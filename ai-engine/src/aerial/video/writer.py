"""
Output writer for Aerial AI Engine video processing.

Generates multiple output formats:
- Annotated video (MP4)
- Tracks JSON (complete with trajectories)
- Tracks GeoJSON (for GIS visualization)
- Motion summary (JSON + CSV)
- Summary text report
"""

import csv
import json
import time
from pathlib import Path
from typing import Any
from dataclasses import dataclass, asdict

import cv2


def _to_python_native(val: Any) -> Any:
    """Convert numpy types to Python native types for JSON serialization."""
    if isinstance(val, (bool, int, float, str)) or val is None:
        return val
    elif isinstance(val, (list, tuple)):
        return [_to_python_native(v) for v in val]
    elif isinstance(val, dict):
        return {_to_python_native(k): _to_python_native(v) for k, v in val.items()}
    elif hasattr(val, 'item'):  # numpy scalar
        return val.item()
    elif hasattr(val, '__iter__'):
        return [_to_python_native(v) for v in val]
    else:
        return str(val)
import numpy as np

from aerial.tracking.manager import TrackedObject, TrackState
from aerial.logging import get_logger

logger = get_logger(__name__)


@dataclass
class ProcessingStats:
    """Statistics for processing summary."""
    total_frames: int = 0
    frames_processed: int = 0
    frames_skipped: int = 0
    total_detections: int = 0
    total_tracks: int = 0
    active_tracks_at_end: int = 0
    processing_time_sec: float = 0.0
    inference_time_total_sec: float = 0.0
    tracking_time_total_sec: float = 0.0
    start_time: float = 0.0
    end_time: float = 0.0
    errors: list[str] = None
    
    def __post_init__(self):
        if self.errors is None:
            self.errors = []


@dataclass
class ProcessingResult:
    """Result of video processing."""
    success: bool
    stats: ProcessingStats
    output_dir: str
    video_path: str | None = None
    tracks_json_path: str | None = None
    tracks_geojson_path: str | None = None
    motion_csv_path: str | None = None
    summary_path: str | None = None


class OutputWriter:
    """
    Writes multiple output formats for video processing results.
    """
    
    def __init__(self, output_dir: Path, config: dict):
        self.output_dir = Path(output_dir)
        self.config = config
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.video_writer: cv2.VideoWriter | None = None
        self.tracks_file = None
        self.geojson_file = None
        self.motion_csv_file = None
        self.summary_file = None
        
        # Accumulated data
        self.all_tracks: list = []
        self.frame_detections: list = []
        self.track_counter = 0
        
        # Config
        self.video_codec = config.get("video_codec", "mp4v")
        self.save_annotated = config.get("save_annotated", True)
        self.save_tracks_json = config.get("save_tracks_json", True)
        self.save_tracks_geojson = config.get("save_tracks_geojson", True)
        self.save_motion_csv = config.get("save_motion_csv", True)
        self.save_summary = config.get("save_summary", True)
        self.annotations_config = config.get("annotations", {})
    
    def initialize(self, fps: float, resolution: tuple[int, int], codec: str | None = None) -> None:
        """Initialize video writer and output files."""
        self.fps = fps
        self.resolution = resolution  # (width, height)
        self.video_codec = codec or self.video_codec
        
        # Initialize video writer
        if self.save_annotated:
            fourcc = cv2.VideoWriter_fourcc(*self.video_codec)
            video_path = self.output_dir / "annotated_video.mp4"
            self.video_writer = cv2.VideoWriter(
                str(video_path),
                fourcc,
                fps,
                resolution,
            )
            if not self.video_writer.isOpened():
                logger.warning("video_writer_failed", path=str(video_path))
            else:
                logger.info("video_writer_initialized", path=str(video_path), fps=fps, resolution=resolution)
        
        # Open JSON files for streaming writes
        if self.save_tracks_json:
            tracks_path = self.output_dir / "tracks.json"
            self.tracks_file = open(tracks_path, 'w')
            # Don't write opening here - _write_tracks_json will write complete JSON
        
        if self.save_tracks_geojson:
            geojson_path = self.output_dir / "tracks.geojson"
            self.geojson_file = open(geojson_path, 'w')
            # Don't write opening here - _write_geojson will write complete GeoJSON
        
        # CSV for motion summary
        if self.save_motion_csv:
            csv_path = self.output_dir / "motion_summary.csv"
            self.motion_csv_file = open(csv_path, 'w', newline='')
            csv_writer = csv.writer(self.motion_csv_file)
            csv_writer.writerow([
                "track_id", "class_name", "class_id", "state",
                "first_frame", "last_frame", "duration_frames", "duration_sec",
                "distance_pixels", "distance_norm", "speed_avg_px_frame",
                "speed_max_px_frame", "direction_changes",
                "confidence_avg", "confidence_min", "bbox_area_avg_norm",
                "total_detections"
            ])
        
        logger.info("output_writer_initialized", output_dir=str(self.output_dir))
    
    def write_frame(
        self,
        frame: np.ndarray,
        tracked_objects: list,
        frame_id: int,
    ) -> None:
        """Write annotated frame to video and update tracking data."""
        # Write annotated frame to video
        if self.save_annotated and self.video_writer and self.video_writer.isOpened():
            self.video_writer.write(frame)
        
        # Update track data for final output
        for obj in tracked_objects:
            self._accumulate_track_data(obj, frame_id=frame_id)
    
    def _accumulate_track_data(self, obj: Any, frame_id: int) -> None:
        """Accumulate track data for final output generation."""
        track_id = obj.track_id
        
        # Find or create track record
        track_record = next((t for t in self.all_tracks if t["track_id"] == track_id), None)
        if track_record is None:
            track_record = {
                "track_id": track_id,
                "class_name": obj.class_name,
                "class_id": obj.class_id,
                "state": obj.state.value if hasattr(obj.state, 'value') else str(obj.state),
                "first_frame": frame_id,
                "last_frame": frame_id,
                "total_frames": 1,
                "trajectory": [],
                "velocity_history": [],
                "bbox_history": [],
                "confidence_history": [],
                "frame_ids": [frame_id],
            }
            self.all_tracks.append(track_record)
        else:
            track_record["last_frame"] = frame_id
            track_record["total_frames"] += 1
            track_record["frame_ids"].append(frame_id)
        
        # Update trajectory (normalized coordinates)
        if obj.trajectory:
            track_record["trajectory"] = obj.trajectory.copy()
        
        # Update velocity
        if obj.velocity != (0.0, 0.0):
            track_record["velocity_history"].append({
                "frame": frame_id,
                "vx": obj.velocity[0],
                "vy": obj.velocity[1],
            })
        
        # Update bbox history
        if hasattr(obj, 'bbox_norm') and obj.bbox_norm:
            track_record["bbox_history"].append({
                "frame": frame_id,
                "bbox": obj.bbox_norm,
                "confidence": obj.confidence,
            })
            track_record["confidence_history"].append(obj.confidence)
        
        # Update state
        track_record["state"] = obj.state.value if hasattr(obj.state, 'value') else str(obj.state)
    
    def finalize(self, tracks: list, stats: ProcessingStats) -> dict:
        """Finalize all outputs and return paths."""
        output_paths = {}
        
        # Finalize video
        if self.video_writer:
            self.video_writer.release()
            self.video_writer = None
            output_paths["video"] = str(self.output_dir / "annotated_video.mp4")
            logger.info("video_finalized", path=output_paths["video"])
        
        # Finalize tracks JSON
        if self.save_tracks_json and self.tracks_file:
            self._write_tracks_json(tracks, stats)
            self.tracks_file.close()
            self.tracks_file = None
            output_paths["tracks_json"] = str(self.output_dir / "tracks.json")
        
        # Finalize GeoJSON
        if self.save_tracks_geojson and self.geojson_file:
            self._write_geojson(tracks)
            self.geojson_file.close()
            self.geojson_file = None
            output_paths["geojson"] = str(self.output_dir / "tracks.geojson")
        
        # Finalize motion CSV
        if self.save_motion_csv and self.motion_csv_file:
            self._write_motion_csv(tracks)
            self.motion_csv_file.close()
            self.motion_csv_file = None
            output_paths["motion_csv"] = str(self.output_dir / "motion_summary.csv")
        
        # Finalize summary
        if self.save_summary:
            summary_path = self._write_summary(tracks, stats)
            output_paths["summary"] = str(summary_path)
        
        logger.info("outputs_finalized", paths=list(output_paths.values()))
        return output_paths
    
    def _write_tracks_json(self, tracks: list, stats: ProcessingStats) -> None:
        """Write complete tracks JSON."""
        for t in tracks:
            traj = t.get('trajectory', []) if isinstance(t, dict) else getattr(t, 'trajectory', [])
            print(f"  Track: id={t.get('track_id', getattr(t, 'track_id', 'N/A'))}, class={t.get('class_name', getattr(t, 'class_name', 'N/A'))}, traj_len={len(traj)}")
        # Build metadata
        metadata = {
            "processing_timestamp_ns": int(time.time() * 1e9),
            "video_fps": getattr(self, 'fps', 30.0),
            "video_resolution": list(getattr(self, 'resolution', [640, 640])),
            "total_frames": stats.total_frames,
            "frames_processed": stats.frames_processed,
            "processing_time_sec": stats.processing_time_sec,
            "inference_time_sec": stats.inference_time_total_sec,
            "tracking_time_sec": stats.tracking_time_total_sec,
            "effective_fps": stats.effective_fps,
            "avg_inference_ms": stats.avg_inference_ms,
            "model": "yolo11n",
            "tracking_config": {
                "track_buffer": 30,
                "match_thresh": 0.8,
                "min_box_area": 10.0,
            },
        }
        
        # Prepare track features - use self.all_tracks (accumulated during frame processing)
        features = []
        for track in tracks:
            # Calculate summary metrics
            trajectory = track.get("trajectory", [])
            velocity_history = track.get("velocity_history", [])
            confidence_history = track.get("confidence_history", [])
            bbox_history = track.get("bbox_history", [])
            
            # Convert trajectory points to Python floats (handle numpy floats)
            traj_points = []
            for p in trajectory:
                if isinstance(p, (list, tuple)) and len(p) >= 2:
                    traj_points.append((float(p[0]), float(p[1])))
                elif isinstance(p, (int, float)):
                    traj_points.append((float(p), 0.0))
                else:
                    traj_points.append((0.0, 0.0))
            
            distance_norm = 0.0
            if len(traj_points) >= 2:
                for i in range(1, len(traj_points)):
                    dx = traj_points[i][0] - traj_points[i-1][0]
                    dy = traj_points[i][1] - traj_points[i-1][1]
                    distance_norm += (dx**2 + dy**2)**0.5
            
            speed_avg = 0.0
            speed_max = 0.0
            if velocity_history:
                speeds = [(v["vx"]**2 + v["vy"]**2)**0.5 for v in velocity_history]
                speed_avg = sum(speeds) / len(speeds)
                speed_max = max(speeds)
            
            direction_changes = 0
            if len(velocity_history) >= 3:
                for i in range(2, len(velocity_history)):
                    v1 = velocity_history[i-1]
                    v2 = velocity_history[i]
                    dot = v1["vx"] * v2["vx"] + v1["vy"] * v2["vy"]
                    norm1 = (v1["vx"]**2 + v1["vy"]**2)**0.5
                    norm2 = (v2["vx"]**2 + v2["vy"]**2)**0.5
                    if norm1 > 0 and norm2 > 0:
                        cos_angle = dot / (norm1 * norm2)
                        if cos_angle < -0.5:  # > 120 degrees
                            direction_changes += 1
            
            conf_avg = sum(confidence_history) / len(confidence_history) if confidence_history else 0
            conf_min = min(confidence_history) if confidence_history else 0
            
            bbox_areas = [b["bbox"][2] * b["bbox"][3] for b in bbox_history] if bbox_history else []
            bbox_area_avg = sum(bbox_areas) / len(bbox_areas) if bbox_areas else 0
            
            # Create GeoJSON feature
            feature = {
                "type": "Feature",
                "id": f"track_{track['track_id']}",
                "geometry": {
                    "type": "LineString",
                    "coordinates": traj_points if traj_points else [[0, 0]]
                },
                "properties": {
                    "track_id": track["track_id"],
                    "class_name": track["class_name"],
                    "class_id": track["class_id"],
                    "state": track["state"],
                    "first_frame": track["first_frame"],
                    "last_frame": track["last_frame"],
                    "total_frames": track["total_frames"],
                    "duration_frames": track["total_frames"],
                    "duration_sec": track["total_frames"] / 30.0,  # approximate
                    "distance_norm": round(distance_norm, 6),
                    "speed_avg": round(speed_avg, 6),
                    "speed_max": round(speed_max, 6),
                    "direction_changes": direction_changes,
                    "confidence_avg": round(conf_avg, 4),
                    "confidence_min": round(conf_min, 4),
                    "bbox_area_avg": round(bbox_area_avg, 6),
                    "total_detections": len(bbox_history),
                    "trajectory": trajectory,
                    "velocity_history": velocity_history,
                    "bbox_history": bbox_history,
                    "confidence_history": confidence_history,
                }
            }
            # Convert feature to Python native types for JSON serialization
            features.append(_to_python_native(feature))
        
        # Write JSON
        output = {
            "metadata": metadata,
            "tracks": features,
            "summary": {
                "total_tracks": len(tracks),
                "active_at_end": len([t for t in tracks if t.get("state") == "ACTIVE"]),
                "classes_distribution": self._get_class_distribution(tracks),
                "total_distance_norm": round(sum(
                    sum(((traj[i][0]-traj[i-1][0])**2 + (traj[i][1]-traj[i-1][1])**2)**0.5 
                        for i in range(1, len(traj)))
                    for t in tracks 
                    for traj in [[(float(p[0]), float(p[1])) for p in t.get("trajectory", []) if isinstance(p, (list, tuple)) and len(p) >= 2]]
                    if len(traj) >= 2
                ), 6),
            }
        }
        
        json.dump(_to_python_native(output), self.tracks_file, indent=2)
    
    def _write_geojson(self, tracks: list) -> None:
        """Write complete GeoJSON FeatureCollection."""
        features = []
        for track in tracks:
            trajectory = track.get("trajectory", [])
            if not trajectory:
                continue
            
            # Convert trajectory points to Python floats
            traj_points = []
            for p in trajectory:
                if isinstance(p, (list, tuple)) and len(p) >= 2:
                    traj_points.append((float(p[0]), float(p[1])))
                elif isinstance(p, (int, float)):
                    traj_points.append((float(p), 0.0))
                else:
                    traj_points.append((0.0, 0.0))
            
            feature = {
                "type": "Feature",
                "id": f"track_{track['track_id']}",
                "geometry": {
                    "type": "LineString",
                    "coordinates": traj_points
                },
                "properties": {
                    "track_id": track["track_id"],
                    "class_name": track["class_name"],
                    "class_id": track["class_id"],
                    "state": track["state"],
                    "first_frame": track["first_frame"],
                    "last_frame": track["last_frame"],
                    "total_frames": track["total_frames"],
                    "confidence_avg": round(sum(track.get("confidence_history", [0]))) / max(len(track.get("confidence_history", [1])), 1),
                }
            }
            features.append(_to_python_native(feature))
        
        geojson = {
            "type": "FeatureCollection",
            "features": features
        }
        json.dump(_to_python_native(geojson), self.geojson_file, indent=2)
        self.geojson_file.write('\n')
    
    def _write_motion_csv(self, tracks: list) -> None:
        """Write motion summary CSV."""
        writer = csv.writer(self.motion_csv_file)
        
        for track in tracks:
            trajectory = track.get("trajectory", [])
            velocity_history = track.get("velocity_history", [])
            confidence_history = track.get("confidence_history", [])
            bbox_history = track.get("bbox_history", [])
            
            # Convert trajectory points to Python floats
            traj_points = []
            for p in trajectory:
                if isinstance(p, (list, tuple)) and len(p) >= 2:
                    traj_points.append((float(p[0]), float(p[1])))
                elif isinstance(p, (int, float)):
                    traj_points.append((float(p), 0.0))
                else:
                    traj_points.append((0.0, 0.0))
            
            distance_pixels = 0.0
            distance_norm = 0.0
            if len(traj_points) >= 2:
                for i in range(1, len(traj_points)):
                    dx = (traj_points[i][0] - traj_points[i-1][0]) * 640  # approximate
                    dy = (traj_points[i][1] - traj_points[i-1][1]) * 640
                    dist = (dx**2 + dy**2)**0.5
                    distance_pixels += dist
                    distance_norm += ((traj_points[i][0] - traj_points[i-1][0])**2 + (traj_points[i][1] - traj_points[i-1][1])**2)**0.5
            
            speed_avg = 0.0
            speed_max = 0.0
            if velocity_history:
                speeds = [(v["vx"]**2 + v["vy"]**2)**0.5 for v in velocity_history]
                speed_avg = sum(speeds) / len(speeds)
                speed_max = max(speeds)
            
            direction_changes = 0
            if len(velocity_history) >= 3:
                for i in range(2, len(velocity_history)):
                    v1 = velocity_history[i-1]
                    v2 = velocity_history[i]
                    dot = v1["vx"] * v2["vx"] + v1["vy"] * v2["vy"]
                    norm1 = (v1["vx"]**2 + v1["vy"]**2)**0.5
                    norm2 = (v2["vx"]**2 + v2["vy"]**2)**0.5
                    if norm1 > 0 and norm2 > 0:
                        cos_angle = dot / (norm1 * norm2)
                        if cos_angle < -0.5:
                            direction_changes += 1
            
            conf_avg = sum(confidence_history) / len(confidence_history) if confidence_history else 0
            conf_min = min(confidence_history) if confidence_history else 0
            
            bbox_areas = [b["bbox"][2] * b["bbox"][3] for b in bbox_history] if bbox_history else []
            bbox_area_avg = sum(bbox_areas) / len(bbox_areas) if bbox_areas else 0
            
            writer.writerow([
                track["track_id"],
                track["class_name"],
                track["class_id"],
                track["state"],
                track["first_frame"],
                track["last_frame"],
                track["total_frames"],
                track["total_frames"] / 30.0,
                round(distance_pixels, 2),
                round(distance_norm, 6),
                round(speed_avg, 6),
                round(speed_max, 6),
                direction_changes,
                round(conf_avg, 4),
                round(conf_min, 4),
                round(bbox_area_avg, 6),
                len(bbox_history),
            ])
    
    def _write_summary(self, tracks: list, stats: ProcessingStats) -> Path:
        """Write human-readable summary."""
        summary_path = self.output_dir / "summary.txt"
        
        with open(summary_path, 'w') as f:
            f.write("AERIAL AI PLATFORM - VIDEO PROCESSING SUMMARY\n")
            f.write("=" * 60 + "\n\n")
            
            f.write(f"Video Source: {getattr(self, 'source', 'unknown')}\n")
            f.write(f"Processing Time: {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(stats.start_time))}\n")
            f.write(f"Duration: {stats.processing_time_sec:.1f} seconds\n\n")
            
            f.write("VIDEO PROPERTIES:\n")
            f.write(f"  FPS: {getattr(self, 'fps', 'N/A')}\n")
            f.write(f"  Resolution: {getattr(self, 'resolution', 'N/A')}\n")
            f.write(f"  Total Frames: {stats.total_frames}\n")
            f.write(f"  Frames Processed: {stats.frames_processed}\n")
            f.write(f"  Frames Skipped: {stats.frames_skipped}\n\n")
            
            f.write("PERFORMANCE:\n")
            f.write(f"  Effective FPS: {stats.effective_fps:.1f}\n")
            f.write(f"  Avg Inference: {stats.avg_inference_ms:.1f} ms\n")
            f.write(f"  Total Inference Time: {stats.inference_time_total_sec:.1f}s\n")
            f.write(f"  Total Tracking Time: {stats.tracking_time_total_sec:.1f}s\n\n")
            
            f.write("DETECTIONS & TRACKS:\n")
            f.write(f"  Total Detections: {stats.total_detections}\n")
            f.write(f"  Total Tracks: {stats.total_tracks}\n")
            f.write(f"  Active Tracks at End: {stats.active_tracks_at_end}\n\n")
            
            f.write("TRACKS BY CLASS:\n")
            class_dist = self._get_class_distribution(tracks)
            for cls, count in sorted(class_dist.items(), key=lambda x: -x[1]):
                f.write(f"  {cls}: {count} tracks\n")
            f.write("\n")
            
            f.write("MOTION METRICS:\n")
            total_distance = sum(
                sum(((traj[i][0]-traj[i-1][0])**2 + (traj[i][1]-traj[i-1][1])**2)**0.5 
                    for i in range(1, len(traj)))
                for t in tracks 
                for traj in [[(float(p[0]), float(p[1])) for p in t.get("trajectory", []) if isinstance(p, (list, tuple)) and len(p) >= 2]]
                if len(traj) >= 2
            )
            f.write(f"  Total Distance (norm): {total_distance:.3f}\n")
            
            if stats.errors:
                f.write(f"\nERRORS ({len(stats.errors)}):\n")
                for err in stats.errors[:10]:
                    f.write(f"  - {err}\n")
        
        logger.info("summary_written", path=str(summary_path))
        return summary_path
    
    def _get_class_distribution(self, tracks: list | None = None) -> dict[str, int]:
        """Get distribution of tracks by class."""
        tracks = tracks if tracks is not None else self.all_tracks
        dist = {}
        for track in tracks:
            cls = track.get("class_name", "unknown")
            dist[cls] = dist.get(cls, 0) + 1
        return dist
    
    def close(self) -> None:
        """Close all open resources."""
        if self.video_writer:
            self.video_writer.release()
            self.video_writer = None
        if self.tracks_file:
            self.tracks_file.close()
            self.tracks_file = None
        if self.geojson_file:
            self.geojson_file.close()
            self.geojson_file = None
        if self.motion_csv_file:
            self.motion_csv_file.close()
            self.motion_csv_file = None
        logger.info("output_writer_closed")