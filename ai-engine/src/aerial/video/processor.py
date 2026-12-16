"""
Video processor for Aerial AI Engine.

Orchestrates the complete video processing pipeline:
VideoReader -> PerceptionPipeline -> TrackingManager -> OutputWriter
"""

import asyncio
import time
from pathlib import Path
from dataclasses import dataclass, field
from typing import Any

from aerial.perception.pipeline import PerceptionPipeline, PipelineConfig
from aerial.video.reader import VideoReader, FrameData
from aerial.tracking.manager import TrackingManager
from aerial.video.writer import OutputWriter, ProcessingResult
from aerial.common.types import TrackState
from aerial.logging import get_logger

logger = get_logger(__name__)


@dataclass
class VideoProcessorConfig:
    """Configuration for video processor."""
    # Perception config
    model_name: str = "yolo11n"
    confidence_threshold: float = 0.25
    iou_threshold: float = 0.45
    max_det: int = 300
    classes: list[int] | None = None
    input_shape: tuple[int, int] = (640, 640)
    letterbox: bool = True
    letterbox_auto: bool = True
    letterbox_stride: int = 32
    
    # Tracking config
    tracking_enabled: bool = True
    track_buffer: int = 30
    match_thresh: float = 0.8
    min_box_area: float = 10.0
    mot20: bool = False
    
    # Video config
    target_fps: float | None = None
    max_frames: int | None = None
    start_frame: int = 0
    
    # Output config
    output_dir: str = "output"
    video_codec: str = "mp4v"
    save_annotated: bool = True
    save_tracks_json: bool = True
    save_tracks_geojson: bool = True
    save_motion_csv: bool = True
    save_summary: bool = True
    
    # Annotation config
    bbox_thickness: int = 2
    font_scale: float = 0.5
    show_track_id: bool = True
    show_confidence: bool = True
    show_class_name: bool = True
    show_trajectory: bool = True
    trajectory_length: int = 30
    trajectory_thickness: int = 2
    color_by_class: bool = True


@dataclass
class ProcessingStats:
    """Statistics for video processing."""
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
    errors: list[str] = field(default_factory=list)
    
    @property
    def effective_fps(self) -> float:
        if self.processing_time_sec > 0:
            return self.frames_processed / self.processing_time_sec
        return 0.0
    
    @property
    def avg_inference_ms(self) -> float:
        if self.frames_processed > 0:
            return (self.inference_time_total_sec * 1000) / self.frames_processed
        return 0.0


class VideoProcessor:
    """
    Main video processor orchestrating the complete pipeline.
    """
    
    def __init__(self, config: VideoProcessorConfig | None = None):
        self.config = config or VideoProcessorConfig()
        self.perception: PerceptionPipeline | None = None
        self.tracker: TrackingManager | None = None
        self.writer: OutputWriter | None = None
        self.reader: VideoReader | None = None
        self.stats = ProcessingStats()
    
    async def initialize(self) -> None:
        """Initialize all pipeline components."""
        logger.info("initializing_video_processor", config=self.config.__dict__)
        
        # Initialize perception pipeline
        pipeline_config = PipelineConfig(
            model_name=self.config.model_name,
            batch_size=1,
            sahi_enabled=False,
            tracking_enabled=self.config.tracking_enabled,
            geo_enabled=False,
            event_generation=False,
            save_annotated=False,
        )
        self.perception = PerceptionPipeline(pipeline_config)
        await self.perception.initialize()
        
        # Initialize tracker
        self.tracker = TrackingManager(
            track_buffer=self.config.track_buffer,
            match_thresh=self.config.match_thresh,
            min_box_area=self.config.min_box_area,
            mot20=self.config.mot20,
        )
        
        logger.info("video_processor_initialized")
    
    async def process_video(self, source: str, output_dir: str | Path) -> ProcessingResult:
        """
        Process a video file end-to-end.
        
        Args:
            source: Path to input video file
            output_dir: Directory for output files
            
        Returns:
            ProcessingResult with stats and output paths
        """
        self.stats.start_time = time.time()
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        try:
            # Initialize reader
            self.reader = VideoReader(
                source=source,
                target_fps=self.config.target_fps,
                max_frames=self.config.max_frames,
                start_frame=self.config.start_frame,
            )
            
            # Initialize writer
            self.writer = OutputWriter(
                output_dir=output_path,
                config={
                    "video_codec": self.config.video_codec,
                    "save_annotated": self.config.save_annotated,
                    "save_tracks_json": self.config.save_tracks_json,
                    "save_tracks_geojson": self.config.save_tracks_geojson,
                    "save_motion_csv": self.config.save_motion_csv,
                    "save_summary": self.config.save_summary,
                    "annotations": {
                        "bbox_thickness": self.config.bbox_thickness,
                        "font_scale": self.config.font_scale,
                        "show_track_id": self.config.show_track_id,
                        "show_confidence": self.config.show_confidence,
                        "show_class_name": self.config.show_class_name,
                        "show_trajectory": self.config.show_trajectory,
                        "trajectory_length": self.config.trajectory_length,
                        "trajectory_thickness": self.config.trajectory_thickness,
                        "color_by_class": self.config.color_by_class,
                    }
                }
            )
            
            # Initialize writer with video properties
            self.writer.initialize(
                fps=self.reader.fps if self.config.target_fps is None else self.config.target_fps,
                resolution=self.reader.resolution,
                codec=self.config.video_codec,
            )
            
            logger.info(
                "video_processing_started",
                source=source,
                fps=self.reader.fps,
                resolution=self.reader.resolution,
                total_frames=self.reader.total_frames,
            )
            
            # Process frames
            await self._process_frames()
            
        except Exception as e:
            logger.error("video_processing_failed", error=str(e))
            self.stats.errors.append(str(e))
            raise
        finally:
            self.stats.end_time = time.time()
            self.stats.processing_time_sec = self.stats.end_time - self.stats.start_time
            
            # Finalize outputs BEFORE cleanup (closes file handles)
            if self.writer:
                all_tracks = self.perception.track_manager.get_all_tracks() if self.perception and self.perception.track_manager else []
                self.writer.finalize(
                    tracks=all_tracks,
                    stats=self.stats,
                )
            
            self._cleanup()
        
        return ProcessingResult(
            success=len(self.stats.errors) == 0,
            stats=self.stats,
            output_dir=str(output_path),
            video_path=str(output_path / "annotated_video.mp4") if self.config.save_annotated else None,
            tracks_json_path=str(output_path / "tracks.json"),
            tracks_geojson_path=str(output_path / "tracks.geojson"),
            motion_csv_path=str(output_path / "motion_summary.csv"),
            summary_path=str(output_path / "summary.txt"),
        )
    
    async def _process_frames(self) -> None:
        """Main frame processing loop."""
        if not self.reader or not self.perception or not self.tracker or not self.writer:
            raise RuntimeError("Components not initialized")
        
        frame_count = 0
        max_frames = self.config.max_frames
        frame_interval = self.reader._frame_interval
        
        logger.info("frame_processing_started", max_frames=max_frames, frame_interval=frame_interval)
        
        for frame_data in self.reader:
            self.stats.total_frames += 1
            frame_start = time.time()
            
            try:
                # Skip frames based on target_fps
                if frame_data.frame_id % self.reader._frame_interval != 0:
                    self.stats.frames_skipped += 1
                    continue
                
                # 1. Perception (inference + postprocess)
                infer_start = time.time()
                perception_output = await self.perception.process_image(frame_data.image, frame_id=frame_data.frame_id)
                self.stats.inference_time_total_sec += time.time() - infer_start
                
                # Get tracked objects from perception pipeline (which includes tracking)
                tracked_objects = perception_output.tracks
                detections = perception_output.detections
                self.stats.total_detections += len(detections)
                # Update tracking stats
                if tracked_objects:
                    self.stats.total_tracks = max(self.stats.total_tracks, max(obj.track_id for obj in tracked_objects) + 1)
                active_count = sum(1 for obj in tracked_objects if obj.state == TrackState.ACTIVE)
                self.stats.active_tracks_at_end = active_count
                
                # 3. Annotate frame
                annotated_frame = None
                if self.config.save_annotated:
                    annotated_frame = self._annotate_frame(
                        frame_data.image,
                        tracked_objects,
                    )
                
                # 4. Write output
                self.writer.write_frame(
                    frame=annotated_frame if annotated_frame is not None else frame_data.image,
                    tracked_objects=tracked_objects,
                    frame_id=frame_data.frame_id,
                )
                
                self.stats.frames_processed += 1
                
                # Progress logging
                if self.stats.frames_processed % 30 == 0:
                    elapsed = time.time() - self.stats.start_time
                    fps = self.stats.frames_processed / elapsed if elapsed > 0 else 0
                    logger.info(
                        "processing_progress",
                        frame=self.stats.frames_processed,
                        fps=round(fps, 1),
                        detections=len(detections),
                        active_tracks=len([t for t in self.tracker.get_active_tracks() if t.state.value == "ACTIVE"]),
                    )
                
                frame_count += 1
                if max_frames and frame_count >= max_frames:
                    break
                    
            except Exception as e:
                logger.error("frame_processing_error", frame=frame_data.frame_id, error=str(e))
                self.stats.errors.append(f"Frame {frame_data.frame_id}: {e}")
                continue
        
        logger.info(
            "frame_processing_completed",
            frames_processed=self.stats.frames_processed,
            frames_skipped=self.stats.frames_skipped,
            total_detections=self.stats.total_detections,
        )
    
    def _annotate_frame(
        self,
        frame: "np.ndarray",
        tracked_objects: list,
    ) -> "np.ndarray":
        """Annotate frame with bounding boxes, track IDs, and trajectories."""
        import cv2
        
        annotated = frame.copy()
        h, w = frame.shape[:2]
        
        # Color palette for classes
        class_colors = {
            "person": (0, 255, 0),
            "car": (255, 0, 0),
            "bus": (0, 0, 255),
            "truck": (255, 255, 0),
            "motorcycle": (255, 0, 255),
            "bicycle": (0, 255, 255),
        }
        
        # Generate consistent colors for track IDs
        track_colors = {}
        
        def get_track_color(track_id: int) -> tuple[int, int, int]:
            if track_id not in track_colors:
                # Generate consistent color from track_id
                np.random.seed(track_id)
                track_colors[track_id] = tuple(np.random.randint(50, 255, 3).tolist())
            return track_colors[track_id]
        
        for obj in tracked_objects:
            if not hasattr(obj, 'bbox_norm') or not obj.bbox_norm:
                continue
            
            # Denormalize bbox
            x_norm, y_norm, w_norm, h_norm = obj.bbox_norm
            x1 = int((x_norm - w_norm / 2) * w)
            y1 = int((y_norm - h_norm / 2) * h)
            x2 = int((x_norm + w_norm / 2) * w)
            y2 = int((y_norm + h_norm / 2) * h)
            
            # Clamp to frame
            x1 = max(0, min(x1, w - 1))
            y1 = max(0, min(y1, h - 1))
            x2 = max(0, min(x2, w))
            y2 = max(0, min(y2, h))
            
            if x2 <= x1 or y2 <= y1:
                continue
            
            # Determine color
            if self.config.color_by_class:
                color = class_colors.get(obj.class_name, (255, 255, 255))
            else:
                color = get_track_color(obj.track_id)
            
            # Draw bounding box
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, self.config.bbox_thickness)
            
            # Draw trajectory
            if self.config.show_trajectory and len(obj.trajectory) > 1:
                traj_pts = []
                for tx, ty in obj.trajectory[-self.config.trajectory_length:]:
                    px = int(tx * w)
                    py = int(ty * h)
                    if 0 <= px < w and 0 <= py < h:
                        traj_pts.append((px, py))
                
                for i in range(1, len(traj_pts)):
                    cv2.line(annotated, traj_pts[i-1], traj_pts[i], color, self.config.trajectory_thickness)
            
            # Draw label
            label_parts = []
            if self.config.show_track_id:
                label_parts.append(f"ID:{obj.track_id}")
            if self.config.show_class_name:
                label_parts.append(obj.class_name)
            if self.config.show_confidence:
                label_parts.append(f"{obj.confidence:.2f}")
            
            if label_parts:
                label = " | ".join(label_parts)
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, self.config.font_scale, 1)
                cv2.rectangle(annotated, (x1, y1 - th - 4), (x1 + tw + 4, y1), color, -1)
                cv2.putText(annotated, label, (x1 + 2, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, self.config.font_scale, (0, 0, 0), 1)
        
        return annotated
    
    def _cleanup(self) -> None:
        """Clean up resources."""
        if self.reader:
            self.reader.close()
        if self.writer:
            self.writer.close()
        logger.info("video_processor_cleaned_up")


# Convenience function for simple usage
async def process_video(
    source: str,
    output_dir: str | Path,
    config: VideoProcessorConfig | None = None,
) -> Any:
    """
    Convenience function to process a video.
    
    Args:
        source: Input video path
        output_dir: Output directory
        config: Optional configuration
        
    Returns:
        ProcessingResult
    """
    processor = VideoProcessor(config)
    await processor.initialize()
    return await processor.process_video(source, output_dir)