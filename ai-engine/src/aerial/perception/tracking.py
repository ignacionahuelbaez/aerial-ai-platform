"""
ByteTrack implementation for Aerial AI Engine.

Port of the official ByteTrack tracker (https://github.com/ifzhang/ByteTrack)
adapted for async pipeline integration.
"""

import numpy as np
from dataclasses import dataclass, field
from typing import Any
from uuid import UUID, uuid4

from aerial.config import settings
from aerial.logging import get_logger
from aerial.metrics import (
    TRACKS_ACTIVE,
    TRACKS_CREATED,
    TRACKS_LOST,
    TRACK_DURATION,
    increment_counter,
    observe_histogram,
    set_gauge,
)
from aerial.common.types import TrackedObject, TrackState
from aerial.perception.postprocess import EnrichedDetection

logger = get_logger(__name__)


@dataclass
class STrack:
    """Single track state (internal ByteTrack representation)."""
    track_id: int
    tlwh: np.ndarray  # top-left x, y, width, height (pixel coordinates)
    score: float
    class_id: int
    class_name: str
    frame_id: int
    start_frame: int
    tracklet_len: int = 0
    state: int = 0  # 0=New, 1=Tracked, 2=Lost, 3=Removed
    kalman_filter: Any = None
    smooth_feat: np.ndarray | None = None
    curr_feat: np.ndarray | None = None
    uuid: UUID = field(default_factory=uuid4)

    def __post_init__(self):
        if self.kalman_filter is None:
            self.kalman_filter = KalmanFilter()

    def activate(self, frame_id: int) -> None:
        """Activate a new track."""
        self.frame_id = frame_id
        self.start_frame = frame_id
        self.tracklet_len = 0
        self.state = 1  # Tracked
        self.kalman_filter.initiate(self.tlwh_to_xyah(self.tlwh))

    def re_activate(self, new_track: "STrack", frame_id: int) -> None:
        """Re-activate a lost track with new detection."""
        self.tlwh = new_track.tlwh
        self.score = new_track.score
        self.class_id = new_track.class_id
        self.class_name = new_track.class_name
        self.frame_id = frame_id
        self.tracklet_len = 0
        self.state = 1
        self.kalman_filter.update(self.tlwh_to_xyah(self.tlwh))

    def update(self, new_track: "STrack", frame_id: int) -> None:
        """Update track with matched detection."""
        self.frame_id = frame_id
        self.tracklet_len += 1
        self.tlwh = new_track.tlwh
        self.score = new_track.score
        self.class_id = new_track.class_id
        self.class_name = new_track.class_name
        self.kalman_filter.update(self.tlwh_to_xyah(self.tlwh))

    def mark_lost(self) -> None:
        """Mark track as lost."""
        self.state = 2  # Lost

    def mark_removed(self) -> None:
        """Mark track as removed."""
        self.state = 3  # Removed

    @property
    def is_activated(self) -> bool:
        return self.state == 1

    @property
    def is_lost(self) -> bool:
        return self.state == 2

    @property
    def is_removed(self) -> bool:
        return self.state == 3

    @staticmethod
    def tlwh_to_xyah(tlwh: np.ndarray) -> np.ndarray:
        """Convert tlwh to xyah (center x, center y, aspect ratio, height)."""
        x, y, w, h = tlwh
        return np.array([x + w / 2, y + h / 2, w / h, h], dtype=np.float32)

    @staticmethod
    def xyah_to_tlwh(xyah: np.ndarray) -> np.ndarray:
        """Convert xyah to tlwh."""
        x, y, a, h = xyah
        w = a * h
        return np.array([x - w / 2, y - h / 2, w, h], dtype=np.float32)

    def to_detection_dict(self, frame_shape: tuple[int, int]) -> dict:
        """Convert to detection dictionary with normalized coordinates."""
        h, w = frame_shape
        x, y, w_box, h_box = self.tlwh
        return {
            "track_id": str(self.uuid),
            "class_name": self.class_name,
            "class_id": self.class_id,
            "confidence": float(self.score),
            "bbox": [x / w, y / h, w_box / w, h_box / h],
            "frame_id": self.frame_id,
        }


class KalmanFilter:
    """Kalman filter for track state estimation (constant velocity model)."""

    def __init__(self):
        # State: [x, y, a, h, vx, vy, va, vh]
        self.ndim = 8
        self.dt = 1.0

        # State transition matrix
        self.F = np.eye(self.ndim, dtype=np.float32)
        for i in range(4):
            self.F[i, i + 4] = self.dt

        # Observation matrix (observe x, y, a, h)
        self.H = np.eye(4, self.ndim, dtype=np.float32)

        # Process noise covariance
        self.Q = np.eye(self.ndim, dtype=np.float32)
        self.Q[4:, 4:] *= 0.01  # Velocity noise
        self.Q[:4, :4] *= 0.001  # Position noise

        # Measurement noise covariance
        self.R = np.eye(4, dtype=np.float32)
        self.R[:2, :2] *= 1.0   # Position measurement noise
        self.R[2, 2] *= 0.1     # Aspect ratio noise
        self.R[3, 3] *= 10.0    # Height measurement noise

        # Initial state covariance
        self.P = np.eye(self.ndim, dtype=np.float32) * 100.0

        # State variables
        self.mean: np.ndarray | None = None
        self.covariance: np.ndarray | None = None

    def initiate(self, measurement: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Initialize filter with first measurement."""
        self.mean = np.zeros(self.ndim, dtype=np.float32)
        self.mean[:4] = measurement
        self.mean[4:6] = 0.0  # Initial velocity
        self.mean[6] = 0.0    # Aspect ratio velocity
        self.mean[7] = 0.0    # Height velocity

        self.covariance = self.P.copy()
        return self.mean, self.covariance

    def predict(self) -> None:
        """Predict next state."""
        if self.mean is None or self.covariance is None:
            return
        self.mean = self.F @ self.mean
        self.covariance = self.F @ self.covariance @ self.F.T + self.Q

    def update(self, measurement: np.ndarray) -> None:
        """Update with measurement."""
        if self.mean is None or self.covariance is None:
            return
        # Innovation
        y = measurement - self.H @ self.mean
        S = self.H @ self.covariance @ self.H.T + self.R
        K = self.covariance @ self.H.T @ np.linalg.inv(S)

        self.mean = self.mean + K @ y
        self.covariance = (np.eye(self.ndim) - K @ self.H) @ self.covariance

    def project(self, mean: np.ndarray, covariance: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Project state to measurement space."""
        mean = self.H @ mean
        covariance = self.H @ covariance @ self.H.T + self.R
        return mean, covariance


class ByteTracker:
    """
    ByteTrack multi-object tracker.

    Associates detections to tracks using IoU + Kalman filter prediction.
    Handles low-score detections for track recovery (the "Byte" part).
    """

    def __init__(
        self,
        track_buffer: int = 30,
        match_thresh: float = 0.8,
        min_box_area: float = 10.0,
        mot20: bool = False,
    ):
        self.track_buffer = track_buffer
        self.match_thresh = match_thresh
        self.min_box_area = min_box_area
        self.mot20 = mot20

        self.tracked_tracks: list[STrack] = []
        self.lost_tracks: list[STrack] = []
        self.removed_tracks: list[STrack] = []

        self.frame_id = 0
        self.track_id_count = 0

    def update(
        self,
        detections: np.ndarray,  # [N, 6] x1, y1, x2, y2, score, class_id
        frame_shape: tuple[int, int],
    ) -> list[STrack]:
        """
        Update tracker with new detections.

        Args:
            detections: Array of [x1, y1, x2, y2, score, class_id] in pixel coordinates
            frame_shape: (height, width) of current frame

        Returns:
            List of active tracks
        """
        self.frame_id += 1

        # Convert detections to STrack objects
        det_tracks = self._detections_to_tracks(detections, frame_shape)

        # Separate high and low confidence detections
        high_conf = [t for t in det_tracks if t.score >= settings.inference.confidence_threshold]
        low_conf = [t for t in det_tracks if t.score < settings.inference.confidence_threshold]

        # Predict tracked tracks
        for track in self.tracked_tracks:
            track.kalman_filter.predict()

        # First association: high confidence detections with tracked tracks
        matches, unmatched_tracks, unmatched_dets = self._associate(
            self.tracked_tracks, high_conf, self.match_thresh
        )

        # Update matched tracks
        for track_idx, det_idx in matches:
            track = self.tracked_tracks[track_idx]
            det = high_conf[det_idx]
            track.update(det, self.frame_id)

        # Second association: low confidence detections with unmatched tracks
        if len(unmatched_tracks) > 0 and len(low_conf) > 0:
            matches2, unmatched_tracks2, _ = self._associate(
                [self.tracked_tracks[i] for i in unmatched_tracks],
                low_conf,
                0.5,  # Lower threshold for low-conf
            )
            for track_idx, det_idx in matches2:
                track = self.tracked_tracks[unmatched_tracks[track_idx]]
                det = low_conf[det_idx]
                track.update(det, self.frame_id)
            unmatched_tracks = [unmatched_tracks[i] for i in unmatched_tracks2]

        # Handle unmatched tracked tracks
        for track_idx in unmatched_tracks:
            track = self.tracked_tracks[track_idx]
            if not self.mot20:
                track.mark_lost()
                self.lost_tracks.append(track)

        # Third association: unmatched high-conf detections with lost tracks
        if len(self.lost_tracks) > 0 and len(unmatched_dets) > 0:
            matches3, _, unmatched_dets3 = self._associate(
                self.lost_tracks,
                [high_conf[i] for i in unmatched_dets],
                0.5,
            )
            for track_idx, det_idx in matches3:
                track = self.lost_tracks[track_idx]
                det = high_conf[unmatched_dets[det_idx]]
                track.re_activate(det, self.frame_id)
                self.tracked_tracks.append(track)

            # Remove matched lost tracks
            self.lost_tracks = [t for i, t in enumerate(self.lost_tracks) if i not in [m[0] for m in matches3]]

            unmatched_dets = [unmatched_dets[i] for i in unmatched_dets3]

        # Create new tracks for remaining unmatched high-conf detections
        for det_idx in unmatched_dets:
            det = high_conf[det_idx]
            if det.tlwh[2] * det.tlwh[3] > self.min_box_area:
                new_track = STrack(
                start_frame=self.frame_id,
                    track_id=self.track_id_count,
                    tlwh=det.tlwh,
                    score=det.score,
                    class_id=det.class_id,
                    class_name=det.class_name,
                    frame_id=self.frame_id,
                )
                new_track.activate(self.frame_id)
                self.tracked_tracks.append(new_track)
                self.track_id_count += 1

        # Clean up lost tracks
        self._cleanup_lost_tracks()

        # Update metrics
        self._update_metrics()

        return [t for t in self.tracked_tracks if t.is_activated]

    def _detections_to_tracks(
        self,
        detections: np.ndarray,
        frame_shape: tuple[int, int],
    ) -> list[STrack]:
        """Convert detection array to STrack objects."""
        tracks = []
        for det in detections:
            x1, y1, x2, y2, score, class_id = det
            w = x2 - x1
            h = y2 - y1
            if w <= 0 or h <= 0:
                continue

            # Get class name from COCO classes
            class_names = self._get_class_names()
            class_name = class_names[int(class_id)] if int(class_id) < len(class_names) else f"class_{int(class_id)}"

            track = STrack(
                start_frame=self.frame_id,
                track_id=self.track_id_count,
                tlwh=np.array([x1, y1, w, h], dtype=np.float32),
                score=float(score),
                class_id=int(class_id),
                class_name=class_name,
                frame_id=self.frame_id,
            )
            tracks.append(track)
        return tracks

    def _get_class_names(self) -> list[str]:
        """Get COCO class names."""
        return [
            "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck",
            "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench",
            "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra",
            "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
            "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove",
            "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
            "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
            "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
            "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
            "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
            "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier",
            "toothbrush"
        ]

    def _associate(
        self,
        tracks: list[STrack],
        detections: list[STrack],
        thresh: float,
    ) -> tuple[list[tuple[int, int]], list[int], list[int]]:
        """Associate tracks to detections using IoU."""
        if len(tracks) == 0 or len(detections) == 0:
            return [], list(range(len(tracks))), list(range(len(detections)))

        # Compute IoU matrix
        track_tlwhs = np.array([t.tlwh for t in tracks])
        det_tlwhs = np.array([d.tlwh for d in detections])

        iou_matrix = self._iou_matrix(track_tlwhs, det_tlwhs)

        # Hungarian algorithm (greedy for simplicity)
        matches = []
        matched_tracks = set()
        matched_dets = set()

        # Sort by IoU descending
        indices = np.argwhere(iou_matrix >= thresh)
        if len(indices) > 0:
            ious = iou_matrix[indices[:, 0], indices[:, 1]]
            sorted_idx = np.argsort(ious)[::-1]

            for idx in sorted_idx:
                t_idx, d_idx = indices[idx]
                if t_idx not in matched_tracks and d_idx not in matched_dets:
                    matches.append((t_idx, d_idx))
                    matched_tracks.add(t_idx)
                    matched_dets.add(d_idx)

        unmatched_tracks = [i for i in range(len(tracks)) if i not in matched_tracks]
        unmatched_dets = [i for i in range(len(detections)) if i not in matched_dets]

        return matches, unmatched_tracks, unmatched_dets

    def _iou_matrix(self, boxes1: np.ndarray, boxes2: np.ndarray) -> np.ndarray:
        """Compute IoU matrix between two sets of boxes (tlwh format)."""
        if len(boxes1) == 0 or len(boxes2) == 0:
            return np.zeros((len(boxes1), len(boxes2)), dtype=np.float32)

        # Convert tlwh to x1y1x2y2
        b1_x1 = boxes1[:, 0]
        b1_y1 = boxes1[:, 1]
        b1_x2 = boxes1[:, 0] + boxes1[:, 2]
        b1_y2 = boxes1[:, 1] + boxes1[:, 3]

        b2_x1 = boxes2[:, 0]
        b2_y1 = boxes2[:, 1]
        b2_x2 = boxes2[:, 0] + boxes2[:, 2]
        b2_y2 = boxes2[:, 1] + boxes2[:, 3]

        # Intersection
        xi1 = np.maximum(b1_x1[:, None], b2_x1[None, :])
        yi1 = np.maximum(b1_y1[:, None], b2_y1[None, :])
        xi2 = np.minimum(b1_x2[:, None], b2_x2[None, :])
        yi2 = np.minimum(b1_y2[:, None], b2_y2[None, :])

        iw = np.maximum(0, xi2 - xi1)
        ih = np.maximum(0, yi2 - yi1)
        inter = iw * ih

        # Union
        area1 = boxes1[:, 2] * boxes1[:, 3]
        area2 = boxes2[:, 2] * boxes2[:, 3]
        union = area1[:, None] + area2[None, :] - inter

        return inter / (union + 1e-6)

    def _cleanup_lost_tracks(self) -> None:
        """Remove lost tracks that exceed buffer."""
        to_remove = []
        for track in self.lost_tracks:
            if self.frame_id - track.frame_id > self.track_buffer:
                track.mark_removed()
                to_remove.append(track)

        for track in to_remove:
            self.lost_tracks.remove(track)
            self.removed_tracks.append(track)

    def _update_metrics(self) -> None:
        """Update Prometheus metrics."""
        active_tracks = [t for t in self.tracked_tracks if t.is_activated]
        set_gauge(TRACKS_ACTIVE, len(active_tracks), {"job_id": "video"})

        # Track creation/loss events are handled in TrackManager


class TrackManager:
    """High-level track manager with lifecycle and event generation."""

    def __init__(self, tracker: ByteTracker | None = None):
        self.tracker = tracker or ByteTracker(
            track_buffer=settings.tracking.track_buffer,
            match_thresh=settings.tracking.match_thresh,
            min_box_area=settings.tracking.min_box_area,
            mot20=settings.tracking.mot20,
        )
        self.active_tracks: dict[UUID, STrack] = {}  # uuid -> STrack
        self.track_history: dict[UUID, list[dict]] = {}  # uuid -> list of detection dicts

    def update(
        self,
        inference_results: list,  # List of InferenceResult
        frame_shape: tuple[int, int],
        frame_id: int,
    ) -> list[dict]:
        """
        Update tracks with inference results.

        Returns list of enriched detection dicts with track info.
        """
        # Combine all detections from batch
        all_boxes = []
        all_scores = []
        all_class_ids = []
        all_batch_indices = []

        for result in inference_results:
            if len(result.boxes) > 0:
                all_boxes.append(result.boxes)
                all_scores.append(result.scores)
                all_class_ids.append(result.class_ids)
                all_batch_indices.append(result.batch_indices)

        if not all_boxes:
            # No detections - still need to age tracks
            self.tracker.frame_id = frame_id
            active = self.tracker.update(np.empty((0, 6)), frame_shape)
            return self._tracks_to_detections(active, frame_shape)

        boxes = np.vstack(all_boxes)
        scores = np.hstack(all_scores)
        class_ids = np.hstack(all_class_ids)
        batch_indices = np.hstack(all_batch_indices)

        # Convert normalized xywh to pixel x1y1x2y2
        h, w = frame_shape
        x1 = (boxes[:, 0] - boxes[:, 2] / 2) * w
        y1 = (boxes[:, 1] - boxes[:, 3] / 2) * h
        x2 = (boxes[:, 0] + boxes[:, 2] / 2) * w
        y2 = (boxes[:, 1] + boxes[:, 3] / 2) * h

        detections = np.column_stack([x1, y1, x2, y2, scores, class_ids])

        # Update tracker
        active_tracks = self.tracker.update(detections, frame_shape)

        # Convert to detection dicts with track info
        return self._tracks_to_detections(active_tracks, frame_shape)

    def _tracks_to_detections(self, tracks: list[STrack], frame_shape: tuple[int, int]) -> list[TrackedObject]:
        """Convert active tracks to TrackedObject objects."""
        tracked_objects = []
        for track in tracks:
            det = track.to_detection_dict(frame_shape)
            det["track_uuid"] = str(track.uuid)
            det["track_state"] = "active"

            # Maintain history
            if track.uuid not in self.track_history:
                self.track_history[track.uuid] = []
            self.track_history[track.uuid].append(det)

            # Limit history size
            if len(self.track_history[track.uuid]) > 100:
                self.track_history[track.uuid] = self.track_history[track.uuid][-100:]

            # Create TrackedObject
            tracked_obj = TrackedObject(
                track_id=track.track_id,
                detection=EnrichedDetection(
                    detection_id=track.uuid,
                    frame_id=track.uuid,  # placeholder
                    track_id=track.track_id,
                    class_name=track.class_name,
                    class_id=track.class_id,
                    confidence=track.score,
                    bbox=det["bbox"],
                    polygon=None,
                    geo_location=None,
                    attributes={},
                    timestamp_ns=0,
                ),
                state=TrackState.ACTIVE,
                trajectory=[(p["bbox"][0] + p["bbox"][2] / 2, p["bbox"][1] + p["bbox"][3] / 2) for p in self.track_history.get(track.uuid, [])],
                velocity=(0.0, 0.0),
                age=track.tracklet_len,
                time_since_update=0,
                class_name=track.class_name,
                class_id=track.class_id,
                confidence=track.score,
                bbox_norm=det["bbox"],
            )
            tracked_objects.append(tracked_obj)

        return tracked_objects

    def get_track_history(self, track_uuid: UUID) -> list[dict]:
        """Get full history for a track."""
        return self.track_history.get(track_uuid, [])

    def get_active_tracks(self) -> list[dict]:
        """Get all currently active tracks."""
        active = [t for t in self.tracker.tracked_tracks if t.is_activated]
        return [t.to_detection_dict((640, 640)) for t in active]  # placeholder shape

    def get_all_tracks(self) -> list:
        """Get all tracks (active + lost), deduplicated by track_id."""
        all_tracks = self.tracker.tracked_tracks + self.tracker.lost_tracks
        # Deduplicate by track_id, keeping the most recent (last) occurrence
        seen_ids = set()
        unique_tracks = []
        for track in reversed(all_tracks):
            if track.track_id not in seen_ids:
                seen_ids.add(track.track_id)
                unique_tracks.append(track)
        unique_tracks.reverse()  # Restore original order
        return [
            {
                "track_id": t.track_id,
                "class_name": t.class_name,
                "class_id": t.class_id,
                "state": "ACTIVE" if t.is_activated else "LOST",
                "first_frame": t.start_frame,
                "last_frame": t.frame_id,
                "total_frames": t.tracklet_len,
                "trajectory": [p for p in self.track_history.get(t.uuid, [])],
                "velocity_avg": [0.0, 0.0],
                "distance_traveled_norm": 0.0,
                "confidence_avg": 0.0,
            }
            for t in unique_tracks
        ]