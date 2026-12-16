"""
Post-processing for Aerial AI Engine.

Handles geo-registration, semantic filtering, attribute enrichment, and event generation.
"""

import math
from dataclasses import dataclass
from typing import Any
from uuid import UUID, uuid4

import numpy as np
from shapely.geometry import Point, Polygon, shape

from aerial.config import settings
from aerial.logging import get_logger
from aerial.metrics import EVENTS_EMITTED, increment_counter
from aerial.perception.geo import GeoProjector, GeoRegistrationResult, create_projector_from_metadata
from aerial.queue.events import Event, get_event_publisher

logger = get_logger(__name__)


@dataclass
class EnrichedDetection:
    """Detection with geo-registration and attributes."""
    detection_id: UUID
    frame_id: UUID
    track_id: UUID | None
    class_name: str
    class_id: int
    confidence: float
    bbox: list[float]  # [x, y, w, h] normalized
    polygon: list[list[float]] | None  # [[lon, lat], ...]
    geo_location: GeoRegistrationResult | None
    attributes: dict[str, Any]
    timestamp_ns: int


class SemanticFilter:
    """Filters detections based on semantic rules."""

    def __init__(self, config: dict[str, Any] | None = None):
        self.config = config or {}
        self.min_size_pixels = self.config.get("min_size_pixels", 100)
        self.max_size_pixels = self.config.get("max_size_pixels", 50000)
        self.allowed_classes = self.config.get("allowed_classes", None)
        self.denied_classes = self.config.get("denied_classes", [])
        self.min_confidence = self.config.get("min_confidence", 0.1)
        self.min_persistence = self.config.get("min_persistence", 1)  # frames
        self.zone_filters: dict[str, dict] = self.config.get("zones", {})

    def filter(
        self,
        detections: list[EnrichedDetection],
        frame_shape: tuple[int, int],
        track_history: dict[UUID, list[dict]] | None = None,
    ) -> list[EnrichedDetection]:
        """Apply all semantic filters."""
        filtered = []

        for det in detections:
            # Size filter
            bbox = det.bbox
            w_px = bbox[2] * frame_shape[1]
            h_px = bbox[3] * frame_shape[0]
            area = w_px * h_px

            if area < self.min_size_pixels:
                continue
            if area > self.max_size_pixels:
                continue

            # Confidence filter
            if det.confidence < self.min_confidence:
                continue

            # Class filter
            if self.allowed_classes and det.class_name not in self.allowed_classes:
                continue
            if det.class_name in self.denied_classes:
                continue

            # Persistence filter (track must exist for N frames)
            if track_history and det.track_id:
                history = track_history.get(det.track_id, [])
                if len(history) < self.min_persistence:
                    continue

            # Zone filter
            if self.zone_filters and det.geo_location:
                if not self._check_zones(det):
                    continue

            filtered.append(det)

        return filtered

    def _check_zones(self, det: EnrichedDetection) -> bool:
        """Check if detection passes zone filters."""
        if not det.geo_location:
            return True

        point = Point(det.geo_location.lon, det.geo_location.lat)

        for zone_name, zone_config in self.zone_filters.items():
            zone_type = zone_config.get("type", "inclusion")
            zone_polygon = zone_config.get("polygon")

            if not zone_polygon:
                continue

            try:
                polygon = shape(zone_polygon)
                inside = polygon.contains(point)

                if zone_type == "inclusion" and not inside:
                    return False
                elif zone_type == "exclusion" and inside:
                    return False
            except Exception:
                continue

        return True


class AttributeEnricher:
    """Enriches detections with additional attributes."""

    def __init__(self):
        pass

    def enrich(
        self,
        detections: list[EnrichedDetection],
        frame_image: np.ndarray | None = None,
    ) -> list[EnrichedDetection]:
        """Add attributes to detections."""
        for det in detections:
            # Dominant color (if frame available)
            if frame_image is not None:
                det.attributes["color"] = self._extract_dominant_color(
                    frame_image, det.bbox
                )

            # Orientation (for vehicles)
            if det.class_name in ["car", "truck", "bus", "motorcycle", "bicycle"]:
                det.attributes["orientation"] = self._estimate_orientation(det)

            # Size category
            det.attributes["size_category"] = self._categorize_size(det)

            # Speed estimate (if track history available)
            # This would need track history - placeholder
            # det.attributes["speed_kmh"] = ...

        return detections

    def _extract_dominant_color(self, frame: np.ndarray, bbox: list[float]) -> str:
        """Extract dominant color from detection region."""
        h, w = frame.shape[:2]
        x = int(bbox[0] * w)
        y = int(bbox[1] * h)
        bw = int(bbox[2] * w)
        bh = int(bbox[3] * h)

        # Clamp to frame
        x = max(0, min(x, w - 1))
        y = max(0, min(y, h - 1))
        bw = max(1, min(bw, w - x))
        bh = max(1, min(bh, h - y))

        roi = frame[y:y+bh, x:x+bw]
        if roi.size == 0:
            return "unknown"

        # Simple average color
        avg_color = np.mean(roi.reshape(-1, 3), axis=0)
        r, g, b = avg_color

        # Basic color naming
        if r > 200 and g > 200 and b > 200:
            return "white"
        elif r < 50 and g < 50 and b < 50:
            return "black"
        elif r > g and r > b:
            return "red"
        elif g > r and g > b:
            return "green"
        elif b > r and b > g:
            return "blue"
        elif r > 150 and g > 150:
            return "yellow"
        elif r > 150 and b > 150:
            return "magenta"
        elif g > 150 and b > 150:
            return "cyan"
        else:
            return "gray"

    def _estimate_orientation(self, det: EnrichedDetection) -> str:
        """Estimate object orientation from bbox aspect ratio."""
        w, h = det.bbox[2], det.bbox[3]
        aspect = w / h if h > 0 else 1.0

        if aspect > 2.0:
            return "horizontal"
        elif aspect < 0.5:
            return "vertical"
        else:
            return "square"

    def _categorize_size(self, det: EnrichedDetection) -> str:
        """Categorize detection size."""
        area = det.bbox[2] * det.bbox[3]
        if area < 0.001:
            return "tiny"
        elif area < 0.01:
            return "small"
        elif area < 0.1:
            return "medium"
        else:
            return "large"


class EventGenerator:
    """Generates events from detection and track changes."""

    def __init__(self):
        self.publisher = get_event_publisher()
        self.previous_tracks: dict[UUID, dict] = {}  # track_uuid -> track info
        self.previous_detections: set[UUID] = set()

    async def generate_events(
        self,
        current_detections: list[EnrichedDetection],
        current_tracks: list[dict],
        frame_id: UUID,
        timestamp_ns: int,
        job_id: UUID | None = None,
        stream_id: UUID | None = None,
        zones: list[dict] | None = None,
    ) -> list[Event]:
        """Generate events from state changes."""
        events = []
        current_track_uuids = {t.get("track_uuid") for t in current_tracks if t.get("track_uuid")}
        current_detection_uuids = {d.detection_id for d in current_detections}

        # Track events
        for track in current_tracks:
            track_uuid = track.get("track_uuid")
            if not track_uuid:
                continue

            track_uuid = UUID(track_uuid) if isinstance(track_uuid, str) else track_uuid
            prev = self.previous_tracks.get(track_uuid)

            if prev is None:
                # New track
                events.append(Event.create(
                    event_type="track_start",
                    data=track,
                    job_id=job_id,
                    stream_id=stream_id,
                ))
            else:
                # Check for zone transitions
                if zones and track.get("geo_location"):
                    zone_events = self._check_zone_transitions(
                        track, prev, zones, job_id, stream_id, timestamp_ns
                    )
                    events.extend(zone_events)

                # Check for attribute changes
                attr_events = self._check_attribute_changes(
                    track, prev, job_id, stream_id, timestamp_ns
                )
                events.extend(attr_events)

            self.previous_tracks[track_uuid] = track

        # Lost tracks
        for track_uuid, prev in list(self.previous_tracks.items()):
            if track_uuid not in current_track_uuids:
                events.append(Event.create(
                    event_type="track_lost",
                    data=prev,
                    job_id=job_id,
                    stream_id=stream_id,
                ))
                del self.previous_tracks[track_uuid]

        # Detection events (new detections not associated with tracks yet)
        for det in current_detections:
            if det.detection_id not in self.previous_detections:
                events.append(Event.create(
                    event_type="detection_new",
                    data={
                        "detection_id": str(det.detection_id),
                        "frame_id": str(det.frame_id),
                        "track_id": str(det.track_id) if det.track_id else None,
                        "class_name": det.class_name,
                        "class_id": det.class_id,
                        "confidence": det.confidence,
                        "bbox": det.bbox,
                        "geo_location": {
                            "lat": det.geo_location.lat,
                            "lon": det.geo_location.lon,
                            "alt": det.geo_location.alt,
                            "uncertainty_m": det.geo_location.uncertainty_m,
                        } if det.geo_location else None,
                        "attributes": det.attributes,
                    },
                    job_id=job_id,
                    stream_id=stream_id,
                ))

        self.previous_detections = current_detection_uuids

        # Publish events
        if events:
            await self.publisher.publish_batch(events)

        # Record metrics
        for event in events:
            increment_counter(EVENTS_EMITTED, {"event_type": event.event_type})

        return events

    def _check_zone_transitions(
        self,
        current: dict,
        previous: dict,
        zones: list[dict],
        job_id: UUID | None,
        stream_id: UUID | None,
        timestamp_ns: int,
    ) -> list[Event]:
        """Check for zone enter/exit events."""
        events = []

        if not current.get("geo_location") or not previous.get("geo_location"):
            return events

        curr_geo = current["geo_location"]
        prev_geo = previous["geo_location"]

        curr_point = Point(curr_geo["lon"], curr_geo["lat"])
        prev_point = Point(prev_geo["lon"], prev_geo["lat"])

        for zone in zones:
            zone_id = zone.get("zone_id")
            zone_name = zone.get("name", "Unknown")
            zone_polygon = zone.get("polygon")

            if not zone_polygon:
                continue

            try:
                polygon = shape(zone_polygon)
                curr_inside = polygon.contains(curr_point)
                prev_inside = polygon.contains(prev_point)

                if curr_inside and not prev_inside:
                    events.append(Event.create(
                        event_type="zone_enter",
                        data={
                            "track_id": current.get("track_uuid"),
                            "zone_id": zone_id,
                            "zone_name": zone_name,
                            "geo_location": curr_geo,
                        },
                        job_id=job_id,
                        stream_id=stream_id,
                    ))
                elif not curr_inside and prev_inside:
                    events.append(Event.create(
                        event_type="zone_exit",
                        data={
                            "track_id": current.get("track_uuid"),
                            "zone_id": zone_id,
                            "zone_name": zone_name,
                            "geo_location": curr_geo,
                            "dwell_time_sec": current.get("track_duration_sec", 0),
                        },
                        job_id=job_id,
                        stream_id=stream_id,
                    ))
            except Exception as e:
                logger.warning("zone_check_failed", error=str(e))

        return events

    def _check_attribute_changes(
        self,
        current: dict,
        previous: dict,
        job_id: UUID | None,
        stream_id: UUID | None,
        timestamp_ns: int,
    ) -> list[Event]:
        """Check for significant attribute changes."""
        events = []

        # Compare attributes
        curr_attrs = current.get("attributes", {})
        prev_attrs = previous.get("attributes", {})

        for key in set(curr_attrs.keys()) | set(prev_attrs.keys()):
            curr_val = curr_attrs.get(key)
            prev_val = prev_attrs.get(key)

            if curr_val != prev_val:
                events.append(Event.create(
                    event_type="attribute_change",
                    data={
                        "track_id": current.get("track_uuid"),
                        "attribute": key,
                        "old_value": prev_val,
                        "new_value": curr_val,
                    },
                    job_id=job_id,
                    stream_id=stream_id,
                ))

        return events


class PostProcessor:
    """Main post-processing pipeline."""

    def __init__(
        self,
        geo_enabled: bool = True,
        filter_config: dict | None = None,
        enrich_attributes: bool = True,
        generate_events: bool = True,
    ):
        self.geo_enabled = geo_enabled
        self.filter = SemanticFilter(filter_config)
        self.enricher = AttributeEnricher() if enrich_attributes else None
        self.event_generator = EventGenerator() if generate_events else None
        self.projector: GeoProjector | None = None

    def set_projector(self, projector: GeoProjector) -> None:
        """Set geo-projector for this session."""
        self.projector = projector

    def set_projector_from_metadata(self, metadata: dict, frame_shape: tuple[int, int]) -> None:
        """Create and set projector from frame metadata."""
        if self.geo_enabled:
            self.projector = create_projector_from_metadata(metadata, frame_shape)

    async def process(
        self,
        inference_results: list,  # List of InferenceResult
        frame_shape: tuple[int, int],
        frame_id: UUID,
        timestamp_ns: int,
        frame_image: np.ndarray | None = None,
        metadata: dict | None = None,
        job_id: UUID | None = None,
        stream_id: UUID | None = None,
        track_manager=None,  # TrackManager instance
        zones: list[dict] | None = None,
    ) -> tuple[list[EnrichedDetection], list[Event]]:
        """
        Full post-processing pipeline.

        Returns:
            Tuple of (enriched_detections, events)
        """
        # 1. Convert inference results to detection dicts
        detections = self._inference_to_detections(inference_results, frame_id)

        # 2. Geo-registration
        if self.geo_enabled and self.projector:
            detections = self._geo_register(detections, frame_shape)

        # 3. Semantic filtering
        track_history = {}
        if track_manager:
            track_history = track_manager.track_history
        detections = self.filter.filter(detections, frame_shape, track_history)

        # 4. Attribute enrichment
        if self.enricher:
            detections = self.enricher.enrich(detections, frame_image)

        # 5. Event generation
        events = []
        if self.event_generator and track_manager:
            current_tracks = track_manager.get_active_tracks()
            events = await self.event_generator.generate_events(
                detections, current_tracks, frame_id, timestamp_ns,
                job_id, stream_id, zones
            )

        return detections, events

    def _inference_to_detections(
        self,
        inference_results: list,
        frame_id: UUID,
    ) -> list[EnrichedDetection]:
        """Convert InferenceResult objects to EnrichedDetection list."""
        detections = []

        for result in inference_results:
            for i in range(len(result.boxes)):
                det = EnrichedDetection(
                    detection_id=uuid4(),
                    frame_id=frame_id,
                    track_id=None,  # Will be set by track manager
                    class_name=self._class_id_to_name(int(result.class_ids[i])),
                    class_id=int(result.class_ids[i]),
                    confidence=float(result.scores[i]),
                    bbox=result.boxes[i].tolist(),
                    polygon=None,
                    geo_location=None,
                    attributes={},
                    timestamp_ns=0,  # Will be set by caller
                )
                detections.append(det)

        return detections

    def _geo_register(
        self,
        detections: list[EnrichedDetection],
        frame_shape: tuple[int, int],
    ) -> list[EnrichedDetection]:
        """Apply geo-registration to detections."""
        if not self.projector:
            return detections

        for det in detections:
            result = self.projector.project_bbox(det.bbox, frame_shape)
            if result:
                det.geo_location = result

        return detections

    @staticmethod
    def _class_id_to_name(class_id: int) -> str:
        """Convert COCO class ID to name."""
        names = [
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
        return names[class_id] if class_id < len(names) else f"class_{class_id}"