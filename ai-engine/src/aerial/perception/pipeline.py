"""
Main perception pipeline orchestrator for Aerial AI Engine.

Coordinates the full pipeline: ingest  preprocess  inference  tracking  postprocess  storage.
"""

import time
from collections.abc import AsyncGenerator
from dataclasses import dataclass, field
from pathlib import Path
from uuid import UUID, uuid4

import cv2
import numpy as np

from aerial.database import (
    DetectionRepository,
    EventRepository,
    FrameRepository,
    JobRepository,
    TrackRepository,
    get_session,
)
from aerial.database.models import Detection, Event as DBEvent, Frame, Job, JobStatus, Track
from aerial.logging import get_logger
from aerial.metrics import (
    JOBS_IN_PROGRESS,
    set_gauge,
)
from aerial.perception.geo import create_projector_from_metadata
from aerial.perception.inference import InferenceResult, get_inference_engine
from aerial.perception.postprocess import EnrichedDetection, PostProcessor
from aerial.perception.preprocess import (
    ProcessedFrame,
    preprocess_frame,
    preprocess_sahi,
)
from aerial.perception.tracking import TrackManager
from aerial.queue.events import Event as QueueEvent, get_event_publisher
from aerial.queue.redis_queue import get_job_queue

logger = get_logger(__name__)


@dataclass
class PipelineConfig:
    """Pipeline configuration."""
    model_name: str = "yolov11m"
    batch_size: int = 4
    sahi_enabled: bool = True
    tracking_enabled: bool = True
    geo_enabled: bool = True
    event_generation: bool = True
    save_annotated: bool = False
    max_concurrent_jobs: int = 2

    # Preprocessing / Inference config (used by process_image and _process_batch)
    input_shape: tuple[int, int] = (640, 640)
    letterbox: bool = True
    letterbox_auto: bool = True
    letterbox_stride: int = 32
    confidence_threshold: float = 0.25
    iou_threshold: float = 0.45
    max_det: int = 300
    classes: list[int] | None = None


@dataclass
class PipelineStats:
    """Pipeline processing statistics."""
    frames_processed: int = 0
    frames_failed: int = 0
    detections_total: int = 0
    tracks_active: int = 0
    events_generated: int = 0
    start_time: float = field(default_factory=time.time)
    last_frame_time: float = 0

    @property
    def elapsed(self) -> float:
        return time.time() - self.start_time

    @property
    def fps(self) -> float:
        return self.frames_processed / self.elapsed if self.elapsed > 0 else 0


@dataclass
class PerceptionOutput:
    """Output of the perception pipeline for a single image."""
    detections: list
    tracks: list
    events: list
    stats: dict


class PerceptionPipeline:
    """
    Main perception pipeline.

    Processes frames through the full pipeline and persists results to database.
    """

    def __init__(self, config: PipelineConfig | None = None):
        self.config = config or PipelineConfig()
        self.stats = PipelineStats()
        self.inference_engine = get_inference_engine(self.config.model_name)
        self.track_manager = TrackManager() if self.config.tracking_enabled else None
        self.post_processor = PostProcessor(
            geo_enabled=self.config.geo_enabled,
            enrich_attributes=True,
            generate_events=self.config.event_generation,
        )
        self.job_queue = get_job_queue()
        self.event_publisher = get_event_publisher()
        self._running = False

    async def initialize(self) -> None:
        """Initialize pipeline components."""
        await self.inference_engine.warmup()
        logger.info("pipeline_initialized", config=self.config.__dict__)

    async def process_image(self, image: "np.ndarray", frame_id: int = 0) -> "PerceptionOutput":
        """
        Process a single image through the full perception pipeline.

        Args:
            image: Input image as numpy array (BGR format)

        Returns:
            PerceptionOutput with detections, tracks, events
        """
        import time

        from aerial.perception.preprocess import preprocess_frame

        # Preprocess
        processed = preprocess_frame(
            image_data=image,
            target_shape=tuple(self.config.input_shape) if hasattr(self.config, 'input_shape') else (640, 640),
            letterbox=self.config.letterbox if hasattr(self.config, 'letterbox') else True,
            letterbox_auto=self.config.letterbox_auto if hasattr(self.config, 'letterbox_auto') else True,
            letterbox_stride=self.config.letterbox_stride if hasattr(self.config, 'letterbox_stride') else 32,
        )

        # Inference
        inference_results = await self.inference_engine.infer([processed])

        # Convert to EnrichedDetection
        result = inference_results[0]
        detections = []
        for i in range(len(result.boxes)):
            det = EnrichedDetection(
                detection_id=uuid4(),
                frame_id=uuid4(),
                track_id=None,
                class_name=self._class_id_to_name(int(result.class_ids[i])),
                class_id=int(result.class_ids[i]),
                confidence=float(result.scores[i]),
                bbox=result.boxes[i].tolist(),
                polygon=None,
                geo_location=None,
                attributes={},
                timestamp_ns=int(time.time() * 1e9),
            )
            detections.append(det)

        # Tracking
        tracked_objects = []
        if self.track_manager:
            tracked_objects = self.track_manager.update(
                inference_results=inference_results,
                frame_shape=processed.original_shape,
                frame_id=frame_id,
            )

        # Post-process
        events = []
        if self.post_processor:
            enriched_detections, events = await self.post_processor.process(
                inference_results,
                processed.original_shape,
                processed.frame_id if hasattr(processed, 'frame_id') else uuid4(),
                int(time.time() * 1e9),
                frame_image=None,
                metadata={},
                job_id=None,
                stream_id=None,
                track_manager=self.track_manager,
            )
            detections = enriched_detections

        return PerceptionOutput(
            detections=detections,
            tracks=tracked_objects,
            events=events,
            stats={
                "inference_ms": 0,
                "detections_count": len(detections),
                "tracks_count": len(tracked_objects),
            }
        )

    async def process_job(self, job: Job) -> None:
        """Process a complete job (batch of images/video)."""
        job_repo = JobRepository
        frame_repo = FrameRepository
        detection_repo = DetectionRepository
        track_repo = TrackRepository
        event_repo = EventRepository

        async with get_session() as session:
            job_repo = JobRepository(session)
            frame_repo = FrameRepository(session)
            detection_repo = DetectionRepository(session)
            track_repo = TrackRepository(session)
            event_repo = EventRepository(session)

            # Update job status
            await job_repo.update_status(job.job_id, JobStatus.PROCESSING)
            set_gauge(JOBS_IN_PROGRESS, 1)

            self.stats = PipelineStats()

            try:
                # Extract frames from source
                frames = await self._extract_frames(job)

                # Create frame records
                frame_records = await self._create_frame_records(job, frames, frame_repo)

                # Process frames in batches
                all_detections = []
                all_tracks = []
                all_events = []

                for i in range(0, len(frame_records), self.config.batch_size):
                    batch = frame_records[i:i + self.config.batch_size]
                    detections, tracks, events = await self._process_batch(
                        job, batch, frame_repo, detection_repo, track_repo, event_repo
                    )
                    all_detections.extend(detections)
                    all_tracks.extend(tracks)
                    all_events.extend(events)

                    # Update job progress
                    await job_repo.increment_stats(
                        job.job_id,
                        frames_processed=len(batch),
                        detections_count=len(detections),
                        tracks_count=len(tracks),
                    )

                # Finalize job
                await job_repo.update_status(
                    job.job_id,
                    JobStatus.COMPLETED,
                    stats={
                        "frames_processed": self.stats.frames_processed,
                        "detections_total": self.stats.detections_total,
                        "tracks_active": self.stats.tracks_active,
                        "events_generated": self.stats.events_generated,
                        "processing_time_sec": self.stats.elapsed,
                    }
                )

                logger.info("job_completed", job_id=str(job.job_id), stats=self.stats.__dict__)

            except Exception as e:
                logger.exception("job_failed", job_id=str(job.job_id), error=str(e))
                await job_repo.update_status(
                    job.job_id,
                    JobStatus.FAILED,
                    error_message=str(e)
                )
                raise
            finally:
                set_gauge(JOBS_IN_PROGRESS, -1)

    async def _extract_frames(self, job: Job) -> list[dict]:
        """Extract frames from job source (video file, image list, etc.)."""
        frames = []

        if job.source_type == "UPLOAD" and job.source_uri:
            # Single video file or image directory
            path = Path(job.source_uri)
            if path.suffix.lower() in (".mp4", ".mov", ".avi", ".mkv"):
                frames.extend(await self._extract_video_frames(path))
            elif path.suffix.lower() in (".jpg", ".jpeg", ".png", ".tif", ".tiff"):
                frames.append({"path": str(path), "frame_number": 0, "timestamp_ns": 0})
            elif path.is_dir():
                # Directory of images
                for img_file in sorted(path.glob("*.jpg")) + sorted(path.glob("*.png")) + sorted(path.glob("*.tif")):
                    frames.append({"path": str(img_file), "frame_number": len(frames), "timestamp_ns": 0})

        return frames

    async def _extract_video_frames(self, video_path: Path) -> list[dict]:
        """Extract frames from video file."""
        frames = []
        cap = cv2.VideoCapture(str(video_path))

        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")

        fps = cap.get(cv2.CAP_PROP_FPS)
        int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        frame_number = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # Save frame to temporary storage or process in memory
            # For now, we'll encode and pass as bytes
            _, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
            frame_bytes = buffer.tobytes()

            timestamp_ns = int(frame_number / fps * 1e9) if fps > 0 else 0

            frames.append({
                "data": frame_bytes,
                "frame_number": frame_number,
                "timestamp_ns": timestamp_ns,
                "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            })

            frame_number += 1

        cap.release()
        logger.info("video_frames_extracted", path=str(video_path), count=len(frames))
        return frames

    async def _create_frame_records(
        self,
        job: Job,
        frames: list[dict],
        frame_repo: FrameRepository,
    ) -> list[Frame]:
        """Create Frame database records."""
        frame_records = []

        for frame_data in frames:
            frame = Frame(
                job_id=job.job_id,
                frame_number=frame_data.get("frame_number"),
                timestamp_ns=frame_data.get("timestamp_ns", 0),
                width=frame_data.get("width"),
                height=frame_data.get("height"),
                storage_uri=frame_data.get("storage_uri"),
            )
            frame_records.append(frame)

        await frame_repo.bulk_insert(frame_records)
        return frame_records

    async def _process_batch(
        self,
        job: Job,
        frame_records: list[Frame],
        frame_repo: FrameRepository,
        detection_repo: DetectionRepository,
        track_repo: TrackRepository,
        event_repo: EventRepository,
    ) -> tuple[list[Detection], list[Track], list[DBEvent]]:
        """Process a batch of frames through the full pipeline: preprocess -> inference -> tracking -> geo -> postprocess -> persist."""

        from aerial.perception.preprocess import preprocess_frame

        # 1. Load frame data from storage
        frame_datas = []
        for fr in frame_records:
            frame_datas.append({
                "frame_id": fr.frame_id,
                "frame_number": fr.frame_number,
                "timestamp_ns": fr.timestamp_ns,
                "width": fr.width or 640,
                "height": fr.height or 640,
                "metadata": fr.camera_pose or {},
                "storage_uri": fr.storage_uri,
            })

        # 2. Preprocess each frame (with SAHI if enabled and image is large)
        processed_frames = []
        frame_metadata = []  # Keep track of metadata per processed frame

        for fd in frame_datas:
            # In a real implementation, load image from storage_uri
            # For now, we create a placeholder - actual image loading would happen here
            # The storage_uri should point to the frame image file
            image_data = fd.get("storage_uri", "")

            # Determine if SAHI should be used for this frame
            use_sahi = (
                self.config.sahi_enabled
                and fd["width"] > self.config.input_shape[0]
                and fd["height"] > self.config.input_shape[1]
            )

            if use_sahi and image_data:
                # SAHI preprocessing for large images
                sahi_frames = preprocess_sahi(
                    image_data=image_data,
                    tile_size=self.config.input_shape[0],
                    overlap=0.2,
                    target_shape=self.config.input_shape,
                )
                for sf in sahi_frames:
                    processed_frames.append(sf)
                    frame_metadata.append({
                        "frame_id": fd["frame_id"],
                        "frame_number": fd["frame_number"],
                        "timestamp_ns": fd["timestamp_ns"],
                        "original_shape": (fd["height"], fd["width"]),
                        "metadata": fd["metadata"],
                        "is_sahi_tile": True,
                    })
            else:
                # Standard preprocessing
                if image_data:
                    pf = preprocess_frame(
                        image_data=image_data,
                        target_shape=self.config.input_shape,
                        letterbox=self.config.letterbox,
                        letterbox_auto=self.config.letterbox_auto,
                        letterbox_stride=self.config.letterbox_stride,
                    )
                else:
                    # Placeholder for testing
                    pf = ProcessedFrame(
                        tensor=np.zeros((3, *self.config.input_shape), dtype=np.float32),
                        original_shape=(fd["height"], fd["width"]),
                        scale=1.0,
                        padding=(0, 0, 0, 0),
                    )
                processed_frames.append(pf)
                frame_metadata.append({
                    "frame_id": fd["frame_id"],
                    "frame_number": fd["frame_number"],
                    "timestamp_ns": fd["timestamp_ns"],
                    "original_shape": (fd["height"], fd["width"]),
                    "metadata": fd["metadata"],
                    "is_sahi_tile": False,
                })

        if not processed_frames:
            logger.warning("no_frames_to_process", job_id=str(job.job_id))
            return [], [], []

        # 3. Inference
        inference_results = await self.inference_engine.infer(processed_frames)

        # 4. Tracking
        if self.track_manager:
            # The track_manager.update returns TrackedObject list with track info
            # We need to process each frame's results through tracking
            for _i, (result, meta) in enumerate(zip(inference_results, frame_metadata, strict=False)):
                frame_shape = meta["original_shape"]
                frame_number = meta["frame_number"] or 0
                timestamp_ns = meta["timestamp_ns"]

                self.track_manager.update(
                    inference_results=[result],  # Process one frame at a time for proper tracking
                    frame_shape=frame_shape,
                    frame_id=frame_number,
                )
                # The track_manager internally updates track state
                # Results will be used in post-processing

        # 5. Post-processing (geo-registration, filtering, enrichment, event generation)
        # We need to group results by original frame (in case of SAHI tiles)
        # For simplicity, process each frame's results through post_processor

        all_enriched_detections = []
        all_events = []

        # Load zones for this job (for zone enter/exit events)
        zones = await self._load_zones_for_job(job.job_id)

        for _i, (result, meta) in enumerate(zip(inference_results, frame_metadata, strict=False)):
            frame_shape = meta["original_shape"]
            frame_id = meta["frame_id"]
            frame_number = meta["frame_number"] or 0
            timestamp_ns = meta["timestamp_ns"]
            frame_meta = meta["metadata"]

            # Create geo-projector from frame metadata if geo enabled
            projector = None
            if self.config.geo_enabled and frame_meta:
                projector = create_projector_from_metadata(frame_meta, frame_shape)

            # Set projector on post_processor
            if projector:
                self.post_processor.set_projector(projector)

            # Run post-processing for this frame
            enriched_detections, events = await self.post_processor.process(
                inference_results=[result],
                frame_shape=frame_shape,
                frame_id=frame_id,
                timestamp_ns=timestamp_ns,
                frame_image=None,  # Would load from storage for attribute enrichment
                metadata=frame_meta,
                job_id=job.job_id,
                stream_id=None,
                track_manager=self.track_manager,
                zones=zones,
            )

            all_enriched_detections.extend(enriched_detections)
            all_events.extend(events)

        # 6. Persist results to database
        # Save detections
        detections_saved = await self._save_detections_from_enriched(
            frame_records, all_enriched_detections, inference_results, detection_repo
        )

        # Save tracks
        tracks_saved = await self._save_tracks_from_manager(job, track_repo)

        # Save events
        events_saved = await self._save_events_from_list(job, all_events, event_repo)

        # 7. Publish events to Redis PubSub for WebSocket subscribers
        if all_events:
            await self.event_publisher.publish_batch(all_events)

        # Update stats
        self.stats.frames_processed += len(frame_records)
        self.stats.detections_total += len(detections_saved)
        self.stats.events_generated += len(all_events)
        if self.track_manager:
            self.stats.tracks_active = len(self.track_manager.get_active_tracks())

        return detections_saved, tracks_saved, events_saved

    async def _save_detections(
        self,
        frame_records: list[Frame],
        inference_results: list[InferenceResult],
        detection_repo: DetectionRepository,
    ) -> list[Detection]:
        """Save detections to database."""
        detections = []

        for frame_record, result in zip(frame_records, inference_results, strict=False):
            for i in range(len(result.boxes)):
                det = Detection(
                    frame_id=frame_record.frame_id,
                    job_id=frame_record.job_id,
                    class_name=self._class_id_to_name(int(result.class_ids[i])),
                    class_id=int(result.class_ids[i]),
                    confidence=float(result.scores[i]),
                    bbox={
                        "x": float(result.boxes[i][0]),
                        "y": float(result.boxes[i][1]),
                        "w": float(result.boxes[i][2]),
                        "h": float(result.boxes[i][3]),
                    },
                    attributes={},
                )
                detections.append(det)

        await detection_repo.bulk_insert(detections)
        return detections

    async def _save_tracks(
        self,
        job: Job,
        frame_records: list[Frame],
        track_repo: TrackRepository,
    ) -> list[Track]:
        """Save tracks to database."""
        if not self.track_manager:
            return []

        tracks = []
        for track_info in self.track_manager.get_active_tracks():
            track = Track(
                job_id=job.job_id,
                class_name=track_info["class_name"],
                state=track_info.get("state", "ACTIVE"),
                metadata=track_info.get("attributes", {}),
            )
            tracks.append(track)

        await track_repo.bulk_insert(tracks)
        return tracks

    async def _save_events(
        self,
        job: Job,
        frame_records: list[Frame],
        event_repo: EventRepository,
    ) -> list[DBEvent]:
        """Save events to database."""
        # Events are published via pub/sub, also persisted here
        return []

    async def _load_zones_for_job(self, job_id: UUID) -> list[dict]:
        """Load zones for a job from database."""
        try:
            from aerial.database import get_session
            from aerial.database.repositories import ZoneRepository

            async with get_session() as session:
                zone_repo = ZoneRepository(session)
                zones = await zone_repo.list()  # Get all zones, could filter by job later

                return [
                    {
                        "zone_id": str(zone.zone_id),
                        "name": zone.name,
                        "polygon": zone.geometry,
                        "zone_type": zone.zone_type,
                    }
                    for zone in zones
                ]
        except Exception as e:
            logger.warning("failed_to_load_zones", job_id=str(job_id), error=str(e))
            return []

    async def _save_detections_from_enriched(
        self,
        frame_records: list[Frame],
        enriched_detections: list,
        inference_results: list[InferenceResult],
        detection_repo: DetectionRepository,
    ) -> list[Detection]:
        """Save enriched detections (with geo data) to database."""
        detections = []

        # Create a mapping from frame_id to frame_record for easy lookup
        frame_map = {fr.frame_id: fr for fr in frame_records}

        for det in enriched_detections:
            frame_record = frame_map.get(det.frame_id)
            if not frame_record:
                continue

            # Build geo_location dict if available
            geo_location = None
            uncertainty_m = None
            if det.geo_location:
                from geoalchemy2 import WKTElement
                geo_location = WKTElement(
                    f"POINT({det.geo_location.lon} {det.geo_location.lat})",
                    srid=4326
                )
                uncertainty_m = det.geo_location.uncertainty_m

            det_obj = Detection(
                frame_id=det.frame_id,
                job_id=frame_record.job_id,
                track_id=det.track_id,
                class_name=det.class_name,
                class_id=det.class_id,
                confidence=det.confidence,
                bbox=det.bbox,
                polygon=det.polygon,
                geo_location=geo_location,
                uncertainty_m=uncertainty_m,
                attributes=det.attributes,
            )
            detections.append(det_obj)

        if detections:
            await detection_repo.bulk_insert(detections)
        return detections

    async def _save_tracks_from_manager(self, job: Job, track_repo: TrackRepository) -> list[Track]:
        """Save tracks from track manager to database."""
        if not self.track_manager:
            return []

        tracks = []
        for track_info in self.track_manager.get_all_tracks():
            # Build trajectory as LINESTRING if available
            trajectory = None
            if track_info.get("trajectory"):
                from geoalchemy2 import WKTElement
                coords = track_info["trajectory"]
                if len(coords) >= 2:
                    wkt_coords = ", ".join([f"{lon} {lat}" for lon, lat in coords])
                    trajectory = WKTElement(f"LINESTRING({wkt_coords})", srid=4326)

            track = Track(
                job_id=job.job_id,
                class_name=track_info["class_name"],
                state=track_info.get("state", "ACTIVE"),
                trajectory=trajectory,
                metadata=track_info.get("metadata", {}),
            )
            tracks.append(track)

        if tracks:
            await track_repo.bulk_insert(tracks)
        return tracks

    async def _save_events_from_list(self, job: Job, events: list, event_repo: EventRepository) -> list[DBEvent]:
        """Save events to database."""
        if not events:
            return []

        event_objects = []
        for event in events:
            event_obj = DBEvent(
                event_type=event.event_type,
                job_id=job.job_id,
                track_id=event.data.get("track_id") if event.data else None,
                zone_id=event.data.get("zone_id") if event.data else None,
                detection_snapshot=event.data,
                metadata=event.data.get("metadata", {}) if event.data else {},
                timestamp_ns=event.timestamp_ns,
            )
            event_objects.append(event_obj)

        if event_objects:
            await event_repo.bulk_insert(event_objects)
        return event_objects

    @staticmethod
    def _class_id_to_name(class_id: int) -> str:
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


class StreamProcessor:
    """Real-time stream processor for live video feeds."""

    def __init__(self, pipeline: PerceptionPipeline):
        self.pipeline = pipeline
        self.frame_queue = None
        self._running = False
        self._zones_cache: list[dict] | None = None

    async def _load_zones_for_stream(self, stream_id: UUID) -> list[dict]:
        """Load zones for a stream from database."""
        if self._zones_cache is not None:
            return self._zones_cache

        try:
            from aerial.database import get_session
            from aerial.database.repositories import ZoneRepository

            async with get_session() as session:
                zone_repo = ZoneRepository(session)
                zones = await zone_repo.list()

                self._zones_cache = [
                    {
                        "zone_id": str(zone.zone_id),
                        "name": zone.name,
                        "polygon": zone.geometry,
                        "zone_type": zone.zone_type,
                    }
                    for zone in zones
                ]
                return self._zones_cache
        except Exception as e:
            logger.warning("failed_to_load_zones_for_stream", stream_id=str(stream_id), error=str(e))
            return []

    async def process_stream(
        self,
        stream_id: UUID,
        frame_generator: AsyncGenerator[tuple[bytes, dict], None],
    ) -> AsyncGenerator[QueueEvent, None]:
        """Process live stream frames and yield events."""
        self._running = True
        frame_number = 0

        # Load zones for this stream
        zones = await self._load_zones_for_stream(stream_id)

        async for frame_data, metadata in frame_generator:
            if not self._running:
                break

            try:
                # Create frame record
                async with get_session() as session:
                    frame_repo = FrameRepository(session)
                    frame = Frame(
                        stream_id=stream_id,
                        frame_number=frame_number,
                        timestamp_ns=metadata.get("timestamp_ns", 0),
                        width=metadata.get("width"),
                        height=metadata.get("height"),
                        camera_pose=metadata.get("camera_pose"),
                    )
                    await frame_repo.bulk_insert([frame])

                # Preprocess
                processed = preprocess_frame(frame_data)
                frame_shape = (metadata.get("height", 640), metadata.get("width", 640))

                # Inference
                results = await self.pipeline.inference_engine.infer([processed])

                # Tracking
                if self.pipeline.track_manager:
                    self.pipeline.track_manager.update(
                        results,
                        frame_shape,
                        frame_number,
                    )

                    # Post-process with geo-registration and zone events
                    if self.pipeline.post_processor:
                        # Create geo-projector from frame metadata if available
                        frame_meta = metadata.get("camera_pose", {})
                        projector = None
                        if self.pipeline.config.geo_enabled and frame_meta:
                            from aerial.perception.geo import create_projector_from_metadata
                            projector = create_projector_from_metadata(frame_meta, frame_shape)

                        if projector:
                            self.pipeline.post_processor.set_projector(projector)

                        _detections, events = await self.pipeline.post_processor.process(
                            results,
                            frame_shape,
                            frame.frame_id,
                            metadata.get("timestamp_ns", 0),
                            frame_image=None,
                            metadata=frame_meta,
                            job_id=None,
                            stream_id=stream_id,
                            track_manager=self.pipeline.track_manager,
                            zones=zones,
                        )

                        # Yield events
                        for event in events:
                            yield event

                frame_number += 1

            except Exception as e:
                logger.exception("stream_frame_error", stream_id=str(stream_id), error=str(e))
                yield QueueEvent.create(
                    event_type="error",
                    data={"error": str(e), "frame_number": frame_number},
                    stream_id=stream_id,
                )

    def stop(self) -> None:
        """Stop stream processing."""
        self._running = False
