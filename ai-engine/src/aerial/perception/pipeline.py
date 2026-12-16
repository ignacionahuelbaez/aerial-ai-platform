"""
Main perception pipeline orchestrator for Aerial AI Engine.

Coordinates the full pipeline: ingest  preprocess  inference  tracking  postprocess  storage.
"""

import asyncio
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, AsyncGenerator, Callable
from uuid import UUID, uuid4

import cv2
import numpy as np

from aerial.config import settings
from aerial.database import (
    get_session,
    JobRepository,
    FrameRepository,
    DetectionRepository,
    TrackRepository,
    EventRepository,
)
from aerial.database.models import Job, Frame, Detection, Track, Event, JobStatus
from aerial.logging import get_logger, CorrelationContext, bind_context, clear_context
from aerial.metrics import (
    FRAMES_PROCESSED,
    JOB_PROCESSING_DURATION,
    JOBS_IN_PROGRESS,
    increment_counter,
    observe_histogram,
    set_gauge,
    track_duration,
)
from aerial.perception.preprocess import (
    preprocess_frame,
    preprocess_sahi,
    ProcessedFrame,
)
from aerial.perception.inference import get_inference_engine, InferenceResult
from aerial.perception.tracking import TrackManager
from aerial.perception.geo import create_projector_from_metadata
from aerial.perception.postprocess import PostProcessor, EnrichedDetection
from aerial.queue.redis_queue import get_job_queue, JobMessage, FrameMessage
from aerial.queue.events import get_event_publisher, Event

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
        from aerial.perception.preprocess import preprocess_frame, ProcessedFrame
        from aerial.perception.postprocess import PostProcessor, EnrichedDetection
        from uuid import uuid4
        import time
        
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
        
        # Create output object
        from dataclasses import dataclass
        from typing import Any
        
        @dataclass
        class PerceptionOutput:
            detections: list
            tracks: list
            events: list
            stats: dict
        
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
                logger.error("job_failed", job_id=str(job.job_id), error=str(e))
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
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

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
    ) -> tuple[list[Detection], list[Track], list[Event]]:
        """Process a batch of frames through the full pipeline."""
        # Prepare frame data for preprocessing
        frame_datas = []
        for fr in frame_records:
            # In real implementation, load from storage_uri
            # For now, create dummy frame data
            frame_datas.append({
                "frame_id": fr.frame_id,
                "data": b"",  # Would load from storage
                "width": fr.width or 640,
                "height": fr.height or 640,
                "metadata": fr.camera_pose or {},
            })

        # Preprocess
        processed_frames = []
        for fd in frame_datas:
            # This is where we'd decode actual image data
            # For now, create dummy processed frames
            pf = ProcessedFrame(
                tensor=np.zeros((3, 640, 640), dtype=np.float32),  # placeholder
                original_shape=(fd["height"], fd["width"]),
                scale=1.0,
                padding=(0, 0, 0, 0),
            )
            processed_frames.append(pf)

        # Inference
        inference_results = await self.inference_engine.infer(processed_frames)

        # Tracking
        enriched_detections = []
        if self.track_manager:
            # Convert inference results to format expected by track manager
            track_detections = self.track_manager.update(
                inference_results,
                (frame_records[0].height or 640, frame_records[0].width or 640),
                frame_records[0].frame_number or 0,
            )
            # Merge tracking info back to detections
            for i, result in enumerate(inference_results):
                # Convert to enriched detections
                pass

        # Post-processing (geo, filter, enrich, events)
        # This would use the PostProcessor with projector from frame metadata

        # Persist results
        detections_saved = await self._save_detections(frame_records, inference_results, detection_repo)
        tracks_saved = await self._save_tracks(job, frame_records, track_repo)
        events_saved = await self._save_events(job, frame_records, event_repo)

        # Update stats
        self.stats.frames_processed += len(frame_records)
        self.stats.detections_total += len(detections_saved)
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

        for frame_record, result in zip(frame_records, inference_results):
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
    ) -> list[Event]:
        """Save events to database."""
        # Events are published via pub/sub, also persisted here
        return []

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

    async def process_stream(
        self,
        stream_id: UUID,
        frame_generator: AsyncGenerator[tuple[bytes, dict], None],
    ) -> AsyncGenerator[Event, None]:
        """Process live stream frames and yield events."""
        self._running = True
        frame_number = 0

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

                # Inference
                results = await self.pipeline.inference_engine.infer([processed])

                # Tracking
                if self.pipeline.track_manager:
                    enriched = self.pipeline.track_manager.update(
                        results,
                        (metadata.get("height", 640), metadata.get("width", 640)),
                        frame_number,
                    )

                    # Post-process
                    if self.pipeline.post_processor:
                        detections, events = await self.pipeline.post_processor.process(
                            results,
                            (metadata.get("height", 640), metadata.get("width", 640)),
                            frame.frame_id,
                            metadata.get("timestamp_ns", 0),
                            job_id=None,
                            stream_id=stream_id,
                            track_manager=self.pipeline.track_manager,
                        )

                        # Yield events
                        for event in events:
                            yield event

                frame_number += 1

            except Exception as e:
                logger.error("stream_frame_error", stream_id=str(stream_id), error=str(e))
                yield Event.create(
                    event_type="error",
                    data={"error": str(e), "frame_number": frame_number},
                    stream_id=stream_id,
                )

    def stop(self) -> None:
        """Stop stream processing."""
        self._running = False