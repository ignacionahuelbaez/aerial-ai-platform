"""
Video reader module for Aerial AI Engine.

Provides frame-by-frame video reading with metadata extraction.
Supports local video files (mp4, avi, mov, mkv).
"""

import cv2
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Optional
import logging

from aerial.logging import get_logger

logger = get_logger(__name__)


@dataclass
class FrameData:
    """Single frame data with metadata."""
    frame_id: int                    # Secuencial 0, 1, 2...
    timestamp_ns: int                # Nanosegundos desde inicio del video
    image: "np.ndarray"              # BGR uint8 (H, W, 3)
    metadata: dict                   # {fps, resolution, codec, ...}


class VideoReader:
    """
    Lectura eficiente de video frame por frame.
    
    Soporta:
    - Archivos locales (mp4, avi, mov, mkv)
    - Control de FPS (target_fps)
    - Límite de frames (max_frames)
    - Metadatos completos del video
    """
    
    def __init__(
        self,
        source: str | Path,
        target_fps: Optional[float] = None,      # None = FPS nativo
        max_frames: Optional[int] = None,        # None = todo el video
        start_frame: int = 0,                    # Frame inicial
    ):
        self.source = Path(source)
        self.target_fps = target_fps
        self.max_frames = max_frames
        self.start_frame = start_frame
        
        self._cap: Optional[cv2.VideoCapture] = None
        self._fps: float = 0.0
        self._total_frames: int = 0
        self._width: int = 0
        self._height: int = 0
        self._codec: str = ""
        self._duration_sec: float = 0.0
        self._frame_interval: int = 1  # Saltar frames para target_fps
        
        self._open_video()
    
    def _open_video(self) -> None:
        """Abre el video y extrae metadatos."""
        if not self.source.exists():
            raise FileNotFoundError(f"Video no encontrado: {self.source}")
        
        self._cap = cv2.VideoCapture(str(self.source))
        
        if not self._cap.isOpened():
            raise RuntimeError(f"No se pudo abrir el video: {self.source}")
        
        # Extraer metadatos
        self._fps = self._cap.get(cv2.CAP_PROP_FPS)
        self._total_frames = int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self._width = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self._height = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fourcc = int(self._cap.get(cv2.CAP_PROP_FOURCC))
        self._codec = "".join([chr((fourcc >> 8 * i) & 0xFF) for i in range(4)])
        
        if self._fps > 0:
            self._duration_sec = self._total_frames / self._fps
        else:
            self._duration_sec = 0.0
            self._fps = 30.0  # Fallback
        
        # Calcular intervalo de frames para target_fps
        if self.target_fps and self.target_fps < self._fps:
            self._frame_interval = max(1, int(round(self._fps / self.target_fps)))
        else:
            self._frame_interval = 1
        
        # Saltar al frame inicial
        if self.start_frame > 0:
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, self.start_frame)
        
        logger.info(
            "video_opened",
            source=str(self.source),
            fps=self._fps,
            total_frames=self._total_frames,
            resolution=f"{self._width}x{self._height}",
            codec=self._codec,
            duration_sec=self._duration_sec,
            target_fps=self.target_fps,
            frame_interval=self._frame_interval,
        )
    
    def __iter__(self) -> Iterator[FrameData]:
        """Itera sobre frames del video."""
        if not self._cap or not self._cap.isOpened():
            raise RuntimeError("Video no está abierto")
        
        frame_id = 0
        yielded = 0
        frame_interval = self._frame_interval
        max_frames = self.max_frames
        start_time = time.time()
        
        while True:
            ret, frame = self._cap.read()
            if not ret:
                break
            
            # Saltar frames según intervalo
            if frame_id % frame_interval != 0:
                frame_id += 1
                continue
            
            # Calcular timestamp en nanosegundos
            timestamp_ns = int((frame_id / self._fps) * 1e9) if self._fps > 0 else int((time.time() - start_time) * 1e9)
            
            # Metadata del frame
            metadata = {
                "fps": self._fps,
                "resolution": [self._width, self._height],
                "codec": self._codec,
                "frame_interval": frame_interval,
            }
            
            yield FrameData(
                frame_id=yielded,
                timestamp_ns=timestamp_ns,
                image=frame,
                metadata=metadata,
            )
            
            yielded += 1
            frame_id += 1
            
            if max_frames and yielded >= max_frames:
                break
        
        logger.info("video_iteration_complete", frames_yielded=yielded)
    
    def close(self) -> None:
        """Cierra el video."""
        if self._cap and self._cap.isOpened():
            self._cap.release()
            self._cap = None
            logger.debug("video_closed")
    
    def __enter__(self):
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
    
    # Properties
    @property
    def fps(self) -> float:
        return self._fps
    
    @property
    def total_frames(self) -> int:
        return self._total_frames
    
    @property
    def width(self) -> int:
        return self._width
    
    @property
    def height(self) -> int:
        return self._height
    
    @property
    def resolution(self) -> tuple[int, int]:
        return (self._width, self._height)
    
    @property
    def duration_sec(self) -> float:
        return self._duration_sec
    
    @property
    def codec(self) -> str:
        return self._codec
    
    def get_frame_at(self, frame_index: int) -> Optional[FrameData]:
        """Obtiene un frame específico por índice."""
        if not self._cap or not self._cap.isOpened():
            return None
        
        if frame_index < 0 or frame_index >= self._total_frames:
            return None
        
        self._cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        ret, frame = self._cap.read()
        
        if not ret:
            return None
        
        timestamp_ns = int((frame_index / self._fps) * 1e9) if self._fps > 0 else 0
        metadata = {
            "fps": self._fps,
            "resolution": [self._width, self._height],
            "codec": self._codec,
        }
        
        return FrameData(
            frame_id=frame_index,
            timestamp_ns=timestamp_ns,
            image=frame,
            metadata=metadata,
        )