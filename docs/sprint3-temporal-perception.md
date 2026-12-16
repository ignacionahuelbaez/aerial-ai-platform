# Sprint 3: Temporal Perception Layer

> **Objetivo**: Convertir detecciones frame-a-frame en objetos persistentes a través del tiempo con tracking robusto.

> **Prerrequisito**: Sprint 2.5 completado - paridad de preprocessing validada (paridad exacta con Ultralytics).

---

## 1. Arquitectura del Pipeline de Video

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                         VIDEO PROCESSING PIPELINE                            │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                              │
│  ┌─────────────┐    ┌─────────────┐    ┌─────────────┐    ┌─────────────┐  │
│  │  VIDEO      │    │  FRAME      │    │  PERCEPTION │    │  TRACKING   │  │
│  │  READER     │───►│  EXTRACTOR  │───►│  CORE       │───►│  MANAGER    │  │
│  │             │    │             │    │  (Sprint 2) │    │  (ByteTrack)│  │
│  └─────────────┘    └─────────────┘    └─────────────┘    └──────┬──────┘  │
│                                                                    │         │
│                                                                    ▼         │
│                                                         ┌─────────────────┐  │
│                                                         │  OUTPUT         │  │
│                                                         │  WRITER         │  │
│                                                         │  - Video anotado│  │
│                                                         │  - Tracks JSON  │  │
│                                                         │  - Motion stats │  │
│                                                         └─────────────────┘  │
│                                                                              │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## 2. Componentes Principales

### 2.1 VideoReader - Lectura de Video

```python
# ai-engine/src/aerial/video/reader.py

class VideoReader:
    """
    Lectura eficiente de video con soporte para:
    - Archivos locales (mp4, avi, mov, mkv)
    - Streams RTSP/RTMP
    - Control de FPS (skip frames, target FPS)
    - Metadatos: duración, FPS nativo, resolución, codec
    """
    
    def __init__(
        self,
        source: str | Path,
        target_fps: float | None = None,      # None = nativo
        max_frames: int | None = None,        # Límite de frames
        start_time: float = 0.0,              # Segundos desde inicio
        duration: float | None = None,        # Duración a procesar
    ):
        ...
    
    def __iter__(self) -> Iterator[FrameData]:
        """Yields FrameData con: frame_id, timestamp_ns, image (BGR), metadata"""
        ...
    
    @property
    def fps(self) -> float: ...
    @property
    def total_frames(self) -> int: ...
    @property
    def duration_sec(self) -> float: ...
    @property
    def resolution(self) -> tuple[int, int]: ...
```

**FrameData:**
```python
@dataclass
class FrameData:
    frame_id: int                    # Secuencial 0, 1, 2...
    timestamp_ns: int                # Nanosegundos desde epoch/video start
    image: np.ndarray                # BGR uint8 (H, W, 3)
    metadata: dict                   # {fps, resolution, codec, ...}
```

### 2.2 TrackingManager - Gestión de Tracks (ByteTrack)

```python
# ai-engine/src/aerial/tracking/manager.py

class TrackingManager:
    """
    Wrapper alrededor de ByteTrack con:
    - Track ID persistente
    - Estado: ACTIVE, LOST, REMOVED
    - Historial de posiciones (para motion metrics)
    - Persistencia configurable (buffer frames)
    - Re-identificación opcional (appearance embedding)
    """
    
    def __init__(
        self,
        track_buffer: int = 30,              # Frames antes de marcar LOST
        match_thresh: float = 0.8,           # IoU threshold asociación
        min_box_area: float = 10.0,          # Filtrar ruido
        mot20: bool = False,                 # Modo MOT20 (crowded)
        appearance_enabled: bool = False,    # Re-ID con embeddings
    ):
        self.tracker = ByteTracker(...)
        self.active_tracks: dict[int, Track] = {}
        self.lost_tracks: dict[int, Track] = {}
        self.removed_tracks: dict[int, Track] = {}
        self.frame_count = 0
    
    def update(
        self,
        detections: list[EnrichedDetection],  # Detections con bbox normalizado
        frame_shape: tuple[int, int],          # (H, W) para denormalizar
        frame_id: int,
        timestamp_ns: int,
    ) -> list[TrackedObject]:
        """
        Returns TrackedObject con:
        - track_id: int (persistente)
        - detection: EnrichedDetection (con track_id asignado)
        - state: ACTIVE | LOST | NEW
        - trajectory: list[Point] en píxeles normalizados
        - velocity: (vx, vy) en píxeles/frame
        - age: frames desde creación
        - time_since_update: frames desde última asociación
        """
        ...
    
    def get_active_tracks(self) -> list[TrackedObject]: ...
    def get_all_tracks(self) -> list[TrackedObject]: ...
    def get_track_history(self, track_id: int) -> list[TrackState]: ...
```

**TrackedObject:**
```python
@dataclass
class TrackedObject:
    track_id: int
    detection: EnrichedDetection           # Con track_id asignado
    state: TrackState                      # ACTIVE, LOST, REMOVED, NEW
    trajectory: list[Point2D]              # [(x_norm, y_norm), ...] en 0-1
    velocity: tuple[float, float]          # (vx, vy) normalizado/frame
    age: int                               # Frames desde creación
    time_since_update: int                 # Frames sin actualizar
    class_name: str
    class_id: int
```

### 2.3 VideoProcessor - Orquestador Principal

```python
# ai-engine/src/aerial/video/processor.py

class VideoProcessor:
    """
    Orquesta: VideoReader  PerceptionPipeline  TrackingManager  OutputWriter
    """
    
    def __init__(
        self,
        perception_config: dict,
        tracking_config: dict,
        output_config: dict,
    ):
        self.reader = VideoReader(...)
        self.perception = PerceptionPipeline(perception_config)
        self.tracker = TrackingManager(tracking_config)
        self.writer = OutputWriter(output_config)
    
    async def process_video(self, source: str, output_dir: Path) -> ProcessingResult:
        """
        Procesa video completo:
        1. Abre video, inicializa writer
        2. Para cada frame:
           - Preprocess + Inference + Postprocess (Sprint 2)
           - TrackingManager.update()
           - Annota frame (bbox + track_id + trail)
           - Escribe frame a video output
           - Acumula tracks
        3. Finaliza: escribe tracks.json, motion_summary.json
        4. Retorna ProcessingResult
        """
        ...
```

### 2.4 OutputWriter - Escritura de Resultados

```python
# ai-engine/src/aerial/video/writer.py

class OutputWriter:
    """
    Múltiples formatos de salida:
    - Video anotado (mp4, h264)
    - Tracks JSON (completo + GeoJSON)
    - Motion summary (CSV/JSON)
    - Per-frame detections (opcional)
    """
    
    def __init__(self, output_dir: Path, config: dict):
        self.output_dir = output_dir
        self.video_writer: cv2.VideoWriter | None = None
        self.tracks_file: TextIO | None = None
        self.per_frame_file: TextIO | None = None
    
    def initialize(self, fps: float, resolution: tuple[int, int], codec: str = 'mp4v'):
        """Inicializa video writer y archivos JSON"""
        ...
    
    def write_frame(
        self, 
        frame: np.ndarray, 
        tracked_objects: list[TrackedObject],
        frame_id: int,
    ):
        """Escribe frame anotado a video + detecciones a JSON"""
        ...
    
    def finalize(self, tracks: list[TrackedObject], stats: ProcessingStats):
        """Escribe tracks.json final, motion_summary.json, cierra video"""
        ...
```

---

## 3. Formatos de Salida

### 3.1 Video Anotado (MP4)

```python
# Configuración anotación
ANNOTATION_CONFIG = {
    "bbox_thickness": 2,
    "font_scale": 0.5,
    "show_track_id": True,
    "show_confidence": True,
    "show_class_name": True,
    "show_trajectory": True,           # Trail de últimos N frames
    "trajectory_length": 30,           # Frames de trail
    "trajectory_thickness": 2,
    "color_by_class": True,
    "color_by_track": False,
}
```

### 3.2 Tracks JSON (Formato Completo)

```json
{
  "metadata": {
    "video_source": "input.mp4",
    "processing_timestamp_ns": 1797384093691413504,
    "video_fps": 30.0,
    "video_resolution": [1920, 1080],
    "total_frames": 900,
    "processing_time_sec": 45.2,
    "model": "yolo11n",
    "tracking_config": {
      "track_buffer": 30,
      "match_thresh": 0.8,
      "min_box_area": 10.0
    }
  },
  "tracks": [
    {
      "track_id": 1,
      "class_name": "person",
      "class_id": 0,
      "state": "LOST",
      "first_frame": 10,
      "last_frame": 150,
      "total_frames": 141,
      "trajectory": [
        {"frame": 10, "x": 0.523, "y": 0.634, "timestamp_ns": 123456789},
        {"frame": 11, "x": 0.525, "y": 0.632, "timestamp_ns": 123486789}
      ],
      "velocity_avg": [0.002, -0.001],
      "distance_traveled_norm": 0.15,
      "confidence_avg": 0.87,
      "bbox_history": [
        {"frame": 10, "bbox": [0.45, 0.60, 0.1, 0.2], "conf": 0.85}
      ]
    }
  ],
  "summary": {
    "total_tracks": 12,
    "active_at_end": 3,
    "classes_distribution": {"person": 8, "car": 3, "bus": 1},
    "total_distance_norm": 2.34
  }
}
```

### 3.3 Motion Summary (CSV/JSON)

```json
{
  "per_track_metrics": [
    {
      "track_id": 1,
      "class_name": "person",
      "duration_frames": 141,
      "duration_sec": 4.7,
      "distance_pixels": 245.3,
      "distance_norm": 0.15,
      "speed_avg_px_frame": 1.74,
      "speed_max_px_frame": 4.2,
      "direction_changes": 3,
      "confidence_avg": 0.87,
      "confidence_min": 0.45,
      "bbox_area_avg_norm": 0.02
    }
  ],
  "global_metrics": {
    "total_tracks": 12,
    "avg_track_duration_frames": 87.5,
    "avg_speed_px_frame": 2.1,
    "max_concurrent_tracks": 7,
    "total_distance_pixels": 2940
  }
}
```

---

## 4. Integración con PerceptionPipeline (Sprint 2)

```python
# Flujo integrado en VideoProcessor.process_video()

async def process_video(self, source: str, output_dir: Path):
    # 1. Setup
    reader = VideoReader(source, target_fps=self.config.target_fps)
    self.perception.initialize()
    self.tracker = TrackingManager(self.tracking_config)
    self.writer.initialize(reader.fps, reader.resolution)
    
    # 2. Loop principal
    for frame_data in reader:
        # Perception (Sprint 2)
        output = await self.perception.process_image(frame_data.image)
        detections = output.detections  # EnrichedDetection list
        
        # Tracking
        tracked = self.tracker.update(
            detections=detections,
            frame_shape=frame_data.image.shape[:2],
            frame_id=frame_data.frame_id,
            timestamp_ns=frame_data.timestamp_ns,
        )
        
        # Annotate
        annotated = self._annotate_frame(
            frame_data.image, 
            tracked,
            show_trajectory=True
        )
        
        # Write
        self.writer.write_frame(annotated, tracked, frame_data.frame_id)
    
    # Finalize
    all_tracks = self.tracker.get_all_tracks()
    self.writer.finalize(all_tracks, self._compute_stats())
```

---

## 5. Demo Esperada - Sprint 3

### Entrada
```bash
# Video de prueba
input_video.mp4          # 30 seg, 30 FPS, 1920x1080, múltiples personas/vehículos
```

### Salida Esperada

```bash
output/
├── annotated_video.mp4      # Video con bboxes, track IDs, trails
├── tracks.json              # Tracks completos (formato arriba)
├── tracks.geojson           # GeoJSON para visualización GIS
├── motion_summary.json      # Métricas de movimiento agregadas
├── motion_summary.csv       # CSV para análisis en Python/R
├── per_frame_detections.jsonl  # Opcional: NDJSON por frame
└── summary.txt              # Resumen legible humano
```

### Terminal Output Esperado

```
 SPRINT 3 - Procesamiento de Video
============================================================
 Video: input_video.mp4
   FPS: 30.0 | Resolución: 1920x1080 | Duración: 30.0s | Frames: 900

 Inicializando pipeline...
   Perception: yolo11n (pytorch, cpu)
   Tracking: ByteTrack (buffer=30, match_thresh=0.8)
   Output: output/ (mp4, json, geojson, csv)

 Procesando frames...
[██████████████████████████████] 900/900 frames | 45.2s

 PROCESAMIENTO COMPLETADO
============================================================
 RESULTADOS:
   Frames procesados: 900
   Tracks totales: 15
   Tracks activos al final: 3
   Tiempo procesamiento: 45.2s (20.1 FPS efectivo)

 Tracks por clase:
   person: 8 tracks (452 detecciones)
   car: 4 tracks (198 detecciones)  
   bus: 1 track (87 detecciones)
   truck: 2 tracks (56 detecciones)

 Métricas de movimiento:
   Velocidad promedio: 2.3 px/frame
   Distancia total: 3,240 px
   Tracks simultáneos máx: 6

 ARCHIVOS GENERADOS en output/:
    annotated_video.mp4     (45.2 MB)
    tracks.json             (2.3 MB)
     tracks.geojson          (1.8 MB)
    motion_summary.json     (45 KB)
    motion_summary.csv      (12 KB)
    summary.txt             (3 KB)

 CÓMO REPRODUCIR:
   python -m aerial.video.process input.mp4 output/
```

---

## 6. Criterios de Aceptación (Definition of Done)

### Funcionales
| Criterio | Target |
|----------|--------|
| **Video input** | mp4, avi, mov, RTSP |
| **FPS control** | target_fps configurable |
| **Tracks persistentes** | Track ID estable ≥ 30 frames |
| **Re-identificación** | Opcional (appearance embedding) |
| **Video output** | MP4 h264/mp4v, misma resolución |
| **Tracks JSON** | Formato completo válido |
| **GeoJSON** | FeatureCollection válido |
| **CSV motion** | Importable en pandas |

### Calidad
| Métrica | Target |
|---------|--------|
| **Track ID stability** | > 95% frames con ID consistente |
| **ID switches** | < 5% de tracks |
| **False tracks** | < 2% detecciones |
| **Processing speed** | ≥ 15 FPS (CPU), ≥ 30 FPS (GPU) |
| **Memory** | < 2 GB para video 10 min 1080p |
| **Video quality** | PSNR > 35 dB vs input |

### Tests Automatizados
```python
def test_tracking_stability():
    """Track ID debe ser consistente a través de frames"""
    tracks = process_video("test_tracking.mp4")
    for track in tracks:
        assert track.id_switches < 2  # ≤ 1 switch per track

def test_output_formats():
    """Todos los formatos de salida válidos"""
    result = process_video("test.mp4")
    assert validate_geojson(result.geojson_path)
    assert validate_json_schema(result.tracks_json_path)
    assert validate_csv(result.motion_csv_path)

def test_performance():
    """Throughput mínimo"""
    fps = benchmark_video("1080p_30fps_10s.mp4")
    assert fps >= 15  # CPU baseline
```

---

## 7. Configuración (config/sprint3.yaml)

```yaml
# Sprint 3 - Video Processing Config
video:
  target_fps: null           # null = nativo, o float (ej: 10.0)
  max_frames: null           # null = todo el video
  start_time: 0.0            # Segundos
  duration: null             # null = hasta el final

tracking:
  enabled: true
  track_buffer: 30           # Frames antes de LOST
  match_thresh: 0.8          # IoU threshold
  min_box_area: 10.0         # px^2 mínimo
  mot20: false               # Modo crowded
  appearance_enabled: false  # Re-ID (futuro)

output:
  annotated_video: true
  video_codec: "mp4v"        # mp4v, h264, av1
  video_fps: null            # null = mismo que input
  tracks_json: true
  tracks_geojson: true
  motion_json: true
  motion_csv: true
  per_frame_jsonl: false     # Grande, solo si necesario
  annotations:
    bbox_thickness: 2
    font_scale: 0.5
    show_track_id: true
    show_confidence: true
    show_class_name: true
    show_trajectory: true
    trajectory_length: 30
    trajectory_thickness: 2
    color_by_class: true
```

---

## 8. Riesgos y Mitigación

| Riesgo | Probabilidad | Impacto | Mitigación |
|--------|--------------|---------|------------|
| **ID switches frecuentes** | Media | Alto | Tuning match_thresh, track_buffer; appearance embeddings futuro |
| **Memoria video largo** | Media | Alto | Streaming frame-by-frame, no cargar todo en RAM |
| **FPS bajo CPU** | Alta | Medio | Batch inference, async I/O, model quantization |
| **Video codecs** | Baja | Medio | ffmpeg fallback, probar codecs comunes |
| **RTSP streams** | Media | Alto | Timeout handling, reconexión automática |
| **Tracks fragmentados** | Media | Medio | track_buffer tuning, min_track_length filter |

---

## 9. Próximos Pasos Post-Sprint 3

| Sprint | Enfoque |
|--------|---------|
| **Sprint 4** | Geo-registration completo (pixel  WGS84), DEM integration |
| **Sprint 5** | Multi-camera fusion, stereo depth |
| **Sprint 6** | DJI Adapter integration (MSDK/PSDK) |
| **Sprint 7** | Dashboard real-time, WebSocket streaming |
| **Sprint 8** | Multi-agent, mission planning |

---

## 10. Criterios de Finalización Sprint 3

- [ ] VideoReader funcional (archivos + RTSP)
- [ ] TrackingManager con ByteTrack integrado
- [ ] VideoProcessor orquesta pipeline completo
- [ ] OutputWriter genera: MP4, tracks.json, geojson, motion.csv
- [ ] Demo funcional: input.mp4  output/ con 5+ tracks
- [ ] Test de estabilidad: ID switches < 5%
- [ ] Performance: ≥ 15 FPS CPU, ≥ 30 FPS GPU
- [ ] Tests automatizados pasando
- [ ] Documentación de uso actualizada

---

> **Nota**: Sprint 3 transforma el pipeline de "frame-based" a "object-based temporal". Es la base para geo-registration (Sprint 4), mission planning y dashboard real-time. La calidad del tracking define la utilidad de todo lo que viene después.

---

**Documento**: `docs/sprint3-temporal-perception.md`  
**Estado**: Plan aprobado - Listo para implementación
