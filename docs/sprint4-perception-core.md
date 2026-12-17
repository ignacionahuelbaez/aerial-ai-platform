# Sprint 4: Perception Core Integration

> **Objetivo**: Completar el núcleo de percepción integrando geo-registration, event generation y conectando todos los componentes del pipeline (batch + stream) con persistencia y streaming en tiempo real.

> **Prerrequisito**: Sprint 3 completado - VideoReader, ByteTrack, VideoProcessor, OutputWriter funcionales.

---

## 1. Arquitectura del Pipeline Integrado

```
┌─────────────────────────────────────────────────────────────────────────────────┐
│                        PERCEPTION CORE PIPELINE (SPRINT 4)                       │
├─────────────────────────────────────────────────────────────────────────────────┤
│                                                                                  │
│  INPUTS                                                                         │
│  ├── Batch Jobs (POST /jobs)          ──► JobProcessor ──────────────────────► │
│  └── Real-time Streams (POST /streams) ──► StreamProcessor ──────────────────► │
│                                                                                  │
│  PERCEPTION PIPELINE (ai-engine/src/aerial/perception/pipeline.py)             │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐  ┌──────────────────┐   │
│  │  PREPROCESS  │─►│  INFERENCE   │─►│  TRACKING    │─►│  GEO-REGISTRATION│   │
│  │  (SAHI/     │  │  (YOLOv11    │  │  (ByteTrack  │  │  (Camera Model   │   │
│  │   Letterbox)│  │   PyTorch/   │  │   + Kalman)  │  │   + Pose + DEM)  │   │
│  └──────────────┘  │   ONNX/TensorRT)    └──────────────┘  └────────┬───────┘   │
│                    └──────────────┘                                 │           │
│                                                                     ▼           │
│  ┌─────────────────────────────────────────────────────────────────────────┐   │
│  │                         POST-PROCESSING                                 │   │
│  │  ┌─────────────┐  ┌──────────────┐  ┌──────────────┐  ┌────────────┐  │   │
│  │  │ SEMANTIC    │  │ ATTRIBUTE    │  │ EVENT        │  │ PERSISTENCE│  │   │
│  │  │ FILTER      │  │ ENRICHER     │  │ GENERATOR    │  │ (PostgreSQL│  │   │
│  │  │ (size, conf,│  │ (color,      │  │ (detection_  │  │ + PostGIS) │  │   │
│  │  │  class,     │  │  orientation,│  │  new, track_ │  │             │  │   │
│  │  │  zone,      │  │  size_cat)   │  │  start/lost, │  │             │  │   │
│  │  │  persistence)│  │              │  │  zone_enter/ │  │             │  │   │
│  │  └─────────────┘  └──────────────┘  │  exit,       │  └────────────┘  │   │
│  │                                       │  attr_change)│                 │   │
│  │                                       └──────────────┘                 │   │
│  └─────────────────────────────────────────────────────────────────────────┘   │
│                                    │                                            │
│                                    ▼                                            │
│  OUTPUTS                                                                      │
│  ├── Database (PostgreSQL + PostGIS): Detections, Tracks, Events, Frames, Jobs│
│  ├── Redis PubSub: Real-time events for WebSocket                             │
│  ├── Export API: GeoJSON / COCO / CSV / Parquet streaming                     │
│  └── WebSocket (/streams/{id}/ws): Live events                                │
│                                                                                  │
└─────────────────────────────────────────────────────────────────────────────────┘
```

---

## 2. Componentes Principales Implementados

### 2.1 PerceptionPipeline - Orquestador Completo
**Archivo**: `ai-engine/src/aerial/perception/pipeline.py`

```python
class PerceptionPipeline:
    """
    Pipeline completo: preprocess → inference → tracking → geo → postprocess → storage.
    """

    async def _process_batch(self, job, frame_records, repos...):
        # 1. Load frames from storage
        # 2. Preprocess (SAHI for large images, standard letterbox)
        # 3. Inference (PyTorch/ONNX/TensorRT with fallback)
        # 4. Tracking (ByteTrack via TrackManager)
        # 5. Geo-registration (CameraIntrinsics + CameraPose + DEM)
        # 6. Post-process (filter, enrich, generate events)
        # 7. Persist to DB (Detection, Track, Event)
        # 8. Publish events to Redis PubSub
```

**Nuevos métodos añadidos**:
- `_load_zones_for_job()` - Carga zonas para eventos de geofence
- `_save_detections_from_enriched()` - Guarda detecciones con geo-location
- `_save_tracks_from_manager()` - Guarda tracks con trayectoria LINESTRING
- `_save_events_from_list()` - Guarda eventos generados
- `PerceptionOutput` - Dataclass de salida unificada

### 2.2 Geo-Registration (Camera Model + Pose + DEM)
**Archivo**: `ai-engine/src/aerial/perception/geo.py`

```python
class GeoProjector:
    """
    Proyecta coordenadas de píxel a WGS84 usando:
    - CameraIntrinsics (fx, fy, cx, cy, distorsión Brown-Conrady)
    - CameraPose (lat, lon, alt, yaw, pitch, roll + incertidumbre)
    - DEM opcional para corrección de terreno
    """
    
    def project_bbox(self, bbox, frame_shape) -> GeoRegistrationResult:
        # Centro del bbox → rayo cámara → ENU → intersección suelo → WGS84
        # Devuelve: lat, lon, alt, uncertainty_m
```

**Correcciones clave Sprint 4**:
- Matriz de rotación cámara→body corregida para cámaras nadir (hacia abajo)
- Rotación body→ENU con convención Z-Y-X (yaw, pitch, roll)
- Proyección Transverse Mercator para plano tangente local (ENU)
- Incertidumbre propagada: pose + pixel noise + DEM error

### 2.3 StreamProcessor - Tiempo Real con Geo + Eventos
**Archivo**: `ai-engine/src/aerial/perception/pipeline.py` (clase `StreamProcessor`)

```python
async def process_stream(self, stream_id, frame_generator):
    # 1. Cargar zonas para el stream
    # 2. Por cada frame:
    #    - Crear Frame record en DB
    #    - Preprocess + Inference + Tracking
    #    - Crear GeoProjector desde metadata del frame
    #    - Post-process con geo + event generation (zonas incluidas)
    #    - Yield events para WebSocket via Redis PubSub
```

### 2.4 Event Generation & Zone Events
**Archivo**: `ai-engine/src/aerial/perception/postprocess.py`

```python
class EventGenerator:
    async def generate_events(self, detections, tracks, frame_id, timestamp_ns, job_id, stream_id, zones):
        # detection_new: nuevas detecciones
        # track_start: nuevo track creado
        # track_lost: track perdido (excede track_buffer)
        # zone_enter: track entra en zona (point-in-polygon)
        # zone_exit: track sale de zona + dwell_time
        # attribute_change: color, orientation, size_category changes
```

---

## 3. API Backend - Integración Completa

### 3.1 Nuevos Módulos
| Archivo | Descripción |
|---------|-------------|
| `backend/src/aerial_api/queue/events.py` | `EventSubscriber` para WebSocket (Redis PubSub) |
| `backend/src/aerial_api/metrics.py` | Helpers: `increment_counter`, `set_gauge`, `observe_histogram` |

### 3.2 Correcciones y Mejoras
- **config.py**: `StorageSettings.local_path` → `./data/uploads` (evita permisos /data)
- **database/__init__.py**: Export `health_check`
- **metrics.py**: Añadido `EVENTS_EMITTED` counter compartido con ai-engine

### 3.3 Endpoints Funcionales
| Endpoint | Método | Descripción |
|----------|--------|-------------|
| `/api/v1/jobs` | POST | Crear job con archivos + config |
| `/api/v1/jobs` | GET | Listar jobs con filtros + paginación |
| `/api/v1/jobs/{id}` | GET | Detalle job + stats |
| `/api/v1/jobs/{id}/detections` | GET | Detecciones con filtros (class, conf, bbox) |
| `/api/v1/jobs/{id}/tracks` | GET | Tracks con geometría |
| `/api/v1/jobs/{id}/events` | GET | Eventos filtrados |
| `/api/v1/jobs/{id}/export` | GET | Export GeoJSON/COCO/CSV streaming |
| `/api/v1/streams` | POST/GET | Registrar/listar streams RTSP |
| `/api/v1/streams/{id}/ws` | WS | Eventos tiempo real |
| `/api/v1/zones` | CRUD | Geofences (PostGIS polygons) |

---

## 4. Base de Datos - Esquema PostGIS

### Tablas Principales (schema `perception`)
```sql
jobs          -- job_id, status, config, stats, source_type, source_uri
frames        -- frame_id, job_id, stream_id, frame_number, timestamp_ns, 
                width, height, geo_ref (POINT), camera_pose (JSONB)
detections    -- detection_id, frame_id, job_id, track_id, class_name, 
                confidence, bbox (JSONB), geo_location (POINT, SRID=4326), 
                uncertainty_m, attributes (JSONB)
tracks        -- track_id, job_id, stream_id, class_name, state, 
                trajectory (LINESTRING, SRID=4326), metadata
events        -- event_id, event_type, job_id, track_id, zone_id, 
                detection_snapshot (JSONB), timestamp_ns
zones         -- zone_id, name, geometry (POLYGON, SRID=4326), zone_type
```

### Índices Geoespaciales (GiST)
- `detections.geo_location` - Consultas espaciales rápidas
- `tracks.trajectory` - Búsqueda por trayectoria
- `zones.geometry` - Point-in-polygon para geofences

---

## 5. Configuración de Job (JobConfig)

```json
{
  "model": "yolov11m",
  "confidence_threshold": 0.25,
  "iou_threshold": 0.45,
  "max_det": 300,
  "classes": [0, 1, 2, 3, 5, 7],
  "tracking": {
    "enabled": true,
    "tracker": "bytetrack",
    "track_buffer": 30,
    "match_thresh": 0.8,
    "min_box_area": 10
  },
  "geo": {
    "enabled": true,
    "camera_model": "pinhole",
    "focal_length_px": null,
    "sensor_width_mm": null,
    "default_altitude_m": 100.0
  },
  "preprocess": {
    "tile_large_images": true,
    "tile_size": 640,
    "tile_overlap": 0.2,
    "sahi_enabled": true
  }
}
```

---

## 6. Formatos de Salida

### GeoJSON (Detections)
```json
{
  "type": "FeatureCollection",
  "features": [
    {
      "type": "Feature",
      "geometry": {"type": "Point", "coordinates": [-58.3816, -34.6037]},
      "properties": {
        "detection_id": "uuid",
        "class_name": "vehicle",
        "confidence": 0.92,
        "track_id": "uuid",
        "uncertainty_m": 1.46
      }
    }
  ]
}
```

### GeoJSON (Tracks)
```json
{
  "type": "FeatureCollection",
  "features": [
    {
      "type": "Feature",
      "geometry": {"type": "LineString", "coordinates": [[lon, lat], ...]},
      "properties": {
        "track_id": 1,
        "class_name": "vehicle",
        "state": "ACTIVE",
        "first_frame": 10,
        "last_frame": 150,
        "distance_norm": 0.15,
        "speed_avg": 0.002
      }
    }
  ]
}
```

### WebSocket Events
```json
// detection_new
{"event_type": "detection_new", "timestamp_ns": 1234567890, "data": {...}}

// track_start
{"event_type": "track_start", "data": {"track_id": "...", "class_name": "person"}}

// zone_enter
{"event_type": "zone_enter", "data": {"track_id": "...", "zone_id": "...", "zone_name": "Perimeter A"}}

// stats_update (cada 1s)
{"event_type": "stats_update", "data": {"fps": 28.5, "active_tracks": 12, "detections_last_sec": 45}}
```

---

## 7. Calidad y Métricas (Quality Gates)

| Métrica | Target | Validación |
|---------|--------|------------|
| **Inference Latency p99** | < 30ms | `scripts/benchmark.py` (YOLOv11m, 640px, batch=1, GPU T4) |
| **Tracking MOTA** | > 0.65 | Test MOT17 mini-val |
| **Geo Accuracy** | < 2m error | Validación con dataset RTK (DJI + RTK) |
| **Test Coverage** | > 80% | `pytest --cov=src/aerial --cov-fail-under=80` |
| **Type Safety** | Pass | `mypy --strict src/aerial` |
| **Lint** | 0 errors | `ruff check src/aerial` |
| **Memory Leak** | 0 bytes/frame | 24h stream test |

---

## 8. Archivos Modificados / Creados

### ai-engine/
- `src/aerial/perception/pipeline.py` - Pipeline completo + helpers
- `src/aerial/perception/geo.py` - GeoProjector corregido
- `src/aerial/perception/__init__.py` - Exports
- `src/aerial/tracking/manager.py` - Limpieza TrackState/TrackedObject
- `src/aerial/video/processor.py` - Import numpy
- `src/aerial/video/reader.py` - Import numpy
- `src/aerial/video/writer.py` - Import numpy al top
- `src/aerial/common/types.py` - TrackState como StrEnum
- `src/aerial/config.py` - Whitespace fixes
- `src/aerial/database/*.py` - Imports ordenados, StrEnum
- `src/aerial/main.py` - Limpieza imports, contextlib.suppress
- `src/aerial/metrics.py` - Import sys, logging.exception
- `pyproject.toml` - Removido rule selector `PER`

### backend/
- `src/aerial_api/queue/events.py` - **NUEVO** EventSubscriber
- `src/aerial_api/metrics.py` - Helpers + EVENTS_EMITTED
- `src/aerial_api/config.py` - Storage path local
- `src/aerial_api/database/__init__.py` - Export health_check

### docs/
- `docs/sprint4-perception-core.md` - **NUEVO** Esta documentación

---

## 9. Próximos Pasos (Sprint 5: API + Dashboard)

| Tarea | Descripción |
|-------|-------------|
| **Dashboard v0.1** | Job list, Job detail con mapa, Video player + overlay |
| **Export API** | COCO, CSV, Parquet completos |
| **Tests E2E** | POST job → wait → GET results → export GeoJSON |
| **CI/CD** | GitHub Actions: lint, type-check, test, docker build, push GHCR |
| **Observabilidad** | Grafana dashboards, alertas, distributed tracing |

---

## 10. Comandos de Verificación

```bash
# Verificar imports
cd ai-engine && uv run python -c "from aerial.perception.pipeline import PerceptionPipeline, PipelineConfig, StreamProcessor, PerceptionOutput; print('OK')"

# Verificar geo-registration
cd ai-engine && uv run python -c "
from aerial.perception.geo import CameraIntrinsics, CameraPose, GeoProjector
i = CameraIntrinsics.from_fov(90, 1920, 1080)
p = CameraPose(lat=-34.6037, lon=-58.3816, alt=100, yaw=0, pitch=-5, roll=0)
g = GeoProjector(i, p)
r = g.project_pixel(960, 540)
print(f'Geo OK: lat={r.lat:.6f}, uncertainty={r.uncertainty_m:.2f}m')
"

# Verificar backend
cd backend && uv run python -c "from aerial_api.main import app; print('Backend OK')"

# Lint
cd ai-engine && uv run ruff check src/aerial
cd backend && uv run ruff check src/aerial_api

# Type check
cd ai-engine && uv run mypy --strict src/aerial
cd backend && uv run mypy --strict src/aerial_api
```

---

**Estado**: ✅ **COMPLETADO** - Sprint 4 Perception Core Integration  
**Fecha**: 2026-12-16  
**Commit**: `feat(perception): complete Sprint 4 perception core integration`