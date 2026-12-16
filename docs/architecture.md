# Arquitectura de Referencia: Aerial AI Platform (MVP)

**Versión**: 1.0 — MVP Core, hardware-agnostic
**Estado**: Implementación activa

## 1. Visión General (C4 Level 1: Context)

```
AERIAL AI PLATFORM (CORE)
├── INPUTS
│   ├── Images
│   ├── Video
│   ├── Streams
│   └── Batch
└── PERCEPTION PIPELINE
    ├── Ingest (Validate, Enrich)
    ├── Preprocess (Normalize, Resize, Norm, Tile)
    ├── Inference (YOLOv11 + Track ByteTrk)
    └── PostProcess (Geo, Filter)
└── KNOWLEDGE STORE
    └── PostgreSQL + PostGIS (detections, tracks, events, jobs, frames, geo-index)
└── INTERFACES
    ├── REST API (FastAPI)
    ├── WebSocket (Stream)
    ├── CLI
    └── SDK (Python)
└── DASHBOARD (Next.js + MapLibre)
└── FUTURE ADAPTERS (Pluggable)
    ├── DJI MSDK/PSDK
    ├── MAVLink PX4/AP
    ├── STAC Satellite
    ├── ONVIF RTSP
    └── MQTT IoT
```

## 2. Capas de la Arquitectura

### L0: Infrastructure
- **Compute**: GPU (NVIDIA CUDA) para inferencia, CPU para preprocessing/IO
- **Storage**: PostgreSQL 16+ + PostGIS 3.5+ (primario), Filesystem/S3 (raw media)
- **Queue**: Redis (job queue, cache, pub/sub para WebSocket)
- **Container**: Docker + Docker Compose (dev), Kubernetes (prod futuro)

### L1: Data Contracts (Protobuf + JSON Schema)
```protobuf
// core.proto - Contrato canónico interno
message Frame {
  string frame_id = 1;           // UUID v7 (time-ordered)
  string source_id = 2;          // job_id o stream_id
  int64 timestamp_ns = 3;        // Unix nanoseconds
  int32 frame_number = 4;        // Secuencial en video
  bytes image_data = 5;          // Raw bytes (JPEG/PNG) o referencia storage
  ImageMetadata metadata = 6;    // width, height, channels, encoding
  GeoReference geo_ref = 7;      // Opcional: lat, lon, alt, yaw, pitch, roll, accuracy
}

message Detection {
  string detection_id = 1;       // UUID v7
  string frame_id = 2;
  string track_id = 3;           // Si trackeado
  string class_name = 4;         // person, vehicle, fire, etc.
  int32 class_id = 5;            // COCO class ID
  float confidence = 6;          // 0.0 - 1.0
  BoundingBox bbox = 7;          // x, y, w, h (normalizado 0-1)
  Polygon polygon = 8;           // Opcional: segmentación (SAM)
  GeoLocation geo_location = 9;  // WGS84 proyectado + uncertainty_m
  map<string, string> attributes = 10; // color, orientation, etc.
}

message Track {
  string track_id = 1;
  string class_name = 2;
  repeated Detection detections = 3; // Histórico (ventana deslizante)
  TrackState state = 4;            // ACTIVE, LOST, REMOVED
  GeoTrajectory trajectory = 5;    // Path geo-registrado
  int64 start_time_ns = 6;
  int64 last_update_ns = 7;
}

message Event {
  string event_id = 1;             // UUID v7
  EventType type = 2;              // DETECTION_NEW, TRACK_START, TRACK_LOST, ZONE_ENTER, ZONE_EXIT, ATTRIBUTE_CHANGE
  string track_id = 3;
  string zone_id = 4;              // Si aplica
  int64 timestamp_ns = 5;
  Detection detection = 6;         // Snapshot
  map<string, string> metadata = 7;
}

message Job {
  string job_id = 1;
  JobStatus status = 2;            // PENDING, PROCESSING, COMPLETED, FAILED
  JobConfig config = 3;            // model, confidence_threshold, tracking_enabled, geo_enabled
  JobStats stats = 4;              // frames_processed, detections_count, tracks_count
  int64 created_at_ns = 5;
  int64 started_at_ns = 6;
  int64 completed_at_ns = 7;
}
```

### L2: Perception Pipeline (ai-engine)

```
PERCEPTION PIPELINE STAGES

1. INGESTION (ingest/)
   ├── validate_frame()          # Schema, corrupt check, metadata extract
   ├── enrich_metadata()         # EXIF, GPS, timestamps, sensor info
   └── route_frame()             # Queue a Preprocess worker

2. PREPROCESSING (preprocess/)
   ├── decode_image()            # OpenCV / Pillow / torchvision
   ├── letterbox_resize()        # Mantiene aspect ratio, padding
   ├── normalize()               # ImageNet mean/std o custom
   ├── tile_large_image()        # SAHI slicing para imágenes grandes
   └── batch_collate()           # Dynamic batching para GPU

3. INFERENCE (inference/)
   ├── ModelRegistry             # Carga/descarga modelos (YOLOv11, SAM)
   ├── TensorRTEngine            # ONNX a TensorRT (INT8/FP16)
   ├── InferenceSession          # Thread-safe, batched, async
   ├── postprocess_yolo()        # NMS, confidence filter, format
   └── fallback_onnx()           # CPU fallback si GPU falla

4. TRACKING (tracking/)
   ├── ByteTracker               # Asociación IoU + Kalman + apariencia
   ├── BotSortTracker            # Re-ID embedding + motion (opcional)
   ├── TrackManager              # Lifecycle: create, update, delete
   └── track_to_detections()     # Convierte tracks a detections enriquecidas

5. POSTPROCESSING (postprocess/)
   ├── geo_register()            # Píxel a WGS84 (camera model + pose)
   ├── semantic_filter()         # Reglas: tamaño, zona, persistencia
   ├── attribute_enrich()        # Color dominante, orientación, tipo
   ├── event_generator()         # Emite Events (NEW, LOST, ZONE, etc.)
   └── deduplicate()             # Merge detecciones multi-tile (SAHI)
```

### L3: Platform Services (backend)

| Servicio | Responsabilidad | Tech |
|----------|-----------------|------|
| **API Gateway** | Auth (simple), rate limit, routing, OpenAPI docs | FastAPI |
| **Job Manager** | CRUD jobs, status, progress, cancellation, retry | FastAPI + Redis Queue |
| **Event Stream** | WebSocket hub, Server-Sent Events, replay | FastAPI + Redis PubSub |
| **Data Access** | Repositories: Jobs, Detections, Tracks, Events, Frames | SQLAlchemy 2.0 + AsyncPG |
| **Export Service** | GeoJSON, COCO, CSV, Parquet, Shapefile | Background tasks |
| **Model Registry** | Listar, descargar, versionar modelos (local + S3) | FastAPI + filesystem |

### L4: Interface Layer (dashboard)

| Componente | Tech | Función |
|------------|------|---------|
| **Web App** | Next.js 15 + React 19 + TypeScript | SPA, PWA ready |
| **Map** | MapLibre GL JS + PMTiles | Vector tiles offline-capable |
| **Video** | HLS.js + Canvas overlay | Stream + detection boxes |
| **State** | TanStack Query + Zustand | Server/client state |
| **UI** | shadcn/ui + Tailwind + Radix | Accessible components |

## 3. Flujo de Datos Principal

### 3.1 Job Batch Processing (Imágenes/Video Upload)
```
POST /api/v1/jobs {source: "upload", config: {...}}
     │
     ▼
[Job Created: PENDING] ──► Redis Queue (job:process)
     │
     ▼
Worker: JobProcessor
     │
     ├─► FrameExtractor (video a frames) ──► Frame Queue
     │
     ├─► For each frame:
     │     Frame → Ingest → Preprocess → Inference → Tracking → Postprocess
     │                    │                          │
     │                    ▼                          ▼
     │             [Frame stored]             [Detections + Tracks + Events]
     │                    │                          │
     │                    └──────────┬──────────────┘
     │                               ▼
     │                      [Knowledge Store Write]
     │                               │
     ▼                               ▼
[Job: COMPLETED] ◄────────── [WebSocket: job.completed + results]
```

### 3.2 Real-Time Stream Processing
```
WebSocket /api/v1/stream/{stream_id}
     │
     ▼
[Stream Session Created]
     │
     ▼
Client → Frames (base64/binary) → Ingest → Preprocess → Inference → Tracking → Postprocess
     │                                                                      │
     │                                                                      ▼
     │                                                             [Event Stream]
     │                                                                      │
     └──────────────────────────────────────────────────────────────────────┘
                    WebSocket Push: {type: "detection", data: {...}}
```

## 4. Modelo de Datos (PostgreSQL + PostGIS)

```sql
-- Esquema principal
CREATE SCHEMA perception;

-- Jobs
CREATE TABLE perception.jobs (
    job_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    status VARCHAR(20) NOT NULL DEFAULT 'PENDING',
    config JSONB NOT NULL,
    stats JSONB DEFAULT '{}',
    source_type VARCHAR(20), -- UPLOAD, STREAM, BATCH
    source_uri TEXT,
    error_message TEXT,
    created_at TIMESTAMPTZ DEFAULT now(),
    started_at TIMESTAMPTZ,
    completed_at TIMESTAMPTZ
);

-- Frames (metadata, no almacenamos imagen en DB)
CREATE TABLE perception.frames (
    frame_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    job_id UUID REFERENCES perception.jobs(job_id),
    stream_id UUID,
    frame_number INT,
    timestamp_ns BIGINT,
    width INT, height INT,
    geo_ref GEOGRAPHY(POINT, 4326), -- lat/lon si disponible
    camera_pose JSONB, -- yaw, pitch, roll, alt
    storage_uri TEXT, -- S3/local path
    created_at TIMESTAMPTZ DEFAULT now()
);
CREATE INDEX idx_frames_job ON perception.frames(job_id);
CREATE INDEX idx_frames_stream ON perception.frames(stream_id);

-- Detecciones
CREATE TABLE perception.detections (
    detection_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    frame_id UUID REFERENCES perception.frames(frame_id),
    track_id UUID,
    class_name VARCHAR(50) NOT NULL,
    class_id INT NOT NULL,
    confidence REAL NOT NULL,
    bbox JSONB NOT NULL, -- {x, y, w, h} normalized
    polygon GEOMETRY(POLYGON, 4326), -- Si segmentación + geo
    geo_location GEOGRAPHY(POINT, 4326), -- Centroide proyectado
    uncertainty_m REAL,
    attributes JSONB DEFAULT '{}',
    created_at TIMESTAMPTZ DEFAULT now()
);
CREATE INDEX idx_detections_frame ON perception.detections(frame_id);
CREATE INDEX idx_detections_track ON perception.detections(track_id);
CREATE INDEX idx_detections_geo ON perception.detections USING GIST(geo_location);

-- Tracks
CREATE TABLE perception.tracks (
    track_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    job_id UUID REFERENCES perception.jobs(job_id),
    stream_id UUID,
    class_name VARCHAR(50) NOT NULL,
    state VARCHAR(20) DEFAULT 'ACTIVE', -- ACTIVE, LOST, REMOVED
    trajectory GEOGRAPHY(LINESTRING, 4326),
    start_time TIMESTAMPTZ,
    last_update TIMESTAMPTZ,
    metadata JSONB DEFAULT '{}'
);
CREATE INDEX idx_tracks_job ON perception.tracks(job_id);

-- Eventos
CREATE TABLE perception.events (
    event_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    event_type VARCHAR(30) NOT NULL, -- DETECTION_NEW, TRACK_START, ZONE_ENTER, etc.
    track_id UUID REFERENCES perception.tracks(track_id),
    zone_id UUID,
    detection_snapshot JSONB, -- Copia de la detección al momento
    metadata JSONB DEFAULT '{}',
    timestamp_ns BIGINT NOT NULL,
    created_at TIMESTAMPTZ DEFAULT now()
);
CREATE INDEX idx_events_track ON perception.events(track_id);
CREATE INDEX idx_events_time ON perception.events(timestamp_ns);
CREATE INDEX idx_events_type ON perception.events(event_type);

-- Zonas de interés (Geofences)
CREATE TABLE perception.zones (
    zone_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    name VARCHAR(100),
    geometry GEOGRAPHY(POLYGON, 4326) NOT NULL,
    zone_type VARCHAR(30), -- INCLUSION, EXCLUSION, ALERT
    metadata JSONB DEFAULT '{}',
    created_at TIMESTAMPTZ DEFAULT now()
);
CREATE INDEX idx_zones_geo ON perception.zones USING GIST(geometry);
```

## 5. API Surface (OpenAPI 3.1 - Resumen)

### Jobs
```
POST   /api/v1/jobs                    # Crear job (upload/batch)
GET    /api/v1/jobs                    # Listar con filtros
GET    /api/v1/jobs/{job_id}           # Detalle + stats
GET    /api/v1/jobs/{job_id}/results   # Detecciones paginadas
GET    /api/v1/jobs/{job_id}/tracks    # Tracks paginados
GET    /api/v1/jobs/{job_id}/events    # Eventos paginados
GET    /api/v1/jobs/{job_id}/export    # Descargar GeoJSON/COCO/CSV
DELETE /api/v1/jobs/{job_id}           # Cancelar/Eliminar
```

### Streams (Real-time)
```
POST   /api/v1/streams                 # Registrar stream (RTSP, WebRTC, HTTP)
GET    /api/v1/streams                 # Listar
WS     /api/v1/streams/{stream_id}/ws  # WebSocket bidireccional
POST   /api/v1/streams/{stream_id}/frame  # Push frame (REST fallback)
```

### Models
```
GET    /api/v1/models                  # Listar disponibles
GET    /api/v1/models/{model_id}       # Info + métricas
POST   /api/v1/models/{model_id}/benchmark  # Benchmark en hardware actual
```

### Zones
```
POST   /api/v1/zones                   # Crear geofence
GET    /api/v1/zones                   # Listar
GET    /api/v1/zones/{zone_id}         # Detalle
DELETE /api/v1/zones/{zone_id}         # Eliminar
```

## 6. Despliegue (Docker Compose - Dev)

```yaml
# docker-compose.yml
services:
  postgres:
    image: postgis/postgis:16-3.5
    environment:
      POSTGRES_DB: aerial
      POSTGRES_USER: aerial
      POSTGRES_PASSWORD: ${POSTGRES_PASSWORD}
    volumes:
      - pgdata:/var/lib/postgresql/data
      - ./infrastructure/sql/init.sql:/docker-entrypoint-initdb.d/init.sql
    ports: ["5432:5432"]
    healthcheck: ["CMD-SHELL", "pg_isready -U aerial"]

  redis:
    image: redis:7-alpine
    ports: ["6379:6379"]
    healthcheck: ["CMD", "redis-cli", "ping"]

  api:
    build: ./backend
    environment:
      DATABASE_URL: postgresql+asyncpg://aerial:${POSTGRES_PASSWORD}@postgres:5432/aerial
      REDIS_URL: redis://redis:6379/0
      MODEL_PATH: /models
      LOG_LEVEL: INFO
    volumes:
      - ./models:/models:ro
      - ./data:/data
    ports: ["8000:8000"]
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: 1
              capabilities: [gpu]
    depends_on:
      postgres: {condition: service_healthy}
      redis: {condition: service_healthy}

  worker:
    build: ./ai-engine
    environment:
      DATABASE_URL: postgresql+asyncpg://aerial:${POSTGRES_PASSWORD}@postgres:5432/aerial
      REDIS_URL: redis://redis:6379/0
      MODEL_PATH: /models
      INFERENCE_DEVICE: cuda:0
    volumes:
      - ./models:/models:ro
      - ./data:/data
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: 1
              capabilities: [gpu]
    depends_on:
      postgres: {condition: service_healthy}
      redis: {condition: service_healthy}
    deploy:
      replicas: 2

  dashboard:
    build: ./dashboard
    ports: ["3000:3000"]
    environment:
      NEXT_PUBLIC_API_URL: http://localhost:8000
      NEXT_PUBLIC_WS_URL: ws://localhost:8000
    depends_on: [api]

volumes:
  pgdata:
```

## 7. Decisiones Técnicas Clave (ADR Resumen)

| ADR | Decisión | Rationale |
|-----|----------|-----------|
| **ADR-001** | Python (ai-engine) + FastAPI (backend) | Ecosistema ML maduro, type hints, async, veloz dev |
| **ADR-002** | YOLOv11 (Ultralytics) + ByteTrack | SOTA detection + tracking, export ONNX nativo, MIT license |
| **ADR-003** | PostgreSQL + PostGIS (single DB) | Geo nativo, time-series, JSONB, ACID, evita polyglot |
| **ADR-004** | Redis (Queue + Cache + PubSub) | Simple, probado, soporta todo lo necesario MVP |
| **ADR-005** | TensorRT (GPU) + ONNX Runtime (fallback) | Max performance edge, portable, model-agnostic |
| **ADR-006** | MapLibre GL + PMTiles (Dashboard) | Vector tiles serverless, offline, open source |
| **ADR-007** | UUID v7 (time-ordered) para IDs | Orden natural, particionado eficiente, distributed-friendly |
| **ADR-008** | Protobuf interno, JSON externo | Performance interno, compatibilidad universal externa |

## 8. Extensibilidad (Future Adapters)

```
ADAPTER INTERFACE (Abstract)

class SensorAdapter(ABC):
    @abstractmethod
    def capabilities(self) -> SensorCapabilities: ...

    @abstractmethod
    async def connect(self, config: AdapterConfig) -> bool: ...

    @abstractmethod
    async def start_stream(self) -> AsyncIterator[Frame]: ...

    @abstractmethod
    async def send_command(self, cmd: Command) -> Result: ...

    @abstractmethod
    async def health_check(self) -> HealthStatus: ...

    @abstractmethod
    async def disconnect(self) -> None: ...
```

**Adapters Planeados (Post-MVP)**:
- `DJIAdapter` — MSDK V5 (mobile) + PSDK 3.x (Manifold 3)
- `MAVLinkAdapter` — PX4 / ArduPilot (UDP/Serial)
- `STACAdapter` — Sentinel-2, Landsat, comerciales (API REST)
- `ONVIFAdapter` — Cámaras IP fijas (RTSP + PTZ)
- `MQTTAdapter` — Sensores IoT (telemetría scalar, imágenes MQTT)

---

"Arquitectura correcta = cambiar adapters sin tocar el kernel."

— Principio Aerial AI Platform