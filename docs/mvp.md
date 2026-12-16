# MVP Specification: Aerial AI Platform - Phase 1

> **Versión**: 1.0 — *Contrato de implementación*
> **Alcance**: Núcleo de percepción hardware-agnostic (3 meses)
> **Fuera de alcance**: DJI SDK, Auth avanzado, Multi-tenancy, Entrenamiento

---

## 1. Resumen Ejecutivo

| Aspecto | Definición |
|---------|------------|
| **Producto** | API + Workers + Dashboard para detección/tracking geo-referenciado en imágenes y video aéreo |
| **Entrada** | Imágenes (JPG, PNG, TIFF, GeoTIFF) + Video (MP4, H.264/H.265) + Streams (RTSP, HTTP) |
| **Procesamiento** | YOLOv11 (detección) + ByteTrack (tracking) + Geo-registro (WGS84) |
| **Salida** | Detecciones, Tracks, Eventos estructurados via REST + WebSocket + Export (GeoJSON, COCO, CSV) |
| **Usuario Primario** | Analista geoespacial, Operador de campo, Desarrollador integrador |
| **Despliegue** | Docker Compose (dev), Kubernetes + GPU (prod), Air-gapped ready |

---

## 2. User Stories (MVP Scope)

### Epic 1: Job Management (Batch Processing)
| ID | Story | Acceptance Criteria |
|----|-------|---------------------|
| **JOB-001** | Como analista, quiero subir un video e iniciar un job de análisis | POST /jobs con multipart (video + config JSON)  202 Accepted + job_id |
| **JOB-002** | Como analista, quiero ver el progreso del job | GET /jobs/{id}  status, progress %, frames processed, ETA |
| **JOB-003** | Como analista, quiero listar mis jobs con filtros | GET /jobs?status=COMPLETED&from=2025-01-01  paginated list |
| **JOB-004** | Como analista, quiero cancelar un job en progreso | DELETE /jobs/{id}  status=CANCELLED, workers detienen procesamiento |
| **JOB-005** | Como analista, quiero re-procesar un job con config distinta | POST /jobs/{id}/reprocess {config}  nuevo job clonado |

### Epic 2: Results & Export
| ID | Story | Acceptance Criteria |
|----|-------|---------------------|
| **RES-001** | Como analista, quiero ver detecciones en mapa | GET /jobs/{id}/results  GeoJSON FeatureCollection con geometry, properties |
| **RES-002** | Como analista, quiero ver tracks con trayectorias | GET /jobs/{id}/tracks  LineString geo + timestamps + metadata |
| **RES-003** | Como analista, quiero filtrar resultados | Query params: class, conf_min, bbox, time_range, zone_id |
| **RES-004** | Como analista, quiero exportar a GeoJSON/COCO/CSV | GET /jobs/{id}/export?format=geojson  streaming download |
| **RES-005** | Como desarrollador, quiero integrar resultados en mi app | API documentada (OpenAPI), SDK Python `pip install aerial-client` |

### Epic 3: Real-Time Streams
| ID | Story | Acceptance Criteria |
|----|-------|---------------------|
| **STR-001** | Como operador, quiero conectar un stream RTSP | POST /streams {url: "rtsp://..."}  stream_id + WebSocket URL |
| **STR-002** | Como operador, quiero ver detecciones en tiempo real | WS /streams/{id}/ws  push events: detection, track_start, track_lost, zone_alert |
| **STR-003** | Como operador, quiero overlay de cajas en video | Dashboard: video element + canvas overlay sincronizado < 100ms latency |
| **STR-004** | Como operador, quiero alertas de zona | Definir zona (polígono)  evento ZONE_ENTER/EXIT en WebSocket + notificación visual |

### Epic 4: Dashboard
| ID | Story | Acceptance Criteria |
|----|-------|---------------------|
| **DASH-001** | Como usuario, quiero landing con lista de jobs | Tabla sortable, filterable, paginada, actions (view, export, delete) |
| **DASH-002** | Como usuario, quiero detalle de job con mapa | MapLibre: detections clustered, tracks as lines, zones as polygons |
| **DASH-003** | Como usuario, quiero video player con overlay | HLS.js + canvas: boxes, labels, track IDs, confidence, timestamp |
| **DASH-004** | Como usuario, quiero timeline de tracks | Chart: track ID vs time, color por clase, click  centro en mapa |
| **DASH-005** | Como usuario, quiero crear/editar zonas | MapLibre Draw: polygon, nombre, tipo (alert/exclusion), persist en API |

---

## 3. Especificación Técnica Detallada

### 3.1 Configuración de Job (JobConfig)
```json
{
  "model": "yolov11m",
  "confidence_threshold": 0.25,
  "iou_threshold": 0.45,
  "max_det": 300,
  "classes": [0, 1, 2, 3, 5, 7],  // COCO IDs, null = all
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
    "focal_length_px": null,  // Auto desde EXIF o requerido
    "sensor_width_mm": null,
    "default_altitude_m": 100.0
  },
  "preprocess": {
    "tile_large_images": true,
    "tile_size": 640,
    "tile_overlap": 0.2,
    "sahi_enabled": true
  },
  "output": {
    "save_frames": false,
    "save_annotated": true,
    "export_formats": ["geojson", "coco"]
  }
}
```

### 3.2 Esquema de Detección (Response)
```json
{
  "detection_id": "0192f3a4-b5c6-7890-abcd-ef1234567890",
  "frame_id": "0192f3a4-b5c6-7890-abcd-ef1234567891",
  "track_id": "0192f3a4-b5c6-7890-abcd-ef1234567892",
  "class_name": "vehicle",
  "class_id": 2,
  "confidence": 0.92,
  "bbox": {"x": 0.45, "y": 0.32, "w": 0.15, "h": 0.08},
  "polygon": null,
  "geo_location": {
    "type": "Point",
    "coordinates": [-58.3816, -34.6037],
    "uncertainty_m": 3.2
  },
  "attributes": {
    "color": "white",
    "orientation": "north",
    "vehicle_type": "truck"
  },
  "timestamp_ns": 1736789234123456789
}
```

### 3.3 Eventos WebSocket (Stream)
```json
// detection_new
{"type": "detection_new", "timestamp_ns": 1736789234123456789, "data": {...Detection...}}

// track_start
{"type": "track_start", "timestamp_ns": 1736789234123456789, "data": {"track_id": "...", "class_name": "person", "initial_detection": {...}}}

// track_lost
{"type": "track_lost", "timestamp_ns": 1736789234123456789, "data": {"track_id": "...", "last_detection": {...}, "duration_sec": 12.5}}

// zone_enter
{"type": "zone_enter", "timestamp_ns": 1736789234123456789, "data": {"track_id": "...", "zone_id": "...", "zone_name": "Perimeter A"}}

// zone_exit
{"type": "zone_exit", "timestamp_ns": 1736789234123456789, "data": {"track_id": "...", "zone_id": "...", "dwell_time_sec": 45.2}}

// stats_update (cada 1s)
{"type": "stats_update", "timestamp_ns": 1736789234123456789, "data": {"fps": 28.5, "active_tracks": 12, "detections_last_sec": 45, "gpu_mem_gb": 6.2}}
```

---

## 4. Stack Tecnológico (Locked para MVP)

| Capa | Tecnología | Versión | Justificación |
|------|------------|---------|---------------|
| **AI Engine** | Python | 3.11+ | Ecosistema ML, type hints, async |
|  | PyTorch | 2.3+ | Ultralytics YOLOv11, TensorRT export |
|  | Ultralytics | 8.2+ | YOLOv11 oficial, export ONNX nativo |
|  | ONNX Runtime | 1.18+ | CPU fallback, GPU CUDA EP |
|  | TensorRT | 10.0+ | INT8/FP16 optimization (opcional, si GPU NVIDIA) |
|  | OpenCV | 4.9+ | Video I/O, preprocessing, geo |
|  | NumPy/Pandas | Latest | Array ops, data manipulation |
| **Backend** | FastAPI | 0.110+ | Async, OpenAPI, Pydantic, performance |
|  | SQLAlchemy | 2.0+ | Async ORM, type-safe |
|  | AsyncPG | 0.29+ | PostgreSQL async driver |
|  | Redis | 5.0+ | Queue, cache, pub/sub |
|  | Pydantic | 2.7+ | Validation, settings, serialization |
|  | Structlog | 24.1+ | Structured JSON logging |
|  | Prometheus Client | 0.19+ | Metrics exposition |
| **Database** | PostgreSQL | 16+ | ACID, JSONB, extensions |
|  | PostGIS | 3.5+ | Geo nativo, GiST indexes |
| **Queue/Cache** | Redis | 7.2+ | Streams, PubSub, sorted sets |
| **Dashboard** | Next.js | 15+ | App Router, RSC, Turbopack |
|  | React | 19+ | Concurrent features |
|  | TypeScript | 5.5+ | Strict mode |
|  | MapLibre GL | 4.7+ | Vector tiles, open source |
|  | Tailwind CSS | 3.4+ | Utility-first, fast |
|  | shadcn/ui | Latest | Accessible components |
|  | TanStack Query | 5.17+ | Server state management |
|  | Zustand | 4.5+ | Client state |
| **Infra** | Docker | 26+ | Multi-stage builds |
|  | Docker Compose | 2.27+ | Local dev stack |
|  | NVIDIA Container Toolkit | Latest | GPU passthrough |
| **CI/CD** | GitHub Actions | - | Native, free for public |
|  | Ruff | 0.4+ | Lint + format (reemplaza black/flake8) |
|  | MyPy | 1.10+ | Type checking |
|  | Pytest | 8.2+ | Testing + coverage |
|  | Cosign/Sigstore | 2.2+ | Container signing |

---

## 5. Modelos de IA (MVP)

### 5.1 YOLOv11 (Ultralytics)
| Variante | Parámetros | mAP@0.5 (COCO) | Latencia T4 (ms) | Uso MVP |
|----------|------------|----------------|------------------|---------|
| **yolov11n** | 2.6M | 39.5 | ~6 | Edge rápido |
| **yolov11s** | 9.4M | 47.0 | ~12 | Balance |
| **yolov11m** | 20.1M | **51.5** | **~22** | **Default MVP** |
| **yolov11l** | 25.3M | 53.4 | ~35 | Alta precisión |
| **yolov11x** | 56.9M | 54.7 | ~55 | Máxima precisión |

**Clases COCO objetivo (subset)**:
- Person: 0
- Bicycle: 1
- Car: 2
- Motorcycle: 3
- Bus: 5
- Truck: 7
- *Custom entrenados*: Fire (80), Smoke (81), Crop/Weed (82+)

### 5.2 ByteTrack (Tracking)
- **Implementación**: Port oficial (C++/Python)  Python puro en ai-engine
- **Parámetros clave**:
  - `track_buffer`: 30 frames (mantener tracks perdidos)
  - `match_thresh`: 0.8 (IoU threshold asociación)
  - `min_box_area`: 10 px² (filtrar ruido)
  - `mot20`: False (no crowd)
- **Kalman Filter**: Constante velocity model (x, y, vx, vy)

### 5.3 Geo-Registration (Camera Model)
```
Entrada requerida por frame:
  - Camera intrinsics: fx, fy, cx, cy, dist_coeffs (k1,k2,p1,p2,k3)
  - Camera pose: lat, lon, alt (WGS84), yaw, pitch, roll (degrees)
  - DEM opcional: GeoTIFF para terreno no plano

Algoritmo:
  1. Pixel (u,v)  Rayo normalizado en cámara (xn, yn, 1)
  2. Aplicar distorsión inversa (Brown-Conrady)
  3. Rotar por pose (R_yaw * R_pitch * R_roll)
  4. Intersección rayo-plano (z = alt - terrain_height)
  5. Convertir ENU local  WGS84 (lat, lon)
  6. Propagar incertidumbre (covarianza pose + pixel noise)
```

---

## 6. API Contract (OpenAPI 3.1 - Extractos)

### Job Creation
```yaml
POST /api/v1/jobs
requestBody:
  content:
    multipart/form-data:
      schema:
        type: object
        properties:
          config:
            type: string
            format: json
            description: JobConfig JSON
          files:
            type: array
            items:
              type: string
              format: binary
            description: Imágenes o video
          source_type:
            type: string
            enum: [UPLOAD, STREAM, BATCH]
responses:
  '202':
    description: Job creado
    content:
      application/json:
        schema:
          $ref: '#/components/schemas/JobResponse'
```

### WebSocket Stream
```yaml
GET /api/v1/streams/{stream_id}/ws
parameters:
  - name: stream_id
    in: path
    required: true
    schema: {type: string, format: uuid}
responses:
  '101':
    description: Switching Protocols
    headers:
      Sec-WebSocket-Protocol:
        schema: {type: string}
        enum: [aerial.v1.json]
```

---

## 7. Criterios de Aceptación (Definition of Done - MVP)

### Funcionales
- [ ] **JOB-001 a JOB-005**: Completos, probados, documentados
- [ ] **RES-001 a RES-005**: Completos, GeoJSON válido (geojsonlint), COCO válido (pycocotools)
- [ ] **STR-001 a STR-004**: RTSP  WebSocket  Dashboard overlay < 200ms end-to-end
- [ ] **DASH-001 a DASH-005**: Dashboard usable sin consola, responsive, PWA installable

### No Funcionales
| Métrica | Target | Test Method |
|---------|--------|-------------|
| **API Latency p99** | < 200ms | Locust load test (100 users, 10 min) |
| **Inference Latency p99** | < 30ms (YOLOv11m, 640px, batch=1, GPU T4) | Benchmark script 1000 iters |
| **Stream Latency (glass-to-glass)** | < 500ms | Timestamp frame  WS event |
| **Throughput Batch** | 30 FPS sustained (video 1080p) | Job 10 min video, measure completion |
| **Memory Leak** | 0 bytes/frame (24h stream) | `tracemalloc` + `nvidia-smi` monitoring |
| **DB Write Throughput** | 10k detections/sec | Bulk insert test |
| **Export Time** | < 30s (100k detections GeoJSON) | Integration test |

### Calidad
- [ ] **Test Coverage**: > 80% (unit + integration)
- [ ] **Type Safety**: `mypy --strict` pasa en ai-engine, backend
- [ ] **Lint**: `ruff check .` 0 errors
- [ ] **Security**: `bandit -r .` 0 high, `trivy` 0 critical en images
- [ ] **Docs**: OpenAPI spec completa, READMEs por package, ADRs en `/docs/adr/`

### Operacional
- [ ] `docker compose up` levanta stack completo en < 3 min
- [ ] `docker compose down -v` limpia todo (ephemeral)
- [ ] Health checks: `/healthz` (liveness), `/readyz` (readiness con DB/Redis/GPU/Models)
- [ ] Logs JSON estructurados con `trace_id` correlacionado requestworkerDB
- [ ] Métricas Prometheus expuestas en `:9090/metrics` (jobs, frames, latency, GPU, queue depth)

---

## 8. Riesgos y Mitigación (MVP)

| Riesgo | Probabilidad | Impacto | Mitigación |
|--------|--------------|---------|------------|
| **TensorRT build falla en CI** | Media | Alto | Fallback ONNX Runtime CUDA EP obligatorio, TRT opcional |
| **Geo-registration accuracy insuficiente** | Media | Alto | Validar con dataset conocido (DJI + RTK), requerir pose precisa |
| **ByteTrack ID switches frecuentes** | Media | Medio | Tuning params, añadir appearance embedding (ReID) opcional |
| **Video decoding bottlenecks** | Baja | Medio | HW decode (nvdec/vaapi), frame sampling configurable |
| **Dashboard performance 10k+ detections** | Media | Alto | Clustering mapa, virtualización tablas, pagination cursor |
| **GPU OOM en batch grande** | Media | Alto | Dynamic batching, gradient checkpointing, model offload CPU |

---

## 9. Entregables Finales (Handoff)

```
aerial-ai-platform/
├── docs/
│   ├── vision.md
│   ├── architecture.md
│   ├── roadmap.md
│   ├── mvp.md (este archivo)
│   └── adr/                 # ADR-001 a ADR-008
├── ai-engine/               # Python package (pip install -e .)
│   ├── pyproject.toml
│   ├── src/aerial/
│   └── tests/
├── backend/                 # FastAPI service
│   ├── pyproject.toml
│   ├── src/aerial_api/
│   └── tests/
├── dashboard/               # Next.js app
│   ├── package.json
│   ├── src/
│   └── public/
├── datasets/                # Sample data + scripts
│   ├── sample_video.mp4
│   ├── sample_images/
│   └── download_samples.py
├── infrastructure/
│   ├── docker/
│   │   ├── Dockerfile.ai-engine
│   │   ├── Dockerfile.backend
│   │   ├── Dockerfile.dashboard
│   │   └── docker-compose.yml
│   ├── sql/
│   │   └── init.sql
│   └── monitoring/
│       ├── prometheus.yml
│       └── grafana-dashboards/
├── scripts/
│   ├── dev.sh               # Setup completo local
│   ├── benchmark.py         # Inference benchmarks
│   └── export_model.py      # ONNX  TensorRT
├── tests/
│   ├── integration/
│   └── e2e/
├── .github/workflows/
│   ├── ci.yml
│   └── release.yml
├── README.md
├── LICENSE (MIT)
├── .env.example
├── .gitignore
└── Makefile                 # Comandos comunes
```

---

## 10. Próximos Pasos Inmediatos (Semana 1)

1. **Inicializar repositorio** con estructura completa
2. **Configurar pyproject.toml** (ai-engine, backend) + `package.json` (dashboard)
3. **Docker Compose** funcional: postgres+postgis, redis, api, worker, dashboard
4. **Alembic migrations** para schema inicial
5. **CI/CD pipeline** básico: lint  type-check  test  build
6. **Model Registry** skeleton + download YOLOv11m ONNX
7. **Health endpoints** + structured logging + Prometheus metrics

---

> **"MVP no es mínimo. Es *mínimo viable* — usable, medible, extensible."**
>
> — *Principio Aerial AI Platform*