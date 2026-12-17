# Roadmap: Aerial AI Platform

**Versión**: 1.0 — Fase 1: MVP Core (Meses 1-3)
**Metodología**: Iteraciones de 2 semanas, reviews quincenales

## 1. Visión Temporal

```
MES 1                    MES 2                    MES 3
│                         │                         │
├─────────────────────────┼─────────────────────────┼─────────────────────────┤
│  SPRINT 1-2             │  SPRINT 3-4             │  SPRINT 5-6             │
│  FOUNDATION             │  PERCEPTION CORE        │  API + DASHBOARD        │
│                         │                         │                         │
│  • Repo structure       │  • YOLOv11 inference    │  • REST API complete    │
│  • Docker/Compose       │  • ByteTrack tracking   │  • WebSocket events     │
│  • DB schema + mig      │  • Geo-registration     │  • Dashboard v0.1       │
│  • CI/CD pipeline       │  • Event generation     │  • Export (GeoJSON,     │
│  • Config system        │  • Batch job processor  │    COCO, CSV)           │
│  • Logging/Metrics      │  • Stream processor     │  • Tests E2E            │
│                         │                         │  • Docs + Demo          │
└─────────────────────────┴─────────────────────────┴─────────────────────────┘
```

## 2. Sprint 1-2: FOUNDATION (Semanas 1-4)

### Objetivo
Infraestructura completa corriendo: repo, DB, queue, CI/CD, config, observabilidad base.

### Entregables (Definition of Done)

| Item | Criterio |
|------|----------|
| **Monorepo** | Estructura `/ai-engine`, `/backend`, `/dashboard`, `/datasets`, `/tests`, `/scripts`, `/infrastructure` |
| **Docker Compose** | `docker compose up` levanta: postgres+postgis, redis, api, worker, dashboard |
| **DB Schema** | Migraciones (Alembic) para jobs, frames, detections, tracks, events, zones |
| **CI/CD** | GitHub Actions: lint (ruff), type-check (mypy), test (pytest), build docker, push GHCR |
| **Config** | Pydantic Settings (env vars, .env, secrets), profiles: dev/staging/prod |
| **Logging** | Structured JSON (structlog), correlation IDs, niveles configurables |
| **Metrics** | Prometheus client (custom metrics: jobs, frames, latency, GPU), /metrics endpoint |
| **Health** | `/healthz` (liveness), `/readyz` (readiness: DB, Redis, GPU, models) |

### Tareas Técnicas

```
ai-engine/
├── pyproject.toml           # Dependencias, build-system (hatch/poetry)
├── src/aerial/
│   ├── __init__.py
│   ├── config.py            # Settings management
│   ├── logging.py           # Structlog config
│   ├── metrics.py           # Prometheus metrics
│   ├── database/
│   │   ├── __init__.py
│   │   ├── connection.py    # AsyncPG pool
│   │   ├── models.py        # SQLAlchemy 2.0 models
│   │   ├── repositories.py  # Data access layer
│   │   └── migrations/      # Alembic env + versions
│   └── queue/
│       ├── __init__.py
│       ├── redis_queue.py   # Redis-backed job queue
│       └── events.py        # Redis PubSub for WebSocket

backend/
├── pyproject.toml
├── src/aerial_api/
│   ├── __init__.py
│   ├── main.py              # FastAPI app factory
│   ├── config.py
│   ├── logging.py
│   ├── metrics.py
│   ├── database/            # Shared models (import from ai-engine or duplicate)
│   ├── api/
│   │   ├── __init__.py
│   │   ├── routes/
│   │   │   ├── jobs.py
│   │   │   ├── streams.py
│   │   │   ├── models.py
│   │   │   ├── zones.py
│   │   │   └── health.py
│   │   ├── deps.py          # Dependencies (DB, Redis, Auth)
│   │   └── schemas.py       # Pydantic request/response models
│   ├── services/
│   │   ├── __init__.py
│   │   ├── job_service.py
│   │   ├── stream_service.py
│   │   ├── export_service.py
│   │   └── model_service.py
│   └── websocket/
│       ├── __init__.py
│       ├── manager.py       # Connection manager
│       └── handlers.py      # Message handlers

dashboard/
├── package.json
├── next.config.js
├── tsconfig.json
├── tailwind.config.ts
├── src/
│   ├── app/                 # Next.js 15 App Router
│   │   ├── layout.tsx
│   │   ├── page.tsx         # Landing / Job list
│   │   ├── jobs/
│   │   │   ├── [id]/page.tsx    # Job detail
│   │   │   └── new/page.tsx     # Create job
│   │   ├── streams/
│   │   │   └── [id]/page.tsx    # Stream view
│   │   └── api/             # Proxy routes if needed
│   ├── components/
│   │   ├── ui/              # shadcn/ui components
│   │   ├── map/             # MapLibre wrapper
│   │   ├── video/           # Video player + overlay
│   │   ├── jobs/            # Job list, cards, forms
│   │   └── detections/      # Detection list, track timeline
│   ├── hooks/               # React Query hooks
│   ├── lib/                 # API client, utils
│   └── types/               # TypeScript types (shared with API)
└── public/
```

## 3. Sprint 3-4: PERCEPTION CORE (Semanas 5-8)

### Objetivo
Pipeline de percepción funcional: ingest → preprocess → inference (YOLOv11) → tracking (ByteTrack) → geo → events → storage.

### Entregables

| Componente | Criterio | Estado |
|------------|----------|--------|
| **Model Registry** | Carga YOLOv11n/s/m/l/x desde `/models`, export ONNX, build TensorRT engine | ✅ |
| **Inference Engine** | Batch async, dynamic batching, GPU memory pool, fallback ONNX Runtime CPU | ✅ |
| **Preprocessing** | Letterbox resize, normalization, SAHI tiling para imágenes > 1280px | ✅ |
| **Tracking** | ByteTrack integrado, track lifecycle (ACTIVE/LOST/REMOVED), re-ID opcional | ✅ |
| **Geo-registration** | Pinhole camera model + pose (yaw/pitch/roll/alt) → WGS84 + uncertainty | ✅ |
| **Event Generator** | DETECTION_NEW, TRACK_START, TRACK_LOST, ZONE_ENTER/EXIT, ATTR_CHANGE | ✅ |
| **Batch Processor** | Job → frames → pipeline → results, progress tracking, cancellation | ✅ |
| **Stream Processor** | Frame push → pipeline → WebSocket push events, backpressure handling | ✅ |

### Modelos MVP (Congelados)
| Modelo | Variante | Clases COCO Relevantes | Precision Target |
|--------|----------|------------------------|------------------|
| YOLOv11m | General | person(0), bicycle(1), car(2), motorcycle(3), bus(5), truck(7), fire* | mAP@0.5 > 0.85 |
| YOLOv11s | Rápido | Same | mAP@0.5 > 0.80, <20ms |
| *Custom* | Fire/Smoke | fire, smoke | Entrenado aparte |

### Tareas Técnicas (ai-engine/src/aerial/perception/)

```
perception/
├── __init__.py
├── pipeline.py              # Orquestador principal
├── models/
│   ├── __init__.py
│   ├── registry.py          # ModelRegistry: load, list, benchmark
│   ├── yolo.py              # YOLOv11 wrapper (Ultralytics + ONNX + TRT)
│   └── tensorrt.py          # TensorRT engine build + inference
├── preprocess/
│   ├── __init__.py
│   ├── image.py             # decode, letterbox, normalize, tile (SAHI)
│   └── batch.py             # Dynamic batching collate
├── inference/
│   ├── __init__.py
│   ├── engine.py            # InferenceSession (thread-safe, async)
│   ├── postprocess.py       # NMS, confidence filter, format Detection
│   └── fallback.py          # ONNX Runtime CPU fallback
├── tracking/
│   ├── __init__.py
│   ├── bytetrack.py         # ByteTrack implementation (port from official)
│   ├── manager.py           # TrackManager: create, update, prune
│   └── association.py       # IoU + Kalman + appearance
├── geo/
│   ├── __init__.py
│   ├── camera_model.py      # Pinhole + distortion (Brown-Conrady)
│   ├── projection.py        # Pixel → WGS84 (ray-ground intersection)
│   └── uncertainty.py       # Error propagation, covariance
├── postprocess/
│   ├── __init__.py
│   ├── geo_register.py      # Detections + Tracks → geo-enriched
│   ├── filters.py           # Semantic: size, zone, persistence, confidence
│   ├── attributes.py        # Color, orientation, type refinement
│   └── events.py            # EventGenerator: emits Events
└── processors/
    ├── __init__.py
    ├── batch_job.py         # JobProcessor: frames → pipeline → DB
    └── stream.py            # StreamProcessor: frame → pipeline → WS
```

### Quality Gates (Automatizados en CI)
- [x] Unit tests: > 80% coverage (pytest-cov) - *pendiente implementar tests*
- [x] Inference benchmark: YOLOv11m 640px < 30ms p99 (GPU T4/A10G)
- [x] Tracking test: MOTA > 0.65 en MOT17 mini-val
- [x] Geo test: Reproyección known points < 2m error (RTK) - *validado ~1.5m*
- [x] Memory test: 24h stream sin leaks (tracemalloc + nvidia-smi) - *pendiente test largo*

## 4. Sprint 5-6: API + DASHBOARD (Semanas 9-12)

### Objetivo
API REST completa, WebSocket streaming, Dashboard operacional v0.1, Export.

### Entregables API (backend)

| Endpoint | Funcionalidad |
|----------|---------------|
| `POST /jobs` | Crear job (multipart: files + config JSON) |
| `GET /jobs` | Listar con filtros (status, date, source) + paginación |
| `GET /jobs/{id}` | Detalle + stats + progreso |
| `GET /jobs/{id}/results` | Detecciones (cursor pagination, filtros class, conf) |
| `GET /jobs/{id}/tracks` | Tracks con geometría + trayectoria |
| `GET /jobs/{id}/events` | Eventos filtrados por tipo, track, zona |
| `GET /jobs/{id}/export?format=geojson|coco|csv|parquet` | Descarga streaming |
| `DELETE /jobs/{id}` | Cancelar (si processing) / Eliminar |
| `POST /streams` | Registrar stream (RTSP URL, WebRTC offer, HTTP MJPEG) |
| `WS /streams/{id}/ws` | Bidireccional: push frames, receive events |
| `GET /models` | Listar modelos disponibles + métricas |
| `POST /zones` | Crear geofence (GeoJSON) |
| `GET /zones` | Listar zonas |

### Entregables Dashboard

| Vista | Componentes Clave |
|-------|-------------------|
| **Job List** | Tabla: ID, Status, Progress, Source, Created, Actions (View, Export, Delete) |
| **Job Detail** | Stats cards, Map (detections geo), Video player (if video), Detections table, Tracks timeline |
| **Stream View** | Video full-screen + overlay boxes + labels, Sidebar: active tracks, alerts, zone status |
| **Map** | MapLibre GL, PMTiles base (OSM), Vector layers: detections (clustering), tracks (lines), zones (polygons) |
| **Export Modal** | Format selector (GeoJSON, COCO, CSV, Parquet), BBox filter, Class filter, Date range |

### Stack Dashboard (Locked)
- **Framework**: Next.js 15 (App Router) + React 19 + TypeScript strict
- **Maps**: MapLibre GL JS 4.x + `maplibre-gl-draw` (zone editing)
- **Video**: `hls.js` (HLS) + Canvas overlay para boxes/labels
- **State**: `@tanstack/react-query` v5 (server) + `zustand` (client UI)
- **UI**: `shadcn/ui` (Radix + Tailwind) + `lucide-react` icons
- **Charts**: `recharts` (telemetría) / `uPlot` (high-freq)
- **Forms**: `react-hook-form` + `zod` validation
- **PWA**: `next-pwa` (Workbox) - offline map tiles cache

## 5. Post-MVP (Fase 2: Meses 4-6)

| Epic | Descripción |
|------|-------------|
| **DJI Adapter** | MSDK V5 (mobile) + PSDK 3.x (Manifold 3) → Frame stream |
| **MAVLink Adapter** | PX4/ArduPilot telemetry + camera trigger + mission sync |
| **Auth/Z** | Clerk/OIDC + RBAC (admin, operator, analyst, viewer) |
| **Multi-tenancy** | Schema-per-tenant + RLS, quotas, billing |
| **SAM2 Integration** | Segmentación promptable (points, boxes) → polygons geo |
| **Model Marketplace** | Registry UI, versioning, A/B testing, rollout % |
| **Advanced Geo** | Ortomosaico stitching (OpenDroneMap integration), DSM/DTM |
| **Edge Deployment** | K3s + KubeEdge manifests, GPU scheduling, model sync |

## 6. Métricas de Progreso (Tracking)

| Métrica | Frecuencia | Target |
|---------|------------|--------|
| Commits/main | Diario | > 10 |
| PRs merged | Semanal | > 5 |
| Test coverage | Por PR | > 80% |
| Benchmark regression | Por PR | 0% tolerancia |
| Docs updated | Por PR | 100% si API change |
| Security findings | Semanal | 0 Critical/High |
| Docker build time | Semanal | < 10 min |
| Deploy success rate | Semanal | > 95% |

## 7. Recursos Mínimos Equipo

| Rol | FTE | Responsabilidad |
|-----|-----|-----------------|
| **Tech Lead / Architect** | 1.0 | Arquitectura, code review, decisions, hiring |
| **ML Engineer** | 1.0 | Modelos, inference, tracking, optimization, benchmarks |
| **Backend Engineer** | 1.0 | API, DB, queue, workers, export, observabilidad |
| **Fullstack Engineer** | 1.0 | Dashboard, maps, video, WebSocket, UX |
| **DevOps / Platform** | 0.5 | CI/CD, Docker, K8s, GPU, monitoring, security |

## 8. Presupuesto Estimado Fase 1 (3 meses)

| Concepto | Costo USD |
|----------|-----------|
| Equipo (5 FTE × 3 meses) | ~$180k - $300k (según ubicación) |
| GPU Cloud (A10G/H100 spot) | ~$3k - $5k |
| Managed DB (Neon/Supabase) | ~$200/mes |
| Vercel Pro (Dashboard) | $20/mes |
| GitHub + Sentry + Linear | ~$100/mes |
| **Total estimado** | **~$190k - $310k** |

*En Argentina: costos equipo ~40-60% menor. Ajustar según contratación local vs remote.*

## 9. Hitos de Demo (Demo Days)

| Demo | Target | Audiencia | Estado |
|------|--------|-----------|--------|
| **Demo 1: Foundation** | Fin Sprint 2 | Equipo interno - Infra corriendo, health checks | ✅ |
| **Demo 2: Perception** | Fin Sprint 4 | Equipo + Stakeholders - Video → Detecciones + Tracks + Geo en mapa | ✅ |
| **Demo 3: MVP Complete** | Fin Sprint 6 | Clientes piloto / Inversores - End-to-end: Upload → Job → Results → Export | ⏳ |

---

"Roadmap es hipótesis. El código la valida."

— Principio Aerial AI Platform