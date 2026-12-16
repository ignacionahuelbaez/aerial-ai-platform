# Aerial AI Platform

**Hardware-agnostic aerial perception platform** — Detect, track, and geo-register objects in aerial imagery from any sensor.

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![Node 20+](https://img.shields.io/badge/node-20+-green.svg)](https://nodejs.org/)

## Vision

Build a sensor-agnostic perception platform that processes aerial imagery from any source (drones, satellites, fixed cameras, IoT sensors), detects and tracks objects using state-of-the-art AI, geo-registers detections to WGS84 coordinates, and exposes everything via a clean REST API + WebSocket interface.

Core principle: DJI, PX4, ArduPilot, satellites, fixed cameras = just adapters. The perception kernel knows nothing about hardware protocols.

## Architecture

```
AERIAL AI PLATFORM
├── INPUTS
│   ├── Images
│   ├── Video
│   ├── Streams
│   └── Batch
└── PERCEPTION PIPELINE
    ├── Ingest (Validate, Enrich)
    ├── Preprocess (SAHI, Norm, Tile)
    ├── Inference (YOLOv11 + ByteTrack)
    └── Postprocessing
        ├── Geo-register
        ├── Semantic filter
        └── Event generation
└── INTERFACES
    ├── REST API (FastAPI)
    ├── WebSocket (Events)
    ├── CLI
    └── SDK
└── DASHBOARD (Next.js + MapLibre)
└── FUTURE ADAPTERS (Pluggable)
    ├── DJI MSDK/PSDK
    ├── MAVLink PX4/AP
    ├── STAC Satellite
    ├── ONVIF RTSP
    └── MQTT IoT
```

## Features (MVP)

| Feature | Status | Description |
|---------|--------|-------------|
| Object Detection | In Progress | YOLOv11 (n/s/m/l/x) via Ultralytics |
| Multi-Object Tracking | In Progress | ByteTrack (IoU + Kalman + appearance) |
| Geo-registration | Planned | Pixel to WGS84 via camera model + pose + DEM |
| SAHI Tiling | Planned | Slicing large images with overlap & NMS merge |
| REST API | In Progress | FastAPI + OpenAPI 3.1 |
| WebSocket Events | Planned | Real-time detection/track/zone events |
| GeoJSON/COCO/CSV Export | Planned | Standard formats for GIS integration |
| Zone/Geofence Alerts | Planned | Polygon zones with enter/exit events |
| Dashboard | In Progress | Next.js + MapLibre GL + Video overlay |
| PostgreSQL + PostGIS | In Progress | Geo-native storage with GiST indexes |
| Prometheus Metrics | Planned | Full observability stack |

## Quick Start

### Prerequisites
- Docker & Docker Compose
- NVIDIA GPU (for GPU acceleration) or CPU-only mode
- 16GB+ RAM recommended

### 1. Clone & Configure
```bash
git clone https://github.com/your-org/aerial-ai-platform.git
cd aerial-ai-platform

# Configure environment
cp .env.example .env
# Edit .env with your settings
```

### 2. Start Services
```bash
# Start infrastructure
cd infrastructure/docker
docker-compose up -d postgres redis

# Start API + Worker
docker-compose up -d api worker

# Start Dashboard (in separate terminal)
cd ../../dashboard
npm install
npm run dev
```

### 3. Access
- **API Docs**: http://localhost:8000/docs
- **Dashboard**: http://localhost:3000
- **Health Check**: http://localhost:8000/healthz

## API Usage

### Create a Job (Batch Processing)
```bash
curl -X POST "http://localhost:8000/api/v1/jobs" \
  -F 'config={"model":"yolov11m","confidence_threshold":0.25,"tracking":{"enabled":true}}' \
  -F "files=@survey_video.mp4" \
  -F "source_type=UPLOAD"
```

### Get Results
```bash
# Get detections as GeoJSON
curl "http://localhost:8000/api/v1/jobs/{job_id}/export?format=geojson" \
  -o detections.geojson

# Get tracks
curl "http://localhost:8000/api/v1/jobs/{job_id}/tracks"

# Get events
curl "http://localhost:8000/api/v1/jobs/{job_id}/events"
```

### Real-time Stream
```bash
# Register stream
curl -X POST "http://localhost:8000/api/v1/streams" \
  -H "Content-Type: application/json" \
  -d '{"name":"drone-1","source_url":"rtsp://192.168.1.100:554/stream","source_type":"RTSP"}'

# Connect WebSocket
ws://localhost:8000/api/v1/streams/{stream_id}/ws
```

### Python SDK
```python
from aerial_client import AerialClient

client = AerialClient("http://localhost:8000")

# Batch job
job = client.jobs.create(
    files=["survey.mp4"],
    config={"model": "yolov11m", "tracking": {"enabled": True}}
)

# Wait for completion
job.wait()

# Export GeoJSON
job.export("geojson", "output.geojson")

# Real-time stream
async for event in client.streams.watch(stream_id):
    if event.type == "detection_new":
        print(f"Detected: {event.data.class_name} at {event.data.geo_location}")
```

## Models

| Model | Params | mAP@0.5 | Latency (T4) | Use Case |
|-------|--------|---------|--------------|----------|
| YOLOv11n | 2.6M | 39.5 | ~6ms | Edge/Real-time |
| YOLOv11s | 9.4M | 47.0 | ~12ms | Balanced |
| **YOLOv11m** | **20.1M** | **51.5** | **~22ms** | **Default** |
| YOLOv11l | 25.3M | 53.4 | ~35ms | High accuracy |
| YOLOv11x | 56.9M | 54.7 | ~55ms | Maximum accuracy |

### Custom Classes (Fine-tuned)
- Fire/Smoke: Wildfire detection
- Crop/Weed: Precision agriculture
- Infrastructure: Power lines, towers, solar panels
- Maritime: Vessels, buoys, oil spills

## Geo-registration

Each detection includes WGS84 coordinates with uncertainty estimation:

```json
{
  "detection_id": "uuid",
  "class_name": "vehicle",
  "confidence": 0.92,
  "bbox": {"x": 0.45, "y": 0.32, "w": 0.15, "h": 0.08},
  "geo_location": {
    "lat": -34.6037,
    "lon": -58.3816,
    "alt": 100.5,
    "uncertainty_m": 2.3
  },
  "attributes": {"color": "white", "orientation": "north"}
}
```

Required metadata per frame:
- Camera intrinsics (fx, fy, cx, cy, distortion)
- Pose: lat, lon, alt, yaw, pitch, roll
- Optional: DEM for terrain correction

## Adapters (Pluggable)

| Adapter | Protocol | Status | Description |
|---------|----------|--------|-------------|
| `dji-msdk-v5` | DJI Mobile SDK V5 | Planned | Matrice 300/350, Mavic 3 Enterprise |
| `dji-psdk-v3` | DJI Payload SDK 3.x | Planned | Manifold 3 onboard processing |
| `mavlink-px4` | MAVLink 2.0 | Planned | PX4/ArduPilot autopilots |
| `stac-satellite` | STAC API | Planned | Sentinel-2, Landsat, commercial |
| `onvif-rtsp` | ONVIF/RTSP | Planned | Fixed IP cameras |
| `mqtt-iot` | MQTT 5.0 | Planned | IoT sensors, telemetry |

**Adapter Interface**:
```python
class SensorAdapter(ABC):
    async def connect(self, config: AdapterConfig) -> bool
    async def start_stream(self) -> AsyncIterator[Frame]
    async def send_command(self, cmd: Command) -> Result
    async def health_check(self) -> HealthStatus
```

## Observability

- **Metrics**: Prometheus (`/metrics`) - latency, throughput, GPU, queue depth
- **Logs**: Structured JSON with correlation IDs
- **Traces**: OpenTelemetry (Jaeger/Tempo)
- **Profiling**: Pyroscope continuous profiling
- **Health**: `/healthz` (liveness) + `/readyz` (readiness)

## Development

### Project Structure
```
aerial-ai-platform/
├── ai-engine/          # Python perception kernel
├── backend/            # FastAPI REST API + WebSocket
├── dashboard/          # Next.js 15 + MapLibre GL
├── datasets/           # Sample data & download scripts
├── infrastructure/     # Docker, SQL, Terraform
├── scripts/            # Dev, benchmark, export tools
└── docs/               # Architecture, ADRs, MVP spec
```

### Running Tests
```bash
# AI Engine
cd ai-engine && uv run pytest -xvs

# Backend
cd backend && uv run pytest -xvs

# Dashboard
cd dashboard && npm run test
```

### Benchmarking
```bash
# Inference benchmark
python scripts/benchmark.py --model data/models/yolov11m.pt --batch-sizes 1 2 4 8

# Model export
python scripts/export_model.py --model data/models/yolov11m.pt --engine data/models/yolov11m.engine --benchmark
```

## Deployment

### Production (Kubernetes)
```bash
# Build images
docker build -t aerial-api:latest -f infrastructure/docker/Dockerfile.backend .
docker build -t aerial-worker:latest -f infrastructure/docker/Dockerfile.ai-engine .
docker build -t aerial-dashboard:latest -f infrastructure/docker/Dockerfile.dashboard .

# Deploy with Helm
helm install aerial ./infrastructure/helm/aerial-platform
```

### Air-gapped / On-premise
```bash
# Save images
docker save aerial-api:latest aerial-worker:latest aerial-dashboard:latest | gzip > aerial-images.tar.gz

# Transfer and load on target machine
docker load < aerial-images.tar.gz

# Run with offline docker-compose
docker-compose -f docker-compose.airgapped.yml up -d
```

## Documentation

- [Vision & Principles](docs/vision.md)
- [Architecture](docs/architecture.md)
- [Roadmap](docs/roadmap.md)
- [MVP Specification](docs/mvp.md)
- [Technology Decisions (ADRs)](docs/technology-decisions.md)

## Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit changes (`git commit -m 'Add amazing feature'`)
4. Push to branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

### Code Style
- **Python**: Ruff (lint + format), MyPy (strict)
- **TypeScript**: ESLint + Prettier, strict mode
- **Commits**: Conventional Commits

## License

MIT License - see [LICENSE](LICENSE) for details.

## Acknowledgments

- [Ultralytics](https://github.com/ultralytics/ultralytics) for YOLOv11
- [ByteTrack](https://github.com/ifzhang/ByteTrack) for tracking
- [MapLibre](https://maplibre.org/) for mapping
- [FastAPI](https://fastapi.tiangulo.com/) for API framework
- [Next.js](https://nextjs.org/) for dashboard framework