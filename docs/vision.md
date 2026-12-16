# Vision del Proyecto: Aerial AI Platform

**Plataforma de percepción aérea basada en IA** — Núcleo independiente de hardware para análisis de imágenes y video aéreo.

## 1. Identidad y Propósito

### Nombre del Proyecto
**Aerial AI Platform** — Core Perception Engine

### Misión
Construir una plataforma de percepción aérea modular y extensible que procese imágenes y video de cualquier fuente (drones, satélites, cámaras fijas), detecte y trackee objetos, genere eventos estructurados y los exponga via API — sin depender de ningún proveedor de hardware específico.

### Visión a 3 Años
Ser el motor de percepción estándar para aplicaciones geoespaciales en Latinoamérica, integrando fuentes heterogéneas bajo una API unificada, con arquitectura plugin-ready para sensores presentes y futuros.

## 2. Principios Arquitectónicos (Non-Negotiables)

| Principio | Descripción |
|-----------|-------------|
| **Hardware-Agnostic Core** | El núcleo de IA no conoce protocolos de drone. DJI, PX4, ArduPilot, satélite, cámara IP = adapters intercambiables. |
| **API-First** | Todo se expone via API REST + WebSocket. El dashboard es un consumidor más. |
| **Modularidad Extrema** | Detección, tracking, geo-registro, export = plugins reemplazables en caliente. |
| **Observabilidad Nativa** | Métricas, logs, trazas, profiling desde día 1. |
| **Reproducibilidad** | Determinismo en inferencia, versionado de modelos, data lineage. |
| **Privacidad por Diseño** | Despliegue on-premise / air-gapped nativo. Zero telemetry por defecto. |

## 3. Objetivos del MVP (Fase 1 - Meses 1-3)

### Core Capabilities
- [ ] **Ingestión**: Imágenes (JPG, PNG, TIFF) + Video (MP4, H.264/H.265) via API y CLI
- [ ] **Detección**: YOLOv11 (personas, vehículos, infraestructura, fuego, cultivos)
- [ ] **Tracking**: ByteTrack / BoT-SORT para asociación temporal
- [ ] **Geo-registro**: Proyección píxel a WGS84 (requiere metadata GPS/pose)
- [ ] **Eventos**: Detección nueva, track perdido, entrada/salida zona, cambio atributo
- [ ] **API**: REST (CRUD jobs, results, events) + WebSocket (streaming tiempo real)
- [ ] **Dashboard**: Mapa (MapLibre), video overlay, lista detecciones, timeline tracks
- [ ] **Export**: GeoJSON, COCO JSON, CSV, Parquet

### Out of Scope (Fase 1)
- Integración DJI SDK (adapter futuro)
- Entrenamiento de modelos (solo inferencia)
- Orquestación de misiones
- Multi-tenancy / Auth avanzado
- Federación edge-to-edge

## 4. Usuarios y Casos de Uso MVP

| Usuario | Flujo Principal |
|---------|-----------------|
| **Analista Geoespacial** | Sube ortomosaico -> obtiene detecciones GeoJSON -> importa en QGIS |
| **Operador de Campo** | Conecta stream RTSP -> ve detecciones en tiempo real -> exporta alertas |
| **Desarrollador** | POST /jobs con video -> WebSocket events -> integra en su app |
| **Investigador** | Batch processing dataset -> métricas mAP, MOTA -> paper |

## 5. Métricas de Éxito (North Stars)

| Métrica | Target MVP |
|---------|------------|
| Latencia inferencia (YOLOv11m, 640px) | < 30ms p99 (GPU) |
| Throughput video | 30 FPS sustained |
| mAP@0.5 (COCO val) | > 0.85 |
| MOTA (MOT17) | > 0.65 |
| API p99 latency | < 200ms |
| Uptime | 99.5% |

## 6. Diferenciadores

1. **Sensor-agnostic desde el día 1** — No es un wrapper de DJI SDK
2. **Geo-nativo** — Cada detección tiene geometría WGS84 + incertidumbre
3. **Plugin-ready** — Adapters, modelos, exporters = plugins
4. **Open Core** — Kernel MIT, enterprise modules opcionales
5. **Argentino, Global** — Docs/Code en inglés, equipo en LatAm

---

"El hardware vuela. La inteligencia aterriza."

— Motto Aerial AI Platform