#!/usr/bin/env python3
"""
Sprint 2 - Consolidación del Núcleo de Percepción.

Objetivos:
1. Pipeline estable usando módulos reales del ai-engine (ModelRegistry, Preprocess, Inference, Postprocess)
2. Formato de salida estandarizado (GeoJSON-ready, con metadatos completos)
3. Intercambio de modelos fácil (ModelRegistry)
4. Configuración via YAML/JSON
5. Demo reproducible al final

Uso:
    python sprint2_consolidate.py
    python sprint2_consolidate.py --config config/sprint2.yaml
    python sprint2_consolidate.py --image mi_foto.jpg --model yolo11s.pt
"""

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path
from typing import Any
from urllib.request import urlretrieve

import cv2
import numpy as np
import yaml

# Añadir src al path para importar módulos del ai-engine
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from aerial.perception.models import ModelRegistry
from aerial.perception.preprocess import preprocess_frame, ProcessedFrame
from aerial.perception.inference import InferenceEngine, InferenceResult
from aerial.perception.postprocess import PostProcessor, EnrichedDetection
from aerial.config import settings

# Configuración por defecto
DEFAULT_CONFIG = {
    "model": "yolo11n",
    "confidence_threshold": 0.25,
    "iou_threshold": 0.45,
    "max_det": 300,
    "classes": None,
    "input_shape": [640, 640],
    "letterbox": True,
    "save_annotated": True,
    "output_dir": "sprint2_output",
}

DEFAULT_TEST_IMAGE_URL = "https://ultralytics.com/images/bus.jpg"
DEFAULT_TEST_IMAGE = "test_image.jpg"


class PerceptionPipeline:
    """
    Pipeline de percepción consolidado usando módulos del ai-engine.
    """

    def __init__(self, config: dict):
        self.config = config
        self.model_registry = ModelRegistry()
        self.inference_engine = None
        self.post_processor = PostProcessor(
            geo_enabled=False,  # Geo se habilita en sprints futuros
            filter_config={"min_confidence": 0.01, "min_size_pixels": 1, "max_size_pixels": 1000000,"min_confidence": 0.01, "min_size_pixels": 1,
                "min_confidence": config.get("confidence_threshold", 0.25),
            },
            enrich_attributes=True,
            generate_events=False,
        )

    async def initialize(self):
        """Inicializa motor de inferencia y calienta modelo."""
        model_name = self.config.get("model", "yolo11n")
        print(f" Inicializando pipeline con modelo: {model_name}")

        # Registrar y cargar modelo
        self.model_registry.discover_models()
        model_info = self.model_registry.load_model(model_name)

        # Crear motor de inferencia
        self.inference_engine = InferenceEngine(model_name)

        # Warmup
        print(" Warmup del modelo...")
        await self.inference_engine.warmup(num_iterations=3)

        print(f" Pipeline listo (backend: {model_info.backend}, device: {model_info.device})")

    async def switch_model(self, model_name: str) -> bool:
        """Cambia el modelo en caliente."""
        try:
            print(f" Cambiando a modelo: {model_name}")
            self.model_registry.load_model(model_name, force_reload=True)
            self.inference_engine = InferenceEngine(model_name)
            await self.inference_engine.warmup(num_iterations=2)
            self.config["model"] = model_name
            print(f" Modelo cambiado a: {model_name}")
            return True
        except Exception as e:
            print(f" Error cambiando modelo: {e}")
            return False

    async def process_image(self, image_path: Path) -> dict:
        """Procesa una imagen completa: preprocess -> inference -> postprocess."""
        start_total = time.perf_counter()

        # 1. Preprocess
        start_pre = time.perf_counter()
        processed: ProcessedFrame = preprocess_frame(
            image_data=str(image_path),
            target_shape=tuple(self.config.get("input_shape", [640, 640])),
            letterbox=self.config.get("letterbox", True),
            letterbox_auto=self.config.get("letterbox_auto", True),
            letterbox_stride=self.config.get("letterbox_stride", 32),
            normalize=True,
        )
        preprocess_time = (time.perf_counter() - start_pre) * 1000

        # 2. Inference
        start_inf = time.perf_counter()
        inference_results = await self.inference_engine.infer([processed])
        inference_time = (time.perf_counter() - start_inf) * 1000

        # 3. Postprocess (convertir a EnrichedDetection)
        start_post = time.perf_counter()
        result = inference_results[0]
        detections = self._inference_to_enriched(result, processed)
        detections = self.post_processor.filter.filter(
            detections,
            tuple(self.config.get("input_shape", [640, 640])),
            track_history={}
        )
        detections = self.post_processor.enricher.enrich(detections, None)
        postprocess_time = (time.perf_counter() - start_post) * 1000

        total_time = (time.perf_counter() - start_total) * 1000

        # 4. Generar imagen anotada si se solicita
        annotated_img = None
        if self.config.get("save_annotated", True):
            annotated_img = self._draw_detections(image_path, detections)

        # 5. Construir output estandarizado
        output = self._build_standard_output(
            image_path=image_path,
            detections=detections,
            timings={
                "preprocess_ms": round(preprocess_time, 2),
                "inference_ms": round(inference_time, 2),
                "postprocess_ms": round(postprocess_time, 2),
                "total_ms": round(total_time, 2),
            },
            model_info=self.model_registry.get_model(self.config.get("model")),
            annotated_image=annotated_img,
        )

        return output

    def _inference_to_enriched(self, result: InferenceResult, processed: ProcessedFrame) -> list[EnrichedDetection]:
        """Convierte InferenceResult a lista de EnrichedDetection."""
        from uuid import uuid4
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
        return detections

    def _draw_detections(self, image_path: Path, detections: list[EnrichedDetection]) -> np.ndarray:
        """Dibuja detecciones en la imagen original."""
        img = cv2.imread(str(image_path))
        if img is None:
            return None

        h, w = img.shape[:2]
        for det in detections:
            x, y, bw, bh = det.bbox
            x1, y1 = int(x * w), int(y * h)
            x2, y2 = int((x + bw) * w), int((y + bh) * h)

            color = (int(hash(det.class_name) % 255), 255, 128)
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)

            label = f"{det.class_name} {det.confidence:.2f}"
            cv2.putText(img, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        return img

    def _build_standard_output(
        self,
        image_path: Path,
        detections: list[EnrichedDetection],
        timings: dict,
        model_info: Any,
        annotated_image: np.ndarray | None,
    ) -> dict:
        """Construye output JSON estandarizado (GeoJSON-ready)."""
        from uuid import uuid4

        features = []
        for det in detections:
            feature = {
                "type": "Feature",
                "id": str(det.detection_id),
                "geometry": {
                    "type": "Point",
                    "coordinates": [0, 0]
                },
                "properties": {
                    "detection_id": str(det.detection_id),
                    "class_name": det.class_name,
                    "class_id": det.class_id,
                    "confidence": det.confidence,
                    "bbox_normalized": det.bbox,
                    "bbox_pixels": None,
                    "attributes": det.attributes,
                    "timestamp_ns": det.timestamp_ns,
                }
            }
            features.append(feature)

        annotated_path = None
        if annotated_image is not None:
            output_dir = Path(self.config.get("output_dir", "sprint2_output"))
            output_dir.mkdir(parents=True, exist_ok=True)
            annotated_path = output_dir / f"annotated_{image_path.stem}.jpg"
            cv2.imwrite(str(annotated_path), annotated_image)

        return {
            "metadata": {
                "pipeline_version": "2.0",
                "timestamp_ns": int(time.time() * 1e9),
                "processing_timings_ms": timings,
                "model": {
                    "name": self.config.get("model"),
                    "backend": model_info.backend if model_info else "unknown",
                    "device": model_info.device if model_info else "unknown",
                    "input_shape": model_info.input_shape if model_info else self.config.get("input_shape"),
                    "classes": model_info.classes if model_info else [],
                },
                "config": {
                    "confidence_threshold": self.config.get("confidence_threshold"),
                    "iou_threshold": self.config.get("iou_threshold"),
                    "max_det": self.config.get("max_det"),
                    "input_shape": self.config.get("input_shape"),
                    "letterbox": self.config.get("letterbox"),
                },
                "image": {
                    "source": str(image_path),
                    "annotated_output": str(annotated_path) if annotated_path else None,
                },
            },
            "detections": {
                "type": "FeatureCollection",
                "features": features,
                "summary": {
                    "total": len(features),
                    "by_class": self._count_by_class(detections),
                }
            }
        }

    def _count_by_class(self, detections: list[EnrichedDetection]) -> dict[str, int]:
        counts = {}
        for det in detections:
            counts[det.class_name] = counts.get(det.class_name, 0) + 1
        return counts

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


def download_test_image(url: str, path: Path) -> Path:
    if path.exists():
        return path
    print(f"  Descargando imagen de prueba...")
    urlretrieve(url, path)
    return path


def load_config(config_path: Path | None) -> dict:
    config = DEFAULT_CONFIG.copy()
    if config_path and config_path.exists():
        with open(config_path) as f:
            if config_path.suffix in (".yaml", ".yml"):
                user_config = yaml.safe_load(f)
            else:
                user_config = json.load(f)
            config.update(user_config)
    return config


def save_outputs(output: dict, output_dir: Path, image_stem: str):
    output_dir.mkdir(parents=True, exist_ok=True)

    json_path = output_dir / f"{image_stem}_detections.json"
    with open(json_path, "w") as f:
        json.dump(output, f, indent=2)

    geojson_path = output_dir / f"{image_stem}.geojson"
    with open(geojson_path, "w") as f:
        json.dump(output["detections"], f, indent=2)

    summary_path = output_dir / f"{image_stem}_summary.txt"
    with open(summary_path, "w") as f:
        f.write(f"SPRINT 2 - RESUMEN\n")
        f.write(f"{'='*50}\n")
        f.write(f"Modelo: {output['metadata']['model']['name']}\n")
        f.write(f"Backend: {output['metadata']['model']['backend']}\n")
        f.write(f"Device: {output['metadata']['model']['device']}\n")
        f.write(f"Tiempo total: {output['metadata']['processing_timings_ms']['total_ms']:.1f} ms\n")
        f.write(f"  - Preprocess: {output['metadata']['processing_timings_ms']['preprocess_ms']:.1f} ms\n")
        f.write(f"  - Inference:  {output['metadata']['processing_timings_ms']['inference_ms']:.1f} ms\n")
        f.write(f"  - Postprocess: {output['metadata']['processing_timings_ms']['postprocess_ms']:.1f} ms\n")
        f.write(f"\nDetecciones: {output['detections']['summary']['total']}\n")
        for cls, count in output['detections']['summary']['by_class'].items():
            f.write(f"  - {cls}: {count}\n")

    return json_path, geojson_path, summary_path


async def main_async():
    parser = argparse.ArgumentParser(description="Sprint 2 - Núcleo de Percepción Consolidado")
    parser.add_argument("--image", type=str, help="Ruta a imagen")
    parser.add_argument("--config", type=str, help="Archivo de configuración YAML/JSON")
    parser.add_argument("--model", type=str, help="Override modelo (yolo11n, yolo11s, etc.)")
    parser.add_argument("--list-models", action="store_true", help="Listar modelos disponibles")
    parser.add_argument("--switch-model", type=str, help="Cambiar modelo en caliente y procesar")
    args = parser.parse_args()

    print(" SPRINT 2 - Núcleo de Percepción Consolidado")
    print("=" * 60)

    config = DEFAULT_CONFIG.copy()
    if args.config:
        config_path = Path(args.config)
        if config_path.exists():
            with open(config_path) as f:
                if config_path.suffix in (".yaml", ".yml"):
                    user_config = yaml.safe_load(f)
                else:
                    user_config = json.load(f)
                config.update(user_config)
    if args.model:
        config["model"] = args.model

    pipeline = PerceptionPipeline(config)

    if args.list_models:
        models = pipeline.model_registry.list_models()
        print("\n MODELOS DISPONIBLES:")
        for m in models:
            status = " loaded" if m["loaded"] else " available"
            print(f"  - {m['name']} ({m['backend']}, {m['device']}) {status}")
        return

    if args.image:
        img_path = Path(args.image)
        if not img_path.exists():
            print(f" Imagen no encontrada: {img_path}")
            sys.exit(1)
    else:
        img_path = download_test_image(DEFAULT_TEST_IMAGE_URL, Path(DEFAULT_TEST_IMAGE))

    await pipeline.initialize()

    if args.switch_model:
        await pipeline.switch_model(args.switch_model)

    print(f"\n Procesando: {img_path}")
    output = await pipeline.process_image(img_path)

    output_dir = Path(config.get("output_dir", "sprint2_output"))
    output_dir.mkdir(parents=True, exist_ok=True)

    json_path = output_dir / f"{img_path.stem}_detections.json"
    with open(json_path, "w") as f:
        json.dump(output, f, indent=2)

    geojson_path = output_dir / f"{img_path.stem}.geojson"
    with open(geojson_path, "w") as f:
        json.dump(output["detections"], f, indent=2)

    summary_path = output_dir / f"{img_path.stem}_summary.txt"
    with open(summary_path, "w") as f:
        f.write(f"SPRINT 2 - RESUMEN\n")
        f.write(f"{'='*50}\n")
        f.write(f"Modelo: {output['metadata']['model']['name']}\n")
        f.write(f"Backend: {output['metadata']['model']['backend']}\n")
        f.write(f"Device: {output['metadata']['model']['device']}\n")
        f.write(f"Tiempo total: {output['metadata']['processing_timings_ms']['total_ms']:.1f} ms\n")
        f.write(f"  - Preprocess: {output['metadata']['processing_timings_ms']['preprocess_ms']:.1f} ms\n")
        f.write(f"  - Inference:  {output['metadata']['processing_timings_ms']['inference_ms']:.1f} ms\n")
        f.write(f"  - Postprocess: {output['metadata']['processing_timings_ms']['postprocess_ms']:.1f} ms\n")
        f.write(f"\nDetecciones: {output['detections']['summary']['total']}\n")
        for cls, count in output['detections']['summary']['by_class'].items():
            f.write(f"  - {cls}: {count}\n")

    print("\n" + "=" * 60)
    print(" RESULTADO")
    print("=" * 60)
    print(f"Modelo: {output['metadata']['model']['name']} ({output['metadata']['model']['backend']})")
    print(f"Tiempo total: {output['metadata']['processing_timings_ms']['total_ms']:.1f} ms")
    print(f"  Preprocess:  {output['metadata']['processing_timings_ms']['preprocess_ms']:.1f} ms")
    print(f"  Inference:   {output['metadata']['processing_timings_ms']['inference_ms']:.1f} ms")
    print(f"  Postprocess: {output['metadata']['processing_timings_ms']['postprocess_ms']:.1f} ms")
    print(f"Detecciones: {output['detections']['summary']['total']}")
    for cls, count in output['detections']['summary']['by_class'].items():
        print(f"  - {cls}: {count}")

    print(f"\n ARCHIVOS GENERADOS en {config.get('output_dir', 'sprint2_output')}/:")
    print(f"   {json_path.name}      - JSON completo con metadatos")
    print(f"    {geojson_path.name}    - GeoJSON FeatureCollection")
    print(f"   {summary_path.name}    - Resumen legible")
    if output["metadata"]["image"]["annotated_output"]:
        print(f"    annotated_{img_path.stem}.jpg - Imagen anotada")

    print("\n SPRINT 2 COMPLETADO - Pipeline consolidado funcional")
    print("\n CÓMO REPRODUCIR:")
    print(f"   python {Path(__file__).name}")
    print(f"   python {Path(__file__).name} --image foto.jpg --model yolo11s")
    print(f"   python {Path(__file__).name} --config config/sprint2.yaml")
    print(f"   python {Path(__file__).name} --list-models")
    print(f"   python {Path(__file__).name} --switch-model yolo11m  # Cambio en caliente")


def main():
    asyncio.run(main_async())


if __name__ == "__main__":
    main()
