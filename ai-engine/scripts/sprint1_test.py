#!/usr/bin/env python3
"""
Sprint 1 - Detección funcional mínima.

Objetivo:
1. Descargar modelo YOLOv11n oficial (Ultralytics)
2. Ejecutar inferencia sobre una imagen de prueba
3. Generar output.jpg (imagen anotada)
4. Generar detections.json (detecciones estructuradas)
5. Documentar reproducción

Uso:
    python sprint1_test.py
    # O con imagen propia:
    python sprint1_test.py --image mi_foto.jpg
"""

import argparse
import json
import sys
from pathlib import Path
from urllib.request import urlretrieve

import cv2
import numpy as np
from ultralytics import YOLO


# Imagen de prueba por defecto (COCO val2017 - 640x480)
DEFAULT_TEST_IMAGE_URL = "https://ultralytics.com/images/bus.jpg"
DEFAULT_TEST_IMAGE = "test_image.jpg"
MODEL_NAME = "yolo11n.pt"  # Modelo más ligero (~6MB, 39.5 mAP)
OUTPUT_IMAGE = "output.jpg"
OUTPUT_JSON = "detections.json"


def download_test_image(url: str, path: Path) -> Path:
    """Descarga imagen de prueba si no existe."""
    if path.exists():
        print(f" Imagen ya existe: {path}")
        return path
    print(f"  Descargando imagen de prueba desde {url}...")
    urlretrieve(url, path)
    print(f" Imagen guardada en: {path}")
    return path


def download_model(model_name: str) -> Path:
    """Descarga modelo YOLO si no existe (Ultralytics lo hace automáticamente)."""
    model_path = Path(model_name)
    if model_path.exists():
        print(f" Modelo ya existe: {model_path}")
    else:
        print(f"  Descargando modelo {model_name} (primera vez, ~6MB)...")
    return model_path


def run_inference(model_path: Path, image_path: Path) -> tuple[np.ndarray, list]:
    """Ejecuta inferencia y retorna imagen anotada + lista de detecciones."""
    print(f" Cargando modelo: {model_path}")
    model = YOLO(str(model_path))

    print(f" Ejecutando inferencia en: {image_path}")
    results = model(str(image_path), verbose=False)

    # Imagen anotada (la primera resultado)
    annotated = results[0].plot()

    # Extraer detecciones estructuradas
    detections = []
    for box in results[0].boxes:
        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
        conf = float(box.conf[0].cpu().numpy())
        cls_id = int(box.cls[0].cpu().numpy())
        cls_name = model.names[cls_id]

        detections.append({
            "class_id": cls_id,
            "class_name": cls_name,
            "confidence": round(conf, 4),
            "bbox_xyxy": [round(float(x1), 2), round(float(y1), 2), round(float(x2), 2), round(float(y2), 2)],
            "bbox_xywh": [round(float(x1), 2), round(float(y1), 2), round(float(x2 - x1), 2), round(float(y2 - y1), 2)],
        })

    return annotated, detections


def save_outputs(annotated_img: np.ndarray, detections: list, out_img: Path, out_json: Path):
    """Guarda imagen anotada y JSON de detecciones."""
    cv2.imwrite(str(out_img), annotated_img)
    print(f" Imagen anotada guardada: {out_img}")

    output_data = {
        "model": MODEL_NAME,
        "image": str(out_img),
        "num_detections": len(detections),
        "detections": detections
    }
    with open(out_json, "w") as f:
        json.dump(output_data, f, indent=2)
    print(f" Detecciones guardadas: {out_json}")


def print_summary(detections: list):
    """Imprime resumen legible."""
    print("\n" + "=" * 60)
    print(" RESUMEN DE DETECCIONES")
    print("=" * 60)
    if not detections:
        print("  (ninguna detección)")
    else:
        for i, det in enumerate(detections, 1):
            print(f"  {i}. {det['class_name']} (id:{det['class_id']})  conf={det['confidence']:.2%}  bbox={det['bbox_xyxy']}")
    print(f"\nTotal: {len(detections)} objetos detectados")


def main():
    parser = argparse.ArgumentParser(description="Sprint 1 - YOLO inference test")
    parser.add_argument("--image", type=str, help="Ruta a imagen personalizada")
    parser.add_argument("--model", type=str, default=MODEL_NAME, help="Modelo YOLO a usar")
    parser.add_argument("--no-download", action="store_true", help="No descargar imagen de prueba")
    args = parser.parse_args()

    print(" SPRINT 1 - Detección YOLO funcional")
    print("=" * 60)

    # 1. Preparar imagen
    if args.image:
        img_path = Path(args.image)
        if not img_path.exists():
            print(f" Imagen no encontrada: {img_path}")
            sys.exit(1)
        print(f" Usando imagen personalizada: {img_path}")
    else:
        if args.no_download:
            print(" Se requiere --image o permitir descarga")
            sys.exit(1)
        img_path = download_test_image(DEFAULT_TEST_IMAGE_URL, Path(DEFAULT_TEST_IMAGE))

    # 2. Preparar modelo
    model_path = download_model(args.model)

    # 3. Inferencia
    annotated, detections = run_inference(model_path, img_path)

    # 4. Guardar outputs
    save_outputs(annotated, detections, Path(OUTPUT_IMAGE), Path(OUTPUT_JSON))

    # 5. Resumen
    print_summary(detections)

    print("\n SPRINT 1 COMPLETADO")
    print(f"   - Imagen anotada: {OUTPUT_IMAGE}")
    print(f"   - Detecciones JSON: {OUTPUT_JSON}")
    print("\n CÓMO REPRODUCIR:")
    print(f"   python {Path(__file__).name}")
    print(f"   python {Path(__file__).name} --image mi_foto.jpg")
    print(f"   python {Path(__file__).name} --model yolo11s.pt  # modelo más preciso")


if __name__ == "__main__":
    main()
