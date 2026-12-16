#!/usr/bin/env python3
"""
Model export script for Aerial AI Platform.

Exports PyTorch models to ONNX and builds TensorRT engines.
"""

import argparse
import subprocess
import sys
from pathlib import Path

from ultralytics import YOLO


def export_onnx(model_path: str, output_path: str = None, opset: int = 12, simplify: bool = True) -> Path:
    """Export PyTorch model to ONNX format."""
    print(f"Loading model from {model_path}...")
    model = YOLO(model_path)

    output_path = output_path or Path(model_path).with_suffix(".onnx")
    print(f"Exporting to ONNX: {output_path}")

    # Ultralytics export
    model.export(
        format="onnx",
        opset=opset,
        simplify=simplify,
        dynamic=True,  # Dynamic batch size
        half=False,  # Keep FP32 for ONNX, TensorRT will handle FP16/INT8
    )

    # Find exported file (ultralytics saves to runs/detect/export/)
    exported_files = list(Path("runs/detect/export").rglob("*.onnx"))
    if not exported_files:
        exported_files = list(Path(".").rglob("*.onnx"))

    if exported_files:
        exported = exported_files[0]
        if exported != output_path:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            exported.rename(output_path)
        print(f" ONNX export complete: {output_path}")
        return output_path
    else:
        raise RuntimeError("ONNX export failed - no output file found")


def build_tensorrt_engine(
    onnx_path: Path,
    output_path: Path = None,
    precision: str = "fp16",  # fp32, fp16, int8
    workspace_gb: int = 4,
    batch_size: int = 1,
) -> Path:
    """Build TensorRT engine from ONNX model using trtexec."""
    output_path = output_path or onnx_path.with_suffix(".engine")
    print(f"Building TensorRT engine: {output_path}")

    # Check trtexec availability
    if not subprocess.run(["which", "trtexec"], capture_output=True).returncode == 0:
        raise RuntimeError("trtexec not found. Install TensorRT or add to PATH.")

    cmd = [
        "trtexec",
        f"--onnx={onnx_path}",
        f"--saveEngine={output_path}",
        f"--workspace={workspace_gb * 1024}",  # MB
        "--explicitBatch",
    ]

    if precision == "fp16":
        cmd.append("--fp16")
    elif precision == "int8":
        cmd.append("--int8")
        # INT8 requires calibration - would need calibration dataset
        print(" INT8 precision requires calibration dataset. Using FP16 instead.")
        cmd = [c for c in cmd if c != "--int8"]
        cmd.append("--fp16")

    # Set min/opt/max batch size for dynamic shapes
    cmd.extend([
        f"--minShapes=input:1x3x640x640",
        f"--optShapes=input:{batch_size}x3x640x640",
        f"--maxShapes=input:{batch_size * 4}x3x640x640",
    ])

    print(f"Running: {' '.join(cmd)}")

    result = subprocess.run(cmd, capture_output=True, text=True, timeout=600)

    if result.returncode != 0:
        print(f"STDOUT:\n{result.stdout}")
        print(f"STDERR:\n{result.stderr}")
        raise RuntimeError(f"TensorRT build failed with code {result.returncode}")

    print(f" TensorRT engine built: {output_path}")
    return output_path


def benchmark_tensorrt(engine_path: Path, batch_size: int = 1, iterations: int = 100) -> dict:
    """Quick benchmark of TensorRT engine."""
    print(f"Benchmarking TensorRT engine: {engine_path}")

    cmd = [
        "trtexec",
        f"--loadEngine={engine_path}",
        f"--batch={batch_size}",
        f"--iterations={iterations}",
        "--avgRuns=10",
    ]

    result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)

    if result.returncode != 0:
        print(f"Benchmark failed: {result.stderr}")
        return {}

    # Parse output for throughput
    output = result.stdout
    throughput = None
    latency = None

    for line in output.split("\n"):
        if "Throughput:" in line:
            throughput = float(line.split(":")[1].strip().split()[0])
        elif "Latency:" in line and "median" in line.lower():
            latency = float(line.split(":")[1].strip().split()[0])

    return {
        "throughput_fps": throughput,
        "median_latency_ms": latency,
        "batch_size": batch_size,
    }


def main():
    parser = argparse.ArgumentParser(description="Export and optimize Aerial AI models")
    parser.add_argument("--model", type=str, required=True, help="Input PyTorch model (.pt)")
    parser.add_argument("--onnx", type=str, help="Output ONNX path")
    parser.add_argument("--engine", type=str, help="Output TensorRT engine path")
    parser.add_argument("--precision", type=str, default="fp16", choices=["fp32", "fp16", "int8"], help="TensorRT precision")
    parser.add_argument("--batch-size", type=int, default=1, help="Max batch size for TensorRT")
    parser.add_argument("--workspace", type=int, default=4, help="TensorRT workspace size (GB)")
    parser.add_argument("--opset", type=int, default=12, help="ONNX opset version")
    parser.add_argument("--no-simplify", action="store_true", help="Disable ONNX simplification")
    parser.add_argument("--benchmark", action="store_true", help="Run TensorRT benchmark after build")

    args = parser.parse_args()

    model_path = Path(args.model)
    if not model_path.exists():
        print(f" Model not found: {model_path}")
        sys.exit(1)

    onnx_path = Path(args.onnx) if args.onnx else model_path.with_suffix(".onnx")
    engine_path = Path(args.engine) if args.engine else model_path.with_suffix(".engine")

    print("=" * 60)
    print("Aerial AI Platform - Model Export")
    print("=" * 60)

    # Step 1: Export ONNX
    print("\n Step 1: Exporting to ONNX...")
    export_onnx(str(model_path), str(onnx_path), opset=args.opset, simplify=not args.no_simplify)

    # Step 2: Build TensorRT engine
    if args.engine or True:  # Always build engine for now
        print("\n Step 2: Building TensorRT engine...")
        build_tensorrt_engine(
            onnx_path,
            engine_path,
            precision=args.precision,
            workspace_gb=args.workspace,
            batch_size=args.batch_size,
        )

    # Step 3: Benchmark
    if args.benchmark:
        print("\n Step 3: Benchmarking TensorRT engine...")
        results = benchmark_tensorrt(engine_path, args.batch_size)
        if results:
            print(f"Throughput: {results.get('throughput_fps', 'N/A')} FPS")
            print(f"Latency: {results.get('median_latency_ms', 'N/A')} ms")

    print("\n" + "=" * 60)
    print(" Export complete!")
    print(f"ONNX: {onnx_path}")
    print(f"TensorRT: {engine_path}")
    print("=" * 60)


if __name__ == "__main__":
    main()