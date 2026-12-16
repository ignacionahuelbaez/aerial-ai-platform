#!/usr/bin/env python3
"""
Inference benchmark script for Aerial AI Platform.

Tests model inference performance across different backends and batch sizes.
"""

import argparse
import time
import json
import statistics
from pathlib import Path
from typing import Dict, List

import torch
import numpy as np
from ultralytics import YOLO


def benchmark_pytorch(
    model_path: str,
    batch_sizes: List[int],
    input_shape: tuple = (640, 640),
    iterations: int = 100,
    warmup: int = 10,
    device: str = "cuda",
) -> Dict:
    """Benchmark PyTorch model."""
    print(f"Loading PyTorch model from {model_path}...")
    model = YOLO(model_path)
    model.to(device)
    model.eval()

    results = {}

    for batch_size in batch_sizes:
        print(f"\nBenchmarking batch_size={batch_size}...")
        dummy_input = torch.randn(batch_size, 3, *input_shape).to(device)

        # Warmup
        with torch.no_grad():
            for _ in range(warmup):
                _ = model(dummy_input, verbose=False)

        if device == "cuda":
            torch.cuda.synchronize()

        # Benchmark
        times = []
        for i in range(iterations):
            start = time.perf_counter()
            with torch.no_grad():
                _ = model(dummy_input, verbose=False)
            if device == "cuda":
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            times.append(elapsed)

        times_ms = [t * 1000 for t in times]
        results[f"batch_{batch_size}"] = {
            "mean_ms": statistics.mean(times_ms),
            "median_ms": statistics.median(times_ms),
            "stdev_ms": statistics.stdev(times_ms) if len(times_ms) > 1 else 0,
            "min_ms": min(times_ms),
            "max_ms": max(times_ms),
            "p95_ms": np.percentile(times_ms, 95),
            "p99_ms": np.percentile(times_ms, 99),
            "fps": batch_size / statistics.mean(times),
        }

        print(f"  Mean: {results[f'batch_{batch_size}']['mean_ms']:.2f} ms")
        print(f"  P95:  {results[f'batch_{batch_size}']['p95_ms']:.2f} ms")
        print(f"  FPS:  {results[f'batch_{batch_size}']['fps']:.1f}")

    return results


def benchmark_onnx(
    model_path: str,
    batch_sizes: List[int],
    input_shape: tuple = (640, 640),
    iterations: int = 100,
    warmup: int = 10,
) -> Dict:
    """Benchmark ONNX Runtime model."""
    try:
        import onnxruntime as ort
    except ImportError:
        print("ONNX Runtime not available, skipping...")
        return {}

    print(f"Loading ONNX model from {model_path}...")
    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    session = ort.InferenceSession(model_path, providers=providers)
    input_name = session.get_inputs()[0].name

    results = {}

    for batch_size in batch_sizes:
        print(f"\nBenchmarking batch_size={batch_size}...")
        dummy_input = np.random.randn(batch_size, 3, *input_shape).astype(np.float32)

        # Warmup
        for _ in range(warmup):
            _ = session.run(None, {input_name: dummy_input})

        # Benchmark
        times = []
        for _ in range(iterations):
            start = time.perf_counter()
            _ = session.run(None, {input_name: dummy_input})
            elapsed = time.perf_counter() - start
            times.append(elapsed)

        times_ms = [t * 1000 for t in times]
        results[f"batch_{batch_size}"] = {
            "mean_ms": statistics.mean(times_ms),
            "median_ms": statistics.median(times_ms),
            "stdev_ms": statistics.stdev(times_ms) if len(times_ms) > 1 else 0,
            "min_ms": min(times_ms),
            "max_ms": max(times_ms),
            "p95_ms": np.percentile(times_ms, 95),
            "p99_ms": np.percentile(times_ms, 99),
            "fps": batch_size / statistics.mean(times),
        }

        print(f"  Mean: {results[f'batch_{batch_size}']['mean_ms']:.2f} ms")
        print(f"  FPS:  {results[f'batch_{batch_size}']['fps']:.1f}")

    return results


def main():
    parser = argparse.ArgumentParser(description="Benchmark Aerial AI models")
    parser.add_argument("--model", type=str, default="data/models/yolov11m.pt", help="Model path")
    parser.add_argument("--onnx", type=str, help="ONNX model path")
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 2, 4, 8], help="Batch sizes to test")
    parser.add_argument("--iterations", type=int, default=100, help="Number of iterations per batch size")
    parser.add_argument("--warmup", type=int, default=10, help="Warmup iterations")
    parser.add_argument("--device", type=str, default="cuda", choices=["cuda", "cpu"], help="Device for PyTorch")
    parser.add_argument("--input-shape", type=int, nargs=2, default=[640, 640], help="Input H W")
    parser.add_argument("--output", type=str, default="benchmark_results.json", help="Output JSON file")

    args = parser.parse_args()

    input_shape = tuple(args.input_shape)
    batch_sizes = args.batch_sizes

    print("=" * 60)
    print("Aerial AI Platform - Inference Benchmark")
    print("=" * 60)
    print(f"Model: {args.model}")
    print(f"Input shape: {input_shape}")
    print(f"Batch sizes: {batch_sizes}")
    print(f"Iterations: {args.iterations}")
    print(f"Device: {args.device}")
    print("=" * 60)

    all_results = {
        "model": args.model,
        "input_shape": input_shape,
        "batch_sizes": batch_sizes,
        "iterations": args.iterations,
        "device": args.device,
        "pytorch": {},
        "onnx": {},
    }

    # PyTorch benchmark
    if Path(args.model).exists():
        all_results["pytorch"] = benchmark_pytorch(
            args.model, batch_sizes, input_shape, args.iterations, args.warmup, args.device
        )
    else:
        print(f"Model not found: {args.model}")

    # ONNX benchmark
    if args.onnx and Path(args.onnx).exists():
        all_results["onnx"] = benchmark_onnx(
            args.onnx, batch_sizes, input_shape, args.iterations, args.warmup
        )
    elif args.onnx:
        print(f"ONNX model not found: {args.onnx}")

    # Save results
    with open(args.output, "w") as f:
        json.dump(all_results, f, indent=2)

    print(f"\n Results saved to {args.output}")

    # Summary
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    for backend, results in all_results.items():
        if backend in ["pytorch", "onnx"] and results:
            print(f"\n{backend.upper()}:")
            for batch_key, metrics in results.items():
                print(f"  {batch_key}: {metrics['mean_ms']:.1f} ms | {metrics['fps']:.1f} FPS")


if __name__ == "__main__":
    main()