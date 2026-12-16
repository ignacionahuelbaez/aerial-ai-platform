#!/usr/bin/env python3
"""
Sprint 3 Test - Temporal Perception Layer.

Tests video processing pipeline with tracking.

Usage:
    python sprint3_test.py --video test_video.mp4 --output output/
"""

import argparse
import asyncio
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from aerial.video.processor import VideoProcessor, VideoProcessorConfig, process_video


async def main():
    parser = argparse.ArgumentParser(description="Sprint 3 - Video Processing with Tracking")
    parser.add_argument("--video", type=str, help="Input video file")
    parser.add_argument("--output", type=str, default="sprint3_output", help="Output directory")
    parser.add_argument("--model", type=str, default="yolo11n", help="Model to use")
    parser.add_argument("--target-fps", type=float, help="Target FPS (default: native)")
    parser.add_argument("--max-frames", type=int, help="Max frames to process")
    parser.add_argument("--no-tracking", action="store_true", help="Disable tracking")
    args = parser.parse_args()
    
    if not args.video:
        # Create a test video from test_image.jpg for testing
        print("No video provided, creating test video from test_image.jpg...")
        import cv2
        import numpy as np
        
        img = cv2.imread("test_image.jpg")
        if img is None:
            print("test_image.jpg not found!")
            return
        
        # Create test video
        test_video = "test_video.mp4"
        h, w = img.shape[:2]
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(test_video, fourcc, 30.0, (w, h))
        
        # Create 90 frames with slight movement simulation
        for i in range(90):
            # Simulate moving objects by shifting slightly
            shifted = np.roll(img, shift=(i*2, i), axis=(0, 1))
            out.write(shifted)
        out.release()
        print(f"Created test video: {test_video}")
        args.video = test_video
    
    # Validate video exists
    if not Path(args.video).exists():
        print(f"Video not found: {args.video}")
        return
    
    print(f"\n SPRINT 3 - Procesamiento de Video")
    print(f"   Video: {args.video}")
    print(f"   Output: {args.output}")
    print(f"   Model: {args.model}")
    if args.target_fps:
        print(f"   Target FPS: {args.target_fps}")
    if args.max_frames:
        print(f"   Max Frames: {args.max_frames}")
    print("=" * 60)
    
    config = VideoProcessorConfig(
        model_name=args.model,
        target_fps=args.target_fps,
        max_frames=args.max_frames,
        tracking_enabled=not args.no_tracking,
        output_dir=args.output,
    )
    
    try:
        result = await process_video(args.video, args.output, config)
        
        print("\n" + "=" * 60)
        if result.success:
            print(" PROCESAMIENTO COMPLETADO")
        else:
            print(" PROCESAMIENTO CON ERRORES")
        
        print(f"\n RESULTADOS:")
        print(f"   Frames procesados: {result.stats.frames_processed}")
        print(f"   Frames saltados: {result.stats.frames_skipped}")
        print(f"   Detecciones totales: {result.stats.total_detections}")
        print(f"   Tracks totales: {result.stats.total_tracks}")
        print(f"   Tracks activos al final: {result.stats.active_tracks_at_end}")
        print(f"   Tiempo total: {result.stats.processing_time_sec:.1f}s")
        print(f"   FPS efectivo: {result.stats.effective_fps:.1f}")
        print(f"   Inferencia promedio: {result.stats.avg_inference_ms:.1f} ms")
        
        print(f"\n ARCHIVOS GENERADOS:")
        if result.video_path:
            print(f"    Video anotado: {result.video_path}")
        if result.tracks_json_path:
            print(f"    Tracks JSON: {result.tracks_json_path}")
        if result.tracks_geojson_path:
            print(f"     GeoJSON: {result.tracks_geojson_path}")
        if result.motion_csv_path:
            print(f"    Motion CSV: {result.motion_csv_path}")
        if result.summary_path:
            print(f"    Summary: {result.summary_path}")
        
        if result.stats.errors:
            print(f"\n  ERRORES ({len(result.stats.errors)}):")
            for err in result.stats.errors[:5]:
                print(f"   - {err}")
        
    except Exception as e:
        print(f"\n ERROR: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    asyncio.run(main())