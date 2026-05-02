"""Confidence threshold calibration tool.

Runs the VLM against a labeled dataset of screenshots with known
ground-truth coordinates, and plots accuracy vs. confidence threshold
to find the optimal operating point.

Usage:
    python scripts/calibrate_confidence.py --dataset path/to/labels.json
"""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

from parallax.config import load_config
from parallax.edge.vlm_client import Holo2Client, GroundNextClient
from parallax.schemas import DisplayMetadata
from parallax.utils.logging import setup_logging


async def calibrate(dataset_path: str, backend: str, endpoint: str) -> None:
    """Run calibration against a labeled dataset.

    Expected dataset format (JSON):
    [
        {
            "screenshot": "path/to/screenshot.png",
            "task": "Click the Save button",
            "ground_truth_x": 450,
            "ground_truth_y": 320,
            "tolerance_px": 30
        },
        ...
    ]
    """
    with open(dataset_path) as f:
        samples = json.load(f)

    if backend == "holo2":
        client = Holo2Client(endpoint=endpoint)
    else:
        client = GroundNextClient(endpoint=endpoint)

    display = DisplayMetadata(resolution=(1920, 1080), dpi_scale=1.0, monitors=1)

    results: list[dict] = []

    for i, sample in enumerate(samples):
        screenshot_path = Path(sample["screenshot"])
        if not screenshot_path.exists():
            print(f"  [{i+1}] SKIP — {screenshot_path} not found")
            continue

        screenshot_bytes = screenshot_path.read_bytes()
        tolerance = sample.get("tolerance_px", 30)

        try:
            result = await client.localize(screenshot_bytes, sample["task"], display)
            dx = abs(result.x - sample["ground_truth_x"])
            dy = abs(result.y - sample["ground_truth_y"])
            hit = dx <= tolerance and dy <= tolerance

            results.append({
                "task": sample["task"],
                "confidence": result.confidence,
                "predicted": (result.x, result.y),
                "ground_truth": (sample["ground_truth_x"], sample["ground_truth_y"]),
                "error_px": max(dx, dy),
                "hit": hit,
            })

            status = "HIT" if hit else "MISS"
            print(f"  [{i+1}/{len(samples)}] {status} conf={result.confidence:.2f} "
                  f"err={max(dx, dy)}px — {sample['task']}")

        except Exception as e:
            print(f"  [{i+1}] ERROR — {e}")

    if not results:
        print("\nNo results to analyze.")
        return

    # Analyze thresholds
    print("\n" + "=" * 60)
    print("Threshold Analysis")
    print("=" * 60)

    for threshold in [0.3, 0.5, 0.6, 0.7, 0.8, 0.9]:
        above = [r for r in results if r["confidence"] >= threshold]
        if not above:
            print(f"  threshold={threshold:.1f}  n=0  accuracy=N/A")
            continue
        accuracy = sum(1 for r in above if r["hit"]) / len(above)
        coverage = len(above) / len(results)
        print(f"  threshold={threshold:.1f}  n={len(above):3d}  "
              f"accuracy={accuracy:.1%}  coverage={coverage:.1%}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibrate VLM confidence threshold")
    parser.add_argument("--dataset", required=True, help="Path to labeled dataset JSON")
    parser.add_argument("--backend", choices=["holo2", "groundnext"], default="holo2")
    parser.add_argument("--endpoint", default="http://localhost:8000/v1")
    args = parser.parse_args()

    setup_logging("INFO")
    asyncio.run(calibrate(args.dataset, args.backend, args.endpoint))


if __name__ == "__main__":
    main()
