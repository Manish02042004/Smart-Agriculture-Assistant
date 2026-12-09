"""
benchmark_models.py - compare the PyTorch and ONNX versions of the disease model.

Both files hold the SAME MobileNetV2 network:
    models/disease_mobilenetv2.pt             the PyTorch model (server side)
    static/offline/disease_mobilenetv2.onnx   the ONNX model (browser side)

This script measures, for each one:
    1. model file size (MB)
    2. time to load the model / create the inference session
    3. average time for ONE prediction (ms), averaged over several runs

It writes:
    reports/benchmark_models.json
    reports/benchmark_models.csv

The numbers are measured on THIS machine on CPU, so they describe relative
speed (which model is lighter/faster) rather than absolute values everywhere.

Run it with:   python training/benchmark_models.py
"""

import csv
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
REPORTS_DIR = ROOT / "reports"
PT_FILE = ROOT / "models" / "disease_mobilenetv2.pt"
ONNX_FILE = ROOT / "static" / "offline" / "disease_mobilenetv2.onnx"

IMAGE_SIZE = (224, 224)

N_RUNS = 30
WARMUP_RUNS = 3


def benchmark_pytorch() -> dict:
    """File size, load time and per-prediction latency of the PyTorch model."""
    if not PT_FILE.exists():
        return {"model": "pytorch", "status": "missing", "note": f"{PT_FILE.name} not found"}

    import torch
    from torch import nn
    from torchvision import models

    file_size_mb = round(PT_FILE.stat().st_size / 1e6, 2)

    start = time.perf_counter()
    checkpoint = torch.load(PT_FILE, map_location="cpu", weights_only=False)
    classes = checkpoint["classes"]
    model = models.mobilenet_v2(weights=None)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, len(classes))
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    load_time_ms = (time.perf_counter() - start) * 1000

    dummy = torch.randn(1, 3, *IMAGE_SIZE)
    with torch.no_grad():
        for _ in range(WARMUP_RUNS):
            model(dummy)
        start = time.perf_counter()
        for _ in range(N_RUNS):
            model(dummy)
        average_ms = (time.perf_counter() - start) * 1000 / N_RUNS

    return {
        "model": "pytorch",
        "status": "ok",
        "file": PT_FILE.name,
        "file_size_mb": file_size_mb,
        "load_time_ms": round(load_time_ms, 2),
        "avg_latency_ms": round(average_ms, 2),
        "runs": N_RUNS,
        "n_classes": len(classes),
    }


def benchmark_onnx() -> dict:
    """File size, session-creation time and per-prediction latency of the ONNX model."""
    if not ONNX_FILE.exists():
        return {"model": "onnx", "status": "missing", "note": f"{ONNX_FILE.name} not found"}

    import onnxruntime as ort

    file_size_mb = round(ONNX_FILE.stat().st_size / 1e6, 2)

    start = time.perf_counter()
    session = ort.InferenceSession(str(ONNX_FILE), providers=["CPUExecutionProvider"])
    load_time_ms = (time.perf_counter() - start) * 1000

    input_name = session.get_inputs()[0].name
    dummy = np.random.randn(1, 3, *IMAGE_SIZE).astype(np.float32)
    for _ in range(WARMUP_RUNS):
        session.run(None, {input_name: dummy})
    start = time.perf_counter()
    for _ in range(N_RUNS):
        session.run(None, {input_name: dummy})
    average_ms = (time.perf_counter() - start) * 1000 / N_RUNS

    return {
        "model": "onnx",
        "status": "ok",
        "file": ONNX_FILE.name,
        "file_size_mb": file_size_mb,
        "load_time_ms": round(load_time_ms, 2),
        "avg_latency_ms": round(average_ms, 2),
        "runs": N_RUNS,
    }


def write_outputs(results: list) -> None:
    """Save the comparison as JSON (to cite) and CSV (to paste into a table)."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "note": "Measured on CPU on this machine; compare relatively, not absolutely.",
        "image_size": list(IMAGE_SIZE),
        "runs": N_RUNS,
        "warmup_runs": WARMUP_RUNS,
        "results": results,
    }
    with open(REPORTS_DIR / "benchmark_models.json", "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)

    columns = ["model", "status", "file", "file_size_mb", "load_time_ms",
               "avg_latency_ms", "runs", "n_classes"]
    with open(REPORTS_DIR / "benchmark_models.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in results:
            writer.writerow(row)


def print_table(results: list) -> None:
    header = f"{'model':9} {'status':8} {'size(MB)':>9} {'load(ms)':>9} {'latency(ms)':>12} {'runs':>5}"
    print(header)
    print("-" * len(header))
    for row in results:
        if row["status"] != "ok":
            print(f"{row['model']:9} {row['status']:8} {row.get('note', '')}")
            continue
        print(
            f"{row['model']:9} {row['status']:8} {row['file_size_mb']:>9} "
            f"{row['load_time_ms']:>9} {row['avg_latency_ms']:>12} {row['runs']:>5}"
        )


def main() -> int:
    print("=" * 68)
    print("Benchmark: PyTorch vs ONNX disease model")
    print("=" * 68)

    results = [benchmark_pytorch(), benchmark_onnx()]
    print_table(results)

    write_outputs(results)
    print(f"\nSaved -> {REPORTS_DIR / 'benchmark_models.json'}")
    print(f"Saved -> {REPORTS_DIR / 'benchmark_models.csv'}")

    if all(row["status"] != "ok" for row in results):
        print("\nNo model file was available, so nothing was measured.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
