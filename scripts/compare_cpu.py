"""Compare YOLO11n raw FP32 CPU predictions and benchmark isolated backends."""
import argparse
import csv
import hashlib
import json
import os
import platform
from subprocess import run as run_process
import sys
import tempfile
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np

from edge_ai.benchmarking import backend_order, compare_raw, summarize
from edge_ai.preprocessing import load_image_tensor


def sha256(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def write_json(path: Path, content: object) -> None:
    path.write_text(json.dumps(content, indent=2, allow_nan=False), encoding="utf-8")


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError("No rows to write")
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def versions() -> dict:
    result = {}
    for package in ("torch", "torchvision", "ultralytics", "onnx", "onnxruntime", "numpy", "Pillow"):
        try:
            result[package] = version(package)
        except PackageNotFoundError:
            result[package] = None
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=Path("weights/yolo11n.pt"))
    parser.add_argument("--onnx", type=Path, default=Path("weights/yolo11n.onnx"))
    parser.add_argument("--image", type=Path, default=Path("test_data/ai_generated_car.jpg"))
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iterations", type=int, default=100, help="Timed calls per backend per round")
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--output-dir", type=Path, default=Path("benchmark_results"))
    args = parser.parse_args()
    if args.threads < 1 or args.warmup < 0 or args.iterations < 1 or args.rounds < 1:
        parser.error("threads, iterations and rounds must be positive; warmup must be nonnegative")
    paths = {"pytorch": args.weights.resolve(), "onnxruntime": args.onnx.resolve()}
    image = args.image.resolve()
    for path in (*paths.values(), image):
        if not path.is_file():
            parser.error(f"Missing file: {path}")

    tensor = load_image_tensor(image)
    # Each worker reads exactly these same bytes once, outside measurement.
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    run_dir = args.output_dir / f"cpu_{run_id}"
    run_dir.mkdir(parents=True, exist_ok=False)
    metadata = {
        "status": "in_progress",
        "run_id": run_id,
        "python": sys.version,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "logical_cpu_count": os.cpu_count(),
        "versions": versions(),
        "model_files": {name: {"name": p.name, "sha256": sha256(p)} for name, p in paths.items()},
        "image_file": {"name": image.name, "sha256": sha256(image)},
        "tensor_sha256": hashlib.sha256(tensor.tobytes()).hexdigest(),
        "input_shape": list(tensor.shape),
        "dtype": str(tensor.dtype),
        "threads": args.threads,
        "warmup_per_block": args.warmup,
        "untimed_contract_checks_per_block": 1,
        "iterations_per_block": args.iterations,
        "rounds": args.rounds,
        "pytorch": {"device": "cpu", "fused": True, "inference_mode": True, "compiled": False, "inter_op_threads": 1},
        "onnxruntime": {"providers": ["CPUExecutionProvider"], "graph_optimization": "ORT_ENABLE_ALL",
                        "execution_mode": "ORT_SEQUENTIAL", "inter_op_threads": 1},
        "scope": "Sequential NumPy-to-NumPy FP32 raw inference; one image; no preprocessing, postprocessing, load or HTTP",
        "order": [list(backend_order(n)) for n in range(1, args.rounds + 1)],
    }
    write_json(run_dir / "metadata.json", metadata)

    rows, block_rows, parity_rows = [], [], []
    try:
        with tempfile.TemporaryDirectory(prefix="edge_cpu_") as tmp:
            tmp = Path(tmp)
            shared_tensor = tmp / "input.npy"
            np.save(shared_tensor, tensor, allow_pickle=False)
            worker_env = dict(os.environ, OMP_NUM_THREADS=str(args.threads), MKL_NUM_THREADS=str(args.threads))
            for round_number in range(1, args.rounds + 1):
                predictions = {}
                for position, name in enumerate(backend_order(round_number), start=1):
                    prefix = tmp / f"{round_number}_{name}"
                    print(f"Round {round_number}/{args.rounds}: {name} (position {position})", flush=True)
                    run_process(
                        [sys.executable, "-m", "scripts._cpu_benchmark_worker",
                         "--backend", name, "--model", str(paths[name]),
                         "--tensor", str(shared_tensor), "--output", str(prefix),
                         "--threads", str(args.threads), "--warmup", str(args.warmup),
                         "--iterations", str(args.iterations)],
                        check=True, env=worker_env,
                    )
                    predictions[name] = np.load(prefix.with_suffix(".npy"), allow_pickle=False)
                    block = json.loads(prefix.with_suffix(".json").read_text(encoding="utf-8"))
                    samples = block["samples_ms"]
                    if len(samples) != args.iterations:
                        raise ValueError("Incomplete worker result")
                    block_stats = summarize(samples, block["wall_ms"])
                    block_rows.append({"backend": name, "round": round_number, "position": position, **block_stats})
                    rows.extend({"backend": name, "round": round_number, "position": position,
                                 "iteration": i, "latency_ms": ms}
                                for i, ms in enumerate(samples, start=1))
                parity = compare_raw(predictions["pytorch"], predictions["onnxruntime"])
                parity_rows.append({"round": round_number, **parity})
                write_json(run_dir / "parity.json", parity_rows)
                for key in ("boxes", "class_scores"):
                    info = parity[key]
                    print(f"  {key}: max_abs={info['max_abs_error']:.8g}, "
                          f"mean_abs={info['mean_abs_error']:.8g}, "
                          f"mismatches={info['mismatched_values']}")
                print("  RAW PARITY:", "PASSED" if parity["passed"] else "FAILED")
                if not parity["passed"]:
                    raise ValueError("Raw parity failed; do not interpret this run as an equivalent-model speedup")

        summary = []
        for name in paths:
            samples = [row["latency_ms"] for row in rows if row["backend"] == name]
            wall = sum(row["wall_ms"] for row in block_rows if row["backend"] == name)
            summary.append({"backend": name, **summarize(samples, wall)})
        speedup = summary[0]["mean_ms"] / summary[1]["mean_ms"]
        write_csv(run_dir / "latencies.csv", rows)
        write_csv(run_dir / "rounds.csv", block_rows)
        write_csv(run_dir / "summary.csv", summary)
        write_json(run_dir / "summary.json", {"summary": summary, "onnx_mean_latency_speedup": speedup})
        metadata["status"] = "passed"
        write_json(run_dir / "metadata.json", metadata)
        print("\nCPU FP32 RAW INFERENCE (single-image serial)")
        print(f"{'Backend':<14} {'Mean ms':>10} {'P50 ms':>10} {'P95 ms':>10} {'P99 ms':>10} {'Images/s':>10}")
        for row in summary:
            print(f"{row['backend']:<14} {row['mean_ms']:10.3f} {row['p50_ms']:10.3f} "
                  f"{row['p95_ms']:10.3f} {row['p99_ms']:10.3f} {row['throughput_images_per_s']:10.2f}")
        print(f"ORT speedup (mean latency): {speedup:.3f}x")
        print(f"Results: {run_dir.resolve()}")
    except Exception as exc:
        metadata["status"] = "failed"
        metadata["error"] = str(exc)
        write_json(run_dir / "metadata.json", metadata)
        if rows:
            write_csv(run_dir / "partial_latencies.csv", rows)
        print(f"Failed run diagnostics: {run_dir.resolve()}", file=sys.stderr)
        raise


if __name__ == "__main__":
    main()
