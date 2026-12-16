"""Numerical parity and timing helpers independent of torch and ORT."""
from time import perf_counter_ns

import numpy as np

from edge_ai.contracts import RawBackend, validate_raw_output

# Explicit engineering acceptance thresholds for this FP32 experiment.
BOX_ATOL = 0.01  # pixels
BOX_RTOL = 1e-4
SCORE_ATOL = 1e-4
SCORE_RTOL = 1e-3


def _compare(reference: np.ndarray, actual: np.ndarray, *, atol: float, rtol: float) -> dict:
    absolute = np.abs(actual.astype(np.float64) - reference.astype(np.float64))
    limit = atol + rtol * np.abs(reference.astype(np.float64))
    failures = int(np.count_nonzero(absolute > limit))
    return {
        "atol": atol,
        "rtol": rtol,
        "max_abs_error": float(absolute.max()),
        "mean_abs_error": float(absolute.mean()),
        "mismatched_values": failures,
        "total_values": int(absolute.size),
        "passed": failures == 0,
    }


def compare_raw(reference: np.ndarray, actual: np.ndarray) -> dict:
    validate_raw_output(reference)
    validate_raw_output(actual)
    boxes = _compare(reference[:, :4, :], actual[:, :4, :], atol=BOX_ATOL, rtol=BOX_RTOL)
    scores = _compare(reference[:, 4:, :], actual[:, 4:, :], atol=SCORE_ATOL, rtol=SCORE_RTOL)
    return {
        "boxes": boxes,
        "class_scores": scores,
        "passed": boxes["passed"] and scores["passed"],
    }


def measure(backend: RawBackend, tensor: np.ndarray, warmup: int, iterations: int) -> tuple[list[float], float]:
    """Time sequential CPU NumPy-to-NumPy calls, excluding warmup and setup."""
    if warmup < 0 or iterations < 1:
        raise ValueError("warmup must be nonnegative and iterations positive")
    for _ in range(warmup):
        backend.predict(tensor)

    samples = []
    block_start = perf_counter_ns()
    for _ in range(iterations):
        start = perf_counter_ns()
        output = backend.predict(tensor)
        samples.append((perf_counter_ns() - start) / 1e6)
        del output
    wall_ms = (perf_counter_ns() - block_start) / 1e6
    return samples, wall_ms


def summarize(samples: list[float], wall_ms: float) -> dict:
    data = np.asarray(samples, dtype=np.float64)
    if data.size == 0 or not np.isfinite(data).all() or np.any(data < 0):
        raise ValueError("Expected nonempty, finite, nonnegative timings")
    if not np.isfinite(wall_ms) or wall_ms <= 0:
        raise ValueError("Wall time must be finite and positive")
    return {
        "samples": int(data.size),
        "mean_ms": float(data.mean()),
        "std_ms": float(data.std(ddof=0)),
        "min_ms": float(data.min()),
        "p50_ms": float(np.percentile(data, 50)),
        "p95_ms": float(np.percentile(data, 95)),
        "p99_ms": float(np.percentile(data, 99)),
        "max_ms": float(data.max()),
        "wall_ms": float(wall_ms),
        "throughput_images_per_s": float(data.size * 1000 / wall_ms),
    }


def backend_order(round_number: int) -> tuple[str, str]:
    if round_number < 1:
        raise ValueError("Round numbers start at 1")
    return ("pytorch", "onnxruntime") if round_number % 2 else ("onnxruntime", "pytorch")
