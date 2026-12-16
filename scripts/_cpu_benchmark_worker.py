"""Internal worker: one backend, one measurement block, one fresh process."""
import argparse
import json
from pathlib import Path

import numpy as np

from edge_ai.benchmarking import measure
from edge_ai.raw_backends import (
    ONNXRuntimeCPUBackend, PyTorchCPUBackend, validate_raw_output,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("pytorch", "onnxruntime"), required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--tensor", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, required=True)
    parser.add_argument("--warmup", type=int, required=True)
    parser.add_argument("--iterations", type=int, required=True)
    args = parser.parse_args()
    tensor = np.load(args.tensor, allow_pickle=False)
    if tensor.shape != (1, 3, 640, 640) or tensor.dtype != np.float32 or not tensor.flags.c_contiguous:
        raise ValueError("Unexpected shared input tensor")
    if args.threads < 1:
        parser.error("--threads must be positive")

    cls = PyTorchCPUBackend if args.backend == "pytorch" else ONNXRuntimeCPUBackend
    backend = cls(args.model, args.threads)
    prediction = backend.predict(tensor)
    validate_raw_output(prediction)
    np.save(args.output.with_suffix(".npy"), prediction, allow_pickle=False)
    del prediction

    samples, wall_ms = measure(backend, tensor, args.warmup, args.iterations)
    args.output.with_suffix(".json").write_text(
        json.dumps({"samples_ms": samples, "wall_ms": wall_ms}, allow_nan=False),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
