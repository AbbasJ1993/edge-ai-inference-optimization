"""Shared static YOLO11n tensor contract, independent of inference runtimes."""
from types import TracebackType
from typing import Protocol, Self

import numpy as np

INPUT_SHAPE = (1, 3, 640, 640)
OUTPUT_SHAPE = (1, 84, 8400)


class RawBackend(Protocol):
    def predict(self, tensor: np.ndarray) -> np.ndarray:
        """Accept CPU NCHW float32, return CPU raw predictions as NumPy."""
        ...


class InferenceBackend(RawBackend, Protocol):
    """Managed, synchronous, host-to-host YOLO11n inference.

    Input: finite contiguous float32 NumPy tensor with INPUT_SHAPE.
    Caller must not mutate input until predict returns.
    Output: independent, contiguous float32 NumPy array with OUTPUT_SHAPE.
    Calls on one instance must not overlap execution or cleanup.
    No guarantee of parallel execution or cross-instance runtime safety.
    Closing is terminal and idempotent; predict after close raises RuntimeError.
    """

    def close(self) -> None:
        ...

    def __enter__(self) -> Self:
        ...

    def __exit__(self, exc_type: type[BaseException] | None,
                 exc: BaseException | None,
                 traceback: TracebackType | None) -> None:
        ...


def validate_raw_output(output: np.ndarray) -> None:
    if output.shape != OUTPUT_SHAPE:
        raise ValueError(f"Expected raw (1, 84, 8400), got {output.shape}")
    if output.dtype != np.float32 or not np.isfinite(output).all():
        raise ValueError("Expected finite float32 raw predictions")


def validate_tensor(value, shape):
    if not isinstance(value, np.ndarray) or value.shape != shape:
        raise ValueError(f'Expected NumPy tensor with shape {shape}')
    if value.dtype != np.float32 or not value.flags.c_contiguous:
        raise ValueError('Expected contiguous FP32 tensor')
    if not np.isfinite(value).all():
        raise ValueError('Tensor contains NaN or Inf')
