"""Opt-in host inference lifecycle and memory ownership; not a benchmark runner."""
from collections.abc import Callable
from threading import Lock
from types import TracebackType
from typing import Self

import numpy as np

from edge_ai.contracts import INPUT_SHAPE, RawBackend, validate_raw_output, validate_tensor
from edge_ai.exceptions import (BackendClosedError, BackendCleanupError,
                                InferenceExecutionError, InvalidInputError, InvalidOutputError)


class ManagedBackend:
    """Serialize use of an exclusively owned synchronous RawBackend.

    The wrapped backend must support execution on the calling thread or handle
    its own device/thread affinity. Its output must be stable until the next
    invocation. Do not access it independently while this wrapper owns it.
    Cleanup is optional and explicit: pass the appropriate resource closer.
    No retry, implicit CPU fallback, or guarantee of GPU memory reclamation.
    Callbacks must not re-enter this wrapper.
    """

    def __init__(self, backend: RawBackend, *, cleanup: Callable[[], None] | None = None):
        self._backend: RawBackend | None = backend
        self._cleanup = cleanup
        self._lock = Lock()
        self._closed = False

    def _require_open(self) -> RawBackend:
        if self._closed or self._backend is None:
            raise BackendClosedError('Inference backend is closed')
        return self._backend

    def predict(self, tensor: np.ndarray) -> np.ndarray:
        with self._lock:
            backend = self._require_open()
            try:
                validate_tensor(tensor, INPUT_SHAPE)
            except ValueError as exc:
                raise InvalidInputError(str(exc)) from exc
            try:
                output = backend.predict(tensor)
            except Exception as exc:
                raise InferenceExecutionError(f'Inference failed: {exc}') from exc
            try:
                if not isinstance(output, np.ndarray):
                    raise ValueError('Expected NumPy raw predictions')
                validate_raw_output(output)
            except ValueError as exc:
                raise InvalidOutputError(str(exc)) from exc
            # Copy BEFORE releasing the lock: even a borrowed reusable buffer
            # becomes independent of later requests and backend destruction.
            return output.copy(order='C')

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            cleanup = self._cleanup
            try:
                if cleanup is not None:
                    cleanup()
            except Exception as exc:
                raise BackendCleanupError(f'Backend cleanup failed: {exc}') from exc
            finally:
                self._cleanup = None
                self._backend = None

    def __enter__(self) -> Self:
        with self._lock:
            self._require_open()
        return self

    def __exit__(self, exc_type: type[BaseException] | None,
                 exc: BaseException | None,
                 traceback: TracebackType | None) -> None:
        self.close()
