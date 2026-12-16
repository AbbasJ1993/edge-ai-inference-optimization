"""Host-to-host adapters and explicit backend selection for the managed API.

The original low-level benchmark runners remain unchanged. GPU resident modes
are deliberately not exposed through the host NumPy contract.
"""
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from edge_ai.contracts import INPUT_SHAPE, InferenceBackend, RawBackend
from edge_ai.config import BACKEND_NAMES, BackendConfig
from edge_ai.exceptions import (BackendDependencyError, BackendInitializationError,
                                ConfigurationError, EdgeAIError)
from edge_ai.cuda_backend import ONNXRuntimeCUDABackend
from edge_ai.io_binding import BoundRunner
from edge_ai.managed_backend import ManagedBackend
from edge_ai.pytorch_cuda_backend import PyTorchCUDABackend
from edge_ai.raw_backends import ONNXRuntimeCPUBackend, PyTorchCPUBackend
from edge_ai.tensorrt_backend import TensorRTRunner



class TensorRTHostAdapter:
    """Adapt a sequential runner; output is borrowed until managed copying.

    Use on the runner's owning thread only. The factory enforces this.
    """

    def __init__(self, runner: TensorRTRunner):
        self._runner = runner

    def predict(self, tensor: np.ndarray) -> np.ndarray:
        return self._runner.execute(tensor, 'host')

    def close(self) -> None:
        self._runner.close()


class ORTBoundHostAdapter:
    """Always upload the current request and return a host result."""

    def __init__(self, runner: BoundRunner):
        if runner.mode != 'bound_host_io':
            raise ValueError('Host adapter requires bound_host_io')
        self._runner = runner

    def predict(self, tensor: np.ndarray) -> np.ndarray:
        return self._runner.execute(tensor)


class _ThreadOwnedBackend:
    """Internal bridge: initialize, execute, release on one dedicated thread.

    Only accessed through an exclusively owning ManagedBackend. No callbacks
    may call back into the bridge. Not a pool or a parallel execution mechanism.
    """

    def __init__(self, build: Callable[[], RawBackend]):
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='edge-ai-gpu')
        self._backend: RawBackend | None = None
        try:
            self._executor.submit(self._initialize, build).result()
        except BaseException:
            self._executor.shutdown(wait=True)
            raise

    def _initialize(self, build: Callable[[], RawBackend]) -> None:
        self._backend = build()

    def _predict(self, tensor: np.ndarray) -> np.ndarray:
        if self._backend is None:
            raise RuntimeError('Owner backend unavailable')
        return self._backend.predict(tensor)

    def predict(self, tensor: np.ndarray) -> np.ndarray:
        return self._executor.submit(self._predict, tensor).result()

    def _release(self) -> None:
        backend = self._backend
        try:
            close = getattr(backend, 'close', None)
            if close is not None:
                close()
        finally:
            self._backend = None

    def close(self) -> None:
        try:
            self._executor.submit(self._release).result()
        finally:
            self._executor.shutdown(wait=True)


def _build_tensorrt(path: Path) -> RawBackend:
    import tensorrt as trt
    from cuda.bindings import runtime as cuda

    # Deserialize only trusted locally built engine files.
    return TensorRTHostAdapter(TensorRTRunner(trt, cuda, path.read_bytes()))


def _build_bound_ort(path: Path, threads: int) -> RawBackend:
    import onnxruntime as ort

    backend = ONNXRuntimeCUDABackend(path, threads)
    initial = np.zeros(INPUT_SHAPE, dtype=np.float32)
    return ORTBoundHostAdapter(BoundRunner(backend, initial, 'bound_host_io', ort))


def _owned(build: Callable[[], RawBackend]) -> InferenceBackend:
    raw = _ThreadOwnedBackend(build)
    try:
        return ManagedBackend(raw, cleanup=raw.close)
    except BaseException:
        raw.close()
        raise


def create_backend(backend: str, model_path: str | Path, *, threads: int = 4) -> InferenceBackend:
    """Backward-compatible entry point for explicit backend selection."""
    return create_backend_from_config(BackendConfig(backend, model_path, threads))


def create_backend_from_config(config: BackendConfig) -> InferenceBackend:
    """Build a managed host inference backend without automatic substitution."""
    if not isinstance(config, BackendConfig):
        raise ConfigurationError('Expected BackendConfig')
    path = config.require_model()
    backend, threads = config.backend, config.threads
    try:
        if backend == 'tensorrt':
            return _owned(lambda: _build_tensorrt(path))
        if backend == 'ort_cuda_bound':
            return _owned(lambda: _build_bound_ort(path, threads))
        factories = {'pytorch_cpu': PyTorchCPUBackend,
                     'pytorch_cuda': PyTorchCUDABackend,
                     'ort_cpu': ONNXRuntimeCPUBackend,
                     'ort_cuda': ONNXRuntimeCUDABackend}
        return ManagedBackend(factories[backend](path, threads))
    except EdgeAIError:
        raise
    except ImportError as exc:
        raise BackendDependencyError(f'{backend} dependency unavailable: {exc}') from exc
    except Exception as exc:
        raise BackendInitializationError(f'{backend} initialization failed: {exc}') from exc
