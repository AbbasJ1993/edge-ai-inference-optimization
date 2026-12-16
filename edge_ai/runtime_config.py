"""Configure PyTorch once per process, before any model initialization.

This policy assumes ownership of PyTorch configuration in a fresh process.
Do not change its global settings externally or fork an initialized runtime.
The lock serializes configuration, not inference across model instances.
"""
import os
from threading import Lock

from edge_ai.exceptions import RuntimeConfigurationError

_lock = Lock()
_threads: int | None = None
_cuda_ready = False
_failed = False


def _cuda_settings(torch):
    return (torch.backends.fp32_precision,
            torch.backends.cuda.matmul.fp32_precision,
            torch.backends.cudnn.fp32_precision,
            torch.backends.cudnn.conv.fp32_precision,
            torch.backends.cudnn.benchmark)


def configure_pytorch(torch, threads: int, *, cuda: bool = False) -> None:
    """Set intra-op threads and one inter-op thread exactly once in this process.

    Identical requests are verified, not reapplied. Conflicts require a fresh
    process. A partially failed initial configuration cannot safely be retried.
    CUDA precision is initialized once, separately from the CPU thread policy.
    """
    global _threads, _cuda_ready, _failed
    if type(threads) is not int or threads < 1:
        raise RuntimeConfigurationError('threads must be a positive integer')
    with _lock:
        if _failed:
            raise RuntimeConfigurationError('Previous PyTorch configuration failed; use a fresh process')
        if _threads is not None and _threads != threads:
            raise RuntimeConfigurationError(
                f'PyTorch threads already configured to {_threads}; requested {threads}; use a fresh process')
        if cuda and os.environ.get('TORCH_ALLOW_TF32_CUBLAS_OVERRIDE') == '1':
            raise RuntimeConfigurationError('Environment forces TF32; remove override')
        try:
            if _threads is None:
                torch.set_num_threads(threads)
                torch.set_num_interop_threads(1)
                _threads = threads
            if torch.get_num_threads() != threads or torch.get_num_interop_threads() != 1:
                raise RuntimeConfigurationError('PyTorch thread settings differ from configured policy')
            if cuda:
                if not _cuda_ready:
                    torch.backends.fp32_precision = 'ieee'
                    torch.backends.cuda.matmul.fp32_precision = 'ieee'
                    torch.backends.cudnn.fp32_precision = 'ieee'
                    torch.backends.cudnn.conv.fp32_precision = 'ieee'
                    torch.backends.cudnn.benchmark = False
                    _cuda_ready = True
                if _cuda_settings(torch) != ('ieee', 'ieee', 'ieee', 'ieee', False):
                    raise RuntimeConfigurationError('Could not verify IEEE FP32 configuration')
        except Exception as exc:
            _failed = True
            if isinstance(exc, RuntimeConfigurationError):
                raise
            raise RuntimeConfigurationError(f'PyTorch configuration failed; use a fresh process: {exc}') from exc
