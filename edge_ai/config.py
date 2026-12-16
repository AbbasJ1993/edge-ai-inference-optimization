"""Immutable configuration for the static host-to-host inference API."""
from dataclasses import dataclass
from pathlib import Path

from edge_ai.exceptions import ConfigurationError, ModelNotFoundError

BACKEND_NAMES = ('pytorch_cpu', 'pytorch_cuda', 'ort_cpu', 'ort_cuda',
                 'ort_cuda_bound', 'tensorrt')


@dataclass(frozen=True, slots=True)
class BackendConfig:
    """Select a backend explicitly. CUDA uses device 0; threads is ignored by TRT.

    The first PyTorch initialization fixes its process-wide thread policy.
    ONNX Runtime threads are configured per session. No implicit fallback.
    """
    backend: str
    model_path: str | Path
    threads: int = 4

    def __post_init__(self) -> None:
        if self.backend not in BACKEND_NAMES:
            raise ConfigurationError(f'Unknown backend {self.backend!r}; choose from {BACKEND_NAMES}')
        if type(self.threads) is not int or self.threads < 1:
            raise ConfigurationError('threads must be a positive integer')
        if not isinstance(self.model_path, (str, Path)):
            raise ConfigurationError('model_path must be a string or Path')
        try:
            path = Path(self.model_path).expanduser().resolve()
        except (OSError, RuntimeError, ValueError) as exc:
            raise ConfigurationError(f'Invalid model path: {exc}') from exc
        suffix = ('.pt' if self.backend.startswith('pytorch_') else
                  '.engine' if self.backend == 'tensorrt' else '.onnx')
        if path.suffix.lower() != suffix:
            raise ConfigurationError(f'{self.backend} requires a {suffix} model file')
        object.__setattr__(self, 'model_path', path)

    def require_model(self) -> Path:
        path = Path(self.model_path)
        if not path.is_file():
            raise ModelNotFoundError(str(path))
        return path
