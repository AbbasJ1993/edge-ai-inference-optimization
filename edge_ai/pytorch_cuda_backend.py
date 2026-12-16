"""Eager FP32 YOLO, host NumPy input and output, no TF32 or NMS."""
from pathlib import Path
import numpy as np

from edge_ai.runtime_config import configure_pytorch


def validate_tensor(array, shape):
    if not isinstance(array, np.ndarray) or array.shape != shape or array.dtype != np.float32:
        raise ValueError(f'Expected NumPy FP32 tensor {shape}')
    if not array.flags.c_contiguous or not np.isfinite(array).all():
        raise ValueError('Tensor must be contiguous and finite')


class PyTorchCUDABackend:
    def __init__(self, path: Path, threads: int):
        import torch

        if threads < 1:
            raise ValueError('threads must be positive')
        if not path.is_file():
            raise FileNotFoundError(path)
        if not torch.cuda.is_available():
            raise RuntimeError('PyTorch CUDA unavailable')
        configure_pytorch(torch, threads, cuda=True)
        from ultralytics import YOLO
        self.torch = torch
        self.device = torch.device('cuda:0')
        self.model = YOLO(str(path), task='detect').model.to('cpu').float().eval()
        self.model.fuse(verbose=False)
        self.model.to(self.device).eval()
        if any(p.device != self.device or p.dtype != torch.float32 for p in self.model.parameters()):
            raise RuntimeError('Expected FP32 model parameters on cuda:0')
        self.info = {
            'torch': torch.__version__, 'torch_cuda': torch.version.cuda,
            'cudnn': torch.backends.cudnn.version(),
            'gpu': torch.cuda.get_device_name(0),
            'compute_capability': list(torch.cuda.get_device_capability(0)),
            'matmul_precision': torch.backends.cuda.matmul.fp32_precision,
            'cudnn_precision': torch.backends.cudnn.fp32_precision,
            'conv_precision': torch.backends.cudnn.conv.fp32_precision,
            'cudnn_benchmark': torch.backends.cudnn.benchmark,
            'fused': True, 'compiled': False, 'inference_mode': True,
            'intra_op_threads': torch.get_num_threads(),
            'inter_op_threads': torch.get_num_interop_threads(),
        }
        if any(self.info[k] != 'ieee' for k in ('matmul_precision', 'cudnn_precision', 'conv_precision')):
            raise RuntimeError('Could not verify IEEE FP32 configuration')

    def predict(self, tensor: np.ndarray) -> np.ndarray:
        with self.torch.inference_mode():
            x = self.torch.from_numpy(tensor).to(self.device, non_blocking=False)
            result = self.model(x)
            if isinstance(result, (tuple, list)):
                result = result[0]
            if not isinstance(result, self.torch.Tensor) or result.device != self.device:
                raise RuntimeError('Expected raw prediction tensor on GPU')
            return result.detach().to('cpu', non_blocking=False).numpy()
