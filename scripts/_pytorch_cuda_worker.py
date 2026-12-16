"""Run one isolated PyTorch CUDA benchmark block."""
import argparse
from importlib.metadata import distributions
import json
from pathlib import Path
import sys
import numpy as np
from edge_ai.benchmarking import measure
from edge_ai.pytorch_cuda_backend import PyTorchCUDABackend, validate_tensor


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('model', 'tensor', 'output'):
        p.add_argument('--' + key, type=Path, required=True)
    for key in ('threads', 'warmup', 'iterations'):
        p.add_argument('--' + key, type=int, required=True)
    a = p.parse_args()
    if min(a.threads, a.iterations) < 1 or a.warmup < 0:
        p.error('Invalid measurement parameters')
    tensor = np.load(a.tensor, allow_pickle=False)
    validate_tensor(tensor, (1, 3, 640, 640))
    backend = PyTorchCUDABackend(a.model, a.threads)
    prediction = backend.predict(tensor)
    validate_tensor(prediction, (1, 84, 8400))
    np.save(a.output.with_suffix('.npy'), prediction, allow_pickle=False)
    del prediction
    samples, wall_ms = measure(backend, tensor, a.warmup, a.iterations)
    packages = {d.metadata['Name']: d.version for d in distributions()}
    a.output.with_suffix('.json').write_text(json.dumps({
        'samples_ms': samples, 'wall_ms': wall_ms,
        'pytorch_info': backend.info, 'python': sys.version,
        'versions': packages,
    }, allow_nan=False), encoding='utf-8')


if __name__ == '__main__':
    main()
