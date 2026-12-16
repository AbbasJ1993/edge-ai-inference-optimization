"""One fresh ORT session and process per device and round."""
import argparse
import json
from pathlib import Path

import numpy as np

from edge_ai.benchmarking import measure
from edge_ai.cuda_backend import ONNXRuntimeCUDABackend
from edge_ai.raw_backends import ONNXRuntimeCPUBackend, validate_raw_output
from scripts.smoke_test_cuda import provider_counts


def verify_cuda_events(counts):
    if counts.get("CUDAExecutionProvider", 0) <= 0:
        raise RuntimeError("No profiled CUDA node events")
    if any(n > 0 for provider, n in counts.items() if provider != "CUDAExecutionProvider"):
        raise RuntimeError(f"Unexpected non-CUDA node events: {dict(counts)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', choices=('cpu', 'cuda'), required=True)
    for key in ('model', 'tensor', 'output'):
        parser.add_argument('--' + key, type=Path, required=True)
    parser.add_argument('--profile-dir', type=Path, required=True)
    for key in ('threads', 'warmup', 'iterations'):
        parser.add_argument('--' + key, type=int, required=True)
    args = parser.parse_args()
    if min(args.threads, args.iterations) < 1 or args.warmup < 0:
        parser.error('Invalid measurement parameters')
    tensor = np.load(args.tensor, allow_pickle=False)
    if tensor.shape != (1, 3, 640, 640) or tensor.dtype != np.float32 or not tensor.flags.c_contiguous:
        raise ValueError('Invalid shared tensor')
    counts = {}
    cuda_options = None
    if args.device == 'cuda':
        backend = ONNXRuntimeCUDABackend(args.model, args.threads,
                                        profile_prefix=args.profile_dir / (args.output.name + '_profile'))
        try:
            prediction = backend.predict(tensor)
            validate_raw_output(prediction)
        finally:
            profile = Path(backend.session.end_profiling())
        counts = dict(provider_counts(json.loads(profile.read_text(encoding='utf-8'))))
        verify_cuda_events(counts)
        cuda_options = backend.cuda_options
    else:
        backend = ONNXRuntimeCPUBackend(args.model, args.threads)
        backend.session.disable_fallback()
        prediction = backend.predict(tensor)
        validate_raw_output(prediction)
    np.save(args.output.with_suffix('.npy'), prediction, allow_pickle=False)
    del prediction
    # Profiling has ended before warm-up and all timed calls.
    samples, wall_ms = measure(backend, tensor, args.warmup, args.iterations)
    args.output.with_suffix('.json').write_text(json.dumps({
        'samples_ms': samples, 'wall_ms': wall_ms,
        'active_providers': backend.session.get_providers(),
        'cuda_provider_options': cuda_options, 'profile_node_events': counts,
    }, allow_nan=False), encoding='utf-8')


if __name__ == '__main__':
    main()
