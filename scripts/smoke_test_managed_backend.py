"""Real-model smoke validation; no timing or change to final benchmark results."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
from threading import Barrier

import numpy as np

from edge_ai.backend_adapters import BACKEND_NAMES, create_backend
from edge_ai.benchmarking import compare_raw
from edge_ai.preprocessing import load_image_tensor


def check(condition, message):
    if not condition:
        raise RuntimeError(message)


def exercise(backend, tensor):
    # Flipping in the host tensor gives the second request distinct content.
    changed = np.ascontiguousarray(tensor[..., ::-1])
    check(not np.array_equal(tensor, changed), 'Smoke input must not be horizontally symmetric')
    first = backend.predict(tensor)
    saved = first.copy()
    second = backend.predict(changed)
    check(np.array_equal(first, saved), 'First output was overwritten')
    check(not np.shares_memory(first, second), 'Output memory is shared')
    check(not np.array_equal(first, second), 'Changed input did not change output')
    # Exercise callers on different threads, still serial inside ManagedBackend.
    barrier = Barrier(2, timeout=10)

    def request(value):
        barrier.wait()
        return backend.predict(value)

    with ThreadPoolExecutor(max_workers=2) as pool:
        a = pool.submit(request, tensor)
        b = pool.submit(request, changed)
        repeated, changed_repeat = a.result(), b.result()
    check(compare_raw(saved, repeated)['passed'], 'Repeated original input failed parity')
    check(compare_raw(second, changed_repeat)['passed'], 'Repeated changed input failed parity')
    check(np.array_equal(first, saved), 'First output changed after concurrent calls')
    check(not np.shares_memory(repeated, changed_repeat), 'Concurrent outputs share memory')
    return {'output_shape': list(first.shape), 'dtype': str(first.dtype),
            'independent_outputs': True, 'changed_input_changes_output': True,
            'cross_thread_repeat_parity': True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', required=True, choices=BACKEND_NAMES)
    parser.add_argument('--model', required=True, type=Path)
    parser.add_argument('--image', type=Path, default=Path('test_data/ai_generated_car.jpg'))
    parser.add_argument('--threads', type=int, default=4)
    args = parser.parse_args()
    tensor = load_image_tensor(args.image)
    with create_backend(args.backend, args.model, threads=args.threads) as backend:
        result = exercise(backend, tensor)
    backend.close()
    try:
        backend.predict(tensor)
    except RuntimeError as exc:
        check('closed' in str(exc).lower(), 'Unexpected post-close error')
    else:
        raise RuntimeError('Closed backend accepted inference')
    result.update(status='passed', backend=args.backend, close_verified=True,
                  model_sha256=hashlib.sha256(args.model.read_bytes()).hexdigest())
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
