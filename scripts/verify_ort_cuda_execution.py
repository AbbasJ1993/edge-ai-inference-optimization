"""Profile a fresh CUDA session with the existing raw backend settings.

This is a diagnostic, not a latency benchmark. Node event counts are not
unique node counts; CPU assignments may coexist with CUDA execution.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from edge_ai.cuda_backend import ONNXRuntimeCUDABackend
from edge_ai.io_binding import BoundRunner
from edge_ai.contracts import validate_raw_output
from edge_ai.preprocessing import load_image_tensor


def count_providers(events):
    return dict(Counter(e['args']['provider'] for e in events
                        if e.get('cat') == 'Node' and e.get('args', {}).get('provider')))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', type=Path, required=True)
    p.add_argument('--image', type=Path, default=Path('test_data/ai_generated_car.jpg'))
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--mode', choices=('session_run','bound_host_io'), required=True)
    args = p.parse_args()
    import onnxruntime as ort
    x = load_image_tensor(args.image)
    with TemporaryDirectory() as tmp:
        backend = ONNXRuntimeCUDABackend(args.model.resolve(),args.threads,
                                        profile_prefix=Path(tmp)/'ort_cuda')
        try:
            if args.mode == 'session_run':
                output = backend.predict(x)
            else:
                runner = BoundRunner(backend,x,'bound_host_io',ort)
                output = runner.execute(x)
            validate_raw_output(output)
        finally:
            profile = backend.session.end_profiling()
        events = json.loads(Path(profile).read_text(encoding='utf-8'))
        counts = count_providers(events)
        report = dict(status='passed' if counts.get('CUDAExecutionProvider',0)>0 else 'failed',
                      ort_version=ort.__version__,mode=args.mode,
                      active_providers=backend.session.get_providers(),
                      provider_node_events=counts,tf32=backend.cuda_options.get('use_tf32'))
        print(json.dumps(report,indent=2))
        if report['status'] != 'passed': raise RuntimeError('No CUDA-attributed node events')


if __name__ == '__main__':
    main()
