"""Verify CUDA provider execution, not benchmark performance."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from time import perf_counter


def provider_counts(events):
    return Counter(event.get('args', {}).get('provider') for event in events
                   if event.get('cat') == 'Node'
                   and event.get('args', {}).get('provider'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, default=Path('weights/yolo11n.onnx'))
    args = parser.parse_args()
    import numpy as np
    import onnxruntime as ort
    if not args.model.is_file():
        raise FileNotFoundError(args.model)
    print('ONNX Runtime:', ort.__version__)
    print('Available providers:', ort.get_available_providers())
    if 'CUDAExecutionProvider' not in ort.get_available_providers():
        raise RuntimeError('CUDA EP is not available in this installation.')
    ort.preload_dlls(directory='')
    run_dir = Path('benchmark_results') / ('cuda_smoke_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ'))
    run_dir.mkdir(parents=True, exist_ok=False)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    options.enable_profiling = True
    options.profile_file_prefix = str(run_dir / 'ort_profile')
    session = ort.InferenceSession(str(args.model), sess_options=options,
        providers=[('CUDAExecutionProvider', {'device_id': 0, 'use_tf32': 0}), 'CPUExecutionProvider'])
    session.disable_fallback()
    active = session.get_providers()
    print('Active providers:', active)
    if not active or active[0] != 'CUDAExecutionProvider':
        session.end_profiling()
        raise RuntimeError('CUDA session creation failed; refusing CPU-only fallback.')
    cuda_options = session.get_provider_options()['CUDAExecutionProvider']
    print('CUDA use_tf32:', cuda_options.get('use_tf32'))
    if cuda_options.get('use_tf32') != '0':
        session.end_profiling()
        raise RuntimeError('Could not confirm use_tf32=0.')
    try:
        inp = session.get_inputs()[0]
        if inp.shape != [1, 3, 640, 640] or inp.type != 'tensor(float)':
            raise RuntimeError(f'Unexpected input contract: {inp.shape}, {inp.type}')
        tensor = np.random.default_rng(42).random((1, 3, 640, 640), dtype=np.float32)
        start = perf_counter()
        outputs = session.run(None, {inp.name: tensor})
        elapsed_ms = (perf_counter() - start) * 1000
        if len(outputs) != 1:
            raise RuntimeError(f'Unexpected output count: {len(outputs)}')
        output = outputs[0]
        if output.shape != (1, 84, 8400) or output.dtype != np.float32 or not np.isfinite(output).all():
            raise RuntimeError('Output contract or finite-value check failed.')
    finally:
        profile_path = Path(session.end_profiling())
    counts = provider_counts(json.loads(profile_path.read_text(encoding='utf-8')))
    print('Output:', output.shape, output.dtype)
    print('Profile node events:', dict(counts))
    print(f'Profiled first run: {elapsed_ms:.3f} ms (not a benchmark)')
    passed = counts['CUDAExecutionProvider'] > 0
    report = {'status': 'passed' if passed else 'failed', 'onnxruntime': ort.__version__,
              'model_sha256': hashlib.sha256(args.model.read_bytes()).hexdigest(),
              'input_kind': 'synthetic random FP32, seed 42', 'input_shape': list(tensor.shape),
              'output_shape': list(output.shape), 'active_providers': active,
              'cuda_provider_options': cuda_options, 'profile_node_events': dict(counts),
              'profiled_first_run_ms': elapsed_ms, 'profile_file': profile_path.name}
    report_path = run_dir / 'cuda_smoke.json'
    report_path.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print('Report:', report_path)
    if not passed:
        raise RuntimeError('No CUDA node events observed; inspect profile before proceeding.')
    print('CUDA SMOKE TEST PASSED — actual CUDA node execution observed.')


if __name__ == '__main__':
    main()
