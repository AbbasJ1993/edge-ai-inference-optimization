"""Run real YOLO backend smoke tests in separate, explicit interpreters.

No implicit skips, environment installation, or benchmark timing. Run from
repository root. Each selected case is required to pass, including provenance.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from datetime import datetime, timezone


CASES = (
    ('ort_cpu', 'ort_cpu', 'cpu_python', 'onnx_model'),
    ('pytorch_cpu', 'pytorch_cpu', 'cpu_python', 'pt_model'),
    ('ort_cuda', 'ort_cuda', 'gpu_python', 'onnx_model'),
    ('ort_cuda_bound', 'ort_cuda_bound', 'gpu_python', 'onnx_model'),
    ('pytorch_cuda', 'pytorch_cuda', 'torch_python', 'pt_model'),
    ('tensorrt_fp32', 'tensorrt', 'trt_python', 'fp32_engine'),
    ('tensorrt_mixed', 'tensorrt', 'trt_python', 'mixed_engine'),
)
CHECKS = ('independent_outputs', 'changed_input_changes_output',
          'cross_thread_repeat_parity', 'close_verified')


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def selected_cases(suite):
    return {'cpu': CASES[:2], 'gpu': CASES[2:], 'all': CASES}[suite]


def validate_result(result, backend, model_sha256):
    if not isinstance(result, dict):
        raise ValueError('Expected JSON object')
    if (result.get('status') != 'passed' or result.get('backend') != backend
            or result.get('output_shape') != [1, 84, 8400]
            or result.get('dtype') != 'float32'
            or result.get('model_sha256') != model_sha256
            or any(result.get(key) is not True for key in CHECKS)):
        raise ValueError('Smoke result failed contract or model provenance check')


def run_case(case, args, root):
    name, backend, python_key, model_key = case
    interpreter = getattr(args, python_key).absolute()  # preserve venv symlinks
    model = getattr(args, model_key).resolve()
    image = args.image.resolve()
    record = dict(case=name, backend=backend, python=str(interpreter),
                  model=str(model), image=str(image), status='failed')
    try:
        for path in (interpreter, model, image):
            if not path.is_file():
                raise FileNotFoundError(path)
        model_hash, image_hash = digest(model), digest(image)
        record.update(model_sha256=model_hash, image_sha256=image_hash)
        command = [str(interpreter), '-m', 'scripts.smoke_test_managed_backend',
                   '--backend', backend, '--model', str(model), '--image', str(image),
                   '--threads', str(args.threads)]
        proc = subprocess.run(command, cwd=root, capture_output=True, text=True,
                              encoding='utf-8', errors='replace', timeout=args.timeout)
        record.update(returncode=proc.returncode, stderr=proc.stderr)
        if proc.returncode != 0:
            record['stdout'] = proc.stdout
            raise RuntimeError(f'Smoke process exited with {proc.returncode}')
        # Do not silently accept ambiguous or partial JSON output.
        try:
            result = json.loads(proc.stdout)
        except ValueError:
            record['stdout'] = proc.stdout
            raise
        record['result'] = result
        validate_result(result, backend, model_hash)
        if digest(model) != model_hash or digest(image) != image_hash:
            raise ValueError('Model or image changed during execution')
        record['status'] = 'passed'
    except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as exc:
        record['error'] = f'{type(exc).__name__}: {exc}'
    return record


def run_suite(args, root):
    cases = selected_cases(args.suite)
    results = []
    for case in cases:
        result = run_case(case, args, root)
        results.append(result)
        print(f"{case[0]}: {result['status']}", flush=True)
    passed = sum(r['status'] == 'passed' for r in results)
    return dict(status='passed' if passed == len(cases) else 'failed',
                suite=args.suite, timestamp_utc=datetime.now(timezone.utc).isoformat(),
                selected=len(cases), passed=passed, failed=len(cases)-passed,
                threads=args.threads, timeout_seconds=args.timeout, cases=results,
                scope='Source-tree real model smoke; serialized managed calls; not performance or dataset accuracy')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--suite', choices=('cpu', 'gpu', 'all'), required=True)
    defaults = {'cpu-python': 'edge-inference-cpu-env/Scripts/python.exe',
                'gpu-python': 'edge-inference-gpu-env/Scripts/python.exe',
                'torch-python': 'edge-inference-torch-gpu-env/Scripts/python.exe',
                'trt-python': 'edge-inference-tensorrt-env/Scripts/python.exe',
                'onnx-model': 'weights/yolo11n.onnx', 'pt-model': 'weights/yolo11n.pt',
                'fp32-engine': 'benchmark_results/tensorrt_smoke_20261212T151237_020094Z/yolo11n_fp32.engine',
                'mixed-engine': 'benchmark_results/tensorrt_mixed_smoke_20261213T151912_595201Z/yolo11n_mixed.engine',
                'image': 'test_data/ai_generated_car.jpg'}
    for name, value in defaults.items():
        parser.add_argument('--'+name, type=Path, default=Path(value))
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--timeout', type=int, default=180)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.threads < 1 or args.timeout < 1:
        parser.error('threads and timeout must be positive')
    root = Path.cwd()
    if not (root/'scripts/smoke_test_managed_backend.py').is_file():
        parser.error('Run from repository root')
    report = run_suite(args, root)
    destination = args.output or Path('benchmark_results/integration_tests') / f'{args.suite}_report.json'
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    print(f"Integration: {report['passed']}/{report['selected']} passed; {destination}")
    return 0 if report['status'] == 'passed' else 1


if __name__ == '__main__':
    sys.exit(main())
