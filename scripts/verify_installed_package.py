"""Verify installed wheel provenance and exercise real backends outside the checkout.
Run the orchestrator at the repository root; each worker runs with -I in a
fresh temporary directory. No installation, model downloads, or benchmarking.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from email.parser import BytesParser
import hashlib
from importlib import metadata
import json
from pathlib import Path
import subprocess
import sys
import sysconfig
from tempfile import TemporaryDirectory
from threading import Barrier
import zipfile

DIST = 'edge-ai-inference-optimization'
CASES = (
    ('ort_cpu', 'ort_cpu', 'consumer_python', 'onnx_model'),
    ('pytorch_cpu', 'pytorch_cpu', 'cpu_python', 'pt_model'),
    ('ort_cuda', 'ort_cuda', 'gpu_python', 'onnx_model'),
    ('ort_cuda_bound', 'ort_cuda_bound', 'gpu_python', 'onnx_model'),
    ('pytorch_cuda', 'pytorch_cuda', 'torch_python', 'pt_model'),
    ('tensorrt_fp32', 'tensorrt', 'trt_python', 'fp32_engine'),
    ('tensorrt_mixed', 'tensorrt', 'trt_python', 'mixed_engine'),
)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write_json(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def verified_wheel(wheel, validation):
    report = json.loads(Path(validation).read_text(encoding='utf-8'))
    require(report['status'] == 'passed' and report['distribution'] == DIST,
            'Expected a passed package artifact report')
    require(Path(wheel).name == report['wheel'] and digest(wheel) == report['wheel_sha256'],
            'Wheel name or SHA256 differs from validated distribution')
    return report


def verify_installation(wheel, validation, root):
    report = verified_wheel(wheel, validation)
    require(sys.flags.isolated == 1, 'Worker must run with python -I')
    root = Path(root).resolve()
    require(not Path.cwd().resolve().is_relative_to(root), 'Worker cwd is in repository')
    require(all(Path(p or '.').resolve() != root for p in sys.path), 'Repository root in sys.path')
    purelib = Path(sysconfig.get_path('purelib')).resolve()
    dist = metadata.distribution(DIST)
    require(dist.version == report['version'], 'Installed version mismatch')
    require(Path(dist.locate_file('')).resolve() == purelib, 'Distribution not installed in environment site-packages')
    package = purelib / 'edge_ai'
    with zipfile.ZipFile(wheel) as archive:
        names = [name for name in archive.namelist() if name.startswith('edge_ai/') and name.endswith('.py')]
        require(len(names) == len(set(names)) == report['library_modules'], 'Unexpected wheel modules')
        installed = {p.relative_to(purelib).as_posix() for p in package.rglob('*.py')}
        require(installed == set(names), 'Installed module list differs from wheel')
        for name in names:
            path = purelib / name
            require(path.resolve().is_relative_to(package.resolve()) and path.read_bytes() == archive.read(name),
                    f'Installed source differs from wheel: {name}')
        meta = [n for n in archive.namelist() if n.endswith('.dist-info/METADATA')]
        require(len(meta) == 1, 'Unexpected wheel metadata')
        require(BytesParser().parsebytes(archive.read(meta[0]))['Version'] == dist.version, 'Wheel version mismatch')
        require(Path(dist.locate_file(meta[0])).read_bytes() == archive.read(meta[0]), 'Installed METADATA differs from wheel')
    import edge_ai
    require(Path(edge_ai.__file__).resolve() == (package/'__init__.py').resolve(), 'Imported wrong edge_ai package')
    return dict(distribution=DIST, version=dist.version, wheel_sha256=report['wheel_sha256'],
                verified_modules=len(names), package_location=str(Path(edge_ai.__file__).resolve()),
                isolated_mode=True, installed_wheel_verified=True, working_directory=str(Path.cwd()),
                python_version=sys.version.split()[0], python_executable=sys.executable)


def verify_origins(package_location):
    package = Path(package_location).parent.resolve()
    for name, module in tuple(sys.modules.items()):
        if name == 'edge_ai' or name.startswith('edge_ai.'):
            require(getattr(module, '__file__', None) and Path(module.__file__).resolve().is_relative_to(package),
                    f'Unexpected import origin: {name}')


def exercise(backend_name, model, image_path, threads):
    import numpy as np
    from PIL import Image
    from edge_ai.backend_adapters import create_backend_from_config
    from edge_ai.config import BackendConfig
    from edge_ai.contracts import INPUT_SHAPE, OUTPUT_SHAPE
    from edge_ai.exceptions import BackendClosedError, InvalidInputError
    from edge_ai.benchmarking import compare_raw
    from edge_ai.preprocessing import letterbox_tensor_with_transform
    from edge_ai.postprocessing import postprocess

    with Image.open(image_path) as image:
        tensor, transform = letterbox_tensor_with_transform(image)
    require(tensor.shape == INPUT_SHAPE and tensor.dtype == np.float32 and tensor.flags.c_contiguous,
            'Unexpected input contract')
    changed = np.ascontiguousarray(tensor[..., ::-1])
    require(not np.array_equal(tensor, changed), 'Image tensor must not be horizontally symmetric')
    with create_backend_from_config(BackendConfig(backend_name, model, threads)) as backend:
        first = backend.predict(tensor)
        saved = first.copy()
        second = backend.predict(changed)
        require(first.shape == OUTPUT_SHAPE and first.dtype == np.float32 and first.flags.c_contiguous and np.isfinite(first).all(), 'Invalid raw output')
        require(np.array_equal(first, saved) and not np.shares_memory(first, second), 'Output ownership failed')
        require(not np.array_equal(first, second), 'Changed input produced unchanged output')
        barrier = Barrier(2, timeout=15)

        def request(value):
            barrier.wait()
            return backend.predict(value)

        with ThreadPoolExecutor(max_workers=2) as pool:
            a = pool.submit(request, tensor)
            b = pool.submit(request, changed)
            repeated, changed_repeat = a.result(), b.result()
        require(compare_raw(saved, repeated)['passed'] and compare_raw(second, changed_repeat)['passed'], 'Cross-thread repeat parity failed')
        require(np.array_equal(first, saved) and not np.shares_memory(repeated, changed_repeat), 'Concurrent output ownership failed')
        try:
            backend.predict(tensor.astype(np.float64))
        except InvalidInputError:
            pass
        else:
            raise RuntimeError('Invalid input accepted')
        detections = postprocess(first, transform, confidence=0.5, iou_threshold=0.45, max_det=300)
        require(bool(detections), 'Expected at least one detection on the known benchmark image')
        for detection in detections:
            x1, y1, x2, y2 = detection.bbox
            require(0 <= detection.class_id < 80 and 0.5 < detection.confidence <= 1
                    and 0 <= x1 < x2 <= transform.original_width
                    and 0 <= y1 < y2 <= transform.original_height, 'Invalid decoded detection')
    backend.close()
    try:
        backend.predict(tensor)
    except BackendClosedError:
        pass
    else:
        raise RuntimeError('Closed backend accepted inference')
    require(np.array_equal(first, saved), 'Output changed after closing backend')
    from dataclasses import asdict
    return dict(output_shape=list(first.shape), dtype=str(first.dtype), independent_outputs=True,
                changed_input_changes_output=True, cross_thread_repeat_parity=True,
                invalid_input_rejected=True, close_verified=True, postprocessing_verified=True,
                detections=[asdict(d) for d in detections], detection_count=len(detections))


def worker(args):
    result = verify_installation(args.wheel, args.validation, args.root)
    model_hash, image_hash = digest(args.model), digest(args.image)
    result.update(exercise(args.backend, args.model, args.image, args.threads))
    verify_origins(result['package_location'])
    require(digest(args.model) == model_hash and digest(args.image) == image_hash, 'Model or image changed during inference')
    versions = {}
    for name in ('numpy', 'Pillow', 'onnxruntime', 'onnxruntime-gpu', 'torch', 'torchvision', 'ultralytics', 'tensorrt-cu13', 'cuda-python'):
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            pass
    result.update(status='passed', backend=args.backend, model_sha256=model_hash,
                  image_sha256=image_hash, dependencies=versions)
    write_json(args.result, result)
    return 0


def decode(data):
    if not data:
        return ''
    if data.startswith((b'\xff\xfe', b'\xfe\xff')):
        return data.decode('utf-16', errors='replace')
    if data.count(b'\x00') > len(data)/5:
        return data.decode('utf-16-le', errors='replace')
    return data.decode('utf-8', errors='replace')


def run_case(case, args, evidence, validation):
    name, backend, python_key, model_key = case
    interpreter = getattr(args, python_key).absolute()  # do not resolve venv symlinks
    model, image = getattr(args, model_key).resolve(), args.image.resolve()
    record = dict(case=name, backend=backend, status='failed', python=str(interpreter))
    try:
        require(all(p.is_file() for p in (interpreter, model, image)), 'Interpreter, model, or image missing')
        model_hash, image_hash = digest(model), digest(image)
        require(evidence[name]['model_sha256'] == model_hash and evidence[name]['image_sha256'] == image_hash,
                'Model/image SHA256 differs from validated real-backend evidence')
        with TemporaryDirectory(prefix='edge-ai-consumer-') as tmp:
            result_path = Path(tmp)/'result.json'
            # Direct script with -I: neither checkout nor scripts directory is on sys.path.
            cmd = [str(interpreter), '-I', str(Path(__file__).resolve()), '--worker',
                   '--root', str(args.root), '--wheel', str(args.wheel), '--validation', str(args.validation),
                   '--backend', backend, '--model', str(model), '--image', str(image),
                   '--threads', str(args.threads), '--result', str(result_path)]
            proc = subprocess.run(cmd, cwd=tmp, capture_output=True, timeout=args.timeout)
            record.update(returncode=proc.returncode, stdout=decode(proc.stdout), stderr=decode(proc.stderr))
            require(proc.returncode == 0 and result_path.is_file(), 'Installed consumer process failed')
            result = json.loads(result_path.read_text(encoding='utf-8'))
            checks = ('installed_wheel_verified', 'isolated_mode', 'independent_outputs', 'changed_input_changes_output',
                      'cross_thread_repeat_parity', 'invalid_input_rejected', 'close_verified', 'postprocessing_verified')
            require(result['status'] == 'passed' and result['backend'] == backend
                    and result['model_sha256'] == model_hash and result['image_sha256'] == image_hash
                    and result['wheel_sha256'] == validation['wheel_sha256']
                    and result['verified_modules'] == validation['library_modules']
                    and result['output_shape'] == [1,84,8400] and result['dtype'] == 'float32'
                    and all(result.get(key) is True for key in checks), 'Worker result failed contract')
            require(digest(model) == model_hash and digest(image) == image_hash, 'Model/image changed')
            record['result'] = result
            record['status'] = 'passed'
    except (OSError, ValueError, RuntimeError, KeyError, subprocess.TimeoutExpired) as exc:
        record['error'] = f'{type(exc).__name__}: {exc}'
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--root', type=Path, default=Path.cwd())
    parser.add_argument('--wheel', type=Path, required=True)
    parser.add_argument('--validation', type=Path, required=True)
    parser.add_argument('--suite', choices=('cpu','gpu','all'), default='all')
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--timeout', type=int, default=180)
    parser.add_argument('--backend')
    parser.add_argument('--model', type=Path)
    parser.add_argument('--result', type=Path)
    defaults = {'consumer-python': '.venv-package-smoke/Scripts/python.exe',
                'cpu-python':'edge-inference-cpu-env/Scripts/python.exe',
                'gpu-python':'edge-inference-gpu-env/Scripts/python.exe',
                'torch-python':'edge-inference-torch-gpu-env/Scripts/python.exe',
                'trt-python':'edge-inference-tensorrt-env/Scripts/python.exe',
                'onnx-model':'weights/yolo11n.onnx', 'pt-model':'weights/yolo11n.pt',
                'fp32-engine':'benchmark_results/tensorrt_smoke_20261212T151237_020094Z/yolo11n_fp32.engine',
                'mixed-engine':'benchmark_results/tensorrt_mixed_smoke_20261213T151912_595201Z/yolo11n_mixed.engine',
                'image':'test_data/ai_generated_car.jpg', 'evidence':'docs/reports/integration_report.json',
                'output':'dist/step_0398/installed_package_report.json'}
    for key, value in defaults.items():
        parser.add_argument('--'+key, type=Path, default=Path(value))
    args = parser.parse_args()
    if args.threads < 1 or args.timeout < 1:
        parser.error('threads and timeout must be positive')
    if args.worker:
        return worker(args)
    args.root = args.root.resolve()
    require(Path.cwd().resolve() == args.root, 'Run orchestrator from repository root')
    args.wheel, args.validation = args.wheel.resolve(), args.validation.resolve()
    validation = verified_wheel(args.wheel, args.validation)
    prior = json.loads(args.evidence.read_text(encoding='utf-8'))
    require(prior['status']=='passed' and prior['passed']==7 and prior['failed']==0, 'Expected successful seven-case integration evidence')
    evidence = {r['case']:r for r in prior['cases'] if r['status']=='passed'}
    require(set(evidence) == {c[0] for c in CASES}, 'Missing prior integration cases')
    selected = {'cpu':CASES[:2], 'gpu':CASES[2:], 'all':CASES}[args.suite]
    results = []
    for case in selected:
        record = run_case(case, args, evidence, validation)
        results.append(record)
        print(f"{case[0]}: {record['status']}", flush=True)
    passed = sum(r['status']=='passed' for r in results)
    report = dict(status='passed' if passed==len(selected) else 'failed', suite=args.suite,
                  timestamp_utc=datetime.now(timezone.utc).isoformat(), wheel_sha256=validation['wheel_sha256'],
                  version=validation['version'], evidence_sha256=digest(args.evidence),
                  selected=len(selected), passed=passed, failed=len(selected)-passed, threads=args.threads,
                  cases=results, scope='Installed wheel, isolated worker outside checkout, real model smoke; not performance or dataset accuracy. Only ORT CPU is intended for a newly provisioned runtime environment.')
    write_json(args.output, report)
    print(f'Installed integration: {passed}/{len(selected)} passed; {args.output}')
    return 0 if passed==len(selected) else 1


if __name__ == '__main__':
    sys.exit(main())
