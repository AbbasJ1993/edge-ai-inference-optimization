"""Build TensorRT 11 mixed precision engine; compare with the existing FP32 engine."""
import argparse
from datetime import datetime, timezone
import hashlib
from importlib.metadata import distributions
import json
from pathlib import Path
import platform
import numpy as np

from scripts.smoke_test_tensorrt import (INPUT_SHAPE, OUTPUT_SHAPE, build_engine,
    infer, checked, validate_tensor, sha256)

MIN_IOU = .99
SCORE_ATOL = .01
SETTINGS = {'confidence': .5, 'iou_threshold': .45, 'max_det': 300}


def require_fields(report, expected):
    for key, value in expected.items():
        if report.get(key) != value:
            raise ValueError(f'Report mismatch: {key}')


def error_stats(reference, actual):
    validate_tensor(reference, OUTPUT_SHAPE)
    validate_tensor(actual, OUTPUT_SHAPE)
    error = np.abs(actual.astype(np.float64) - reference.astype(np.float64))
    result = {}
    for name, section in (('boxes', error[:, :4, :]), ('class_scores', error[:, 4:, :])):
        result[name] = {'max_abs_error': float(section.max()),
                        'mean_abs_error': float(section.mean()),
                        'p95_abs_error': float(np.percentile(section, 95)),
                        'p99_abs_error': float(np.percentile(section, 99))}
    return result


def detection_gate(result):
    return bool(result['passed'] and not result['both_empty'] and result['reference_count'] > 0)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mixed-dir', type=Path, required=True)
    p.add_argument('--smoke-dir', type=Path, required=True, help='Successful original FP32 smoke directory')
    p.add_argument('--onnx', type=Path, default=Path('weights/yolo11n.onnx'))
    p.add_argument('--image', type=Path, default=Path('test_data/ai_generated_car.jpg'))
    p.add_argument('--output-dir', type=Path, default=Path('benchmark_results'))
    a = p.parse_args()
    model = a.mixed_dir/'yolo11n_mixed.onnx'
    fp32 = a.smoke_dir/'yolo11n_fp32.engine'
    conversion_path = a.mixed_dir/'conversion.json'
    baseline_path = a.smoke_dir/'tensorrt_smoke.json'
    for path in (model, fp32, conversion_path, baseline_path, a.onnx, a.image):
        if not path.is_file(): p.error(f'Missing file: {path}')
    import tensorrt as trt
    from cuda.bindings import runtime as cuda
    from PIL import Image
    from edge_ai.preprocessing import letterbox_tensor_with_transform
    from edge_ai.benchmarking import compare_raw
    from edge_ai.postprocessing import postprocess
    from edge_ai.detection_parity import compare_detections
    baseline = json.loads(baseline_path.read_text(encoding='utf-8'))
    conversion = json.loads(conversion_path.read_text(encoding='utf-8'))
    with Image.open(a.image) as image:
        tensor, transform = letterbox_tensor_with_transform(image)
    validate_tensor(tensor, INPUT_SHAPE)
    original_hash = sha256(a.onnx)
    tensor_hash = hashlib.sha256(tensor.tobytes()).hexdigest()
    require_fields(baseline, {'status':'passed', 'precision':'FP32 network',
        'tf32_enabled':False, 'device_id':0, 'tensorrt_version':trt.__version__,
        'model_sha256':original_hash, 'image_sha256':sha256(a.image),
        'tensor_sha256':tensor_hash, 'engine_sha256':sha256(fp32),
        'engine_bytes':fp32.stat().st_size, 'input_shape':list(INPUT_SHAPE),
        'output_shape':list(OUTPUT_SHAPE), 'output_dtype':'float32'})
    require_fields(conversion, {'status':'passed', 'source_model_sha256':original_hash,
        'mixed_model_sha256':sha256(model), 'mixed_model_bytes':model.stat().st_size,
        'keep_io_types':True})
    if not trt.__version__.startswith('11.'):
        raise RuntimeError('TensorRT 11 required')
    checked(cuda.cudaSetDevice(0), 'cudaSetDevice')
    workspace = baseline['workspace_mib']
    if not isinstance(workspace, int) or workspace < 1:
        raise ValueError('Invalid FP32 workspace limit')
    out = a.output_dir.resolve()/datetime.now(timezone.utc).strftime('tensorrt_mixed_smoke_%Y%m%dT%H%M%S_%fZ')
    out.mkdir(parents=True, exist_ok=False)
    report = {'status':'in_progress', 'precision':'explicit mixed FP16/FP32 network; FP32 I/O',
              'tensorrt_version':trt.__version__, 'platform':platform.platform(),
              'versions':{d.metadata['Name']:d.version for d in distributions() if d.metadata['Name'].lower().startswith(('tensorrt','cuda','numpy','pillow','nvidia'))},
              'tf32_enabled':False, 'device_id':0, 'workspace_mib':workspace,
              'source_model_sha256':original_hash, 'mixed_model_sha256':sha256(model),
              'image_sha256':sha256(a.image), 'tensor_sha256':tensor_hash,
              'fp32_engine_sha256':sha256(fp32), 'fp32_engine_bytes':fp32.stat().st_size,
              'postprocessing':SETTINGS, 'detection_acceptance':{'min_iou':MIN_IOU,'score_atol':SCORE_ATOL},
              'scope':'Smoke test only. FP32 raw tolerance is diagnostic, not mixed-precision acceptance. Single synchronized host run; not a benchmark.'}
    try:
        logger = trt.Logger(trt.Logger.WARNING)
        print('Building mixed precision engine (TF32 disabled)...', flush=True)
        plan, elapsed = build_engine(trt, logger, model.resolve(), workspace*1024**2)
        engine_path = out/'yolo11n_mixed.engine'
        engine_path.write_bytes(plan)
        report.update(build_ms=elapsed, engine_sha256=sha256(engine_path), engine_bytes=len(plan))
        reference, fp32_ms, _ = infer(trt, cuda, logger, fp32.read_bytes(), tensor)
        actual, mixed_ms, info = infer(trt, cuda, logger, plan, tensor)
        validate_tensor(reference, OUTPUT_SHAPE)
        validate_tensor(actual, OUTPUT_SHAPE)
        np.save(out/'fp32_raw.npy', reference, allow_pickle=False)
        np.save(out/'mixed_raw.npy', actual, allow_pickle=False)
        report.update(fp32_first_run_host_io_ms=fp32_ms, mixed_first_run_host_io_ms=mixed_ms,
                      input_shape=list(tensor.shape), output_shape=list(actual.shape),
                      output_dtype=str(actual.dtype), **info)
        report['fp32_tolerance_diagnostic'] = compare_raw(reference, actual)
        report['raw_errors'] = error_stats(reference, actual)
        matched = compare_detections(postprocess(reference, transform, **SETTINGS),
                                     postprocess(actual, transform, **SETTINGS),
                                     min_iou=MIN_IOU, score_atol=SCORE_ATOL)
        matched['unmatched_reference'] = matched.pop('unmatched_pytorch')
        matched['unmatched_actual'] = matched.pop('unmatched_onnxruntime')
        for match in matched['matches']:
            match['reference_index'] = match.pop('pytorch_index')
            match['actual_index'] = match.pop('onnxruntime_index')
        report['detection_parity'] = matched
        report['execution_passed'] = True
        report['status'] = 'passed' if detection_gate(matched) else 'detection_gate_failed'
        print('Mixed engine build:', elapsed, 'ms')
        print('Strict FP32 diagnostic:', report['fp32_tolerance_diagnostic']['passed'])
        print('Mixed detection gate:', report['status'])
        print('Report:', out, flush=True)
    except Exception as exc:
        report.update(status='failed', error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        (out/'tensorrt_mixed_smoke.json').write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
    if report['status'] != 'passed':
        raise SystemExit(1)


if __name__ == '__main__':
    main()
