"""Compare eager PyTorch CUDA and ORT CUDA, FP32, batch 1, isolated Python environments."""
import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
from importlib.metadata import distributions
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image

from edge_ai.benchmarking import compare_raw, summarize
from edge_ai.detection_parity import compare_detections
from edge_ai.postprocessing import postprocess
from edge_ai.preprocessing import letterbox_tensor_with_transform
from scripts.compare_cpu import sha256, write_csv, write_json


def device_order(round_number):
    return ('pytorch_cuda', 'ort_cuda') if round_number % 2 else ('ort_cuda', 'pytorch_cuda')


def compare_final(reference, actual):
    return compare_detections(reference, actual, min_iou=0.99, score_atol=1e-4)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--torch-python', type=Path, required=True)
    p.add_argument('--pt', type=Path, default=Path('weights/yolo11n.pt'))
    p.add_argument('--onnx', type=Path, default=Path('weights/yolo11n.onnx'))
    p.add_argument('--image', type=Path, default=Path('test_data/ai_generated_car.jpg'))
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--warmup', type=int, default=20)
    p.add_argument('--iterations', type=int, default=100)
    p.add_argument('--rounds', type=int, default=4)
    p.add_argument('--confidence', type=float, default=0.5)
    p.add_argument('--iou', type=float, default=0.45)
    p.add_argument('--output-dir', type=Path, default=Path('benchmark_results'))
    args = p.parse_args()
    if min(args.threads, args.iterations, args.rounds) < 1 or args.warmup < 0:
        p.error('Invalid measurement parameters')
    if not (0 <= args.confidence <= 1 and 0 <= args.iou <= 1):
        p.error('Thresholds must be in [0,1]')
    model, image = args.onnx.resolve(), args.image.resolve()
    pt, torch_python = args.pt.resolve(), args.torch_python.resolve()
    for path in (model, image, pt, torch_python):
        if not path.is_file():
            p.error(f'Missing file: {path}')
    with Image.open(image) as source:
        tensor, transform = letterbox_tensor_with_transform(source)
    run_dir = args.output_dir.resolve() / datetime.now(timezone.utc).strftime('gpu_backends_%Y%m%dT%H%M%S_%fZ')
    run_dir.mkdir(parents=True, exist_ok=False)
    packages = {d.metadata['Name']: d.version for d in distributions()
                if d.metadata['Name'].lower().startswith(('onnxruntime', 'nvidia-', 'numpy', 'pillow'))}
    settings = {'confidence': args.confidence, 'iou_threshold': args.iou, 'max_det': 300}
    metadata = {'status': 'in_progress', 'python': sys.version, 'platform': platform.platform(),
                'processor': platform.processor(), 'logical_cpu_count': os.cpu_count(), 'versions': packages,
                'model_sha256': {'onnx': sha256(model), 'pytorch': sha256(pt)}, 'torch_python': str(torch_python), 'image_sha256': sha256(image),
                'tensor_sha256': hashlib.sha256(tensor.tobytes()).hexdigest(),
                'input_shape': list(tensor.shape), 'dtype': str(tensor.dtype), 'transform': asdict(transform),
                'threads': args.threads, 'warmup_per_block': args.warmup, 'iterations_per_block': args.iterations,
                'rounds': args.rounds, 'order': [device_order(r) for r in range(1, args.rounds+1)],
                'postprocessing': settings, 'ort_graph_optimization': 'ORT_ENABLE_ALL', 'execution_mode': 'ORT_SEQUENTIAL',
                'inter_op_threads': 1, 'scope': 'Sequential CPU NumPy input/output FP32 raw inference, includes CUDA H2D/D2H; excludes setup, warmup, profiling, preprocessing, NMS and HTTP'}
    try:
        smi = subprocess.run(['nvidia-smi'], capture_output=True, text=True, timeout=15, check=False)
        metadata['nvidia_smi'] = smi.stdout if smi.returncode == 0 else smi.stderr
    except (OSError, subprocess.SubprocessError) as exc:
        metadata['nvidia_smi_error'] = str(exc)
    write_json(run_dir / 'metadata.json', metadata)
    rows, blocks, parity_rows, detection_rows = [], [], [], []
    try:
        with tempfile.TemporaryDirectory(prefix='edge_ort_') as folder:
            tmp = Path(folder)
            np.save(tmp / 'input.npy', tensor, allow_pickle=False)
            env = dict(os.environ, OMP_NUM_THREADS=str(args.threads), MKL_NUM_THREADS=str(args.threads))
            for r in range(1, args.rounds+1):
                predictions = {}
                for position, device in enumerate(device_order(r), 1):
                    prefix = tmp / f'{r}_{device}'
                    print(f'Round {r}/{args.rounds}: {device}', flush=True)
                    common = ['--tensor', str(tmp / 'input.npy'), '--output', str(prefix),
                              '--threads', str(args.threads), '--warmup', str(args.warmup),
                              '--iterations', str(args.iterations)]
                    if device == 'pytorch_cuda':
                        cmd = [str(torch_python), '-m', 'scripts._pytorch_cuda_worker',
                               '--model', str(pt)] + common
                    else:
                        cmd = [sys.executable, '-m', 'scripts._ort_device_worker', '--device', 'cuda',
                               '--model', str(model), '--profile-dir', str(run_dir)] + common
                    subprocess.run(cmd, check=True, env=env)
                    predictions[device] = np.load(prefix.with_suffix('.npy'), allow_pickle=False)
                    block = json.loads(prefix.with_suffix('.json').read_text(encoding='utf-8'))
                    samples = block['samples_ms']
                    if len(samples) != args.iterations:
                        raise ValueError('Incomplete block')
                    blocks.append({'device': device, 'round': r, 'position': position, **summarize(samples, block['wall_ms'])})
                    rows.extend({'device': device, 'round': r, 'position': position, 'iteration': i, 'latency_ms': ms}
                                for i, ms in enumerate(samples, 1))
                    keys = ('pytorch_info', 'python', 'versions') if device == 'pytorch_cuda' else ('active_providers', 'cuda_provider_options', 'profile_node_events')
                    metadata.setdefault('device_runs', []).append({'device': device, 'round': r,
                        **{k: block[k] for k in keys}})
                    write_json(run_dir / 'metadata.json', metadata)
                raw = compare_raw(predictions['pytorch_cuda'], predictions['ort_cuda'])
                detections = {d: postprocess(a, transform, **settings) for d, a in predictions.items()}
                final = compare_final(detections['pytorch_cuda'], detections['ort_cuda'])
                parity_rows.append({'round': r, 'raw_parity': raw, 'detection_parity': final})
                detection_rows.append({'round': r, **{d: [asdict(x) for x in ds] for d, ds in detections.items()}})
                write_json(run_dir / 'backend_parity.json', parity_rows)
                write_json(run_dir / 'detections.json', detection_rows)
                print(f"  Raw parity: {raw['passed']}; matched: {final['matched_count']}/{final['reference_count']}; detection parity: {final['passed']}")
                if not raw['passed'] or not final['passed'] or final['both_empty']:
                    raise RuntimeError('Parity failed or both outputs empty; inspect backend_parity.json')
        summary = []
        for d in ('pytorch_cuda', 'ort_cuda'):
            summary.append({'device': d, **summarize([x['latency_ms'] for x in rows if x['device']==d],
                                                     sum(x['wall_ms'] for x in blocks if x['device']==d))})
        speedup = summary[0]['mean_ms']/summary[1]['mean_ms']
        write_csv(run_dir / 'latencies.csv', rows)
        write_csv(run_dir / 'rounds.csv', blocks)
        write_csv(run_dir / 'summary.csv', summary)
        write_json(run_dir / 'summary.json', {'summary': summary, 'ort_vs_pytorch_mean_latency_speedup': speedup})
        metadata['status'] = 'passed'
        for x in summary:
            print(f"{x['device']}: mean={x['mean_ms']:.3f} ms, p95={x['p95_ms']:.3f} ms, throughput={x['throughput_images_per_s']:.2f} images/s")
        print(f'ORT vs PyTorch speedup: {speedup:.3f}x')
    except Exception as exc:
        metadata['status'] = 'failed'
        metadata['error'] = str(exc)
        if rows:
            write_csv(run_dir / 'partial_latencies.csv', rows)
        raise
    finally:
        write_json(run_dir / 'metadata.json', metadata)
        print('Results:', run_dir)


if __name__ == '__main__':
    main()
