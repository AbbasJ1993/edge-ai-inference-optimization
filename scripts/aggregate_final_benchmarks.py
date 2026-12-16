"""Step 3.8.3: aggregate a pinned final benchmark audit. Standard library only."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

# group: (row identifier, configuration -> (baseline, I/O scope))
GROUPS = {
    'cpu': ('backend', {'pytorch': ('pytorch', 'host'), 'onnxruntime': ('pytorch', 'host')}),
    'gpu_backends': ('device', {'pytorch_cuda': ('pytorch_cuda', 'host'), 'ort_cuda': ('pytorch_cuda', 'host')}),
    'ort_devices': ('device', {'cpu': ('cpu', 'host'), 'cuda': ('cpu', 'host')}),
    'graph_cpu': ('level', {k: ('disabled', 'host') for k in ('disabled', 'basic', 'extended', 'all')}),
    'graph_cuda': ('level', {k: ('disabled', 'host') for k in ('disabled', 'basic', 'extended', 'all')}),
    'io_binding': ('mode', {'session_run': ('session_run', 'host'), 'bound_host_io': ('session_run', 'host'), 'bound_resident_input': ('session_run', 'resident_input'), 'bound_resident_io': ('session_run', 'resident')}),
    'trt_fp32': ('mode', {'ort_host': ('ort_host', 'host'), 'trt_host': ('ort_host', 'host'), 'ort_resident': ('ort_resident', 'resident'), 'trt_resident': ('ort_resident', 'resident')}),
    'trt_precision': ('mode', {'fp32_host': ('fp32_host', 'host'), 'mixed_host': ('fp32_host', 'host'), 'fp32_resident': ('fp32_resident', 'resident'), 'mixed_resident': ('fp32_resident', 'resident')}),
}
PARITY_PER_ROUND = dict(zip(GROUPS, (1, 1, 1, 3, 3, 3, 5, 6)))
METRICS = ('mean_ms', 'std_ms', 'min_ms', 'p50_ms', 'p95_ms', 'p99_ms', 'max_ms', 'wall_ms', 'throughput_images_per_s')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verified_path(root, relative, expected_hash):
    path = (root / relative).resolve()
    require(path.is_relative_to(root.resolve()), f'Unsafe path: {relative}')
    require(sha256(path) == expected_hash, f'SHA256 mismatch: {path}')
    return path


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def parity_pass(record):
    """Use experiment acceptance, not optional FP32 diagnostic flags."""
    if isinstance(record.get('passed'), bool):
        return record['passed']
    raw, detection = record.get('raw_parity'), record.get('detection_parity')
    if isinstance(raw, dict) and isinstance(detection, dict):
        if isinstance(raw.get('passed'), bool) and isinstance(detection.get('passed'), bool):
            return raw['passed'] and detection['passed']
    return None


def identities(fields, group):
    if group == 'cpu':
        return fields['model_files.onnxruntime.sha256'], fields['image_file.sha256'], fields['tensor_sha256'], fields['input_shape']
    if group in ('trt_fp32', 'trt_precision'):
        prefix = 'engine_build_report.' if group == 'trt_fp32' else 'fp32_smoke.'
        return tuple(fields[prefix + k] for k in ('model_sha256', 'image_sha256', 'tensor_sha256', 'input_shape'))
    model = fields['model_sha256']
    return model['onnx'] if isinstance(model, dict) else model, fields['image_sha256'], fields['tensor_sha256'], fields['input_shape']


def write_csv(path, rows):
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def aggregate(audit, root, snapshot_only=False, rounds=5, iterations=500, warmup=50):
    data = read_json(audit)
    require(data['schema_version'] == 1, 'Unsupported audit schema')
    require(data['summary_count'] == len(data['runs']), 'Audit count mismatch')
    selected = {}
    for run in data['runs']:
        folder = Path(run['summary_path']).parent.name
        group = next((g for g in GROUPS if folder.startswith(g + '_') and folder[len(g)+1:len(g)+9].isdigit()), None)
        if not group or not run['rows'] or not all(int(r['samples']) == rounds * iterations for r in run['rows']):
            continue
        require(group not in selected, f'Multiple matching runs for {group}; use a pinned audit containing exactly one final run per group')
        selected[group] = run
    require(set(selected) == set(GROUPS), f'Missing groups: {set(GROUPS) - set(selected)}')
    summary, comparisons, parity, manifest = [], [], [], []
    common = None
    pytorch_hashes = []
    engine_hashes = []
    warnings = ['Single fixed input; parity is not dataset accuracy.', 'No HTTP, preprocessing or NMS in timed scope.', 'No sustained RAM/VRAM measurements or independent trial confidence intervals.', 'Host TensorRT reuses pageable output; ORT session.run returns NumPy output.', 'Resident input is preloaded; scope changes are not pure backend speedups.']
    for group, (key, modes) in GROUPS.items():
        run = selected[group]
        require(not run['issues'], f'Audit issues: {group}')
        require(len(run['metadata']) == 1 and len(run['parity_files']) == 1, f'Unexpected evidence layout: {group}')
        meta_entry, parity_entry = run['metadata'][0], run['parity_files'][0]
        fields = meta_entry['fields']
        require(fields['status'] == 'passed' and fields['rounds'] == rounds, f'Metadata status/rounds: {group}')
        identity = identities(fields, group)
        require(identity[3] == [1, 3, 640, 640], f'Unexpected input shape: {group}')
        if common is None:
            common = identity
        require(identity == common, f'Model/input mismatch: {group}')
        if group == 'cpu':
            pytorch_hashes.append(fields['model_files.pytorch.sha256'])
        if group == 'gpu_backends':
            pytorch_hashes.append(fields['model_sha256']['pytorch'])
        if group == 'trt_fp32':
            engine_hashes.append(fields['engine_build_report.engine_sha256'])
        if group == 'trt_precision':
            engine_hashes.extend((fields['fp32_smoke.engine_sha256'], fields['mixed_smoke.fp32_engine_sha256']))
            require(fields['mixed_smoke.source_model_sha256'] == common[0] == fields['conversion.source_model_sha256'], 'Mixed model source mismatch')
            require(fields['mixed_smoke.mixed_model_sha256'] == fields['conversion.mixed_model_sha256'], 'Mixed model mismatch')
            require(fields['mixed_smoke.image_sha256'] == common[1] and fields['mixed_smoke.tensor_sha256'] == common[2], 'Mixed input mismatch')
        expected = rounds * PARITY_PER_ROUND[group]
        require(parity_entry['records'] == expected, f'Parity count mismatch: {group}')
        diag_failures = None
        if not snapshot_only:
            csv_path = verified_path(root, run['summary_path'], run['summary_sha256'])
            with csv_path.open(encoding='utf-8-sig', newline='') as stream:
                require(list(csv.DictReader(stream)) == run['rows'], f'Audit CSV content mismatch: {group}')
            meta = read_json(verified_path(root, meta_entry['path'], meta_entry['sha256']))
            require(meta['status'] == 'passed' and meta['rounds'] == rounds and meta['iterations_per_block'] == iterations and meta['warmup_per_block'] == warmup, f'Raw protocol mismatch: {group}')
            records = read_json(verified_path(root, parity_entry['path'], parity_entry['sha256']))
            require(isinstance(records, list) and len(records) == expected, f'Raw parity count: {group}')
            flags = [parity_pass(r) for r in records]
            require(all(f is True for f in flags), f'Failed/unknown acceptance: {group}')
            passed, unknown = len(flags), 0
            diag_failures = sum(r.get('fp32_tolerance_diagnostic', {}).get('passed') is False for r in records)
        else:
            passed = parity_entry['passed']
            unknown = expected - parity_entry['explicit_pass_flags']
            require(passed == parity_entry['explicit_pass_flags'] and 0 <= unknown <= expected, f'Audit acceptance failure: {group}')
        parity.append(dict(experiment=group, records=expected, passed=passed, unknown=unknown, fp32_diagnostic_failures=diag_failures, verification='audit_only' if snapshot_only else 'source_verified'))
        indexed = {r[key]: r for r in run['rows']}
        require(len(indexed) == len(run['rows']) and set(indexed) == set(modes), f'Unexpected modes: {group}')
        for mode, (baseline, scope) in modes.items():
            raw = indexed[mode]
            metrics = {k: float(raw[k]) for k in METRICS}
            require(all(math.isfinite(v) and v >= 0 for v in metrics.values()) and metrics['mean_ms'] > 0 and metrics['wall_ms'] > 0, f'Invalid metrics: {group}/{mode}')
            require(metrics['min_ms'] <= metrics['p50_ms'] <= metrics['p95_ms'] <= metrics['p99_ms'] <= metrics['max_ms'], f'Invalid percentiles: {group}/{mode}')
            require(math.isclose(metrics['throughput_images_per_s'], int(raw['samples']) * 1000 / metrics['wall_ms'], rel_tol=1e-6), f'Throughput mismatch: {group}/{mode}')
            ratio = float(indexed[baseline]['mean_ms']) / metrics['mean_ms']
            comparison_type = 'baseline' if mode == baseline else ('same_scope' if scope == modes[baseline][1] else 'scope_change')
            row = dict(experiment=group, configuration=mode, scope=scope, samples=int(raw['samples']), **metrics, engine_bytes=int(raw['engine_bytes']) if 'engine_bytes' in raw else None, source_summary=run['summary_path'])
            summary.append(row)
            if mode != baseline:
                comparisons.append(dict(experiment=group, baseline=baseline, configuration=mode, baseline_scope=modes[baseline][1], scope=scope, comparison_type=comparison_type, baseline_mean_ms=float(indexed[baseline]['mean_ms']), mean_ms=metrics['mean_ms'], latency_ratio=ratio, latency_reduction_percent=(1 - 1/ratio)*100, throughput_ratio=metrics['throughput_images_per_s']/float(indexed[baseline]['throughput_images_per_s']), p99_change_percent=(metrics['p99_ms']/float(indexed[baseline]['p99_ms'])-1)*100))
        manifest.append(dict(experiment=group, summary_path=run['summary_path'], summary_sha256=run['summary_sha256'], metadata_path=meta_entry['path'], metadata_sha256=meta_entry['sha256'], parity_path=parity_entry['path'], parity_sha256=parity_entry['sha256']))
    require(len(set(pytorch_hashes)) == 1, 'PyTorch model mismatch')
    require(len(set(engine_hashes)) == 1, 'FP32 engine mismatch')
    report = dict(status='snapshot_only' if snapshot_only else 'passed', audit_sha256=sha256(audit), experiments=len(selected), configurations=len(summary), timed_inferences=sum(r['samples'] for r in summary), parity_records=sum(r['records'] for r in parity), parity_passed=sum(r['passed'] for r in parity), parity_unknown=sum(r['unknown'] for r in parity), rounds=rounds, iterations_per_block=iterations, warmup_per_block=None if snapshot_only else warmup, model_sha256=common[0], image_sha256=common[1], tensor_sha256=common[2], input_shape=common[3], runs=manifest, limitations=warnings)
    return summary, comparisons, parity, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audit', type=Path, default=Path('benchmark_results/final_audit/audit.json'))
    parser.add_argument('--root', type=Path, default=Path('benchmark_results'))
    parser.add_argument('--output', type=Path, default=Path('benchmark_results/final_analysis'))
    parser.add_argument('--snapshot-only', action='store_true', help='Preview only: do not verify original evidence files')
    args = parser.parse_args()
    try:
        summary, comparisons, parity, report = aggregate(args.audit, args.root, args.snapshot_only)
        args.output.mkdir(parents=True, exist_ok=True)
        for name, rows in [('final_summary.csv', summary), ('comparisons.csv', comparisons), ('parity_summary.csv', parity)]:
            write_csv(args.output / name, rows)
        (args.output / 'validation_report.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(1, f'Aggregation failed: {exc}\n')
    print(f"Status: {report['status']} | Experiments: {report['experiments']} | Configurations: {report['configurations']} | Timed inferences: {report['timed_inferences']}")
    print(f"Parity: {report['parity_passed']}/{report['parity_records']} passed, {report['parity_unknown']} unknown")
    print(f'Output: {args.output}')


if __name__ == '__main__':
    main()
