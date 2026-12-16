"""Step 3.8.1: inventory local benchmark evidence without ranking results."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

FIELDS = {
    'status', 'platform', 'python', 'versions', 'scope', 'precision',
    'tf32_enabled', 'device_id', 'input_shape', 'output_shape', 'input_dtype',
    'output_dtype', 'warmup', 'warmup_iterations', 'iterations', 'rounds',
    'threads', 'intra_op_num_threads', 'inter_op_num_threads', 'batch_size',
    'providers', 'active_providers', 'provider_options', 'graph_optimization_level',
    'postprocessing', 'timing_scope', 'timing_method', 'synchronization',
    'model', 'image', 'engine_bytes', 'build_ms', 'gpu', 'cpu', 'hardware',
    'gpu_name', 'cpu_name', 'command', 'argv', 'config', 'settings',
    'benchmark_config', 'benchmark_settings', 'parameters', 'args',
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def select_metadata(value, prefix=''):
    selected = {}
    if isinstance(value, dict):
        for key, item in value.items():
            name = f'{prefix}.{key}' if prefix else key
            if key.lower() in FIELDS or key.lower().endswith('sha256'):
                selected[name] = item
            if isinstance(item, dict):
                selected.update(select_metadata(item, name))
    return selected


def audit(root):
    root = root.resolve()
    if not root.is_dir():
        raise ValueError(f'Benchmark directory not found: {root}')
    entries = []
    for path in sorted(root.rglob('*')):
        if not path.is_file() or path.name.lower() not in {'summary.csv', 'cuda_summary.csv'}:
            continue
        # Exclude the audit's own output directory, if placed under root.
        if 'final_audit' in path.relative_to(root).parts:
            continue
        entry = {'summary_path': path.relative_to(root).as_posix(),
                 'summary_sha256': digest(path), 'issues': []}
        try:
            with path.open(encoding='utf-8-sig', newline='') as f:
                reader = csv.DictReader(f)
                entry['columns'] = reader.fieldnames or []
                entry['rows'] = list(reader)
            if not entry['rows']:
                entry['issues'].append('Empty summary')
            if any(None in row or None in row.values() for row in entry['rows']):
                entry['issues'].append('Malformed CSV row')
        except (OSError, UnicodeError, csv.Error) as exc:
            entry['issues'].append(f'CSV read failed: {exc}')
        entry['metadata'] = []
        for name in ('metadata.json', 'cuda_metadata.json'):
            meta = path.parent / name
            if not meta.is_file():
                continue
            try:
                data = json.loads(meta.read_text(encoding='utf-8-sig'))
                entry['metadata'].append({'path': meta.relative_to(root).as_posix(),
                                          'sha256': digest(meta),
                                          'fields': select_metadata(data),
                                          'top_level_keys': list(data) if isinstance(data, dict) else []})
            except (OSError, UnicodeError, ValueError) as exc:
                entry['issues'].append(f'{name} read failed: {exc}')
        if not entry['metadata']:
            entry['issues'].append('No readable matching metadata in run directory')
        entry['parity_files'] = []
        for p in sorted(path.parent.glob('*parity*.json')):
            try:
                data = json.loads(p.read_text(encoding='utf-8-sig'))
                info = {'path': p.relative_to(root).as_posix(), 'sha256': digest(p)}
                if isinstance(data, list):
                    flags = [x.get('passed') for x in data if isinstance(x, dict) and isinstance(x.get('passed'), bool)]
                    info.update(records=len(data), explicit_pass_flags=len(flags), passed=sum(flags))
                elif isinstance(data, dict):
                    info['top_level_keys'] = list(data)
                    info['status'] = data.get('status')
                    info['passed'] = data.get('passed')
                entry['parity_files'].append(info)
            except (OSError, UnicodeError, ValueError) as exc:
                entry['issues'].append(f'{p.name} read failed: {exc}')
        entries.append(entry)
    if not entries:
        raise ValueError(f'No summary.csv or cuda_summary.csv found under {root}')
    return {'schema_version': 1, 'purpose': 'Inventory only; no comparability or accuracy claims',
            'summary_count': len(entries), 'runs': entries}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('benchmark_results'))
    parser.add_argument('--output', type=Path, default=Path('benchmark_results/final_audit/audit.json'))
    args = parser.parse_args()
    result = audit(args.root)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f"Found {result['summary_count']} benchmark summaries")
    for run in result['runs']:
        print(f"{run['summary_path']} | rows={len(run.get('rows', []))} | issues={len(run['issues'])}")
    print(f'Audit written to: {args.output}')


if __name__ == '__main__':
    main()
