"""Step 3.8.4: reproduce figures from validated benchmark aggregation outputs.

Usage: python -m scripts.plot_final_benchmarks [--input DIR] [--output DIR]
Requires matplotlib. No inference backend or GPU is needed.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

EXPECTED = {
    'cpu': ('pytorch', 'onnxruntime'),
    'gpu_backends': ('pytorch_cuda', 'ort_cuda'),
    'ort_devices': ('cpu', 'cuda'),
    'graph_cpu': ('disabled', 'basic', 'extended', 'all'),
    'graph_cuda': ('disabled', 'basic', 'extended', 'all'),
    'io_binding': ('session_run', 'bound_host_io', 'bound_resident_input', 'bound_resident_io'),
    'trt_fp32': ('ort_host', 'trt_host', 'ort_resident', 'trt_resident'),
    'trt_precision': ('fp32_host', 'mixed_host', 'fp32_resident', 'mixed_resident'),
}
FILES = ('final_summary.csv', 'comparisons.csv', 'parity_summary.csv', 'validation_report.json')
METRICS = ('mean_ms', 'p95_ms', 'p99_ms')
LABELS = ('Mean', 'P95', 'P99')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def number(row, field):
    value = float(row[field])
    require(math.isfinite(value), f'Non-finite {field}: {row}')
    return value


def close(a, b):
    return math.isclose(a, b, rel_tol=1e-8, abs_tol=1e-8)


def load_results(directory):
    summary, comparisons, parity = (read_csv(directory / f) for f in FILES[:3])
    report = json.loads((directory / FILES[3]).read_text(encoding='utf-8-sig'))
    require(report['status'] == 'passed', 'Aggregation validation did not pass')
    rows = {(r['experiment'], r['configuration']): r for r in summary}
    expected_keys = {(e, k) for e, ks in EXPECTED.items() for k in ks}
    require(len(rows) == len(summary) and set(rows) == expected_keys, 'Missing, duplicate or unexpected configurations')
    require(report['experiments'] == len(EXPECTED) and report['configurations'] == len(rows), 'Configuration counts differ from report')
    runs = {r['experiment']: r for r in report['runs']}
    require(len(report['runs']) == len(runs) and set(runs) == set(EXPECTED), 'Run manifest mismatch')
    samples = int(report['rounds']) * int(report['iterations_per_block'])
    require(samples > 0 and int(report['warmup_per_block']) >= 0, 'Invalid benchmark protocol')
    for (e, k), row in rows.items():
        expected_scope = ('resident_input' if k == 'bound_resident_input' else
                          'resident' if k.endswith('_resident') or k == 'bound_resident_io' else 'host')
        require(row['scope'] == expected_scope, f'Scope mismatch: {e}/{k}')
        require(int(row['samples']) == samples, f'Sample count mismatch: {e}/{k}')
        require(row['source_summary'] == runs[e]['summary_path'], f'Source mismatch: {e}/{k}')
        for field in ('mean_ms', 'p50_ms', 'p95_ms', 'p99_ms', 'min_ms', 'max_ms', 'wall_ms', 'throughput_images_per_s'):
            require(number(row, field) > 0, f'Nonpositive metric: {e}/{k}/{field}')
        require(number(row, 'std_ms') >= 0, f'Negative standard deviation: {e}/{k}')
        require(all(number(row, a) <= number(row, b) for a,b in zip(('min_ms','p50_ms','p95_ms','p99_ms'), ('p50_ms','p95_ms','p99_ms','max_ms'))), f'Invalid percentiles: {e}/{k}')
        require(number(row,'min_ms') <= number(row,'mean_ms') <= number(row,'max_ms'), f'Invalid mean: {e}/{k}')
        require(close(number(row,'throughput_images_per_s'), samples * 1000 / number(row,'wall_ms')), f'Throughput mismatch: {e}/{k}')
    require(sum(int(r['samples']) for r in summary) == report['timed_inferences'], 'Total samples mismatch')
    expected_pairs = set()
    for e, ks in EXPECTED.items():
        if e in ('trt_fp32','trt_precision'):
            expected_pairs.update(((e,ks[0],ks[1]),(e,ks[2],ks[3])))
        else:
            expected_pairs.update((e,ks[0],k) for k in ks[1:])
    pairs = {(r['experiment'],r['baseline'],r['configuration']):r for r in comparisons}
    require(len(pairs) == len(comparisons) and set(pairs) == expected_pairs, 'Comparison set mismatch')
    for (e, b, k), row in pairs.items():
        base, other = rows[e,b], rows[e,k]
        bm, om = number(base,'mean_ms'), number(other,'mean_ms')
        require(row['baseline_scope'] == base['scope'] and row['scope'] == other['scope'], f'Comparison scope mismatch: {e}/{k}')
        require(row['comparison_type'] == ('same_scope' if base['scope'] == other['scope'] else 'scope_change'), f'Comparison type mismatch: {e}/{k}')
        checks = {'baseline_mean_ms':bm, 'mean_ms':om, 'latency_ratio':bm/om,
                  'latency_reduction_percent':100*(1-om/bm),
                  'throughput_ratio':number(other,'throughput_images_per_s')/number(base,'throughput_images_per_s'),
                  'p99_change_percent':100*(number(other,'p99_ms')/number(base,'p99_ms')-1)}
        for field, value in checks.items():
            require(close(number(row,field),value), f'Comparison metric mismatch: {e}/{k}/{field}')
    require(len(parity) == len(EXPECTED) and {r['experiment'] for r in parity} == set(EXPECTED), 'Parity experiment mismatch')
    for r in parity:
        require(r['verification'] == 'source_verified' and int(r['unknown']) == 0 and int(r['records']) == int(r['passed']) > 0, f'Parity not verified: {r["experiment"]}')
        require(0 <= int(r['fp32_diagnostic_failures']) <= int(r['records']), 'Invalid diagnostic count')
    for field, column in [('parity_records','records'),('parity_passed','passed'),('parity_unknown','unknown')]:
        require(sum(int(r[column]) for r in parity) == report[field], f'{field} mismatch')
    return rows, pairs, report


def render(rows, pairs, report, output, formats):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.size': 11, 'axes.titlesize': 16, 'axes.labelsize': 11,
                         'figure.dpi': 130, 'savefig.dpi': 200, 'svg.fonttype': 'none',
                         'svg.hashsalt': 'edge-inference-benchmark', 'axes.spines.top': False,
                         'axes.spines.right': False})
    count = report['rounds'] * report['iterations_per_block']
    shape = ' x '.join(map(str, report['input_shape']))
    protocol = f'{count:,} timed samples/configuration | input {shape} | sequential raw inference'
    manifest = []

    def finish(fig, ax, name, title, caption):
        ax.set_title(title, loc='left', fontweight='bold', pad=16)
        ax.set_axisbelow(True)
        ax.grid(axis='y', alpha=.20)
        fig.text(.02,.035,caption,fontsize=9,va='bottom',wrap=True)
        fig.text(.02,.012,protocol,fontsize=8,va='bottom')
        fig.tight_layout(rect=(0,.10,1,1))
        for fmt in formats:
            meta = {'Date':None} if fmt == 'svg' else None
            fig.savefig(output / f'{name}.{fmt}', bbox_inches='tight', pad_inches=.18, metadata=meta)
        plt.close(fig)
        manifest.append({'name':name,'title':title,'caption':caption})

    def grouped(name, title, entries, caption, metrics=METRICS, legend=LABELS, ylabel='Latency (ms)', digits=2):
        fig, ax = plt.subplots(figsize=(max(8.5, len(entries)*1.6),5.2))
        xs = list(range(len(entries)))
        width = .77 / len(metrics)
        largest = 0
        for i, (metric, label) in enumerate(zip(metrics,legend)):
            values = [number(rows[key],metric) for _,key in entries]
            largest = max(largest, max(values))
            bars = ax.bar([x+(i-(len(metrics)-1)/2)*width for x in xs],values,width,label=label)
            ax.bar_label(bars,fmt=f'%.{digits}f',padding=3,fontsize=8)
        ax.set_xticks(xs,[label for label,_ in entries])
        ax.set_ylabel(ylabel)
        ax.set_ylim(0,largest*1.22)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=6))
        if len(metrics)>1:
            ax.legend(frameon=False,ncol=len(metrics),loc='upper right')
        finish(fig,ax,name,title,caption)

    host = [('PyTorch\nCPU',('cpu','pytorch')),('ORT\nCPU',('cpu','onnxruntime')),
            ('PyTorch\nCUDA',('gpu_backends','pytorch_cuda')),('ORT\nCUDA',('trt_fp32','ort_host')),
            ('TensorRT\nFP32',('trt_fp32','trt_host')),('TensorRT\nMixed',('trt_precision','mixed_host'))]
    resident = [('ORT CUDA',('trt_fp32','ort_resident')),('TensorRT FP32',('trt_fp32','trt_resident')),
                ('TensorRT Mixed',('trt_precision','mixed_resident'))]
    cross = 'Cross-experiment overview; separate runs, not a fully controlled comparison.'
    grouped('01_host_latency','Host I/O | Inference latency',host,cross+' GPU transfers included.')
    grouped('02_resident_latency','Resident I/O | Inference latency',resident,cross+' Preloaded device input and device output.')
    grouped('03_host_throughput','Host I/O | Sequential throughput',host,cross+' Throughput from recorded wall time, not HTTP load.',('throughput_images_per_s',),('Images/s',),'Images/s',1)
    grouped('04_resident_throughput','Resident I/O | Sequential throughput',resident,cross+' Throughput from recorded wall time, not HTTP load.',('throughput_images_per_s',),('Images/s',),'Images/s',1)
    for prefix,e,device in [('05','graph_cpu','CPU'),('06','graph_cuda','CUDA')]:
        grouped(f'{prefix}_{e}',f'ORT {device} | Graph optimization',[(k.title(),(e,k)) for k in EXPECTED[e]],'Within-experiment comparison; host I/O. Graph optimization levels, not CUDA Graph capture.')
    grouped('07_io_binding','ORT CUDA | I/O binding and transfer scope',[
        ('Session.run\nH2D + D2H',('io_binding','session_run')),
        ('Bound host I/O\nH2D + D2H',('io_binding','bound_host_io')),
        ('Resident input\nD2H only',('io_binding','bound_resident_input')),
        ('Resident I/O\nNo transfers*',('io_binding','bound_resident_io'))],
        'Within-experiment comparison; transfer scope changes. *No per-iteration H2D/D2H; input preloaded.')
    grouped('08_trt_fp32','ORT CUDA vs. TensorRT FP32',[
        ('ORT\nHost',('trt_fp32','ort_host')),('TRT\nHost',('trt_fp32','trt_host')),
        ('ORT\nResident',('trt_fp32','ort_resident')),('TRT\nResident',('trt_fp32','trt_resident'))],
        'Within-experiment comparison; compare only within each I/O scope. TRT host reuses pageable output.')
    grouped('09_trt_precision','TensorRT | FP32 vs. mixed FP16/FP32',[
        ('FP32\nHost',('trt_precision','fp32_host')),('Mixed\nHost',('trt_precision','mixed_host')),
        ('FP32\nResident',('trt_precision','fp32_resident')),('Mixed\nResident',('trt_precision','mixed_resident'))],
        'Within-experiment comparison; FP32 I/O in both engines. Compare only within each I/O scope.')

    names = {('cpu','onnxruntime'):'PyTorch CPU to ORT CPU',('gpu_backends','ort_cuda'):'PyTorch CUDA to ORT CUDA',
             ('ort_devices','cuda'):'ORT CPU to CUDA',('io_binding','bound_host_io'):'Bound host I/O',
             ('io_binding','bound_resident_input'):'Resident input (scope change)',('io_binding','bound_resident_io'):'Resident I/O (scope change)',
             ('trt_fp32','trt_host'):'ORT to TRT FP32 (host)',('trt_fp32','trt_resident'):'ORT to TRT FP32 (resident)',
             ('trt_precision','mixed_host'):'TRT FP32 to mixed (host)',('trt_precision','mixed_resident'):'TRT FP32 to mixed (resident)'}
    for e in ('graph_cpu','graph_cuda'):
        for k in ('basic','extended','all'):
            names[e,k] = f'ORT {e.split("_")[1].upper()} graph: {k}'
    fig,ax = plt.subplots(figsize=(10.5,8))
    ordered = list(pairs.values())
    values = [number(r,'latency_reduction_percent') for r in ordered]
    bars = ax.barh(range(len(values)),values)
    for b,r in zip(bars,ordered):
        if r['comparison_type']=='scope_change':
            b.set_hatch('///')
    ax.set_yticks(range(len(values)),[names[r['experiment'],r['configuration']] for r in ordered])
    ax.invert_yaxis()
    ax.axvline(0,linewidth=.9)
    ax.bar_label(bars,fmt='%+.1f%%',padding=4,fontsize=9)
    ax.set_xlim(min(0,min(values))-15,max(0,max(values))+15)
    ax.set_xlabel('Mean latency reduction (%) | positive is faster')
    finish(fig,ax,'10_optimization_impact','Optimization impact | Relative to local baselines',
           'Within-experiment baselines; not cumulative. Hatched bars indicate a changed transfer scope.')

    fig,ax = plt.subplots(figsize=(8,4.7))
    sizes = []
    for precision in ('fp32','mixed'):
        a = number(rows['trt_precision',precision+'_host'],'engine_bytes')
        b = number(rows['trt_precision',precision+'_resident'],'engine_bytes')
        require(a == b and a > 0, f'Inconsistent engine size for {precision}')
        sizes.append(a/1048576)
    bars = ax.bar(['TensorRT FP32','TensorRT Mixed FP16/FP32'],sizes,width=.48)
    ax.bar_label(bars,fmt='%.2f MiB',padding=4)
    ax.set_ylim(0,max(sizes)*1.22)
    ax.set_ylabel('Serialized engine size (MiB)')
    finish(fig,ax,'11_engine_size','TensorRT | Serialized engine size',
           f'{100*(1-sizes[1]/sizes[0]):.2f}% smaller serialized engine; this is not runtime VRAM usage.')
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,default=Path('benchmark_results/final_analysis'))
    parser.add_argument('--output',type=Path,default=None)
    parser.add_argument('--formats',nargs='+',choices=('png','svg'),default=['png','svg'])
    args = parser.parse_args()
    output = args.output or args.input / 'figures'
    rows,pairs,report = load_results(args.input)
    manifest = render(rows,pairs,report,output,list(dict.fromkeys(args.formats)))
    provenance = {'status':'passed','validation_scope':'Consistency of aggregation outputs; original evidence verified by upstream aggregation, not re-read here.',
                  'source_sha256':{f:hashlib.sha256((args.input/f).read_bytes()).hexdigest() for f in FILES},
                  'audit_sha256':report['audit_sha256'],'figures':manifest,'formats':list(dict.fromkeys(args.formats)),
                  'matplotlib_version':__import__('matplotlib').__version__}
    (output/'figure_manifest.json').write_text(json.dumps(provenance,indent=2)+'\n',encoding='utf-8')
    ext = 'png' if 'png' in args.formats else 'svg'
    snippets = '# Benchmark figures\n\n' + '\n\n'.join(f'### {x["title"]}\n\n![{x["title"]}]({x["name"]}.{ext})\n\n{x["caption"]}' for x in manifest)+'\n'
    (output/'FIGURES.md').write_text(snippets,encoding='utf-8')
    print(f'Status: passed | Experiments: {report["experiments"]} | Configurations: {len(rows)} | Comparisons: {len(pairs)}')
    print(f'Generated {len(manifest)} figures in {", ".join(provenance["formats"])}: {output}')


if __name__ == '__main__':
    main()
