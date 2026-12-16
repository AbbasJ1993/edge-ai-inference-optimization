"""Compare CUDA I/O policies; only host-I/O modes have equivalent scope."""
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
from edge_ai.benchmarking import summarize
from edge_ai.preprocessing import letterbox_tensor_with_transform
from scripts.compare_cpu import sha256, write_csv, write_json
from edge_ai.io_binding import MODES, mode_order
from scripts.compare_graph_optimizations import check_parity


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--onnx',type=Path,default=Path('weights/yolo11n.onnx'))
    p.add_argument('--image',type=Path,default=Path('test_data/ai_generated_car.jpg'))
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--warmup',type=int,default=20)
    p.add_argument('--iterations',type=int,default=100)
    p.add_argument('--rounds',type=int,default=4)
    p.add_argument('--confidence',type=float,default=.5)
    p.add_argument('--iou',type=float,default=.45)
    p.add_argument('--output-dir',type=Path,default=Path('benchmark_results'))
    a = p.parse_args()
    if min(a.threads,a.iterations,a.rounds)<1 or a.warmup<0:
        p.error('Invalid timing parameters')
    if not (0<=a.confidence<=1 and 0<=a.iou<=1):
        p.error('Thresholds must be in [0,1]')
    model,image = a.onnx.resolve(),a.image.resolve()
    for path in (model,image):
        if not path.is_file(): p.error(f'Missing file: {path}')
    with Image.open(image) as source:
        tensor,transform = letterbox_tensor_with_transform(source)
    run_dir = a.output_dir.resolve()/datetime.now(timezone.utc).strftime('io_binding_%Y%m%dT%H%M%S_%fZ')
    run_dir.mkdir(parents=True,exist_ok=False)
    artifacts = run_dir/'profiles'; artifacts.mkdir()
    settings = {'confidence':a.confidence,'iou_threshold':a.iou,'max_det':300}
    metadata = {'status':'in_progress','device':'cuda','python':sys.version,'platform':platform.platform(),
        'processor':platform.processor(),'logical_cpu_count':os.cpu_count(),
        'versions':{d.metadata['Name']:d.version for d in distributions() if d.metadata['Name'].lower().startswith(('onnx','numpy','pillow','nvidia-'))},
        'model_sha256':sha256(model),'image_sha256':sha256(image),'tensor_sha256':hashlib.sha256(tensor.tobytes()).hexdigest(),
        'input_shape':list(tensor.shape),'dtype':str(tensor.dtype),'transform':asdict(transform),'threads':a.threads,
        'warmup_per_block':a.warmup,'iterations_per_block':a.iterations,'rounds':a.rounds,'modes':{k:{'h2d':v[0],'d2h':v[1]} for k,v in MODES.items()},
        'order':[mode_order(r) for r in range(1,a.rounds+1)],'postprocessing':settings,
        'execution_mode':'ORT_SEQUENTIAL','inter_op_threads':1,
        'scope':'Sequential synchronized FP32 raw inference; mode-specific transfer scope; resident modes use fixed preloaded input; excludes setup, profiling, warmup, preprocessing, NMS and HTTP',
        'graph_optimization':'ORT_ENABLE_ALL','runs':[]}
    try:
        smi = subprocess.run(['nvidia-smi'],capture_output=True,text=True,timeout=15,check=False)
        metadata['nvidia_smi'] = smi.stdout if smi.returncode==0 else smi.stderr
    except (OSError,subprocess.SubprocessError) as exc:
        metadata['nvidia_smi_error']=str(exc)
    write_json(run_dir/'metadata.json',metadata)
    rows,blocks,parities = [],[],[]
    try:
        with tempfile.TemporaryDirectory(prefix='edge_io_') as folder:
            tmp=Path(folder); np.save(tmp/'input.npy',tensor,allow_pickle=False)
            env=dict(os.environ,OMP_NUM_THREADS=str(a.threads),MKL_NUM_THREADS=str(a.threads))
            for r in range(1,a.rounds+1):
                predictions={}
                for position,mode in enumerate(mode_order(r),1):
                    prefix=tmp/f'r{r}_{mode}'
                    print(f'Round {r}/{a.rounds}: CUDA / {mode}',flush=True)
                    subprocess.run([sys.executable,'-m','scripts._io_binding_worker','--mode',mode,
                        '--model',str(model),'--tensor',str(tmp/'input.npy'),'--output',str(prefix),'--profile-dir',str(artifacts),
                        '--threads',str(a.threads),'--warmup',str(a.warmup),'--iterations',str(a.iterations)],check=True,env=env)
                    predictions[mode]=np.load(prefix.with_suffix('.npy'),allow_pickle=False)
                    b=json.loads(prefix.with_suffix('.json').read_text(encoding='utf-8'))
                    if len(b['samples_ms'])!=a.iterations: raise ValueError('Incomplete block')
                    blocks.append({'mode':mode,'round':r,'position':position,**summarize(b['samples_ms'],b['wall_ms'])})
                    rows.extend({'mode':mode,'round':r,'position':position,'iteration':i,'latency_ms':ms} for i,ms in enumerate(b['samples_ms'],1))
                    record={k:v for k,v in b.items() if k not in ('samples_ms','wall_ms')}
                    metadata['runs'].append({'round':r,'mode':mode,**record})
                    write_json(run_dir/'metadata.json',metadata)
                for mode in MODES:
                    if mode=='session_run': continue
                    result=check_parity(predictions['session_run'],predictions[mode],transform,settings)
                    parities.append({'round':r,'reference':'session_run','mode':mode,**result})
                write_json(run_dir/'io_parity.json',parities)
                if not all(x['passed'] for x in parities):
                    raise RuntimeError('Parity failed or both outputs empty; inspect io_parity.json')
        summary=[]
        for mode in MODES:
            s=summarize([x['latency_ms'] for x in rows if x['mode']==mode],sum(x['wall_ms'] for x in blocks if x['mode']==mode))
            summary.append({'mode':mode,**s})
        for s in summary:
            s['latency_ratio_vs_session_run']=summary[0]['mean_ms']/s['mean_ms']
            s['h2d_per_iteration'],s['d2h_per_iteration']=MODES[s['mode']]
            s['same_host_io_scope']=all(MODES[s['mode']])
            print(f"{s['mode']}: {s['mean_ms']:.3f} ms; ratio {s['latency_ratio_vs_session_run']:.3f}x")
        write_csv(run_dir/'summary.csv',summary); write_json(run_dir/'summary.json',summary)
        write_csv(run_dir/'latencies.csv',rows); write_csv(run_dir/'rounds.csv',blocks)
        metadata['status']='passed'
    except Exception as exc:
        metadata['status']='failed'; metadata['error']=str(exc)
        if rows: write_csv(run_dir/'partial_latencies.csv',rows)
        raise
    finally:
        write_json(run_dir/'metadata.json',metadata); print('Results:',run_dir)

if __name__=='__main__':
    main()
