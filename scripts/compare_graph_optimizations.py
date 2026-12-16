"""Compare graph optimization levels on one fixed device (CPU or CUDA)."""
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
from scripts._graph_worker import LEVELS, graph_stats


def level_order(round_number):
    # Balanced Latin square: each level occurs once per position and each ordered pair
    # of adjacent levels occurs once in a complete four-round cycle.
    if round_number < 1:
        raise ValueError('Rounds start at one')
    names = list(LEVELS)
    return [names[(i+round_number-1)%4] for i in (0,1,3,2)]


def check_parity(reference, actual, transform, settings):
    raw = compare_raw(reference,actual)
    final = compare_detections(postprocess(reference,transform,**settings),
                               postprocess(actual,transform,**settings),min_iou=.99,score_atol=1e-4)
    final['unmatched_reference'] = final.pop('unmatched_pytorch')
    final['unmatched_actual'] = final.pop('unmatched_onnxruntime')
    for match in final['matches']:
        match['reference_index'] = match.pop('pytorch_index')
        match['actual_index'] = match.pop('onnxruntime_index')
    return {'raw_parity': raw,'detection_parity': final,
            'passed': raw['passed'] and final['passed'] and not final['both_empty']}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device', choices=('cpu','cuda'), required=True)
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
    run_dir = a.output_dir.resolve()/datetime.now(timezone.utc).strftime(f'graph_{a.device}_%Y%m%dT%H%M%S_%fZ')
    run_dir.mkdir(parents=True,exist_ok=False)
    artifacts = run_dir/'graphs_and_profiles'; artifacts.mkdir()
    settings = {'confidence':a.confidence,'iou_threshold':a.iou,'max_det':300}
    metadata = {'status':'in_progress','device':a.device,'python':sys.version,'platform':platform.platform(),
        'processor':platform.processor(),'logical_cpu_count':os.cpu_count(),
        'versions':{d.metadata['Name']:d.version for d in distributions() if d.metadata['Name'].lower().startswith(('onnx','numpy','pillow','nvidia-'))},
        'model_sha256':sha256(model),'image_sha256':sha256(image),'tensor_sha256':hashlib.sha256(tensor.tobytes()).hexdigest(),
        'input_shape':list(tensor.shape),'dtype':str(tensor.dtype),'transform':asdict(transform),'threads':a.threads,
        'warmup_per_block':a.warmup,'iterations_per_block':a.iterations,'rounds':a.rounds,'levels':LEVELS,
        'order':[level_order(r) for r in range(1,a.rounds+1)],'postprocessing':settings,
        'execution_mode':'ORT_SEQUENTIAL','inter_op_threads':1,
        'scope':'Sequential CPU NumPy input/output FP32 raw inference; CUDA includes H2D/D2H; excludes setup, graph serialization, profiling, warmup, preprocessing, NMS and HTTP',
        'original_graph':graph_stats(model),'runs':[]}
    try:
        smi = subprocess.run(['nvidia-smi'],capture_output=True,text=True,timeout=15,check=False)
        metadata['nvidia_smi'] = smi.stdout if smi.returncode==0 else smi.stderr
    except (OSError,subprocess.SubprocessError) as exc:
        metadata['nvidia_smi_error']=str(exc)
    write_json(run_dir/'metadata.json',metadata)
    rows,blocks,parities,graphs = [],[],[],[]
    try:
        with tempfile.TemporaryDirectory(prefix='edge_graph_') as folder:
            tmp=Path(folder); np.save(tmp/'input.npy',tensor,allow_pickle=False)
            env=dict(os.environ,OMP_NUM_THREADS=str(a.threads),MKL_NUM_THREADS=str(a.threads))
            for r in range(1,a.rounds+1):
                predictions={}
                for position,level in enumerate(level_order(r),1):
                    prefix=tmp/f'r{r}_{level}'
                    print(f'Round {r}/{a.rounds}: {a.device} / {level}',flush=True)
                    subprocess.run([sys.executable,'-m','scripts._graph_worker','--device',a.device,'--level',level,
                        '--model',str(model),'--tensor',str(tmp/'input.npy'),'--output',str(prefix),'--artifact-dir',str(artifacts),
                        '--threads',str(a.threads),'--warmup',str(a.warmup),'--iterations',str(a.iterations)],check=True,env=env)
                    predictions[level]=np.load(prefix.with_suffix('.npy'),allow_pickle=False)
                    b=json.loads(prefix.with_suffix('.json').read_text(encoding='utf-8'))
                    if len(b['samples_ms'])!=a.iterations: raise ValueError('Incomplete block')
                    blocks.append({'level':level,'round':r,'position':position,**summarize(b['samples_ms'],b['wall_ms'])})
                    rows.extend({'level':level,'round':r,'position':position,'iteration':i,'latency_ms':ms} for i,ms in enumerate(b['samples_ms'],1))
                    record={k:v for k,v in b.items() if k not in ('samples_ms','wall_ms','graph')}
                    metadata['runs'].append({'round':r,'level':level,**record})
                    graphs.append({'round':r,'level':level,**b['graph'],'profile_node_events':b['profile_node_events']})
                    write_json(run_dir/'metadata.json',metadata); write_json(run_dir/'graph_stats.json',{'original':metadata['original_graph'],'runs':graphs})
                for level in LEVELS:
                    if level=='disabled': continue
                    result=check_parity(predictions['disabled'],predictions[level],transform,settings)
                    parities.append({'round':r,'reference':'disabled','level':level,**result})
                write_json(run_dir/'graph_parity.json',parities)
                if not all(x['passed'] for x in parities):
                    raise RuntimeError('Parity failed or both outputs empty; inspect graph_parity.json')
        summary=[]
        for level in LEVELS:
            s=summarize([x['latency_ms'] for x in rows if x['level']==level],sum(x['wall_ms'] for x in blocks if x['level']==level))
            summary.append({'level':level,**s})
        for s in summary:
            s['speedup_vs_disabled']=summary[0]['mean_ms']/s['mean_ms']
            print(f"{s['level']}: {s['mean_ms']:.3f} ms; {s['speedup_vs_disabled']:.3f}x")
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
