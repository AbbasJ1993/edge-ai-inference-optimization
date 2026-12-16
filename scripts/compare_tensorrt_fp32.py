"""Compare native TensorRT FP32 and ORT CUDA with matched I/O scopes."""
import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import numpy as np
from PIL import Image
from edge_ai.preprocessing import letterbox_tensor_with_transform
from edge_ai.benchmarking import compare_raw, summarize
from scripts.compare_cpu import sha256, write_csv, write_json
from scripts.compare_graph_optimizations import check_parity

MODES = ('ort_host', 'trt_host', 'ort_resident', 'trt_resident')


def order(round_number):
    if round_number < 1: raise ValueError('Rounds start at 1')
    return [MODES[(i+round_number-1)%4] for i in (0,1,3,2)]


def verify_engine(report, engine, model, image, tensor):
    expected={'status':'passed','precision':'FP32 network','tf32_enabled':False,'device_id':0,
              'model_sha256':sha256(model),'image_sha256':sha256(image),
              'tensor_sha256':hashlib.sha256(tensor.tobytes()).hexdigest(),
              'engine_sha256':sha256(engine),'input_shape':[1,3,640,640],
              'output_shape':[1,84,8400],'output_dtype':'float32'}
    for key,value in expected.items():
        if report.get(key)!=value: raise ValueError(f'Smoke report mismatch: {key}')
    if report.get('engine_bytes')!=engine.stat().st_size: raise ValueError('Engine size mismatch')
    if not str(report.get('tensorrt_version','')).startswith('11.'):
        raise ValueError('Expected TensorRT 11 smoke report')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--trt-python',type=Path,required=True)
    p.add_argument('--smoke-dir',type=Path,required=True)
    p.add_argument('--onnx',type=Path,default=Path('weights/yolo11n.onnx'))
    p.add_argument('--image',type=Path,default=Path('test_data/ai_generated_car.jpg'))
    p.add_argument('--output-dir',type=Path,default=Path('benchmark_results'))
    for k,v in [('threads',4),('warmup',20),('iterations',100),('rounds',4)]: p.add_argument('--'+k,type=int,default=v)
    a=p.parse_args()
    if min(a.threads,a.iterations,a.rounds)<1 or a.warmup<0: p.error('Invalid timing settings')
    model,image,python=a.onnx.resolve(),a.image.resolve(),a.trt_python.resolve()
    smoke=a.smoke_dir.resolve(); engine=smoke/'yolo11n_fp32.engine'; report_path=smoke/'tensorrt_smoke.json'
    for path in (model,image,python,engine,report_path):
        if not path.is_file(): p.error(f'Missing file: {path}')
    with Image.open(image) as source: tensor,transform=letterbox_tensor_with_transform(source)
    report=json.loads(report_path.read_text(encoding='utf-8')); verify_engine(report,engine,model,image,tensor)
    out=a.output_dir.resolve()/datetime.now(timezone.utc).strftime('trt_fp32_%Y%m%dT%H%M%S_%fZ')
    out.mkdir(parents=True,exist_ok=False); profiles=out/'profiles'; profiles.mkdir()
    settings={'confidence':.5,'iou_threshold':.45,'max_det':300}
    metadata={'status':'in_progress','platform':platform.platform(),'python':sys.version,'engine_build_report':report,
      'engine_path':str(engine),'ort_threads':a.threads,'warmup_per_block':a.warmup,'iterations_per_block':a.iterations,'rounds':a.rounds,
      'order':[order(r) for r in range(1,a.rounds+1)],'transform':asdict(transform),'postprocessing':settings,
      'scope':'Sequential synchronized FP32; host includes both H2D and D2H; resident excludes both; no setup, warmup, profiling, preprocessing, NMS or HTTP. TRT reuses pageable host output; ORT session.run returns NumPy output. No CUDA Graph.','runs':[]}
    from importlib.metadata import distributions
    metadata['ort_versions']={d.metadata['Name']:d.version for d in distributions() if d.metadata['Name'].lower().startswith(('onnx','numpy','pillow','nvidia'))}
    try:
        smi=subprocess.run(['nvidia-smi'],capture_output=True,text=True,timeout=15,check=False)
        metadata['nvidia_smi']=smi.stdout if smi.returncode==0 else smi.stderr
    except (OSError,subprocess.SubprocessError) as exc: metadata['nvidia_smi_error']=str(exc)
    write_json(out/'metadata.json',metadata)
    rows=[]; blocks=[]; parity=[]
    try:
        with tempfile.TemporaryDirectory(prefix='edge_trt_') as folder:
            tmp=Path(folder); np.save(tmp/'input.npy',tensor,allow_pickle=False)
            env=dict(os.environ,OMP_NUM_THREADS=str(a.threads),MKL_NUM_THREADS=str(a.threads))
            # Avoid leaking active venv identity to the explicitly selected interpreter.
            env.pop('VIRTUAL_ENV',None); env.pop('PYTHONHOME',None); env.pop('PYTHONPATH',None)
            for r in range(1,a.rounds+1):
                preds={}; changed={}
                for pos,mode in enumerate(order(r),1):
                    prefix=tmp/f'r{r}_{mode}'
                    common=['--tensor',str(tmp/'input.npy'),'--output',str(prefix),'--warmup',str(a.warmup),'--iterations',str(a.iterations)]
                    if mode.startswith('ort'):
                        cmd=[sys.executable,'-m','scripts._io_binding_worker','--mode','session_run' if mode=='ort_host' else 'bound_resident_io',
                             '--model',str(model),'--profile-dir',str(profiles),'--threads',str(a.threads),*common]
                    else:
                        cmd=[str(python),'-m','scripts._trt_fp32_worker','--mode','host' if mode=='trt_host' else 'resident',
                             '--engine',str(engine),'--version',report['tensorrt_version'],'--engine-sha256',report['engine_sha256'],*common]
                    print(f'Round {r}/{a.rounds}: {mode}',flush=True)
                    subprocess.run(cmd,check=True,env=env)
                    b=json.loads(prefix.with_suffix('.json').read_text(encoding='utf-8'))
                    if len(b['samples_ms'])!=a.iterations or not b.get('last_output_parity'): raise RuntimeError('Incomplete block')
                    preds[mode]=np.load(prefix.with_suffix('.npy'),allow_pickle=False)
                    if mode.startswith('trt'): changed[mode]=np.load(prefix.with_name(prefix.name+'_changed.npy'),allow_pickle=False)
                    blocks.append({'mode':mode,'round':r,'position':pos,**summarize(b['samples_ms'],b['wall_ms'])})
                    rows.extend({'mode':mode,'round':r,'position':pos,'iteration':i,'latency_ms':ms} for i,ms in enumerate(b['samples_ms'],1))
                    metadata['runs'].append({'round':r,'mode':mode,**{k:v for k,v in b.items() if k not in ('samples_ms','wall_ms')}})
                    write_json(out/'metadata.json',metadata)
                for ref,actual in [('ort_host','trt_host'),('ort_resident','trt_resident'),('ort_host','ort_resident'),('trt_host','trt_resident')]:
                    parity.append({'round':r,'reference':ref,'actual':actual,**check_parity(preds[ref],preds[actual],transform,settings)})
                alt=compare_raw(changed['trt_host'],changed['trt_resident'])
                parity.append({'round':r,'reference':'trt_host_changed','actual':'trt_resident_changed','raw_parity':alt,'passed':alt['passed']})
                write_json(out/'backend_parity.json',parity)
                if not all(x['passed'] for x in parity):
                    for mode,y in preds.items(): np.save(out/f'failed_r{r}_{mode}.npy',y,allow_pickle=False)
                    raise RuntimeError('Parity failed; inspect backend_parity.json (no speedup summary)')
        summary=[]
        for mode in MODES:
            stats=summarize([x['latency_ms'] for x in rows if x['mode']==mode],sum(x['wall_ms'] for x in blocks if x['mode']==mode))
            summary.append({'mode':mode,'scope':'host' if mode.endswith('host') else 'resident',**stats})
        baseline={x['scope']:x['mean_ms'] for x in summary if x['mode'].startswith('ort')}
        for x in summary:
            x['speedup_vs_ort_same_scope']=baseline[x['scope']]/x['mean_ms']
            print(f"{x['mode']}: {x['mean_ms']:.3f} ms, {x['speedup_vs_ort_same_scope']:.3f}x")
        write_csv(out/'latencies.csv',rows); write_csv(out/'rounds.csv',blocks)
        write_csv(out/'summary.csv',summary); write_json(out/'summary.json',summary)
        metadata['status']='passed'
    except Exception as exc:
        metadata['status']='failed'; metadata['error']=str(exc)
        if rows: write_csv(out/'partial_latencies.csv',rows)
        raise
    finally:
        write_json(out/'metadata.json',metadata); print('Results:',out)

if __name__=='__main__': main()
