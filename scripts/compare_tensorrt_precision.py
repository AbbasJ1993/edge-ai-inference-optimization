"""Compare existing TensorRT FP32 and mixed FP16/FP32 engines, matched I/O scopes.

Uses the validated stage 3.6.2 worker for both engines (both have FP32 I/O).
Strict FP32 tolerances are diagnostic across precisions, mandatory within one
precision. Cross-precision detection acceptance is fixed by stage 3.6.3.
"""
import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import os
import platform
import subprocess
import sys
import tempfile
import numpy as np
from scripts.smoke_test_tensorrt import INPUT_SHAPE, OUTPUT_SHAPE, validate_tensor, sha256
from scripts.smoke_test_tensorrt_mixed import (MIN_IOU, SCORE_ATOL, SETTINGS,
    require_fields, detection_gate, error_stats)

MODES = ('fp32_host', 'mixed_host', 'fp32_resident', 'mixed_resident')


def order(round_number):
    if round_number < 1:
        raise ValueError('Rounds start at 1')
    return [MODES[(i+round_number-1)%4] for i in (0,1,3,2)]


def verify_reports(fp, mixed, conv, model, converted_model, image, tensor, fp_engine, mixed_engine):
    """Verify all report links before any trusted local engine is deserialized."""
    validate_tensor(tensor, INPUT_SHAPE)
    common = {'status':'passed', 'tf32_enabled':False, 'device_id':0,
        'image_sha256':sha256(image), 'tensor_sha256':hashlib.sha256(tensor.tobytes()).hexdigest(),
        'input_shape':list(INPUT_SHAPE), 'output_shape':list(OUTPUT_SHAPE), 'output_dtype':'float32'}
    original_hash, converted_hash = sha256(model), sha256(converted_model)
    fp_hash, mixed_hash = sha256(fp_engine), sha256(mixed_engine)
    require_fields(fp, {**common, 'precision':'FP32 network', 'model_sha256':original_hash,
        'engine_sha256':fp_hash, 'engine_bytes':fp_engine.stat().st_size})
    require_fields(conv, {'status':'passed', 'keep_io_types':True,
        'source_model_sha256':original_hash, 'source_model_bytes':model.stat().st_size,
        'mixed_model_sha256':converted_hash, 'mixed_model_bytes':converted_model.stat().st_size})
    require_fields(mixed, {**common, 'precision':'explicit mixed FP16/FP32 network; FP32 I/O',
        'source_model_sha256':original_hash, 'mixed_model_sha256':converted_hash,
        'fp32_engine_sha256':fp_hash, 'fp32_engine_bytes':fp_engine.stat().st_size,
        'engine_sha256':mixed_hash, 'engine_bytes':mixed_engine.stat().st_size,
        'tensorrt_version':fp['tensorrt_version'], 'workspace_mib':fp['workspace_mib'],
        'execution_passed':True, 'postprocessing':SETTINGS,
        'detection_acceptance':{'min_iou':MIN_IOU,'score_atol':SCORE_ATOL}})
    if not str(fp['tensorrt_version']).startswith('11.'):
        raise ValueError('TensorRT 11 required')
    if not isinstance(fp['workspace_mib'], int) or fp['workspace_mib'] < 1:
        raise ValueError('Invalid workspace')
    if not detection_gate(mixed['detection_parity']):
        raise ValueError('Mixed smoke detection gate did not pass')
    if fp_hash == mixed_hash or original_hash == converted_hash:
        raise ValueError('Expected distinct models and engines')


def verify_block(block, iterations, version, scope):
    require_fields(block, {'tensorrt_version':version,'stable_buffer_addresses':True,
        'changed_input_changes_output':True,'restore_parity':True,'last_output_parity':True,
        'host_output_reused':scope=='host'})
    samples = np.asarray(block['samples_ms'],dtype=np.float64)
    wall = float(block['wall_ms'])
    if (samples.shape != (iterations,) or not np.isfinite(samples).all()
            or (samples<=0).any() or not np.isfinite(wall) or wall<=0):
        raise ValueError('Invalid timing block')


def candidate_diagnostics(reference, actual, threshold=0.5):
    """Localize the worst raw box error; high-score candidates before NMS.

    This is not a detection gate, mAP, or a dataset-level accuracy measure.
    Raw coordinates are xywh in the 640x640 model input space.
    """
    validate_tensor(reference, OUTPUT_SHAPE)
    validate_tensor(actual, OUTPUT_SHAPE)
    r,a = reference[0], actual[0]
    box_error = np.abs(a[:4].astype(np.float64)-r[:4].astype(np.float64))
    rscore, ascore = r[4:].max(axis=0), a[4:].max(axis=0)
    rh, ah = rscore>threshold, ascore>threshold
    component, candidate = np.unravel_index(box_error.argmax(),box_error.shape)
    union = rh | ah
    section = box_error[:,union]
    return {'confidence_threshold':threshold, 'reference_above_threshold':int(rh.sum()),
        'actual_above_threshold':int(ah.sum()), 'union_above_threshold':int(union.sum()),
        'threshold_crossings':int(np.count_nonzero(rh!=ah)),
        'high_score_union_max_box_error':float(section.max()) if section.size else None,
        'high_score_union_mean_box_error':float(section.mean()) if section.size else None,
        'worst_raw_box_component':('center_x','center_y','width','height')[component],
        'worst_raw_candidate_index':int(candidate),
        'worst_raw_box_error':float(box_error[component,candidate]),
        'worst_raw_candidate_reference_score':float(rscore[candidate]),
        'worst_raw_candidate_actual_score':float(ascore[candidate]),
        'worst_raw_candidate_reference_xywh':r[:4,candidate].tolist(),
        'worst_raw_candidate_actual_xywh':a[:4,candidate].tolist()}


def pair_passes(raw, matched, cross_precision):
    return bool(detection_gate(matched) and (cross_precision or raw['passed']))


def compare_pair(reference, actual, transform, cross_precision):
    from edge_ai.benchmarking import compare_raw
    from edge_ai.detection_parity import compare_detections
    from edge_ai.postprocessing import postprocess
    raw = compare_raw(reference,actual)
    matched = compare_detections(postprocess(reference,transform,**SETTINGS),
                                 postprocess(actual,transform,**SETTINGS),
                                 min_iou=MIN_IOU,score_atol=SCORE_ATOL if cross_precision else 1e-4)
    matched['unmatched_reference'] = matched.pop('unmatched_pytorch')
    matched['unmatched_actual'] = matched.pop('unmatched_onnxruntime')
    for match in matched['matches']:
        match['reference_index'] = match.pop('pytorch_index')
        match['actual_index'] = match.pop('onnxruntime_index')
    return {'fp32_tolerance_diagnostic':raw, 'raw_errors':error_stats(reference,actual),
            'candidate_diagnostics':candidate_diagnostics(reference,actual,SETTINGS['confidence']),
            'detection_parity':matched,'raw_tolerance_required':not cross_precision,
            'passed':pair_passes(raw, matched, cross_precision)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--smoke-dir',type=Path,required=True,help='Successful FP32 smoke directory')
    p.add_argument('--mixed-dir',type=Path,required=True,help='Mixed ONNX conversion directory')
    p.add_argument('--mixed-smoke-dir',type=Path,required=True,help='Successful mixed TensorRT smoke directory')
    p.add_argument('--onnx',type=Path,default=Path('weights/yolo11n.onnx'))
    p.add_argument('--image',type=Path,default=Path('test_data/ai_generated_car.jpg'))
    p.add_argument('--output-dir',type=Path,default=Path('benchmark_results'))
    for k,v in [('warmup',20),('iterations',100),('rounds',4)]:
        p.add_argument('--'+k,type=int,default=v)
    a=p.parse_args()
    if min(a.iterations,a.rounds)<1 or a.warmup<0:
        p.error('Invalid timing settings')
    from PIL import Image
    from edge_ai.preprocessing import letterbox_tensor_with_transform
    from edge_ai.benchmarking import compare_raw, summarize
    from scripts.compare_cpu import write_csv, write_json
    import tensorrt as trt
    model,image = a.onnx.resolve(),a.image.resolve()
    fp_engine = a.smoke_dir.resolve()/'yolo11n_fp32.engine'
    mixed_engine = a.mixed_smoke_dir.resolve()/'yolo11n_mixed.engine'
    converted = a.mixed_dir.resolve()/'yolo11n_mixed.onnx'
    fp_path = fp_engine.parent/'tensorrt_smoke.json'
    mixed_path = mixed_engine.parent/'tensorrt_mixed_smoke.json'
    conv_path = converted.parent/'conversion.json'
    for path in (model,image,fp_engine,mixed_engine,converted,fp_path,mixed_path,conv_path):
        if not path.is_file(): p.error(f'Missing file: {path}')
    fp,mixed,conv = [json.loads(path.read_text(encoding='utf-8')) for path in (fp_path,mixed_path,conv_path)]
    with Image.open(image) as source:
        tensor,transform=letterbox_tensor_with_transform(source)
    verify_reports(fp,mixed,conv,model,converted,image,tensor,fp_engine,mixed_engine)
    if trt.__version__ != fp['tensorrt_version']:
        raise RuntimeError('TensorRT version differs from engine build report')
    out=a.output_dir.resolve()/datetime.now(timezone.utc).strftime('trt_precision_%Y%m%dT%H%M%S_%fZ')
    out.mkdir(parents=True,exist_ok=False)
    metadata={'status':'in_progress','platform':platform.platform(),'python':sys.version,
        'fp32_smoke':fp,'mixed_smoke':mixed,'conversion':conv,
        'fp32_engine_path':str(fp_engine),'mixed_engine_path':str(mixed_engine),
        'warmup_per_block':a.warmup,'iterations_per_block':a.iterations,'rounds':a.rounds,
        'order':[order(r) for r in range(1,a.rounds+1)],'transform':asdict(transform),
        'postprocessing':SETTINGS,'mixed_detection_acceptance':{'min_iou':MIN_IOU,'score_atol':SCORE_ATOL},
        'scope':'Sequential synchronized native TensorRT; FP32 I/O in both engines; host includes H2D and D2H with reusable pageable host output; resident uses preloaded fixed input and device output; no build, setup, warmup, profiling, preprocessing, NMS, HTTP or CUDA Graph in timing.',
        'runs':[]}
    try:
        smi=subprocess.run(['nvidia-smi'],capture_output=True,text=True,timeout=15,check=False)
        metadata['nvidia_smi']=smi.stdout if smi.returncode==0 else smi.stderr
    except (OSError,subprocess.SubprocessError) as exc:
        metadata['nvidia_smi_error']=str(exc)
    write_json(out/'metadata.json',metadata)
    rows,blocks,parity=[],[],[]
    engines={'fp32':(fp_engine,fp),'mixed':(mixed_engine,mixed)}
    try:
        with tempfile.TemporaryDirectory(prefix='edge_trt_precision_') as folder:
            tmp=Path(folder); np.save(tmp/'input.npy',tensor,allow_pickle=False)
            env=dict(os.environ); env.pop('PYTHONHOME',None); env.pop('PYTHONPATH',None)
            for r in range(1,a.rounds+1):
                preds={}; changed={}
                for pos,mode in enumerate(order(r),1):
                    precision,scope=mode.split('_'); engine,report=engines[precision]
                    prefix=tmp/f'r{r}_{mode}'
                    # The prior worker requires FP32 I/O, not FP32 internal tensor types.
                    cmd=[sys.executable,'-m','scripts._trt_fp32_worker','--mode',scope,
                        '--engine',str(engine),'--version',report['tensorrt_version'],
                        '--engine-sha256',report['engine_sha256'],'--tensor',str(tmp/'input.npy'),
                        '--output',str(prefix),'--warmup',str(a.warmup),'--iterations',str(a.iterations)]
                    print(f'Round {r}/{a.rounds}: {mode}',flush=True)
                    subprocess.run(cmd,check=True,env=env)
                    b=json.loads(prefix.with_suffix('.json').read_text(encoding='utf-8'))
                    verify_block(b,a.iterations,report['tensorrt_version'],scope)
                    if b['engine_layers'] != report['engine_layers']:
                        raise RuntimeError('Unexpected engine layer count')
                    preds[mode]=np.load(prefix.with_suffix('.npy'),allow_pickle=False)
                    changed[mode]=np.load(prefix.with_name(prefix.name+'_changed.npy'),allow_pickle=False)
                    for y in (preds[mode],changed[mode]): validate_tensor(y,OUTPUT_SHAPE)
                    blocks.append({'mode':mode,'round':r,'position':pos,**summarize(b['samples_ms'],b['wall_ms'])})
                    rows.extend({'mode':mode,'round':r,'position':pos,'iteration':i,'latency_ms':ms}
                                for i,ms in enumerate(b['samples_ms'],1))
                    metadata['runs'].append({'round':r,'mode':mode,'engine_sha256':report['engine_sha256'],
                        **{k:v for k,v in b.items() if k not in ('samples_ms','wall_ms')}})
                    write_json(out/'metadata.json',metadata)
                for ref,actual,cross in [('fp32_host','mixed_host',True),('fp32_resident','mixed_resident',True),
                        ('fp32_host','fp32_resident',False),('mixed_host','mixed_resident',False)]:
                    parity.append({'round':r,'reference':ref,'actual':actual,**compare_pair(preds[ref],preds[actual],transform,cross)})
                # Changed input must agree across scopes within each precision; no detection gate for synthetic alternate.
                for precision in engines:
                    ref,actual=f'{precision}_host',f'{precision}_resident'
                    raw=compare_raw(changed[ref],changed[actual])
                    parity.append({'round':r,'reference':ref+'_changed','actual':actual+'_changed',
                        'fp32_tolerance_diagnostic':raw,'raw_tolerance_required':True,'passed':raw['passed']})
                write_json(out/'precision_parity.json',parity)
                if not all(x['passed'] for x in parity):
                    for mode,y in preds.items(): np.save(out/f'failed_r{r}_{mode}.npy',y,allow_pickle=False)
                    for mode,y in changed.items(): np.save(out/f'failed_r{r}_{mode}_changed.npy',y,allow_pickle=False)
                    raise RuntimeError('Precision or scope gate failed; no speedup summary')
        summary=[]
        for mode in MODES:
            precision,scope=mode.split('_'); _,report=engines[precision]
            stats=summarize([x['latency_ms'] for x in rows if x['mode']==mode],
                            sum(x['wall_ms'] for x in blocks if x['mode']==mode))
            summary.append({'mode':mode,'precision':precision,'scope':scope,'engine_bytes':report['engine_bytes'],**stats})
        baseline={x['scope']:x['mean_ms'] for x in summary if x['precision']=='fp32'}
        for x in summary:
            x['speedup_vs_fp32_same_scope']=baseline[x['scope']]/x['mean_ms']
            x['latency_reduction_percent_vs_fp32']=100*(1-x['mean_ms']/baseline[x['scope']])
            print(f"{x['mode']}: {x['mean_ms']:.3f} ms, {x['speedup_vs_fp32_same_scope']:.3f}x")
        write_csv(out/'latencies.csv',rows); write_csv(out/'rounds.csv',blocks)
        write_csv(out/'summary.csv',summary); write_json(out/'summary.json',summary)
        metadata['status']='passed'
    except Exception as exc:
        metadata['status']='failed'; metadata['error']=str(exc)
        if rows: write_csv(out/'partial_latencies.csv',rows)
        raise
    finally:
        write_json(out/'metadata.json',metadata); print('Results:',out,flush=True)


if __name__=='__main__': main()
