"""Run one isolated TensorRT FP32 benchmark block using an existing engine."""
import argparse
import json
from pathlib import Path
from time import perf_counter
from importlib.metadata import distributions
import numpy as np
from edge_ai.tensorrt_backend import TensorRTRunner
from edge_ai.benchmarking import compare_raw
from scripts.smoke_test_tensorrt import INPUT_SHAPE, OUTPUT_SHAPE, validate_tensor
from scripts.compare_cpu import sha256


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('engine','tensor','output'):
        p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--mode',choices=('host','resident'),required=True)
    p.add_argument('--version',required=True)
    p.add_argument('--engine-sha256',required=True)
    p.add_argument('--warmup',type=int,required=True)
    p.add_argument('--iterations',type=int,required=True)
    a=p.parse_args()
    if a.warmup<0 or a.iterations<1: p.error('Invalid iteration settings')
    import tensorrt as trt
    from cuda.bindings import runtime as cuda
    if trt.__version__ != a.version or sha256(a.engine)!=a.engine_sha256:
        raise RuntimeError('Engine or TensorRT version differs from smoke report')
    tensor=np.load(a.tensor,allow_pickle=False)
    validate_tensor(tensor,INPUT_SHAPE)
    t=perf_counter()
    with TensorRTRunner(trt,cuda,a.engine.read_bytes()) as runner:
        setup=(perf_counter()-t)*1000
        pointers=runner.pointers()
        def output_for(x):
            if a.mode=='resident': runner.upload(x)
            runner.execute(x,a.mode)
            y=runner.readback() if a.mode=='resident' else runner.output
            validate_tensor(y,OUTPUT_SHAPE)
            return y.copy()
        first=output_for(tensor)
        alternate=np.ascontiguousarray(1-tensor,dtype=np.float32)
        changed=output_for(alternate)
        if np.array_equal(first,changed): raise RuntimeError('Changed input did not change output')
        restored=output_for(tensor)
        if not compare_raw(first,restored)['passed']: raise RuntimeError('Restore parity failed')
        for _ in range(a.warmup): runner.execute(tensor,a.mode)
        samples=[]; wall=perf_counter()
        for _ in range(a.iterations):
            t=perf_counter(); runner.execute(tensor,a.mode); samples.append((perf_counter()-t)*1000)
        wall=(perf_counter()-wall)*1000
        last=runner.readback() if a.mode=='resident' else runner.output
        validate_tensor(last,OUTPUT_SHAPE)
        if not compare_raw(first,last)['passed']: raise RuntimeError('Last output parity failed')
        if runner.pointers()!=pointers: raise RuntimeError('GPU buffer addresses changed')
        np.save(a.output.with_suffix('.npy'),first,allow_pickle=False)
        np.save(a.output.with_name(a.output.name+'_changed.npy'),changed,allow_pickle=False)
        record={'samples_ms':samples,'wall_ms':wall,'setup_ms':setup,'engine_layers':runner.engine.num_layers,
            'stable_buffer_addresses':True,'changed_input_changes_output':True,'restore_parity':True,'last_output_parity':True,
            'host_output_reused':a.mode=='host','tensorrt_version':trt.__version__,
            'versions':{d.metadata['Name']:d.version for d in distributions() if d.metadata['Name'].lower().startswith(('tensorrt','cuda','numpy','nvidia'))}}
    a.output.with_suffix('.json').write_text(json.dumps(record,allow_nan=False),encoding='utf-8')

if __name__=='__main__': main()
