"""One fresh CUDA session per I/O policy and round."""
import argparse
import json
from pathlib import Path
from time import perf_counter
import numpy as np
from edge_ai.io_binding import MODES, BoundRunner, validate_input
from edge_ai.cuda_backend import ONNXRuntimeCUDABackend
from edge_ai.raw_backends import validate_raw_output
from edge_ai.benchmarking import compare_raw
from scripts.smoke_test_cuda import provider_counts


def verify_events(counts):
    if counts.get('CUDAExecutionProvider', 0) <= 0 or any(
            v > 0 and k != 'CUDAExecutionProvider' for k,v in counts.items()):
        raise RuntimeError(f'Expected CUDA-only node events: {counts}')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode', choices=MODES, required=True)
    for key in ('model', 'tensor', 'output', 'profile-dir'):
        p.add_argument('--'+key,type=Path,required=True)
    for key in ('threads','warmup','iterations'):
        p.add_argument('--'+key,type=int,required=True)
    a=p.parse_args()
    if min(a.threads,a.iterations)<1 or a.warmup<0: p.error('Invalid timing settings')
    import onnxruntime as ort
    tensor=np.load(a.tensor,allow_pickle=False)
    validate_input(tensor)
    start=perf_counter()
    backend=ONNXRuntimeCUDABackend(a.model,a.threads,profile_prefix=a.profile_dir/(a.output.name+'_profile'))
    if backend.cuda_options.get('enable_cuda_graph') != '0':
        raise RuntimeError('CUDA Graph capture must be disabled')
    runner=None
    try:
        if a.mode!='session_run':
            runner=BoundRunner(backend,tensor,a.mode,ort)
        execute=backend.predict if runner is None else runner.execute
        setup_ms=(perf_counter()-start)*1000
        result=execute(tensor)
        first=runner.readback() if a.mode=='bound_resident_io' else result
        validate_raw_output(first)
    finally:
        profile=Path(backend.session.end_profiling())
    counts=dict(provider_counts(json.loads(profile.read_text(encoding='utf-8'))))
    verify_events(counts)
    refresh_passed=None
    ptrs=None
    if runner is not None:
        ptrs=runner.pointers()
        # Validate a changed frame against ordinary session.run outside timing.
        alternate=np.ascontiguousarray(1.0-tensor,dtype=np.float32)
        ref=backend.predict(alternate)
        validate_raw_output(ref)
        if np.array_equal(ref,first):
            raise RuntimeError('Changed-input check is not discriminating')
        if not MODES[a.mode][0]: runner.upload(alternate)
        changed=execute(alternate)
        if a.mode=='bound_resident_io': changed=runner.readback()
        validate_raw_output(changed)
        refresh_passed=bool(compare_raw(ref,changed)['passed'])
        if not refresh_passed: raise RuntimeError('Changed-input parity failed')
        # Restore original resident contents before warm-up.
        runner.upload(tensor)
        restored=execute(tensor)
        if a.mode=='bound_resident_io': restored=runner.readback()
        validate_raw_output(restored)
        if not compare_raw(first,restored)['passed']: raise RuntimeError('Restore parity failed')
    np.save(a.output.with_suffix('.npy'),first,allow_pickle=False)
    for _ in range(a.warmup): execute(tensor)
    samples=[]
    wall_start=perf_counter()
    for _ in range(a.iterations):
        t=perf_counter(); result=execute(tensor); samples.append((perf_counter()-t)*1000)
    wall_ms=(perf_counter()-wall_start)*1000
    final=runner.readback() if a.mode=='bound_resident_io' else result
    validate_raw_output(final)
    if not compare_raw(first,final)['passed']: raise RuntimeError('Last output parity failed')
    if runner is not None and runner.pointers()!=ptrs: raise RuntimeError('Buffer pointer changed')
    a.output.with_suffix('.json').write_text(json.dumps({
        'samples_ms':samples,'wall_ms':wall_ms,'setup_ms':setup_ms,
        'active_providers':backend.session.get_providers(),'cuda_provider_options':backend.cuda_options,
        'profile_node_events':counts,'profile_file':profile.name,
        'stable_buffer_addresses':True if runner is not None else None,
        'changed_input_parity':refresh_passed,'last_output_parity':True,
        'h2d_per_iteration':MODES[a.mode][0],'d2h_per_iteration':MODES[a.mode][1],
    },allow_nan=False),encoding='utf-8')

if __name__=='__main__': main()
