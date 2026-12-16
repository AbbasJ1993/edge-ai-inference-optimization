"""One fresh ORT session per graph level and round."""
import argparse
from collections import Counter
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from edge_ai.benchmarking import measure
from edge_ai.raw_backends import validate_raw_output
from scripts.smoke_test_cuda import provider_counts

LEVELS = {'disabled': 'ORT_DISABLE_ALL', 'basic': 'ORT_ENABLE_BASIC',
          'extended': 'ORT_ENABLE_EXTENDED', 'all': 'ORT_ENABLE_ALL'}


def graph_stats(path):
    import onnx
    graph = onnx.load(str(path), load_external_data=False).graph
    counts = Counter(f'{n.domain or "ai.onnx"}::{n.op_type}' for n in graph.node)
    return {'node_count': len(graph.node), 'operators': dict(sorted(counts.items()))}


def verify_events(device, counts):
    expected = 'CUDAExecutionProvider' if device == 'cuda' else 'CPUExecutionProvider'
    if counts.get(expected, 0) <= 0:
        raise RuntimeError(f'No {expected} node events: {counts}')
    allowed = {'CPUExecutionProvider', 'CUDAExecutionProvider'} if device == 'cuda' else {'CPUExecutionProvider'}
    if any(n > 0 and p not in allowed for p, n in counts.items()):
        raise RuntimeError(f'Unexpected provider events: {counts}')


class GraphBackend:
    def __init__(self, model, device, level, threads, profile, optimized):
        import onnxruntime as ort
        expected = 'CUDAExecutionProvider' if device == 'cuda' else 'CPUExecutionProvider'
        if expected not in ort.get_available_providers():
            raise RuntimeError(f'{expected} unavailable')
        providers = ['CPUExecutionProvider']
        if device == 'cuda':
            ort.preload_dlls(directory='')
            providers.insert(0, ('CUDAExecutionProvider', {'device_id': 0, 'use_tf32': 0}))
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.graph_optimization_level = getattr(ort.GraphOptimizationLevel, LEVELS[level])
        options.enable_profiling = True
        options.profile_file_prefix = str(profile)
        options.optimized_model_filepath = str(optimized)
        start = perf_counter()
        self.session = ort.InferenceSession(str(model), sess_options=options, providers=providers)
        self.setup_ms = (perf_counter()-start)*1000
        self.session.disable_fallback()
        if self.session.get_providers()[0] != expected:
            raise RuntimeError('Unexpected primary provider')
        self.cuda_options = self.session.get_provider_options().get('CUDAExecutionProvider')
        if device == 'cuda' and (not self.cuda_options or self.cuda_options.get('use_tf32') != '0'):
            raise RuntimeError('Cannot confirm TF32 disabled')
        ins, outs = self.session.get_inputs(), self.session.get_outputs()
        if (len(ins) != 1 or len(outs) != 1 or ins[0].shape != [1,3,640,640]
                or outs[0].shape != [1,84,8400] or ins[0].type != 'tensor(float)'
                or outs[0].type != 'tensor(float)'):
            raise ValueError('Unexpected model contract')
        self.input_name, self.output_name = ins[0].name, outs[0].name

    def predict(self, tensor):
        return self.session.run([self.output_name], {self.input_name: tensor})[0]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device', choices=('cpu','cuda'), required=True)
    p.add_argument('--level', choices=LEVELS, required=True)
    for key in ('model','tensor','output','artifact-dir'):
        p.add_argument('--'+key, type=Path, required=True)
    for key in ('threads','warmup','iterations'):
        p.add_argument('--'+key, type=int, required=True)
    a = p.parse_args()
    if min(a.threads,a.iterations)<1 or a.warmup<0:
        p.error('Invalid timing settings')
    tensor = np.load(a.tensor, allow_pickle=False)
    if tensor.shape != (1,3,640,640) or tensor.dtype != np.float32 or not tensor.flags.c_contiguous:
        raise ValueError('Invalid input contract')
    optimized = a.artifact_dir / (a.output.name + '.onnx')
    backend = GraphBackend(a.model,a.device,a.level,a.threads,a.artifact_dir / (a.output.name+'_profile'),optimized)
    try:
        prediction = backend.predict(tensor)
        validate_raw_output(prediction)
    finally:
        profile = Path(backend.session.end_profiling())
    counts = dict(provider_counts(json.loads(profile.read_text(encoding='utf-8'))))
    verify_events(a.device, counts)
    np.save(a.output.with_suffix('.npy'),prediction,allow_pickle=False)
    del prediction
    stats = graph_stats(optimized)
    samples, wall = measure(backend,tensor,a.warmup,a.iterations)
    a.output.with_suffix('.json').write_text(json.dumps({
        'samples_ms': samples, 'wall_ms': wall, 'setup_with_export_ms': backend.setup_ms,
        'active_providers': backend.session.get_providers(), 'cuda_provider_options': backend.cuda_options,
        'profile_node_events': counts, 'graph': stats, 'optimized_model': optimized.name,
        'profile_file': profile.name}, allow_nan=False),encoding='utf-8')

if __name__ == '__main__':
    main()
