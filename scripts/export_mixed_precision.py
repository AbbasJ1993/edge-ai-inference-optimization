"""Convert the original YOLO ONNX to an explicit mixed FP16/FP32 candidate."""
import argparse
from collections import Counter
from datetime import datetime, timezone
from importlib.metadata import version
import json
from pathlib import Path
import warnings

from scripts.smoke_test_tensorrt import INPUT_SHAPE, OUTPUT_SHAPE, sha256

# Keep potentially sensitive operations and the converter's default exclusions in FP32.
EXTRA_FP32_OPS = ('Softmax', 'Exp', 'Log', 'Div', 'Pow', 'ReduceSum',
                  'ReduceMean', 'ReduceMax', 'ReduceMin', 'ReduceL2')
MIN_POSITIVE = 1e-7
MAX_FINITE = 1e4


def blocked_ops(default_ops):
    return sorted(set(default_ops) | set(EXTRA_FP32_OPS))


def check_io(model, onnx):
    if len(model.graph.input) != 1 or len(model.graph.output) != 1:
        raise ValueError('Expected one input and output')
    for value, expected in ((model.graph.input[0], INPUT_SHAPE),
                            (model.graph.output[0], OUTPUT_SHAPE)):
        tensor = value.type.tensor_type
        shape = tuple(d.dim_value for d in tensor.shape.dim)
        if tensor.elem_type != onnx.TensorProto.FLOAT or shape != expected:
            raise ValueError(f'Unexpected FP32 I/O contract: {value.name}, {shape}')


def graph_stats(model, onnx):
    graph = model.graph
    dtype = onnx.TensorProto.DataType.Name
    return {
        'nodes': len(graph.node),
        'operators': dict(Counter(n.op_type for n in graph.node)),
        'initializer_types': dict(Counter(dtype(t.data_type) for t in graph.initializer)),
        'value_info_types': dict(Counter(dtype(v.type.tensor_type.elem_type)
                                       for v in graph.value_info if v.type.HasField('tensor_type'))),
        'cast_targets': dict(Counter(dtype(a.i) for n in graph.node if n.op_type == 'Cast'
                                     for a in n.attribute if a.name == 'to')),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--onnx', type=Path, default=Path('weights/yolo11n.onnx'))
    p.add_argument('--output-dir', type=Path, default=Path('benchmark_results'))
    a = p.parse_args()
    if not a.onnx.is_file(): p.error(f'Missing source model: {a.onnx}')
    import onnx
    from onnxconverter_common import float16
    out = a.output_dir.resolve() / datetime.now(timezone.utc).strftime('mixed_model_%Y%m%dT%H%M%S_%fZ')
    out.mkdir(parents=True, exist_ok=False)
    report = {'status': 'in_progress', 'source_model_sha256': sha256(a.onnx),
              'source_model_bytes': a.onnx.stat().st_size, 'onnx_version': onnx.__version__,
              'converter_version': version('onnxconverter-common'), 'keep_io_types': True,
              'blocked_ops': blocked_ops(float16.DEFAULT_OP_BLOCK_LIST),
              'min_positive_val': MIN_POSITIVE, 'max_finite_val': MAX_FINITE}
    try:
        source = onnx.load(str(a.onnx))
        onnx.checker.check_model(source)
        check_io(source, onnx)
        report['source_graph'] = graph_stats(source, onnx)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            mixed = float16.convert_float_to_float16(
                source, keep_io_types=True, op_block_list=report['blocked_ops'],
                min_positive_val=MIN_POSITIVE, max_finite_val=MAX_FINITE)
        report['conversion_warnings'] = [str(w.message) for w in caught]
        check_io(mixed, onnx)
        onnx.checker.check_model(mixed, full_check=True)
        report['mixed_graph'] = graph_stats(mixed, onnx)
        if not report['mixed_graph']['initializer_types'].get('FLOAT16'):
            raise RuntimeError('No FP16 initializers found')
        if not report['mixed_graph']['cast_targets'].get('FLOAT16'):
            raise RuntimeError('No explicit FP16 casts found')
        target = out / 'yolo11n_mixed.onnx'
        onnx.save(mixed, str(target))
        report.update(status='passed', mixed_model_sha256=sha256(target),
                      mixed_model_bytes=target.stat().st_size)
        print('MIXED ONNX CONVERSION PASSED:', target, flush=True)
    except Exception as exc:
        report.update(status='failed', error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        (out/'conversion.json').write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')


if __name__ == '__main__':
    main()
