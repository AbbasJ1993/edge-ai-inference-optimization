"""Real ORT CPU integration using a tiny synthetic ONNX graph, not YOLO.

Requires onnx and onnxruntime (CPU). No download, no model weights, no GPU.
The graph reads the first input pixel and broadcasts it to the static raw
output shape. This validates transport/lifecycle, not detection accuracy.
"""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from edge_ai.backend_adapters import create_backend
from edge_ai.contracts import INPUT_SHAPE, OUTPUT_SHAPE
from edge_ai.exceptions import BackendClosedError, InvalidInputError
from scripts.smoke_test_managed_backend import exercise


def build_fixture(path):
    import onnx
    from onnx import TensorProto, helper

    initializers = [helper.make_tensor('index', TensorProto.INT64, [1], [0]),
                    helper.make_tensor('reshape_shape', TensorProto.INT64, [3], [1, 1, 1]),
                    helper.make_tensor('output_shape', TensorProto.INT64, [3], OUTPUT_SHAPE)]
    graph = helper.make_graph([
        helper.make_node('Flatten', ['images'], ['flat'], axis=1),
        helper.make_node('Gather', ['flat', 'index'], ['pixel'], axis=1),
        helper.make_node('Reshape', ['pixel', 'reshape_shape'], ['scalar3']),
        helper.make_node('Expand', ['scalar3', 'output_shape'], ['output0']),
    ], 'host_contract_fixture',
        [helper.make_tensor_value_info('images', TensorProto.FLOAT, INPUT_SHAPE)],
        [helper.make_tensor_value_info('output0', TensorProto.FLOAT, OUTPUT_SHAPE)],
        initializer=initializers)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 13)], ir_version=8)
    onnx.checker.check_model(model)
    onnx.save(model, str(path))


def main():
    import onnxruntime as ort
    with TemporaryDirectory() as tmp:
        path = Path(tmp)/'fixture.onnx'
        build_fixture(path)
        tensor = np.zeros(INPUT_SHAPE, dtype=np.float32)
        tensor[..., 0] = 0.25
        tensor[..., -1] = 0.75
        with create_backend('ort_cpu', path, threads=2) as backend:
            result = exercise(backend, tensor)
            if not np.all(backend.predict(tensor) == np.float32(0.25)):
                raise AssertionError('Fixture output differs from analytic expectation')
            flipped = np.ascontiguousarray(tensor[..., ::-1])
            if not np.all(backend.predict(flipped) == np.float32(0.75)):
                raise AssertionError('Changed fixture output is incorrect')
            try:
                backend.predict(tensor.astype(np.float64))
            except InvalidInputError:
                pass
            else:
                raise AssertionError('Invalid input accepted')
        try:
            backend.predict(tensor)
        except BackendClosedError:
            pass
        else:
            raise AssertionError('Closed backend accepted inference')
    result.update(status='passed', backend='ort_cpu', fixture='synthetic_onnx',
                  ort_version=ort.__version__, analytic_output_verified=True,
                  invalid_input_rejected=True, close_verified=True,
                  scope='Synthetic static host contract; not YOLO numerical accuracy')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
