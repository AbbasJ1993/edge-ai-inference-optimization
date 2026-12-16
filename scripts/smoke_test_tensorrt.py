"""Build and execute the original static FP32 YOLO11n ONNX with TensorRT 11."""
import argparse
from datetime import datetime, timezone
import hashlib
from importlib.metadata import distributions
import json
from pathlib import Path
import platform
from time import perf_counter
import warnings

import numpy as np

# Compatibility exports for existing benchmark scripts.
from edge_ai.contracts import INPUT_SHAPE, OUTPUT_SHAPE, validate_tensor
from edge_ai.cuda_utils import checked


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_engine(trt, logger, model, workspace):
    builder = trt.Builder(logger)
    if builder is None:
        raise RuntimeError('TensorRT builder creation failed')
    network = builder.create_network()  # TensorRT 11: strongly typed by default
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(str(model)):
        errors = '\n'.join(str(parser.get_error(i)) for i in range(parser.num_errors))
        raise RuntimeError(f'ONNX parsing failed:\n{errors}')
    if network.num_inputs != 1 or network.num_outputs != 1:
        raise RuntimeError('Expected exactly one input and output')
    for value, shape in ((network.get_input(0), INPUT_SHAPE), (network.get_output(0), OUTPUT_SHAPE)):
        if tuple(value.shape) != shape or value.dtype != trt.float32:
            raise RuntimeError(f'Unexpected network tensor: {value.name}, {value.shape}, {value.dtype}')
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace)
    config.clear_flag(trt.BuilderFlag.TF32)
    if config.get_flag(trt.BuilderFlag.TF32):
        raise RuntimeError('TF32 must be disabled')
    start = perf_counter()
    plan = builder.build_serialized_network(network, config)
    elapsed = (perf_counter() - start) * 1000
    if plan is None:
        raise RuntimeError('TensorRT engine build failed')
    return bytes(plan), elapsed


def infer(trt, cuda, logger, plan, tensor):
    validate_tensor(tensor, INPUT_SHAPE)
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(plan)
    if engine is None or engine.num_io_tensors != 2:
        raise RuntimeError('Engine could not be loaded or has unexpected I/O count')
    names = [engine.get_tensor_name(i) for i in range(engine.num_io_tensors)]
    inputs = [n for n in names if engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT]
    outputs = [n for n in names if engine.get_tensor_mode(n) == trt.TensorIOMode.OUTPUT]
    if len(inputs) != 1 or len(outputs) != 1:
        raise RuntimeError('Expected one input and output')
    input_name, output_name = inputs[0], outputs[0]
    for name, shape in ((input_name, INPUT_SHAPE), (output_name, OUTPUT_SHAPE)):
        if (tuple(engine.get_tensor_shape(name)) != shape or engine.get_tensor_dtype(name) != trt.float32
                or engine.get_tensor_location(name) != trt.TensorLocation.DEVICE
                or engine.get_tensor_format(name) != trt.TensorFormat.LINEAR):
            raise RuntimeError(f'Unexpected engine I/O contract: {name}')
    context = engine.create_execution_context()
    if context is None:
        raise RuntimeError('Execution context creation failed')
    output = np.empty(OUTPUT_SHAPE, dtype=np.float32)
    d_input = d_output = stream = None
    try:
        d_input = checked(cuda.cudaMalloc(tensor.nbytes), 'cudaMalloc(input)')
        d_output = checked(cuda.cudaMalloc(output.nbytes), 'cudaMalloc(output)')
        stream = checked(cuda.cudaStreamCreate(), 'cudaStreamCreate')
        if not context.set_tensor_address(input_name, int(d_input)) or not context.set_tensor_address(output_name, int(d_output)):
            raise RuntimeError('Tensor address binding failed')
        start = perf_counter()
        checked(cuda.cudaMemcpyAsync(d_input, tensor.ctypes.data, tensor.nbytes,
                    cuda.cudaMemcpyKind.cudaMemcpyHostToDevice, stream), 'H2D')
        if not context.execute_async_v3(int(stream)):
            raise RuntimeError('TensorRT execution failed')
        checked(cuda.cudaMemcpyAsync(output.ctypes.data, d_output, output.nbytes,
                    cuda.cudaMemcpyKind.cudaMemcpyDeviceToHost, stream), 'D2H')
        checked(cuda.cudaStreamSynchronize(stream), 'cudaStreamSynchronize')
        elapsed = (perf_counter() - start) * 1000
        validate_tensor(output, OUTPUT_SHAPE)
        return output, elapsed, {'input_name': input_name, 'output_name': output_name, 'engine_layers': engine.num_layers}
    finally:
        # Attempt every cleanup even if an earlier cleanup reports an error.
        actions = []
        if stream is not None:
            actions.append((cuda.cudaStreamSynchronize, stream))
        if d_output is not None:
            actions.append((cuda.cudaFree, d_output))
        if d_input is not None:
            actions.append((cuda.cudaFree, d_input))
        if stream is not None:
            actions.append((cuda.cudaStreamDestroy, stream))
        for fn, arg in actions:
            try:
                checked(fn(arg), fn.__name__)
            except Exception as exc:
                warnings.warn(f'CUDA cleanup: {exc}', RuntimeWarning)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--onnx', type=Path, default=Path('weights/yolo11n.onnx'))
    p.add_argument('--image', type=Path, default=Path('test_data/ai_generated_car.jpg'))
    p.add_argument('--workspace-mib', type=int, default=1024)
    p.add_argument('--output-dir', type=Path, default=Path('benchmark_results'))
    a = p.parse_args()
    if a.workspace_mib < 1:
        p.error('Workspace must be positive')
    for path in (a.onnx, a.image):
        if not path.is_file():
            p.error(f'Missing file: {path}')
    import tensorrt as trt
    from cuda.bindings import runtime as cuda
    from PIL import Image
    from edge_ai.preprocessing import letterbox_tensor_with_transform
    if int(trt.__version__.split('.')[0]) != 11:
        raise RuntimeError('This smoke test targets TensorRT 11.x')
    checked(cuda.cudaSetDevice(0), 'cudaSetDevice')
    print('TensorRT:', trt.__version__, flush=True)
    with Image.open(a.image) as image:
        tensor, _ = letterbox_tensor_with_transform(image)
    validate_tensor(tensor, INPUT_SHAPE)
    logger = trt.Logger(trt.Logger.WARNING)
    print('Building FP32 engine (TF32 disabled)...', flush=True)
    plan, build_ms = build_engine(trt, logger, a.onnx.resolve(), a.workspace_mib * 1024**2)
    out = a.output_dir / datetime.now(timezone.utc).strftime('tensorrt_smoke_%Y%m%dT%H%M%S_%fZ')
    out.mkdir(parents=True, exist_ok=False)
    engine_file = out / 'yolo11n_fp32.engine'
    engine_file.write_bytes(plan)
    output, first_run_ms, info = infer(trt, cuda, logger, engine_file.read_bytes(), tensor)
    np.save(out / 'raw_output.npy', output, allow_pickle=False)
    report = {'status': 'passed', 'tensorrt_version': trt.__version__, 'platform': platform.platform(),
              'versions': {d.metadata['Name']: d.version for d in distributions() if d.metadata['Name'].lower().startswith(('tensorrt','cuda','nvidia','numpy','pillow'))},
              'model_sha256': sha256(a.onnx), 'image_sha256': sha256(a.image),
              'tensor_sha256': hashlib.sha256(tensor.tobytes()).hexdigest(),
              'engine_sha256': sha256(engine_file), 'engine_bytes': len(plan),
              'precision': 'FP32 network', 'tf32_enabled': False, 'device_id': 0,
              'workspace_mib': a.workspace_mib, 'build_ms': build_ms,
              'first_run_host_io_ms': first_run_ms, 'input_shape': list(tensor.shape),
              'output_shape': list(output.shape), 'output_dtype': str(output.dtype),
              'scope': 'Single synchronized run with H2D and D2H; not a benchmark; no parity or NMS', **info}
    (out / 'tensorrt_smoke.json').write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
    print(f'Build: {build_ms:.2f} ms; first run: {first_run_ms:.2f} ms (not a benchmark)')
    print('Output:', output.shape, output.dtype)
    print('TENSORRT SMOKE TEST PASSED:', out)


if __name__ == '__main__':
    main()
