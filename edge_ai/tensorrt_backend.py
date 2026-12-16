"""Sequential TensorRT 11 FP32 runner with reusable device and host buffers."""
from contextlib import ExitStack
import numpy as np
from edge_ai.contracts import INPUT_SHAPE, OUTPUT_SHAPE, validate_tensor
from edge_ai.cuda_utils import checked


class TensorRTRunner:
    """One execution context, one stream. Not thread-safe; host output is borrowed."""
    def __init__(self, trt, cuda, plan):
        self.cuda = cuda
        self.resources = ExitStack()
        self.closed = False
        self.logger = trt.Logger(trt.Logger.WARNING)
        checked(cuda.cudaSetDevice(0), 'cudaSetDevice')
        self.runtime = trt.Runtime(self.logger)
        self.engine = self.runtime.deserialize_cuda_engine(plan)
        if self.engine is None or self.engine.num_io_tensors != 2:
            raise RuntimeError('Invalid engine I/O count')
        names = [self.engine.get_tensor_name(i) for i in range(2)]
        inputs = [n for n in names if self.engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT]
        outputs = [n for n in names if self.engine.get_tensor_mode(n) == trt.TensorIOMode.OUTPUT]
        if len(inputs) != 1 or len(outputs) != 1:
            raise RuntimeError('Expected one input and output')
        self.input_name, self.output_name = inputs[0], outputs[0]
        for name, shape in ((self.input_name, INPUT_SHAPE), (self.output_name, OUTPUT_SHAPE)):
            if (tuple(self.engine.get_tensor_shape(name)) != shape
                    or self.engine.get_tensor_dtype(name) != trt.float32
                    or self.engine.get_tensor_location(name) != trt.TensorLocation.DEVICE
                    or self.engine.get_tensor_format(name) != trt.TensorFormat.LINEAR):
                raise RuntimeError(f'Unexpected engine I/O: {name}')
        self.context = self.engine.create_execution_context()
        if self.context is None:
            raise RuntimeError('Execution context creation failed')
        self.output = np.empty(OUTPUT_SHAPE, np.float32)
        try:
            self.d_input = checked(cuda.cudaMalloc(int(np.prod(INPUT_SHAPE))*4), 'cudaMalloc input')
            self.resources.callback(lambda: checked(cuda.cudaFree(self.d_input), 'cudaFree input'))
            self.d_output = checked(cuda.cudaMalloc(self.output.nbytes), 'cudaMalloc output')
            self.resources.callback(lambda: checked(cuda.cudaFree(self.d_output), 'cudaFree output'))
            self.stream = checked(cuda.cudaStreamCreate(), 'cudaStreamCreate')
            self.resources.callback(lambda: checked(cuda.cudaStreamDestroy(self.stream), 'cudaStreamDestroy'))
            self.resources.callback(self.sync)
            if not self.context.set_tensor_address(self.input_name, int(self.d_input)) or not self.context.set_tensor_address(self.output_name, int(self.d_output)):
                raise RuntimeError('Tensor address binding failed')
        except BaseException:
            self.close()
            raise

    def sync(self):
        checked(self.cuda.cudaStreamSynchronize(self.stream), 'cudaStreamSynchronize')

    def _upload(self, tensor):
        checked(self.cuda.cudaMemcpyAsync(self.d_input, tensor.ctypes.data, tensor.nbytes,
            self.cuda.cudaMemcpyKind.cudaMemcpyHostToDevice, self.stream), 'H2D')

    def _download(self):
        checked(self.cuda.cudaMemcpyAsync(self.output.ctypes.data, self.d_output, self.output.nbytes,
            self.cuda.cudaMemcpyKind.cudaMemcpyDeviceToHost, self.stream), 'D2H')

    def upload(self, tensor):
        validate_tensor(tensor, INPUT_SHAPE)
        self._upload(tensor)
        self.sync()

    def execute(self, tensor, mode):
        if self.closed or mode not in ('host', 'resident'):
            raise ValueError('Invalid mode or closed runner')
        # Input contract checked before timing; caller owns tensor until synchronization.
        if mode == 'host':
            self._upload(tensor)
        if not self.context.execute_async_v3(int(self.stream)):
            raise RuntimeError('TensorRT execution failed')
        if mode == 'host':
            self._download()
        self.sync()
        return self.output if mode == 'host' else None

    def readback(self):
        self._download()
        self.sync()
        return self.output

    def pointers(self):
        return int(self.d_input), int(self.d_output)

    def close(self):
        if not self.closed:
            self.closed = True
            self.resources.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
