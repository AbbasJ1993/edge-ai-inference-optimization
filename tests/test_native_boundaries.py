"""Mock native APIs at their boundary; these tests never need a GPU."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch, call

import numpy as np

from edge_ai.contracts import INPUT_SHAPE, OUTPUT_SHAPE
from edge_ai.raw_backends import ONNXRuntimeCPUBackend
from edge_ai.tensorrt_backend import TensorRTRunner


class ORTCPUConstructionTests(unittest.TestCase):
    def setUp(self):
        self.session = Mock()
        self.session.get_providers.return_value = ['CPUExecutionProvider']
        self.session.get_inputs.return_value = [NS(name='images', shape=list(INPUT_SHAPE), type='tensor(float)')]
        self.session.get_outputs.return_value = [NS(name='output0', shape=list(OUTPUT_SHAPE), type='tensor(float)')]
        self.options = NS()
        self.ort = NS(SessionOptions=Mock(return_value=self.options),
                      InferenceSession=Mock(return_value=self.session),
                      ExecutionMode=NS(ORT_SEQUENTIAL='seq'),
                      GraphOptimizationLevel=NS(ORT_ENABLE_ALL='all'))
        env = patch.dict(sys.modules, {'onnxruntime': self.ort})
        env.start(); self.addCleanup(env.stop)

    def test_explicit_cpu_options_and_names(self):
        backend = ONNXRuntimeCPUBackend(Path('fixture.onnx'), 3)
        self.assertEqual(self.options.intra_op_num_threads, 3)
        self.assertEqual(self.options.inter_op_num_threads, 1)
        self.assertEqual(self.options.execution_mode, 'seq')
        self.assertEqual(self.options.graph_optimization_level, 'all')
        self.ort.InferenceSession.assert_called_once_with('fixture.onnx', sess_options=self.options, providers=['CPUExecutionProvider'])
        x = np.zeros(INPUT_SHAPE, np.float32); y = np.zeros(OUTPUT_SHAPE, np.float32)
        self.session.run.return_value = [y]
        self.assertIs(backend.predict(x), y)
        args = self.session.run.call_args.args
        self.assertEqual(args[0], ['output0']); self.assertIs(args[1]['images'], x)

    def test_unexpected_provider_rejected(self):
        self.session.get_providers.return_value = ['CUDAExecutionProvider', 'CPUExecutionProvider']
        with self.assertRaises(RuntimeError): ONNXRuntimeCPUBackend(Path('fixture.onnx'), 2)

    def test_wrong_io_count_rejected(self):
        self.session.get_outputs.return_value = []
        with self.assertRaises(ValueError): ONNXRuntimeCPUBackend(Path('fixture.onnx'), 2)

    def test_wrong_input_shape_or_dtype_rejected(self):
        for shape, dtype in [([1, 3, 32, 32], 'tensor(float)'), (list(INPUT_SHAPE), 'tensor(float16)')]:
            with self.subTest(shape=shape,dtype=dtype):
                self.session.get_inputs.return_value = [NS(name='images',shape=shape,type=dtype)]
                with self.assertRaises(ValueError): ONNXRuntimeCPUBackend(Path('fixture.onnx'), 2)


class TensorRTResourceTests(unittest.TestCase):
    def setUp(self):
        self.context = Mock(); self.context.set_tensor_address.return_value = True
        self.context.execute_async_v3.return_value = True
        self.engine = Mock(num_io_tensors=2)
        self.engine.get_tensor_name.side_effect = ['input', 'output']
        self.engine.get_tensor_mode.side_effect = lambda name: name
        self.engine.get_tensor_shape.side_effect = lambda name: INPUT_SHAPE if name == 'input' else OUTPUT_SHAPE
        self.engine.get_tensor_dtype.return_value = 'fp32'
        self.engine.get_tensor_location.return_value = 'device'
        self.engine.get_tensor_format.return_value = 'linear'
        self.engine.create_execution_context.return_value = self.context
        runtime = Mock(); runtime.deserialize_cuda_engine.return_value = self.engine
        self.trt = NS(Logger=Mock(WARNING=1), Runtime=Mock(return_value=runtime),
                      TensorIOMode=NS(INPUT='input', OUTPUT='output'), float32='fp32',
                      TensorLocation=NS(DEVICE='device'), TensorFormat=NS(LINEAR='linear'))
        self.cuda = Mock()
        self.cuda.cudaSetDevice.return_value = (0,)
        self.cuda.cudaMalloc.side_effect = [(0, 100), (0, 200)]
        self.cuda.cudaStreamCreate.return_value = (0, 300)
        for name in ('cudaFree', 'cudaStreamDestroy', 'cudaStreamSynchronize', 'cudaMemcpyAsync'):
            getattr(self.cuda, name).return_value = (0,)
        self.cuda.cudaMemcpyKind = NS(cudaMemcpyHostToDevice='h2d', cudaMemcpyDeviceToHost='d2h')

    def test_success_and_reverse_cleanup_once(self):
        runner = TensorRTRunner(self.trt, self.cuda, b'fake')
        self.assertEqual(runner.pointers(), (100, 200))
        self.assertEqual(self.context.set_tensor_address.call_args_list, [call('input',100),call('output',200)])
        x = np.zeros(INPUT_SHAPE,np.float32)
        self.assertIs(runner.execute(x, 'host'),runner.output)
        self.assertEqual([c.args[3] for c in self.cuda.cudaMemcpyAsync.call_args_list], ['h2d','d2h'])
        self.cuda.reset_mock()
        runner.close(); runner.close()
        self.assertEqual(self.cuda.mock_calls,[call.cudaStreamSynchronize(300),call.cudaStreamDestroy(300),call.cudaFree(200),call.cudaFree(100)])
        with self.assertRaises(ValueError): runner.execute(x,'host')

    def test_second_allocation_failure_frees_first(self):
        self.cuda.cudaMalloc.side_effect = [(0,100),(2,0)]
        with self.assertRaises(RuntimeError): TensorRTRunner(self.trt,self.cuda,b'fake')
        self.cuda.cudaFree.assert_called_once_with(100)
        self.cuda.cudaStreamCreate.assert_not_called()

    def test_stream_creation_failure_frees_both(self):
        self.cuda.cudaStreamCreate.return_value = (2,0)
        with self.assertRaises(RuntimeError): TensorRTRunner(self.trt,self.cuda,b'fake')
        self.assertEqual(self.cuda.cudaFree.call_args_list,[call(200),call(100)])
        self.cuda.cudaStreamDestroy.assert_not_called()

    def test_binding_failure_cleans_all_allocations(self):
        self.context.set_tensor_address.side_effect = [True,False]
        with self.assertRaisesRegex(RuntimeError,'binding'): TensorRTRunner(self.trt,self.cuda,b'fake')
        self.cuda.cudaStreamDestroy.assert_called_once_with(300)
        self.assertEqual(self.cuda.cudaFree.call_args_list,[call(200),call(100)])

    def test_cleanup_error_still_frees_buffers(self):
        runner = TensorRTRunner(self.trt,self.cuda,b'fake')
        self.cuda.cudaStreamSynchronize.return_value = (2,)
        with self.assertRaises(RuntimeError): runner.close()
        self.cuda.cudaStreamDestroy.assert_called_once_with(300)
        self.assertEqual(self.cuda.cudaFree.call_args_list,[call(200),call(100)])
        runner.close()

    def test_invalid_engine_contract_before_allocation(self):
        self.engine.get_tensor_dtype.return_value = 'fp16'
        with self.assertRaisesRegex(RuntimeError,'Unexpected engine I/O'): TensorRTRunner(self.trt,self.cuda,b'fake')
        self.cuda.cudaMalloc.assert_not_called()
