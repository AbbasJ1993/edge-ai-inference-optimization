"""Adapter, factory and thread ownership tests without optional runtimes."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import get_ident
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from edge_ai import backend_adapters as adapters
from edge_ai.contracts import INPUT_SHAPE, OUTPUT_SHAPE
from scripts.smoke_test_managed_backend import exercise


class FakeRaw:
    def __init__(self):
        self.output = np.empty(OUTPUT_SHAPE, np.float32)
        self.events = [('init', get_ident())]

    def predict(self, tensor):
        self.events.append(('predict', get_ident()))
        self.output.fill(tensor.flat[0])
        return self.output

    def close(self):
        self.events.append(('close', get_ident()))


class AdapterTests(unittest.TestCase):
    def setUp(self):
        self.x = np.zeros(INPUT_SHAPE, np.float32)
        self.y = np.ones(INPUT_SHAPE, np.float32)
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def model(self, suffix):
        p = self.root / ('model' + suffix)
        p.write_bytes(b'fake')
        return p

    def test_tensor_rt_adapter_host_and_close(self):
        runner = Mock()
        raw = adapters.TensorRTHostAdapter(runner)
        self.assertIs(raw.predict(self.x), runner.execute.return_value)
        runner.execute.assert_called_once_with(self.x, 'host')
        raw.close()
        runner.close.assert_called_once_with()

    def test_bound_host_adapter(self):
        runner = Mock(mode='bound_host_io')
        raw = adapters.ORTBoundHostAdapter(runner)
        self.assertIs(raw.predict(self.x), runner.execute.return_value)
        runner.execute.assert_called_once_with(self.x)

    def test_bound_resident_modes_rejected(self):
        for mode in ('bound_resident_input', 'bound_resident_io', 'session_run'):
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                adapters.ORTBoundHostAdapter(SimpleNamespace(mode=mode))

    def test_four_standard_backends(self):
        for name, cls, suffix in [('pytorch_cpu','PyTorchCPUBackend','.pt'),
                                  ('pytorch_cuda','PyTorchCUDABackend','.pt'),
                                  ('ort_cpu','ONNXRuntimeCPUBackend','.onnx'),
                                  ('ort_cuda','ONNXRuntimeCUDABackend','.onnx')]:
            with self.subTest(name=name), patch.object(adapters, cls, return_value=FakeRaw()) as build:
                path = self.model(suffix)
                with adapters.create_backend(name, path, threads=2) as backend:
                    a = backend.predict(self.x)
                    b = backend.predict(self.y)
                    self.assertFalse(np.shares_memory(a,b))
                    self.assertEqual(a.flat[0], 0)
                    self.assertEqual(b.flat[0], 1)
                build.assert_called_once_with(path.resolve(), 2)

    def test_thread_owned_initialization_inference_cleanup(self):
        for name, builder, suffix in [('tensorrt','_build_tensorrt','.engine'),
                                      ('ort_cuda_bound','_build_bound_ort','.onnx')]:
            created = []
            def build(*args):
                raw = FakeRaw()
                created.append(raw)
                return raw
            with self.subTest(name=name), patch.object(adapters, builder, side_effect=build):
                with adapters.create_backend(name, self.model(suffix)) as backend:
                    with ThreadPoolExecutor(max_workers=2) as pool:
                        a = pool.submit(backend.predict, self.x)
                        b = pool.submit(backend.predict, self.y)
                        self.assertEqual(a.result().flat[0], 0)
                        self.assertEqual(b.result().flat[0], 1)
                backend.close()
                events = created[0].events
                self.assertEqual([x[0] for x in events], ['init','predict','predict','close'])
                self.assertEqual(len({x[1] for x in events}), 1)
                self.assertNotEqual(events[0][1], get_ident())
                with self.assertRaisesRegex(RuntimeError,'closed'):
                    backend.predict(self.x)

    def test_invalid_backend(self):
        with self.assertRaisesRegex(ValueError,'Unknown backend'):
            adapters.create_backend('auto', self.model('.pt'))

    def test_invalid_threads(self):
        for value in (0,-1,True,1.5):
            with self.subTest(value=value), self.assertRaises(ValueError):
                adapters.create_backend('ort_cpu', self.model('.onnx'), threads=value)

    def test_wrong_extension(self):
        with self.assertRaisesRegex(ValueError,'requires a .engine'):
            adapters.create_backend('tensorrt', self.model('.onnx'))

    def test_missing_model(self):
        with self.assertRaises(FileNotFoundError):
            adapters.create_backend('ort_cpu', self.root/'missing.onnx')

    def test_initialization_failure_no_fallback(self):
        with patch.object(adapters,'_build_tensorrt',side_effect=RuntimeError('GPU unavailable')), \
             patch.object(adapters,'ONNXRuntimeCPUBackend') as cpu:
            with self.assertRaisesRegex(RuntimeError,'GPU unavailable'):
                adapters.create_backend('tensorrt',self.model('.engine'))
            cpu.assert_not_called()

    def test_worker_shutdown_on_failed_init(self):
        executor = Mock()
        executor.submit.return_value.result.side_effect = RuntimeError('init failed')
        with patch.object(adapters,'ThreadPoolExecutor',return_value=executor):
            with self.assertRaisesRegex(RuntimeError,'init failed'):
                adapters._ThreadOwnedBackend(lambda: FakeRaw())
        executor.shutdown.assert_called_once_with(wait=True)

    def test_cleanup_error_propagates_and_closes(self):
        raw = FakeRaw()
        raw.close = Mock(side_effect=RuntimeError('cleanup failed'))
        with patch.object(adapters,'_build_tensorrt',return_value=raw):
            backend = adapters.create_backend('tensorrt',self.model('.engine'))
            with self.assertRaisesRegex(RuntimeError,'cleanup failed'):
                backend.close()
            backend.close()
            raw.close.assert_called_once_with()
            with self.assertRaisesRegex(RuntimeError,'closed'):
                backend.predict(self.x)

    def test_smoke_exercise_with_reusable_buffer(self):
        self.x[..., -1] = 1
        with adapters.ManagedBackend(FakeRaw()) as backend:
            report = exercise(backend,self.x)
        self.assertTrue(report['cross_thread_repeat_parity'])
        self.assertTrue(report['independent_outputs'])

    def test_bound_builder_uses_host_mode(self):
        import sys
        runtime = SimpleNamespace()
        with patch.dict(sys.modules, {'onnxruntime': runtime}), \
             patch.object(adapters,'ONNXRuntimeCUDABackend') as ctor, \
             patch.object(adapters,'BoundRunner') as runner:
            runner.return_value.mode = 'bound_host_io'
            path = self.model('.onnx')
            adapters._build_bound_ort(path,4)
            ctor.assert_called_once_with(path,4)
            b,tensor,mode,ort = runner.call_args.args
            self.assertIs(b,ctor.return_value)
            self.assertEqual(tensor.shape,INPUT_SHAPE)
            self.assertEqual(tensor.dtype,np.float32)
            self.assertEqual(mode,'bound_host_io')
            self.assertIs(ort,runtime)


if __name__ == '__main__':
    unittest.main()
