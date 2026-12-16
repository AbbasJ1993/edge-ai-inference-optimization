"""Configuration, process policy, and public exception regression tests."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

import numpy as np

from edge_ai import backend_adapters as adapters, runtime_config as runtime
from edge_ai.config import BackendConfig
from edge_ai.contracts import INPUT_SHAPE, OUTPUT_SHAPE
from edge_ai.exceptions import (EdgeAIError, ConfigurationError, ModelNotFoundError,
    RuntimeConfigurationError, BackendDependencyError, BackendInitializationError,
    InvalidInputError, InvalidOutputError, BackendClosedError, InferenceExecutionError,
    BackendCleanupError)
from edge_ai.managed_backend import ManagedBackend


class ConfigTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory(); self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / 'model.onnx'; self.path.write_bytes(b'fake')

    def test_immutable_config_resolves_path(self):
        cfg = BackendConfig('ort_cpu', str(self.path), 2)
        self.assertEqual(cfg.model_path, self.path.resolve())
        self.assertEqual(cfg.require_model(), self.path.resolve())
        with self.assertRaises(FrozenInstanceError):
            cfg.threads = 3

    def test_config_error_types(self):
        for args in [('unknown', self.path, 4), ('ort_cpu', self.path, True),
                     ('ort_cpu', self.path, 0), ('tensorrt', self.path, 4),
                     ('ort_cpu', None, 4)]:
            with self.subTest(args=args), self.assertRaises(ConfigurationError):
                BackendConfig(*args)
        with self.assertRaises(ConfigurationError):
            adapters.create_backend_from_config({})

    def test_missing_model(self):
        with self.assertRaises(ModelNotFoundError) as exc:
            adapters.create_backend_from_config(BackendConfig('ort_cpu', self.path.with_name('missing.onnx')))
        self.assertIsInstance(exc.exception, FileNotFoundError)
        self.assertIsInstance(exc.exception, EdgeAIError)

    def test_config_and_legacy_factory_equivalence(self):
        with patch.object(adapters, 'ONNXRuntimeCPUBackend') as build:
            adapters.create_backend_from_config(BackendConfig('ort_cpu', self.path, 2)).close()
            adapters.create_backend('ort_cpu', self.path, threads=2).close()
        self.assertEqual(build.call_count, 2)
        self.assertEqual(build.call_args.args, (self.path.resolve(), 2))

    def test_missing_dependency_preserves_cause(self):
        cause = ModuleNotFoundError('onnxruntime')
        with patch.object(adapters,'ONNXRuntimeCPUBackend',side_effect=cause):
            with self.assertRaises(BackendDependencyError) as exc:
                adapters.create_backend('ort_cpu', self.path)
        self.assertIs(exc.exception.__cause__, cause)

    def test_init_error_preserves_cause_no_fallback(self):
        cause = RuntimeError('CUDA not available')
        with patch.object(adapters,'ONNXRuntimeCUDABackend',side_effect=cause), \
             patch.object(adapters,'ONNXRuntimeCPUBackend') as cpu:
            with self.assertRaises(BackendInitializationError) as exc:
                adapters.create_backend('ort_cuda', self.path)
        self.assertIs(exc.exception.__cause__, cause)
        cpu.assert_not_called()

    def test_runtime_conflict_not_reclassified(self):
        cause = RuntimeConfigurationError('conflict')
        pt = self.path.with_suffix('.pt'); pt.write_bytes(b'fake')
        with patch.object(adapters, 'PyTorchCPUBackend', side_effect=cause):
            with self.assertRaises(RuntimeConfigurationError) as exc:
                adapters.create_backend('pytorch_cpu', pt)
        self.assertIs(exc.exception, cause)


class RuntimePolicyTests(unittest.TestCase):
    def setUp(self):
        state = patch.multiple(runtime, _threads=None, _cuda_ready=False, _failed=False)
        state.start(); self.addCleanup(state.stop)
        env = patch.dict('os.environ', {'TORCH_ALLOW_TF32_CUBLAS_OVERRIDE':'0'})
        env.start(); self.addCleanup(env.stop)
        self.torch = NS(set_num_threads=Mock(), set_num_interop_threads=Mock(),
                        get_num_threads=Mock(return_value=4), get_num_interop_threads=Mock(return_value=1),
                        backends=NS(fp32_precision='tf32', cuda=NS(matmul=NS(fp32_precision='tf32')),
                        cudnn=NS(fp32_precision='tf32',conv=NS(fp32_precision='tf32'),benchmark=True)))

    def test_same_policy_set_once(self):
        for _ in range(3): runtime.configure_pytorch(self.torch, 4)
        self.torch.set_num_threads.assert_called_once_with(4)
        self.torch.set_num_interop_threads.assert_called_once_with(1)

    def test_concurrent_initialization_set_once(self):
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(lambda _: runtime.configure_pytorch(self.torch,4), range(8)))
        self.torch.set_num_interop_threads.assert_called_once_with(1)

    def test_conflicting_threads_rejected(self):
        runtime.configure_pytorch(self.torch, 4)
        with self.assertRaisesRegex(RuntimeConfigurationError, 'already configured'):
            runtime.configure_pytorch(self.torch, 2)
        self.torch.set_num_threads.assert_called_once_with(4)
        runtime.configure_pytorch(self.torch, 4)

    def test_failed_configuration_is_not_retried(self):
        cause = RuntimeError('inter-op already started')
        self.torch.set_num_interop_threads.side_effect = cause
        with self.assertRaises(RuntimeConfigurationError) as exc:
            runtime.configure_pytorch(self.torch,4)
        self.assertIs(exc.exception.__cause__,cause)
        with self.assertRaisesRegex(RuntimeConfigurationError,'Previous'):
            runtime.configure_pytorch(self.torch,4)
        self.torch.set_num_interop_threads.assert_called_once_with(1)

    def test_external_thread_change_detected(self):
        runtime.configure_pytorch(self.torch,4)
        self.torch.get_num_threads.return_value = 2
        with self.assertRaisesRegex(RuntimeConfigurationError,'differ'):
            runtime.configure_pytorch(self.torch,4)

    def test_cuda_policy_after_cpu_does_not_reset_threads(self):
        runtime.configure_pytorch(self.torch,4)
        runtime.configure_pytorch(self.torch,4,cuda=True)
        runtime.configure_pytorch(self.torch,4,cuda=True)
        self.assertEqual(runtime._cuda_settings(self.torch),('ieee','ieee','ieee','ieee',False))
        self.torch.set_num_interop_threads.assert_called_once_with(1)

    def test_cuda_external_drift_rejected(self):
        runtime.configure_pytorch(self.torch,4,cuda=True)
        self.torch.backends.cuda.matmul.fp32_precision = 'tf32'
        with self.assertRaisesRegex(RuntimeConfigurationError,'IEEE'):
            runtime.configure_pytorch(self.torch,4,cuda=True)

    def test_tf32_override_rejected_before_thread_settings(self):
        with patch.dict('os.environ',{'TORCH_ALLOW_TF32_CUBLAS_OVERRIDE':'1'}):
            with self.assertRaisesRegex(RuntimeConfigurationError,'TF32'):
                runtime.configure_pytorch(self.torch,4,cuda=True)
        self.torch.set_num_threads.assert_not_called()


class ManagedErrorsTests(unittest.TestCase):
    def setUp(self):
        self.raw = Mock(); self.raw.predict.return_value = np.zeros(OUTPUT_SHAPE,np.float32)
        self.cleanup = Mock(); self.backend = ManagedBackend(self.raw, cleanup=self.cleanup)
        self.addCleanup(self.backend.close); self.x = np.zeros(INPUT_SHAPE,np.float32)

    def test_invalid_input_and_output_types(self):
        with self.assertRaises(InvalidInputError): self.backend.predict(None)
        self.raw.predict.assert_not_called()
        self.raw.predict.return_value = None
        with self.assertRaises(InvalidOutputError): self.backend.predict(self.x)

    def test_inference_cause(self):
        cause = RuntimeError('native error'); self.raw.predict.side_effect = cause
        with self.assertRaises(InferenceExecutionError) as exc: self.backend.predict(self.x)
        self.assertIs(exc.exception.__cause__,cause)
        self.raw.predict.assert_called_once()

    def test_close_cause_and_terminal_state(self):
        cause = RuntimeError('cleanup error'); self.cleanup.side_effect = cause
        with self.assertRaises(BackendCleanupError) as exc: self.backend.close()
        self.assertIs(exc.exception.__cause__,cause)
        self.backend.close(); self.cleanup.assert_called_once()
        with self.assertRaises(BackendClosedError): self.backend.predict(self.x)

    def test_keyboard_interrupt_not_wrapped(self):
        self.raw.predict.side_effect = KeyboardInterrupt()
        with self.assertRaises(KeyboardInterrupt): self.backend.predict(self.x)


if __name__ == '__main__':
    unittest.main()
