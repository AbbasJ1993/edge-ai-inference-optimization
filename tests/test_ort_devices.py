import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from edge_ai.cuda_backend import ONNXRuntimeCUDABackend
from edge_ai.postprocessing import Detection
from scripts._ort_device_worker import verify_cuda_events
from scripts.compare_ort_devices import compare_final, device_order


class DeviceTests(unittest.TestCase):
    def fake_ort(self, active=None, tf32='0'):
        session = Mock()
        session.get_providers.return_value = active if active is not None else ['CUDAExecutionProvider', 'CPUExecutionProvider']
        session.get_provider_options.return_value = {'CUDAExecutionProvider': {'use_tf32': tf32}}
        session.get_inputs.return_value = [SimpleNamespace(name='images', shape=[1,3,640,640], type='tensor(float)')]
        session.get_outputs.return_value = [SimpleNamespace(name='output0', shape=[1,84,8400], type='tensor(float)')]
        session.run.return_value = [np.zeros((1,84,8400), np.float32)]
        ort = SimpleNamespace(get_available_providers=lambda: ['CUDAExecutionProvider', 'CPUExecutionProvider'],
                              preload_dlls=Mock(), SessionOptions=SimpleNamespace,
                              ExecutionMode=SimpleNamespace(ORT_SEQUENTIAL=0),
                              GraphOptimizationLevel=SimpleNamespace(ORT_ENABLE_ALL=99), InferenceSession=Mock(return_value=session))
        return ort, session

    def test_cuda_backend_contract(self):
        ort, session = self.fake_ort()
        with patch.dict(sys.modules, {'onnxruntime': ort}):
            b = ONNXRuntimeCUDABackend(Path('model.onnx'), 4)
        x = np.zeros((1,3,640,640), np.float32)
        self.assertEqual(b.predict(x).shape, (1,84,8400))
        self.assertIs(session.run.call_args.args[1]['images'], x)
        session.disable_fallback.assert_called_once()
        self.assertEqual(ort.InferenceSession.call_args.kwargs['providers'][0][1]['use_tf32'], 0)

    def test_reject_cpu_fallback(self):
        ort, _ = self.fake_ort(active=['CPUExecutionProvider'])
        with patch.dict(sys.modules, {'onnxruntime': ort}), self.assertRaises(RuntimeError):
            ONNXRuntimeCUDABackend(Path('model.onnx'), 4)

    def test_reject_tf32(self):
        ort, _ = self.fake_ort(tf32='1')
        with patch.dict(sys.modules, {'onnxruntime': ort}), self.assertRaises(RuntimeError):
            ONNXRuntimeCUDABackend(Path('model.onnx'), 4)

    def test_profile(self):
        verify_cuda_events({'CUDAExecutionProvider':239})
        for counts in ({}, {'CPUExecutionProvider':1}, {'CUDAExecutionProvider':239, 'CPUExecutionProvider':1}):
            with self.assertRaises(RuntimeError):
                verify_cuda_events(counts)

    def test_final_match_labels(self):
        d = Detection(2, 0.9, (1,2,100,100))
        report = compare_final([d], [d])
        self.assertTrue(report['passed'])
        self.assertEqual(report['matches'][0]['cpu_index'], 0)
        self.assertEqual(report['matches'][0]['cuda_index'], 0)
        self.assertTrue(compare_final([], [])['both_empty'])
        self.assertFalse(compare_final([d], [])['passed'])

    def test_order(self):
        self.assertEqual(device_order(1), ('cpu','cuda'))
        self.assertEqual(device_order(2), ('cuda','cpu'))
