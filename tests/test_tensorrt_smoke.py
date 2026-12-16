import unittest
import numpy as np
from scripts.smoke_test_tensorrt import validate_tensor, checked, INPUT_SHAPE, OUTPUT_SHAPE


class TensorRTSmokeTests(unittest.TestCase):
    def test_valid(self):
        for shape in (INPUT_SHAPE, OUTPUT_SHAPE):
            validate_tensor(np.zeros(shape, np.float32), shape)

    def test_wrong_shape(self):
        with self.assertRaises(ValueError):
            validate_tensor(np.zeros((1, 3, 32, 32), np.float32), INPUT_SHAPE)

    def test_wrong_type(self):
        with self.assertRaises(ValueError):
            validate_tensor(np.zeros(OUTPUT_SHAPE, np.float16), OUTPUT_SHAPE)

    def test_non_contiguous(self):
        with self.assertRaises(ValueError):
            validate_tensor(np.zeros(INPUT_SHAPE, np.float32)[..., ::-1], INPUT_SHAPE)

    def test_nonfinite(self):
        x = np.zeros(OUTPUT_SHAPE, np.float32)
        x.flat[0] = np.nan
        with self.assertRaises(ValueError):
            validate_tensor(x, OUTPUT_SHAPE)

    def test_cuda_result(self):
        self.assertIsNone(checked((0,), 'sync'))
        self.assertEqual(checked((0, 123), 'malloc'), 123)
        with self.assertRaises(RuntimeError):
            checked((1,), 'sync')
