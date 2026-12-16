import unittest
import numpy as np
from edge_ai.pytorch_cuda_backend import validate_tensor


class TensorContractTests(unittest.TestCase):
    def test_valid(self):
        validate_tensor(np.zeros((1, 3, 8, 8), dtype=np.float32), (1, 3, 8, 8))

    def test_shape(self):
        with self.assertRaises(ValueError):
            validate_tensor(np.zeros((1, 2), dtype=np.float32), (1, 3))

    def test_dtype(self):
        with self.assertRaises(ValueError):
            validate_tensor(np.zeros((1, 3), dtype=np.float64), (1, 3))

    def test_nonfinite(self):
        with self.assertRaises(ValueError):
            validate_tensor(np.array([np.nan], dtype=np.float32), (1,))

    def test_noncontiguous(self):
        with self.assertRaises(ValueError):
            validate_tensor(np.zeros((4, 4), dtype=np.float32).T, (4, 4))
