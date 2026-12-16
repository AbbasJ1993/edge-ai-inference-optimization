import unittest

import numpy as np
from PIL import Image

from edge_ai.preprocessing import letterbox_tensor
from scripts.smoke_test_onnx import validate_output


class PreprocessingTests(unittest.TestCase):
    def test_shape_dtype_and_contiguity(self):
        tensor = letterbox_tensor(Image.new("RGB", (800, 400), "white"))
        self.assertEqual(tensor.shape, (1, 3, 640, 640))
        self.assertEqual(tensor.dtype, np.float32)
        self.assertTrue(tensor.flags.c_contiguous)
        self.assertTrue(np.all((tensor >= 0) & (tensor <= 1)))

    def test_landscape_padding(self):
        tensor = letterbox_tensor(Image.new("RGB", (8, 4), (255, 0, 0)), size=8)
        np.testing.assert_allclose(tensor[0, :, 0, 0], [114 / 255] * 3)
        np.testing.assert_array_equal(tensor[0, :, 2, 0], [1, 0, 0])
        np.testing.assert_array_equal(tensor[0, :, 5, 7], [1, 0, 0])
        np.testing.assert_allclose(tensor[0, :, 6, 0], [114 / 255] * 3)

    def test_portrait_padding_and_channel_order(self):
        tensor = letterbox_tensor(Image.new("RGB", (4, 8), (0, 0, 255)), size=8)
        np.testing.assert_allclose(tensor[0, :, 0, 0], [114 / 255] * 3)
        np.testing.assert_array_equal(tensor[0, :, 0, 2], [0, 0, 1])

    def test_grayscale_conversion(self):
        tensor = letterbox_tensor(Image.new("L", (4, 4), 255), size=4)
        np.testing.assert_array_equal(tensor, np.ones((1, 3, 4, 4), np.float32))

    def test_invalid_size(self):
        with self.assertRaises(ValueError):
            letterbox_tensor(Image.new("RGB", (1, 1)), size=0)

    def test_output_contract(self):
        output = np.zeros((1, 84, 8400), dtype=np.float32)
        validate_output(output)
        with self.assertRaises(ValueError):
            validate_output(output[:, :, :-1])
        with self.assertRaises(ValueError):
            validate_output(output.astype(np.float16))
        output[0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            validate_output(output)


if __name__ == "__main__":
    unittest.main()
