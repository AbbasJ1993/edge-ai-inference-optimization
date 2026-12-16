import json
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image

from edge_ai.detection_parity import compare_detections
from edge_ai.postprocessing import (
    Detection, class_aware_nms, iou_one_to_many, postprocess, restore_boxes, xywh_to_xyxy,
)
from edge_ai.preprocessing import letterbox_tensor, letterbox_tensor_with_transform
from scripts import compare_detections as comparison_script
from scripts.compare_detections import annotate


def raw_candidates(*candidates):
    raw = np.zeros((1, 84, 8400), dtype=np.float32)
    for i, (box, cls, score) in enumerate(candidates):
        raw[0, :4, i] = box
        raw[0, 4 + cls, i] = score
    return raw


class PostprocessingTests(unittest.TestCase):
    def setUp(self):
        _, self.t = letterbox_tensor_with_transform(Image.new("RGB", (1280, 720)))

    def test_tensor_api_unchanged(self):
        image = Image.new("RGB", (1001, 799), "red")
        tensor, t = letterbox_tensor_with_transform(image)
        np.testing.assert_array_equal(tensor, letterbox_tensor(image))
        self.assertEqual(t.resized_width, 640)
        self.assertEqual(t.top, (640 - t.resized_height) // 2)

    def test_transform_actual_rounded_scales(self):
        _, t = letterbox_tensor_with_transform(Image.new("RGB", (1001, 799)))
        box = np.array([[10, 20, 200, 300]], float)
        projected = box * [t.scale_x, t.scale_y, t.scale_x, t.scale_y] + [t.left, t.top, t.left, t.top]
        np.testing.assert_allclose(restore_boxes(projected, t), box, atol=1e-9)

    def test_xywh_to_xyxy(self):
        np.testing.assert_allclose(xywh_to_xyxy(np.array([[50, 60, 20, 40]])), [[40, 40, 60, 80]])

    def test_iou(self):
        boxes = np.array([[0, 0, 10, 10], [5, 0, 15, 10], [20, 20, 30, 30]])
        np.testing.assert_allclose(iou_one_to_many(boxes[0], boxes), [1, 1/3, 0])

    def test_nms_same_class_removed_different_class_retained(self):
        boxes = np.array([[0, 0, 10, 10]] * 3)
        keep = class_aware_nms(boxes, np.array([.9, .8, .7]), np.array([2, 2, 0]), .45)
        np.testing.assert_array_equal(keep, [0, 2])

    def test_nms_ties_deterministic(self):
        boxes = np.array([[0, 0, 10, 10]] * 2)
        keep = class_aware_nms(boxes, np.array([.9, .9]), np.array([2, 2]), .45)
        np.testing.assert_array_equal(keep, [0])

    def test_complete_postprocessing(self):
        raw = raw_candidates(
            ((320, 320, 200, 100), 2, .9),
            ((320, 320, 200, 100), 2, .8),
            ((320, 320, 200, 100), 0, .7),
            ((400, 400, 50, 50), 2, .1),
        )
        detections = postprocess(raw, self.t)
        self.assertEqual([d.class_id for d in detections], [2, 0])
        np.testing.assert_allclose(detections[0].bbox, (440, 260, 840, 460))
        self.assertAlmostEqual(detections[0].confidence, .9, places=6)

    def test_padding_only_box_removed_and_clipping(self):
        raw = raw_candidates(((50, 20, 30, 10), 2, .95), ((10, 140, 50, 60), 2, .9))
        detections = postprocess(raw, self.t)
        self.assertEqual(len(detections), 1)
        np.testing.assert_allclose(detections[0].bbox, (0, 0, 70, 60))

    def test_empty_and_degenerate_candidates(self):
        raw = raw_candidates(((50, 50, 0, 30), 2, .9))
        self.assertEqual(postprocess(raw, self.t), [])

    def test_max_detections_and_threshold(self):
        raw = raw_candidates(((100, 300, 10, 10), 2, .9), ((200, 300, 10, 10), 2, .7))
        self.assertEqual(len(postprocess(raw, self.t, max_det=1)), 1)
        self.assertEqual(len(postprocess(raw, self.t, confidence=.8)), 1)
        with self.assertRaises(ValueError):
            postprocess(raw, self.t, iou_threshold=1.5)

    def test_annotate_does_not_mutate_source(self):
        image = Image.new("RGB", (50, 50), "black")
        out = annotate(image, [Detection(2, .9, (10, 10, 30, 30))], {2: "car"}, "green")
        self.assertEqual(image.getpixel((10, 10)), (0, 0, 0))
        self.assertNotEqual(out.getpixel((30, 30)), (0, 0, 0))


    def test_annotate_subpixel_edge_box(self):
        image = Image.new("RGB", (50, 50), "black")
        out = annotate(image, [Detection(2, .9, (49.8, 49.8, 50.0, 50.0))], {2: "car"}, "green")
        self.assertNotEqual(out.getpixel((49, 49)), (0, 0, 0))


class DetectionParityTests(unittest.TestCase):
    def setUp(self):
        self.a = Detection(2, .9, (0, 0, 100, 100))
        self.b = Detection(0, .8, (200, 200, 300, 300))

    def test_order_independent_matching(self):
        moved = Detection(2, .900001, (.01, 0, 100, 100))
        result = compare_detections([self.a, self.b], [self.b, moved])
        self.assertTrue(result["passed"])
        self.assertEqual(result["matched_count"], 2)

    def test_class_score_and_iou_mismatch(self):
        for other in [Detection(0, .9, self.a.bbox), Detection(2, .8, self.a.bbox),
                      Detection(2, .9, (20, 20, 100, 100))]:
            self.assertFalse(compare_detections([self.a], [other])["passed"])

    def test_unmatched_and_empty(self):
        self.assertFalse(compare_detections([self.a, self.b], [self.a])["passed"])
        result = compare_detections([], [])
        self.assertTrue(result["passed"])
        self.assertTrue(result["both_empty"])
        self.assertFalse(compare_detections([], [self.a])["passed"])

    def test_no_double_matching(self):
        result = compare_detections([self.a, self.a], [self.a])
        self.assertFalse(result["passed"])
        self.assertEqual(result["matched_count"], 1)

    def test_augmenting_path_resolves_ambiguous_pairs(self):
        ref = [Detection(2, .9, (0, 0, 10, 10)), Detection(2, .9, (2, 0, 12, 10))]
        actual = [Detection(2, .9, (0, 0, 10, 10)), Detection(2, .9, (-2, 0, 8, 10))]
        self.assertTrue(compare_detections(ref, actual, min_iou=.6)["passed"])

class DetectionReportTests(unittest.TestCase):
    def run_mocked_script(self, directory: Path, *, fail: bool):
        image = directory / "image.png"
        Image.new("RGB", (1280, 720)).save(image)
        pt, onnx = directory / "test.pt", directory / "test.onnx"
        pt.write_bytes(b"fixture pt")
        onnx.write_bytes(b"fixture onnx")
        prediction = raw_candidates(((320, 320, 200, 100), 2, .9))
        other = prediction.copy()
        if fail:
            other[0, 6, 0] = .1
        ref_backend = SimpleNamespace(model=SimpleNamespace(names={2: "car"}),
                                      predict=lambda tensor: prediction)
        other_backend = SimpleNamespace(predict=lambda tensor: other)
        args = ["compare_detections", "--weights", str(pt), "--onnx", str(onnx),
                "--image", str(image), "--output-dir", str(directory / "results")]
        with patch("sys.argv", args), patch.object(comparison_script, "PyTorchCPUBackend", return_value=ref_backend), \
                patch.object(comparison_script, "ONNXRuntimeCPUBackend", return_value=other_backend), redirect_stdout(StringIO()):
            if fail:
                with self.assertRaises(SystemExit) as exc:
                    comparison_script.main()
                self.assertEqual(exc.exception.code, 1)
            else:
                comparison_script.main()
        return next((directory / "results").iterdir())

    def test_successful_report_and_images(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = self.run_mocked_script(Path(tmp), fail=False)
            report = json.loads((run / "detection_parity.json").read_text())
            self.assertEqual(report["status"], "passed")
            self.assertEqual(report["detection_parity"]["matched_count"], 1)
            result = json.loads((run / "detections.json").read_text())
            self.assertEqual(result["pytorch"][0]["class_name"], "car")
            for name in ("pytorch.png", "onnxruntime.png"):
                with Image.open(run / name) as annotated:
                    self.assertEqual(annotated.size, (1280, 720))

    def test_failed_comparison_still_reports_diagnostics(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = self.run_mocked_script(Path(tmp), fail=True)
            report = json.loads((run / "detection_parity.json").read_text())
            self.assertEqual(report["status"], "failed")
            self.assertFalse(report["detection_parity"]["passed"])


if __name__ == "__main__":
    unittest.main()
