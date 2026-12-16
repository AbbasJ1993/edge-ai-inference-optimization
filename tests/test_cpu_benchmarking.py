import csv
import json
import tempfile
import unittest
from contextlib import redirect_stdout, redirect_stderr
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from scripts import compare_cpu

from edge_ai.benchmarking import backend_order, compare_raw, measure, summarize


class FakeBackend:
    def __init__(self):
        self.calls = 0

    def predict(self, _tensor):
        self.calls += 1
        return np.zeros((1, 84, 8400), dtype=np.float32)


class CPUBenchmarkingTests(unittest.TestCase):
    def setUp(self):
        self.reference = np.zeros((1, 84, 8400), dtype=np.float32)

    def test_identical_raw_outputs(self):
        result = compare_raw(self.reference, self.reference.copy())
        self.assertTrue(result["passed"])
        self.assertEqual(result["boxes"]["max_abs_error"], 0)

    def test_small_rounding_error_passes(self):
        actual = self.reference.copy()
        actual[:, :4, :] += 0.001
        actual[:, 4:, :] += 0.00001
        self.assertTrue(compare_raw(self.reference, actual)["passed"])

    def test_box_error_fails_separately(self):
        actual = self.reference.copy()
        actual[0, 0, 0] = 0.1
        parity = compare_raw(self.reference, actual)
        self.assertFalse(parity["passed"])
        self.assertEqual(parity["boxes"]["mismatched_values"], 1)
        self.assertTrue(parity["class_scores"]["passed"])

    def test_score_error_fails_separately(self):
        actual = self.reference.copy()
        actual[0, 4, 0] = 0.1
        parity = compare_raw(self.reference, actual)
        self.assertFalse(parity["passed"])
        self.assertTrue(parity["boxes"]["passed"])
        self.assertEqual(parity["class_scores"]["mismatched_values"], 1)

    def test_invalid_raw_output_is_rejected(self):
        with self.assertRaises(ValueError):
            compare_raw(self.reference, self.reference[:, :, :-1])
        actual = self.reference.copy()
        actual[0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            compare_raw(self.reference, actual)

    def test_warmup_excluded_from_samples(self):
        fake = FakeBackend()
        samples, wall = measure(fake, np.empty((1, 3, 640, 640), np.float32), 3, 5)
        self.assertEqual(fake.calls, 8)
        self.assertEqual(len(samples), 5)
        self.assertTrue(all(x >= 0 for x in samples))
        self.assertGreater(wall, 0)

    def test_summary_metrics(self):
        stats = summarize([10, 20, 30, 40], 110)
        self.assertEqual(stats["samples"], 4)
        self.assertEqual(stats["mean_ms"], 25)
        self.assertEqual(stats["p50_ms"], 25)
        self.assertAlmostEqual(stats["p95_ms"], 38.5)
        self.assertAlmostEqual(stats["p99_ms"], 39.7)
        self.assertAlmostEqual(stats["throughput_images_per_s"], 4000 / 110)

    def test_invalid_stats(self):
        for samples, wall in [([], 1), ([float("nan")], 1), ([1], 0)]:
            with self.assertRaises(ValueError):
                summarize(samples, wall)

    def test_alternating_backend_order(self):
        self.assertEqual(backend_order(1), ("pytorch", "onnxruntime"))
        self.assertEqual(backend_order(2), ("onnxruntime", "pytorch"))
        self.assertEqual(backend_order(3), backend_order(1))

class OrchestrationTests(unittest.TestCase):
    def run_mocked_experiment(self, root: Path, *, fail: bool):
        # This verifies the parent/report flow, NOT real inference.
        pt, onnx, image = root / "test.pt", root / "test.onnx", root / "image.png"
        pt.write_bytes(b"fixture pt")
        onnx.write_bytes(b"fixture onnx")
        Image.new("RGB", (4, 3)).save(image)
        args = ["compare_cpu", "--weights", str(pt), "--onnx", str(onnx),
                "--image", str(image), "--rounds", "2", "--iterations", "2",
                "--warmup", "1", "--output-dir", str(root / "results")]

        def fake_worker(command, *, check, env):
            def arg(name):
                return command[command.index(name) + 1]

            prefix = Path(arg("--output"))
            result = np.zeros((1, 84, 8400), dtype=np.float32)
            if fail and arg("--backend") == "onnxruntime":
                result[0, 4, 0] = 0.1
            np.save(prefix.with_suffix(".npy"), result)
            prefix.with_suffix(".json").write_text(
                json.dumps({"samples_ms": [1.0, 2.0], "wall_ms": 3.1}),
                encoding="utf-8",
            )

        with patch("sys.argv", args), patch.object(compare_cpu, "run_process", side_effect=fake_worker), \
                redirect_stdout(StringIO()), redirect_stderr(StringIO()):
            if fail:
                with self.assertRaisesRegex(ValueError, "Raw parity failed"):
                    compare_cpu.main()
            else:
                compare_cpu.main()
        return next((root / "results").iterdir())

    def test_successful_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = self.run_mocked_experiment(Path(tmp), fail=False)
            metadata = json.loads((run / "metadata.json").read_text())
            self.assertEqual(metadata["status"], "passed")
            with (run / "latencies.csv").open(newline="") as file:
                self.assertEqual(len(list(csv.DictReader(file))), 8)
            self.assertEqual(len(json.loads((run / "parity.json").read_text())), 2)
            self.assertTrue((run / "summary.csv").is_file())

    def test_parity_failure_blocks_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = self.run_mocked_experiment(Path(tmp), fail=True)
            metadata = json.loads((run / "metadata.json").read_text())
            self.assertEqual(metadata["status"], "failed")
            self.assertTrue((run / "partial_latencies.csv").is_file())
            self.assertFalse((run / "summary.csv").exists())


if __name__ == "__main__":
    unittest.main()
