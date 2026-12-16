"""Contract and lifecycle tests without optional inference runtimes."""
from concurrent.futures import ThreadPoolExecutor
from threading import Event
import unittest
from unittest.mock import Mock

import numpy as np

from edge_ai.contracts import INPUT_SHAPE, OUTPUT_SHAPE, InferenceBackend
from edge_ai.managed_backend import ManagedBackend


class BorrowingBackend:
    def __init__(self):
        self.output = np.zeros(OUTPUT_SHAPE, dtype=np.float32)
        self.calls = 0

    def predict(self, tensor):
        self.calls += 1
        self.output.fill(tensor.flat[0])
        return self.output


class ManagedBackendTests(unittest.TestCase):
    def setUp(self):
        self.raw = BorrowingBackend()
        self.cleanup = Mock()
        self.backend: InferenceBackend = ManagedBackend(self.raw, cleanup=self.cleanup)
        self.addCleanup(self.backend.close)
        self.tensor = np.zeros(INPUT_SHAPE, dtype=np.float32)

    def test_owned_output_survives_reuse_and_close(self):
        a = self.backend.predict(self.tensor)
        self.tensor.fill(2)
        b = self.backend.predict(self.tensor)
        self.assertFalse(np.shares_memory(a, self.raw.output))
        self.assertFalse(np.shares_memory(a, b))
        self.backend.close()
        self.assertTrue(np.all(a == 0))
        self.assertTrue(np.all(b == 2))
        self.assertTrue(a.flags.owndata and a.flags.c_contiguous)

    def test_invalid_input_rejected_before_backend_call(self):
        bad = self.tensor.copy(); bad.flat[0] = np.nan
        for x in (None, self.tensor.astype(np.float64), self.tensor[..., ::-1],
                  self.tensor[:, :, :-1], bad):
            with self.subTest(value_type=type(x)), self.assertRaises(ValueError):
                self.backend.predict(x)
        self.assertEqual(self.raw.calls, 0)

    def test_invalid_output_rejected(self):
        bad = np.zeros(OUTPUT_SHAPE, np.float32); bad.flat[0] = np.inf
        for output in (None, np.zeros((1,)), np.zeros(OUTPUT_SHAPE, np.float64), bad):
            with self.subTest(value_type=type(output)):
                with unittest.mock.patch.object(self.raw, 'predict', return_value=output):
                    with self.assertRaises(ValueError):
                        self.backend.predict(self.tensor)

    def test_noncontiguous_output_normalized(self):
        view = self.raw.output[..., ::-1]
        with unittest.mock.patch.object(self.raw, 'predict', return_value=view):
            out = self.backend.predict(self.tensor)
        self.assertTrue(out.flags.c_contiguous and out.flags.owndata)
        np.testing.assert_array_equal(out, view)

    def test_close_is_terminal_and_idempotent(self):
        self.backend.close(); self.backend.close()
        self.cleanup.assert_called_once_with()
        with self.assertRaises(RuntimeError):
            self.backend.predict(self.tensor)
        with self.assertRaises(RuntimeError):
            self.backend.__enter__()

    def test_context_manager_closes_on_exception(self):
        with self.assertRaisesRegex(ValueError, 'body failed'):
            with self.backend as backend:
                self.assertIs(backend, self.backend)
                raise ValueError('body failed')
        self.cleanup.assert_called_once_with()

    def test_cleanup_error_propagates_but_close_remains_terminal(self):
        self.cleanup.side_effect = RuntimeError('cleanup failed')
        with self.assertRaisesRegex(RuntimeError, 'cleanup failed'):
            self.backend.close()
        self.backend.close()
        self.cleanup.assert_called_once_with()
        with self.assertRaises(RuntimeError):
            self.backend.predict(self.tensor)

    def test_inference_exception_propagates_without_retry(self):
        with unittest.mock.patch.object(self.raw, 'predict', side_effect=RuntimeError('run failed')) as run:
            with self.assertRaisesRegex(RuntimeError, 'run failed'):
                self.backend.predict(self.tensor)
            run.assert_called_once()
        self.cleanup.assert_not_called()

    def test_concurrent_requests_have_independent_outputs(self):
        def task(value):
            tensor = np.full(INPUT_SHAPE, value, np.float32)
            return self.backend.predict(tensor)
        with ThreadPoolExecutor(max_workers=4) as pool:
            outputs = list(pool.map(task, range(8)))
        self.assertEqual(self.raw.calls, 8)
        for i, out in enumerate(outputs):
            self.assertTrue(np.all(out == i))
            self.assertFalse(np.shares_memory(out, self.raw.output))

    def test_close_waits_for_inflight_inference(self):
        entered, release, close_started = Event(), Event(), Event()
        original = self.raw.predict
        def blocking(tensor):
            entered.set()
            if not release.wait(5):
                raise TimeoutError('test release timeout')
            return original(tensor)
        def close():
            close_started.set()
            self.backend.close()
        with unittest.mock.patch.object(self.raw, 'predict', side_effect=blocking):
            with ThreadPoolExecutor(max_workers=2) as pool:
                running = pool.submit(self.backend.predict, self.tensor)
                try:
                    self.assertTrue(entered.wait(5))
                    closing = pool.submit(close)
                    self.assertTrue(close_started.wait(5))
                    self.cleanup.assert_not_called()
                finally:
                    release.set()
                running.result(timeout=5)
                closing.result(timeout=5)
        self.cleanup.assert_called_once_with()

    def test_no_cleanup_callback_required(self):
        with ManagedBackend(self.raw) as backend:
            self.assertEqual(backend.predict(self.tensor).shape, OUTPUT_SHAPE)
        with self.assertRaises(RuntimeError):
            backend.predict(self.tensor)


if __name__ == '__main__':
    unittest.main()
