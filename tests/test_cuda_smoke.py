import unittest
from scripts.smoke_test_cuda import provider_counts


class ProfileTests(unittest.TestCase):
    def test_counts_only_attributed_nodes(self):
        events = [{'cat': 'Node', 'args': {'provider': 'CUDAExecutionProvider'}},
                  {'cat': 'Node', 'args': {'provider': 'CPUExecutionProvider'}},
                  {'cat': 'Session', 'args': {'provider': 'CUDAExecutionProvider'}},
                  {'cat': 'Node', 'args': {}}]
        self.assertEqual(dict(provider_counts(events)), {'CUDAExecutionProvider': 1, 'CPUExecutionProvider': 1})

    def test_no_cuda_events(self):
        self.assertEqual(provider_counts([])['CUDAExecutionProvider'], 0)


if __name__ == '__main__':
    unittest.main()
