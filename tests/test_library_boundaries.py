"""Regression tests for the dependency-only refactor (no model or GPU needed)."""
import ast
from pathlib import Path
import subprocess
import sys
import unittest

import numpy as np

from edge_ai import contracts, cuda_utils, raw_backends, io_binding
from scripts import smoke_test_tensorrt


ROOT = Path(__file__).resolve().parents[1]


class LibraryBoundaryTests(unittest.TestCase):
    def test_core_does_not_import_scripts(self):
        violations = []
        for path in (ROOT / 'edge_ai').rglob('*.py'):
            tree = ast.parse(path.read_bytes(), filename=str(path))
            for node in ast.walk(tree):
                names = ([alias.name for alias in node.names]
                         if isinstance(node, ast.Import) else
                         [node.module or ''] if isinstance(node, ast.ImportFrom) else [])
                for name in names:
                    if name.split('.')[0] == 'scripts':
                        violations.append(f'{path.name}:{node.lineno}: {name}')
        self.assertEqual(violations, [])

    def test_core_imports_without_scripts_or_optional_runtimes(self):
        code = """
import importlib.abc
import pkgutil
import sys

blocked = {'scripts', 'torch', 'torchvision', 'ultralytics', 'onnxruntime', 'tensorrt', 'cuda'}
class BlockImports(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in blocked:
            raise ImportError('Unexpected import: ' + fullname)

sys.meta_path.insert(0, BlockImports())
import edge_ai
import importlib
for module in pkgutil.walk_packages(edge_ai.__path__, edge_ai.__name__ + '.'):
    importlib.import_module(module.name)
assert not blocked.intersection(sys.modules)
"""
        result = subprocess.run([sys.executable, '-c', code], cwd=ROOT,
                                capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_legacy_imports_still_resolve_to_shared_objects(self):
        self.assertIs(raw_backends.RawBackend, contracts.RawBackend)
        self.assertIs(raw_backends.validate_raw_output, contracts.validate_raw_output)
        self.assertIs(smoke_test_tensorrt.validate_tensor, contracts.validate_tensor)
        self.assertIs(smoke_test_tensorrt.checked, cuda_utils.checked)
        for module in (smoke_test_tensorrt, io_binding):
            self.assertIs(module.INPUT_SHAPE, contracts.INPUT_SHAPE)
            self.assertIs(module.OUTPUT_SHAPE, contracts.OUTPUT_SHAPE)

    def test_shared_contract_preserves_validation_policies(self):
        output = np.zeros(contracts.OUTPUT_SHAPE, dtype=np.float32)
        contracts.validate_raw_output(output)
        contracts.validate_tensor(output, contracts.OUTPUT_SHAPE)
        # Raw validation permits non-contiguous output; TRT's strict helper does not.
        view = output[..., ::-1]
        contracts.validate_raw_output(view)
        with self.assertRaises(ValueError):
            contracts.validate_tensor(view, contracts.OUTPUT_SHAPE)
        output.flat[0] = np.nan
        for fn in (contracts.validate_raw_output,
                   lambda x: contracts.validate_tensor(x, contracts.OUTPUT_SHAPE)):
            with self.assertRaises(ValueError):
                fn(output)


if __name__ == '__main__':
    unittest.main()
