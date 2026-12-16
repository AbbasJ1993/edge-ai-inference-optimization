"""Verify report gates and failure paths without invoking native runtimes."""
import json
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from scripts import run_integration_suite as suite


class IntegrationSuiteTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(); self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.args = NS(cpu_python=self.root/'python.exe', onnx_model=self.root/'model.onnx',
                       image=self.root/'image.jpg', threads=4, timeout=30, suite='cpu')
        for path in (self.args.cpu_python,self.args.onnx_model,self.args.image):
            path.write_bytes(b'fixture')
        self.result = dict(status='passed',backend='ort_cpu',output_shape=[1,84,8400],dtype='float32',
                           model_sha256=suite.digest(self.args.onnx_model),**dict.fromkeys(suite.CHECKS,True))

    def test_suite_selection(self):
        self.assertEqual(len(suite.selected_cases('cpu')),2)
        self.assertEqual(len(suite.selected_cases('gpu')),5)
        self.assertEqual(len(suite.selected_cases('all')),7)
        self.assertEqual(len({case[0] for case in suite.CASES}),7)

    def run_mock(self, result=None, code=0, stdout=None):
        text = json.dumps(self.result if result is None else result) if stdout is None else stdout
        with patch.object(suite.subprocess,'run',return_value=NS(returncode=code,stdout=text,stderr='warning')) as run:
            record = suite.run_case(suite.CASES[0],self.args,self.root)
        return record,run

    def test_success_with_stderr_warning(self):
        record,run = self.run_mock()
        self.assertEqual(record['status'],'passed')
        self.assertEqual(record['stderr'],'warning')
        self.assertEqual(run.call_args.args[0][:4],[str(self.args.cpu_python),'-m','scripts.smoke_test_managed_backend','--backend'])
        self.assertEqual(run.call_args.kwargs['timeout'],30)

    def test_contract_failure_and_hash_mismatch(self):
        for changed in ({'model_sha256':'wrong'},{'close_verified':False},{'backend':'ort_cuda'},{'dtype':'float16'},{'independent_outputs':1}):
            with self.subTest(changed=changed):
                record,_=self.run_mock({**self.result,**changed})
                self.assertEqual(record['status'],'failed')

    def test_nonzero_process_exit_and_invalid_json_fail(self):
        for kwargs in ({'code':1},{'stdout':'not json'}):
            with self.subTest(kwargs=kwargs):
                record,_=self.run_mock(**kwargs)
                self.assertEqual(record['status'],'failed')

    def test_missing_model_fails_before_subprocess(self):
        self.args.onnx_model.unlink()
        record,run=self.run_mock()
        self.assertEqual(record['status'],'failed'); run.assert_not_called()

    def test_timeout_is_failure(self):
        with patch.object(suite.subprocess,'run',side_effect=subprocess.TimeoutExpired('python',30)):
            record=suite.run_case(suite.CASES[0],self.args,self.root)
        self.assertEqual(record['status'],'failed')
        self.assertIn('TimeoutExpired',record['error'])

    def test_changed_image_detected(self):
        def change(*args,**kwargs):
            self.args.image.write_bytes(b'changed')
            return NS(returncode=0,stdout=json.dumps(self.result),stderr='')
        with patch.object(suite.subprocess,'run',side_effect=change):
            record=suite.run_case(suite.CASES[0],self.args,self.root)
        self.assertEqual(record['status'],'failed')

    def test_aggregate_requires_every_case(self):
        output = StringIO()
        with patch.object(suite,'run_case',side_effect=[{'status':'passed'},{'status':'failed'}]), redirect_stdout(output):
            report=suite.run_suite(self.args,self.root)
        self.assertEqual((report['status'],report['selected'],report['passed'],report['failed']),('failed',2,1,1))
        self.assertEqual(output.getvalue().splitlines(), ['ort_cpu: passed', 'pytorch_cpu: failed'])
