import unittest
from unittest.mock import Mock
from pathlib import Path
import tempfile
import hashlib
import numpy as np
from edge_ai.tensorrt_backend import TensorRTRunner
from scripts.compare_tensorrt_fp32 import order, MODES, verify_engine

class BenchmarkTests(unittest.TestCase):
    def test_order(self):
        rounds=[order(i) for i in range(1,5)]
        for pos in range(4): self.assertEqual(set(r[pos] for r in rounds),set(MODES))
        self.assertEqual(len({(r[i],r[i+1]) for r in rounds for i in range(3)}),12)
    def test_invalid_order(self):
        with self.assertRaises(ValueError): order(0)
    def runner(self):
        r=TensorRTRunner.__new__(TensorRTRunner); r.closed=False
        r.context=Mock(); r.context.execute_async_v3.return_value=True; r.stream=1
        r.output=np.empty((1,84,8400),np.float32)
        events=Mock(); r._upload=events.upload; r._download=events.download; r.sync=events.sync
        events.attach_mock(r.context.execute_async_v3,'execute')
        return r,events
    def test_host_order(self):
        r,e=self.runner(); x=object(); self.assertIs(r.execute(x,'host'),r.output)
        self.assertEqual([c[0] for c in e.mock_calls],['upload','execute','download','sync'])
    def test_resident_order(self):
        r,e=self.runner(); self.assertIsNone(r.execute(None,'resident'))
        self.assertEqual([c[0] for c in e.mock_calls],['execute','sync'])
    def test_failed_execution(self):
        r,e=self.runner(); r.context.execute_async_v3.return_value=False
        with self.assertRaises(RuntimeError): r.execute(None,'resident')
    def test_engine_provenance(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'data'; p.write_bytes(b'engine'); h=hashlib.sha256(b'engine').hexdigest()
            x=np.zeros((1,3,640,640),np.float32)
            report={'status':'passed','precision':'FP32 network','tf32_enabled':False,'device_id':0,'model_sha256':h,'image_sha256':h,'engine_sha256':h,
                    'tensor_sha256':hashlib.sha256(x.tobytes()).hexdigest(),'input_shape':[1,3,640,640],'output_shape':[1,84,8400],
                    'output_dtype':'float32','engine_bytes':6,'tensorrt_version':'11.5.0.63'}
            verify_engine(report,p,p,p,x)
            report['tf32_enabled']=True
            with self.assertRaises(ValueError): verify_engine(report,p,p,p,x)

if __name__=='__main__': unittest.main()
