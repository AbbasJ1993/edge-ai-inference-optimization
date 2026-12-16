import unittest
import numpy as np
from scripts.export_mixed_precision import blocked_ops, check_io
from scripts.smoke_test_tensorrt_mixed import error_stats, require_fields, detection_gate
from scripts.smoke_test_tensorrt import OUTPUT_SHAPE
from types import SimpleNamespace as NS

class MixedTests(unittest.TestCase):
    def test_block_policy(self):
        result = blocked_ops(['Resize','Softmax'])
        self.assertIn('Resize', result)
        self.assertIn('Div', result)
        self.assertEqual(result.count('Softmax'),1)
        self.assertNotIn('Conv', result)
    def test_io_contract(self):
        def info(name, shape, dtype=1):
            return NS(name=name,type=NS(tensor_type=NS(elem_type=dtype,shape=NS(dim=[NS(dim_value=d) for d in shape]))))
        model=NS(graph=NS(input=[info('images',(1,3,640,640))],output=[info('output0',OUTPUT_SHAPE)]))
        onnx=NS(TensorProto=NS(FLOAT=1))
        check_io(model,onnx)
        model.graph.output[0].type.tensor_type.elem_type=10
        with self.assertRaises(ValueError): check_io(model,onnx)
    def test_error_partition(self):
        ref=np.zeros(OUTPUT_SHAPE,np.float32); actual=ref.copy()
        actual[0,0,0]=2; actual[0,4,0]=.5
        report=error_stats(ref,actual)
        self.assertEqual(report['boxes']['max_abs_error'],2)
        self.assertEqual(report['class_scores']['max_abs_error'],.5)
    def test_nonfinite_rejected(self):
        ref=np.zeros(OUTPUT_SHAPE,np.float32); actual=ref.copy(); actual[0,0,0]=np.inf
        with self.assertRaises(ValueError): error_stats(ref,actual)
    def test_hash_guard(self):
        require_fields({'status':'passed'}, {'status':'passed'})
        with self.assertRaises(ValueError): require_fields({'hash':'a'}, {'hash':'b'})
    def test_gate_nonempty(self):
        self.assertTrue(detection_gate({'passed':True,'both_empty':False,'reference_count':1}))
        self.assertFalse(detection_gate({'passed':True,'both_empty':True,'reference_count':0}))
        self.assertFalse(detection_gate({'passed':False,'both_empty':False,'reference_count':1}))

if __name__=='__main__': unittest.main()
