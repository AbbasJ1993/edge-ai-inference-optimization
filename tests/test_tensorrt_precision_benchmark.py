import hashlib
from pathlib import Path
import tempfile
import unittest
import numpy as np
from scripts.compare_tensorrt_precision import (MODES, order, verify_reports,
    verify_block, candidate_diagnostics, pair_passes, INPUT_SHAPE, OUTPUT_SHAPE, SETTINGS, MIN_IOU, SCORE_ATOL)
from scripts.smoke_test_tensorrt import sha256

class PrecisionBenchmarkTests(unittest.TestCase):
    def test_balanced_order(self):
        rows=[order(r) for r in range(1,5)]
        for col in zip(*rows): self.assertEqual(set(col),set(MODES))
        pairs=[pair for row in rows for pair in zip(row,row[1:])]
        self.assertEqual(len(set(pairs)),12)
        with self.assertRaises(ValueError): order(0)

    def test_candidate_diagnostics(self):
        ref=np.zeros(OUTPUT_SHAPE,np.float32); actual=ref.copy()
        ref[0,4,0]=actual[0,4,0]=.9
        ref[0,4,1]=.4; actual[0,4,1]=.6
        actual[0,0,0]=.5; actual[0,2,2]=23
        report=candidate_diagnostics(ref,actual)
        self.assertEqual(report['reference_above_threshold'],1)
        self.assertEqual(report['actual_above_threshold'],2)
        self.assertEqual(report['threshold_crossings'],1)
        self.assertEqual(report['high_score_union_max_box_error'],.5)
        self.assertEqual(report['worst_raw_candidate_index'],2)
        self.assertEqual(report['worst_raw_box_component'],'width')
        self.assertEqual(report['worst_raw_box_error'],23)
        self.assertEqual(report['worst_raw_candidate_actual_score'],0)

    def test_empty_high_score_set(self):
        ref=np.zeros(OUTPUT_SHAPE,np.float32)
        report=candidate_diagnostics(ref,ref)
        self.assertIsNone(report['high_score_union_max_box_error'])
        self.assertEqual(report['union_above_threshold'],0)

    def test_candidate_nonfinite(self):
        ref=np.zeros(OUTPUT_SHAPE,np.float32); actual=ref.copy(); actual[0,0,0]=np.inf
        with self.assertRaises(ValueError): candidate_diagnostics(ref,actual)

    def test_timing_validation(self):
        block={'tensorrt_version':'11.5','stable_buffer_addresses':True,
            'changed_input_changes_output':True,'restore_parity':True,'last_output_parity':True,
            'host_output_reused':True,'samples_ms':[1,2],'wall_ms':3.1}
        verify_block(block,2,'11.5','host')
        for changed in ({'wall_ms':float('nan')},{'samples_ms':[1,-1]}, {'samples_ms':[1]},
                        {'stable_buffer_addresses':False},{'last_output_parity':False}):
            with self.assertRaises(ValueError): verify_block({**block,**changed},2,'11.5','host')
        with self.assertRaises(ValueError): verify_block(block,2,'11.5','resident')

    def test_cross_precision_gate(self):
        match={'passed':True,'both_empty':False,'reference_count':1}
        raw={'passed':False}
        self.assertTrue(pair_passes(raw,match,True))
        self.assertFalse(pair_passes(raw,match,False))
        self.assertFalse(pair_passes(raw,{**match,'passed':False},True))
        self.assertFalse(pair_passes(raw,{**match,'both_empty':True},True))
        self.assertTrue(pair_passes({'passed':True},match,False))

    def test_report_chain(self):
        with tempfile.TemporaryDirectory() as d:
            paths=[Path(d)/n for n in ('source','converted','image','fp','mixed')]
            for i,p in enumerate(paths): p.write_bytes(bytes([i+1]))
            model,converted,image,fp_engine,mixed_engine=paths
            tensor=np.zeros(INPUT_SHAPE,np.float32)
            common={'status':'passed','tf32_enabled':False,'device_id':0,
                'image_sha256':sha256(image),'tensor_sha256':hashlib.sha256(tensor.tobytes()).hexdigest(),
                'input_shape':list(INPUT_SHAPE),'output_shape':list(OUTPUT_SHAPE),'output_dtype':'float32',
                'tensorrt_version':'11.5','workspace_mib':1024}
            fp={**common,'precision':'FP32 network','model_sha256':sha256(model),
                'engine_sha256':sha256(fp_engine),'engine_bytes':1}
            conv={'status':'passed','keep_io_types':True,'source_model_sha256':sha256(model),
                'source_model_bytes':1,'mixed_model_sha256':sha256(converted),'mixed_model_bytes':1}
            mixed={**common,'precision':'explicit mixed FP16/FP32 network; FP32 I/O',
                'source_model_sha256':sha256(model),'mixed_model_sha256':sha256(converted),
                'fp32_engine_sha256':sha256(fp_engine),'fp32_engine_bytes':1,
                'engine_sha256':sha256(mixed_engine),'engine_bytes':1,'execution_passed':True,
                'postprocessing':SETTINGS,'detection_acceptance':{'min_iou':MIN_IOU,'score_atol':SCORE_ATOL},
                'detection_parity':{'passed':True,'both_empty':False,'reference_count':1}}
            args=(model,converted,image,tensor,fp_engine,mixed_engine)
            verify_reports(fp,mixed,conv,*args)
            for bad in ({'fp32_engine_sha256':'invalid'},{'workspace_mib':512},
                        {'detection_parity':{'passed':True,'both_empty':True,'reference_count':0}}):
                with self.assertRaises(ValueError): verify_reports(fp,{**mixed,**bad},conv,*args)
            mixed_engine.write_bytes(b'changed')
            with self.assertRaises(ValueError): verify_reports(fp,mixed,conv,*args)

if __name__=='__main__': unittest.main()
