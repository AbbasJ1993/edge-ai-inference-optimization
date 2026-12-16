import sys
import unittest
from collections import Counter
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image
from edge_ai.preprocessing import letterbox_tensor_with_transform
from scripts._graph_worker import LEVELS, graph_stats, verify_events
from scripts.compare_graph_optimizations import level_order, check_parity


class GraphOptimizationTests(unittest.TestCase):
    def test_balanced_order(self):
        rows = [level_order(r) for r in range(1,5)]
        self.assertTrue(all(set(row)==set(LEVELS) for row in rows))
        self.assertTrue(all(set(col)==set(LEVELS) for col in zip(*rows)))
        self.assertEqual(len(set(pair for row in rows for pair in zip(row,row[1:]))),12)
        self.assertEqual(level_order(5),rows[0])

    def test_invalid_round(self):
        with self.assertRaises(ValueError): level_order(0)

    def test_provider_verification(self):
        verify_events('cpu', {'CPUExecutionProvider': 10})
        verify_events('cuda', {'CUDAExecutionProvider': 10,'CPUExecutionProvider': 2})
        with self.assertRaises(RuntimeError): verify_events('cuda', {'CPUExecutionProvider': 10})
        with self.assertRaises(RuntimeError): verify_events('cpu', {'CPUExecutionProvider': 10,'CUDAExecutionProvider': 2})

    def test_graph_stats_domain(self):
        nodes=[SimpleNamespace(domain='',op_type='Conv'),SimpleNamespace(domain='com.microsoft',op_type='FusedConv'),SimpleNamespace(domain='',op_type='Conv')]
        fake=SimpleNamespace(load=lambda *args,**kwargs: SimpleNamespace(graph=SimpleNamespace(node=nodes)))
        with patch.dict(sys.modules,{'onnx':fake}):
            self.assertEqual(graph_stats('x'),{'node_count':3,'operators':{'ai.onnx::Conv':2,'com.microsoft::FusedConv':1}})

    def setUp(self):
        _,self.transform=letterbox_tensor_with_transform(Image.new('RGB',(640,640)))
        self.settings={'confidence':.5,'iou_threshold':.45,'max_det':300}
        self.raw=np.zeros((1,84,8400),dtype=np.float32)
        self.raw[0,:4,0]=[320,320,100,100]; self.raw[0,6,0]=.9

    def test_parity_pass(self):
        report=check_parity(self.raw,self.raw.copy(),self.transform,self.settings)
        self.assertTrue(report['passed'])
        self.assertEqual(report['detection_parity']['matched_count'],1)

    def test_parity_fail(self):
        changed=self.raw.copy(); changed[0,6,0]=.6
        self.assertFalse(check_parity(self.raw,changed,self.transform,self.settings)['passed'])

    def test_empty_is_not_evidence(self):
        raw=np.zeros_like(self.raw)
        self.assertFalse(check_parity(raw,raw,self.transform,self.settings)['passed'])

if __name__=='__main__': unittest.main()
