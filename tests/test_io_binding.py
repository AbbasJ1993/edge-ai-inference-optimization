import unittest
from types import SimpleNamespace
from unittest.mock import Mock
import numpy as np
from edge_ai.io_binding import (BoundRunner, MODES, INPUT_SHAPE,
                               OUTPUT_SHAPE, mode_order, validate_input)


class IOBindingTests(unittest.TestCase):
    def setUp(self):
        self.tensor = np.zeros(INPUT_SHAPE, dtype=np.float32)
        self.input_gpu = Mock()
        self.output_gpu = Mock()
        self.input_gpu.data_ptr.return_value = 10
        self.output_gpu.data_ptr.return_value = 20
        self.binding = Mock()
        self.output = np.zeros(OUTPUT_SHAPE, dtype=np.float32)
        self.binding.copy_outputs_to_cpu.return_value = [self.output]
        self.session = Mock()
        self.session.io_binding.return_value = self.binding
        self.ort = Mock()
        self.ort.OrtValue.ortvalue_from_numpy.return_value = self.input_gpu
        self.ort.OrtValue.ortvalue_from_shape_and_type.return_value = self.output_gpu
        self.backend = SimpleNamespace(session=self.session,input_name='images',output_name='output0')

    def runner(self, mode):
        r = BoundRunner(self.backend,self.tensor,mode,self.ort)
        self.binding.reset_mock(); self.session.reset_mock(); self.input_gpu.reset_mock()
        return r

    def test_device_buffers_are_bound_once(self):
        r = BoundRunner(self.backend,self.tensor,'bound_host_io',self.ort)
        self.binding.bind_ortvalue_input.assert_called_once_with('images',self.input_gpu)
        self.binding.bind_ortvalue_output.assert_called_once_with('output0',self.output_gpu)
        self.ort.OrtValue.ortvalue_from_shape_and_type.assert_called_once_with(list(OUTPUT_SHAPE),np.float32,'cuda',0)
        self.assertEqual(r.pointers(),[10,20])

    def test_host_io_copies_each_iteration(self):
        r=self.runner('bound_host_io')
        self.assertIs(r.execute(self.tensor),self.output)
        self.assertIs(r.execute(self.tensor),self.output)
        self.assertEqual(self.input_gpu.update_inplace.call_count,2)
        self.assertEqual(self.binding.synchronize_inputs.call_count,2)
        self.assertEqual(self.session.run_with_iobinding.call_count,2)
        self.assertEqual(self.binding.synchronize_outputs.call_count,2)
        self.assertEqual(self.binding.copy_outputs_to_cpu.call_count,2)
        self.binding.bind_ortvalue_input.assert_not_called()

    def test_resident_input_only_downloads(self):
        r=self.runner('bound_resident_input')
        self.assertIs(r.execute(self.tensor),self.output)
        self.input_gpu.update_inplace.assert_not_called()
        self.binding.copy_outputs_to_cpu.assert_called_once()
        self.binding.synchronize_outputs.assert_called_once()

    def test_resident_io_has_no_timed_copy(self):
        r=self.runner('bound_resident_io')
        self.assertIs(r.execute(self.tensor),self.output_gpu)
        self.input_gpu.update_inplace.assert_not_called()
        self.binding.copy_outputs_to_cpu.assert_not_called()
        self.binding.synchronize_outputs.assert_called_once()
        self.assertIs(r.readback(),self.output)
        self.binding.copy_outputs_to_cpu.assert_called_once()

    def test_host_io_order(self):
        r=self.runner('bound_host_io')
        tracker=Mock()
        tracker.attach_mock(self.input_gpu.update_inplace,'upload')
        tracker.attach_mock(self.binding.synchronize_inputs,'sync_in')
        tracker.attach_mock(self.session.run_with_iobinding,'run')
        tracker.attach_mock(self.binding.synchronize_outputs,'sync_out')
        tracker.attach_mock(self.binding.copy_outputs_to_cpu,'download')
        r.execute(self.tensor)
        self.assertEqual([x[0] for x in tracker.mock_calls],['upload','sync_in','run','sync_out','download'])

    def test_balanced_order(self):
        orders=[mode_order(i) for i in range(1,5)]
        for column in zip(*orders): self.assertEqual(set(column),set(MODES))
        pairs=[(a,b) for row in orders for a,b in zip(row,row[1:])]
        self.assertEqual(len(set(pairs)),12)
        self.assertEqual(mode_order(5),orders[0])
        with self.assertRaises(ValueError): mode_order(0)

    def test_input_contract(self):
        validate_input(self.tensor)
        for bad in [self.tensor.astype(np.float64), self.tensor[:,:,:-1,:], self.tensor[:,:,:,::-1]]:
            with self.assertRaises(ValueError): validate_input(bad)

    def test_invalid_mode(self):
        with self.assertRaises(ValueError): self.runner('session_run')

if __name__ == '__main__': unittest.main()
