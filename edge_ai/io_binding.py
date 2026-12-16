"""Sequential, static-shape CUDA I/O policies for YOLO11n."""
import numpy as np

from edge_ai.contracts import INPUT_SHAPE, OUTPUT_SHAPE

MODES = {
    'session_run': (True, True),
    'bound_host_io': (True, True),
    'bound_resident_input': (False, True),
    'bound_resident_io': (False, False),
}


def mode_order(round_number):
    if round_number < 1:
        raise ValueError('Rounds start at one')
    modes = list(MODES)
    return [modes[(i + round_number - 1) % 4] for i in (0, 1, 3, 2)]


def validate_input(tensor):
    if (not isinstance(tensor, np.ndarray) or tensor.shape != INPUT_SHAPE
            or tensor.dtype != np.float32 or not tensor.flags.c_contiguous):
        raise ValueError('Expected contiguous FP32 input [1,3,640,640]')


class BoundRunner:
    """Owns reusable device buffers. Not thread-safe; output is overwritten each run."""
    def __init__(self, backend, tensor, mode, ort):
        if mode not in MODES or mode == 'session_run':
            raise ValueError('Expected a bound mode')
        validate_input(tensor)
        self.backend = backend
        self.mode = mode
        self.input_gpu = ort.OrtValue.ortvalue_from_numpy(tensor, 'cuda', 0)
        self.output_gpu = ort.OrtValue.ortvalue_from_shape_and_type(
            list(OUTPUT_SHAPE), np.float32, 'cuda', 0)
        self.binding = backend.session.io_binding()
        self.binding.bind_ortvalue_input(backend.input_name, self.input_gpu)
        self.binding.bind_ortvalue_output(backend.output_name, self.output_gpu)
        self.binding.synchronize_inputs()

    def upload(self, tensor):
        self.input_gpu.update_inplace(tensor)
        self.binding.synchronize_inputs()

    def execute(self, tensor):
        upload, download = MODES[self.mode]
        if upload:
            self.upload(tensor)
        self.backend.session.run_with_iobinding(self.binding)
        self.binding.synchronize_outputs()
        if download:
            return self.readback()
        # Device-resident result, not a CPU array. Caller must consume before reuse.
        return self.output_gpu

    def readback(self):
        return self.binding.copy_outputs_to_cpu()[0]

    def pointers(self):
        return [int(self.input_gpu.data_ptr()), int(self.output_gpu.data_ptr())]
