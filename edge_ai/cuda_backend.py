"""CUDA implementation of the existing NumPy-to-NumPy RawBackend contract."""
from pathlib import Path

import numpy as np


class ONNXRuntimeCUDABackend:
    def __init__(self, path: Path, threads: int, *, profile_prefix: Path | None = None):
        import onnxruntime as ort

        if threads < 1:
            raise ValueError("threads must be positive")
        if "CUDAExecutionProvider" not in ort.get_available_providers():
            raise RuntimeError("CUDA EP unavailable")
        ort.preload_dlls(directory="")
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if profile_prefix is not None:
            options.enable_profiling = True
            options.profile_file_prefix = str(profile_prefix)
        self.session = ort.InferenceSession(
            str(path), sess_options=options,
            providers=[("CUDAExecutionProvider", {"device_id": 0, "use_tf32": 0}),
                       "CPUExecutionProvider"],
        )
        self.session.disable_fallback()
        active = self.session.get_providers()
        if not active or active[0] != "CUDAExecutionProvider":
            raise RuntimeError(f"CUDA initialization failed: {active}")
        self.cuda_options = self.session.get_provider_options()["CUDAExecutionProvider"]
        if self.cuda_options.get("use_tf32") != "0":
            raise RuntimeError("Could not verify TF32 disabled")
        inputs, outputs = self.session.get_inputs(), self.session.get_outputs()
        if (len(inputs) != 1 or len(outputs) != 1
                or inputs[0].shape != [1, 3, 640, 640]
                or inputs[0].type != "tensor(float)"
                or outputs[0].shape != [1, 84, 8400]
                or outputs[0].type != "tensor(float)"):
            raise ValueError("Unexpected static FP32 YOLO11n model contract")
        self.input_name = inputs[0].name
        self.output_name = outputs[0].name

    def predict(self, tensor: np.ndarray) -> np.ndarray:
        return self.session.run([self.output_name], {self.input_name: tensor})[0]
