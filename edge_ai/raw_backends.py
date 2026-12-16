"""Small backend contract for raw, batch-1 FP32 YOLO11n inference."""
from pathlib import Path

import numpy as np

from edge_ai.contracts import RawBackend, validate_raw_output  # compatibility exports
from edge_ai.runtime_config import configure_pytorch


class PyTorchCPUBackend:
    def __init__(self, path: Path, threads: int):
        import torch

        # Set before model loading, forward calls, and inter-op work.
        configure_pytorch(torch, threads)
        from ultralytics import YOLO

        self.torch = torch
        self.model = YOLO(str(path), task="detect").model.to("cpu").float().eval()
        # The Ultralytics exporter also fuses eligible layers.
        self.model.fuse(verbose=False)
        self.model.eval()

    def predict(self, tensor: np.ndarray) -> np.ndarray:
        with self.torch.inference_mode():
            result = self.model(self.torch.from_numpy(tensor))
            if isinstance(result, (tuple, list)):
                result = result[0]
            if not isinstance(result, self.torch.Tensor):
                raise TypeError("Expected a raw YOLO detection tensor")
            return result.detach().numpy()


class ONNXRuntimeCPUBackend:
    def __init__(self, path: Path, threads: int):
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(
            str(path), sess_options=options, providers=["CPUExecutionProvider"]
        )
        if self.session.get_providers() != ["CPUExecutionProvider"]:
            raise RuntimeError(f"Unexpected providers: {self.session.get_providers()}")
        inputs, outputs = self.session.get_inputs(), self.session.get_outputs()
        if len(inputs) != 1 or len(outputs) != 1:
            raise ValueError("Expected one input and one raw output")
        if inputs[0].shape != [1, 3, 640, 640] or inputs[0].type != "tensor(float)":
            raise ValueError("Expected a static FP32 NCHW input")
        self.input_name = inputs[0].name
        self.output_name = outputs[0].name

    def predict(self, tensor: np.ndarray) -> np.ndarray:
        return self.session.run([self.output_name], {self.input_name: tensor})[0]
