"""Execute a real image through ONNX Runtime CPU and check the raw contract."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
from edge_ai.preprocessing import load_image_tensor


def validate_output(output: np.ndarray) -> None:
    # Contract of COCO YOLO11n at 640x640, batch 1, raw (no embedded NMS).
    if output.shape != (1, 84, 8400):
        raise ValueError(f"Unexpected output shape: {output.shape}")
    if output.dtype != np.float32:
        raise ValueError(f"Expected FP32, got {output.dtype}")
    if not np.isfinite(output).all():
        raise ValueError("Output contains NaN or infinity")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("weights/yolo11n.onnx"))
    parser.add_argument("--image", type=Path, default=Path("test_data/ai_generated_car.jpg"))
    args = parser.parse_args()
    for path in (args.model, args.image):
        if not path.is_file():
            parser.error(f"Missing file: {path}")

    import onnxruntime as ort

    session = ort.InferenceSession(str(args.model), providers=["CPUExecutionProvider"])
    print("Active session providers:", session.get_providers())
    inputs = session.get_inputs()
    outputs = session.get_outputs()
    for item in inputs:
        print("Input:", item.name, item.shape, item.type)
    for item in outputs:
        print("Output:", item.name, item.shape, item.type)

    if len(inputs) != 1 or len(outputs) != 1:
        raise ValueError("Expected one input and one raw detection output.")
    model_input = inputs[0]
    if model_input.shape != [1, 3, 640, 640] or model_input.type != "tensor(float)":
        raise ValueError("Expected a static FP32 input [1,3,640,640].")

    tensor = load_image_tensor(args.image)
    start = perf_counter()
    output = session.run([outputs[0].name], {model_input.name: tensor})[0]
    elapsed = (perf_counter() - start) * 1000
    validate_output(output)
    print("Actual tensor:", tensor.shape, tensor.dtype)
    print("Actual output:", output.shape, output.dtype)
    print(f"First run session.run() wall time: {elapsed:.3f} ms (not a benchmark)")
    print("SMOKE TEST PASSED — raw output only; no NMS or accuracy validation.")


if __name__ == "__main__":
    main()
