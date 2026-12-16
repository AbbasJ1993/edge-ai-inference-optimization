"""Export the original YOLO11n detection checkpoint to static FP32 ONNX."""
import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=Path("weights/yolo11n.pt"))
    args = parser.parse_args()
    weights = args.weights.resolve()
    if not weights.is_file():
        parser.error(f"Missing checkpoint: {weights}")

    import onnx
    from ultralytics import YOLO

    model = YOLO(str(weights), task="detect")
    exported = Path(model.export(
        format="onnx",
        imgsz=640,
        batch=1,
        dynamic=False,
        opset=17,
        simplify=False,
        half=False,
        nms=False,
        device="cpu",
    ))
    onnx.checker.check_model(str(exported))
    print("ONNX graph validated:", exported.resolve())
    print("Model size (MiB):", round(exported.stat().st_size / 1024**2, 2))


if __name__ == "__main__":
    main()
