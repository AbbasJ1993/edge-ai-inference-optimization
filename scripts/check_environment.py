"""Report package versions and available execution providers."""
import platform
import sys
from importlib.metadata import PackageNotFoundError, version


def main() -> None:
    print("Python:", sys.version)
    print("Platform:", platform.platform())
    for name in ("torch", "torchvision", "ultralytics", "onnx",
                 "onnxruntime", "onnxruntime-gpu", "numpy", "Pillow"):
        try:
            print(f"{name}: {version(name)}")
        except PackageNotFoundError:
            print(f"{name}: not installed")

    import torch
    import onnxruntime as ort

    print("PyTorch CUDA build:", torch.version.cuda)
    print("PyTorch CUDA available:", torch.cuda.is_available())
    print("ORT available providers:", ort.get_available_providers())
    if "CPUExecutionProvider" not in ort.get_available_providers():
        raise RuntimeError("CPUExecutionProvider is unavailable.")


if __name__ == "__main__":
    main()
