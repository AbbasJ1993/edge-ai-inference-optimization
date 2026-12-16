# Step 3.1 — ONNX export and CPU smoke test

Historical setup guide for the initial experiment. Later stages implement parity, postprocessing, GPU backends and packaging; see the [current project overview](README.md).

This is an independent companion to Computer Vision Inference API, not a
replacement for it. No FastAPI source has been changed. The previous checkpoint
and test image are reused to establish a controlled experiment.

## Setup (Windows PowerShell, Python 3.12)

Extract this repository and open its root directory. Copy these two files from
your final API project, preserving the relative paths:

- `weights/yolo11n.pt`
- `test_data/ai_generated_car.jpg`

Weights are not redistributed. If the test image is already present, reuse it; otherwise supply the matching image. Keep the original test-data attribution and review model/software licensing before publishing.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-cpu.txt
python -m pip check
python -m scripts.check_environment
python -m unittest discover -s tests -v
python -m scripts.export_onnx
python -m scripts.smoke_test_onnx
python -m pip freeze > requirements-lock.txt
nvidia-smi
```

If PowerShell activation is restricted, use the venv Python directly:
`.\.venv\Scripts\python.exe -m ...`.

Only the CPU ONNX Runtime package is needed here. Do not simultaneously install
onnxruntime-gpu in this environment. CUDA setup is a separate step, after
checking GPU driver, CUDA and cuDNN compatibility. PyTorch's CPU wheel reporting
CUDA unavailable is expected in this environment.

## Export and smoke-test expectations

- Model: original COCO YOLO11n detection checkpoint, FP32.
- Batch: 1, input: 640x640, static shapes.
- ONNX opset 17, simplification off, embedded NMS off.
- Input tensor: `[1, 3, 640, 640]`, RGB NCHW, FP32, range [0, 1].
- Raw output: `[1, 84, 8400]` for standard 80-class YOLO11n.
- ONNX graph checker succeeds; ONNX Runtime executes on CPU with finite output.

The output has 4 xywh box coordinates and 80 class scores per candidate.
It is not a list of final detections. No NMS, coordinate restoration, mAP,
or numerical PyTorch parity has been implemented yet.

We use shared Pillow RGB letterbox preprocessing for the raw-engine experiments.
It is not guaranteed pixel-identical to the previous Ultralytics (OpenCV)
preprocessing. In the next step all backends will receive the exact same
preprocessed tensor, before separately validating detection parity.

The first-call time is a smoke-test diagnostic, not steady-state latency.

## Roadmap

1. CPU export and smoke test (this step).
2. Comparable raw PyTorch and ORT CPU baseline; output parity and postprocessing.
3. ORT CUDA EP with provider verification, warm-up, latency and throughput.
4. Graph optimizations, profiling and CPU/GPU data transfer; I/O binding.
5. TensorRT FP32 and FP16 if compatible; optional later INT8 calibration.
6. Deployment on Jetson if its JetPack supports the required runtime.
7. Adapter integration with the existing Detector Protocol, end-to-end benchmark.

Track hardware, software versions, model hash and input configuration with
future benchmark results. Do not infer detection accuracy or speedups from a
single successful execution.
