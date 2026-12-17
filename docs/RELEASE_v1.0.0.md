# v1.0.0 — Initial release

Reusable synchronous YOLO11n inference library and reproducible model-level benchmark study.

- Six backend names covering seven tested configurations: PyTorch CPU/CUDA, ORT CPU/CUDA/bound CUDA, TensorRT FP32 and mixed precision.
- Managed input/output validation, serialized inference, independent host outputs and explicit lifecycle.
- Eight experiments, 26 configurations, 65,000 timed calls; 115/115 parity acceptance records (not dataset accuracy).
- 155 hardware-independent tests; 87.12% recorded combined coverage; cross-platform CI.
- v1.0.0 wheel and sdist archive/license validation passed; 7/7 installed-wheel real-model cases passed, with 17 modules verified in each.
- AGPL-3.0-only; third-party notices included.

## Installation
Download the wheel and verify its SHA256 against `SHA256SUMS.txt`. In a Python 3.12 virtual environment, install with `python -m pip install "./edge_ai_inference_optimization-1.0.0-py3-none-any.whl[ort-cpu]"` for CPU inference. Other runtimes require separate compatible environments. Model weights and engines are not included.

## Scope and limitations
Sequential model-level benchmarks on Windows 11 / RTX 3070 Laptop GPU. Not HTTP throughput, dataset mAP, sustained memory profiling or Jetson performance. Jetson deployment deferred until hardware is available. Mixed resident I/O reduced mean latency by 30.58% versus paired FP32 but increased P99 by 10.81%.

See README.md, STEP_03_8.md and docs/README.md for evidence and setup.
