# Deep Learning Inference Optimization

**A comparative study of ONNX Runtime, CUDA, and TensorRT**

[![CI](https://github.com/AbbasJ1993/edge-ai-inference-optimization/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/AbbasJ1993/edge-ai-inference-optimization/actions/workflows/ci.yml)
[![Tests](https://img.shields.io/badge/tests-155%20passed-brightgreen.svg)](TESTING.md)
[![Coverage](https://img.shields.io/badge/coverage-87.12%25-brightgreen.svg)](docs/reports/coverage.json)
[![Python](https://img.shields.io/badge/CI%20tested-Python%203.12%20%7C%203.13-blue.svg)](CI.md)
[![License: AGPL v3](https://img.shields.io/badge/License-AGPL_v3-blue.svg)](LICENSE)

A reusable, synchronous YOLO11n inference library and reproducible model-level benchmarking project. It compares PyTorch and ONNX Runtime on CPU and CUDA, ONNX Runtime graph optimization and I/O binding, and native TensorRT FP32 and mixed FP16/FP32 engines. It is the inference component of a separate computer vision serving project; HTTP serving and concurrent workload benchmarks are outside this repository's measured scope.

## Results at a glance

Reference hardware: Windows 11, Intel Core i7-11370H, NVIDIA GeForce RTX 3070 Laptop GPU. Final experiments: 2026-12-14; batch 1, static 640×640 input, 50 warm-up calls and 500 timed calls per block, five rounds per configuration (8 experiments, 26 configurations, 65,000 timed inferences). Four CPU threads where applicable. Measurements are sequential raw inference, not end-to-end video or HTTP latency.

| Paired experiment | Baseline mean | Optimized mean | Mean latency reduction |
| --- | ---: | ---: | ---: |
| PyTorch CPU → ORT CPU | 58.292 ms | 33.831 ms | 41.96% |
| PyTorch CUDA → ORT CUDA (host I/O) | 10.366 ms | 6.335 ms | 38.89% |
| ORT CUDA → TensorRT FP32 (host I/O) | 6.622 ms | 4.791 ms | 27.65% |
| TensorRT FP32 → Mixed (host I/O) | 5.041 ms | 4.041 ms | 19.84% |
| TensorRT FP32 → Mixed (resident I/O) | 3.263 ms | 2.265 ms | 30.58% |

Each comparison uses its own experimental baseline, not a cumulative speedup. Host I/O includes required host/device transfers; resident I/O excludes them. Mixed resident throughput reached 441.25 images/s, but P99 increased 10.81% versus its paired FP32 baseline. Serialized engine size decreased from 159.54 to 84.21 MiB; this is not a VRAM measurement. Host-to-host I/O binding was slower than session.run in the measured experiment (+8.67% mean latency).

![Host I/O latency overview](docs/figures/01_host_latency.png)

![Paired TensorRT precision results](docs/figures/09_trt_precision.png)

[Full technical analysis](STEP_03_8.md) · [Published evidence and figures](docs/README.md) · [All configurations](docs/benchmark_results/final_summary.csv)

## Library architecture

![Library architecture: shared preprocessing, managed inference backends and postprocessing](docs/architecture/library_architecture.png)

The public host-to-host interface accepts CPU NumPy FP32 `(1, 3, 640, 640)` and returns an independent CPU NumPy FP32 `(1, 84, 8400)` array. Shared postprocessing supports class-aware NMS and coordinate restoration. Managed calls are serialized per instance; TensorRT and ORT bound host mode use an owner thread. Runtime configuration prevents conflicting PyTorch thread policies in one process. Optional runtimes are loaded only when needed. Low-level benchmark paths remain separate from the managed API.

## Quick start (CPU)

From the repository root with Python 3.12 (PowerShell):

```powershell
py -3.12 -m venv .venv-ort-cpu
$python = (Resolve-Path '.\.venv-ort-cpu\Scripts\python.exe').Path
& $python -m pip install ".[ort-cpu]"
& $python -m pip check
```

Supply a trusted static FP32 YOLO11n ONNX model (COCO, batch 1, 640×640, raw predictions, no embedded NMS) at `weights/yolo11n.onnx` and an input image at `test_data/ai_generated_car.jpg`. The repository does not bundle model weights or serialized engines. If the test image is not available, supply an image and adjust the path. For export instructions see [Step 3.1](STEP_03_1.md). Exact benchmark reproduction requires the recorded input/model hashes and compatible runtime versions, not just any YOLO export.

```python
from edge_ai.config import BackendConfig
from edge_ai.backend_adapters import create_backend_from_config
from edge_ai.preprocessing import load_image_tensor

config = BackendConfig("ort_cpu", "weights/yolo11n.onnx", threads=4)
tensor = load_image_tensor("test_data/ai_generated_car.jpg")
with create_backend_from_config(config) as backend:
    output = backend.predict(tensor)
    print(output.shape, output.dtype)
```

Supported backend names: `ort_cpu`, `ort_cuda`, `ort_cuda_bound`, `pytorch_cpu`, `pytorch_cuda`, `tensorrt`. Use separate environments for CPU and GPU ONNX Runtime; never install both ORT distributions together. PyTorch requires the appropriate device-specific wheels; CUDA and TensorRT require compatible NVIDIA drivers and native libraries. See [package installation and build instructions](PACKAGE_README.md) and [technical setup notes](#experiment-guides).

## Validation and CI

| Check | Recorded local result |
| --- | --- |
| Hardware-independent tests | 155/155 passed |
| Statement / branch coverage | 88.97% / 80.22% |
| Combined coverage | 87.12% (gate: 85%) |
| Real YOLO managed-backend smoke tests | 7/7 passed on Windows |
| Final benchmark parity acceptance | 115/115 records passed |
| Wheel and sdist validation | Passed; v1.0.0, 17 modules, AGPL-3.0-only and notices verified |
| Installed-package real-model integration | 7/7 passed on v1.0.0; all 17 installed modules verified in every case |
| Fresh consumer installation | ORT CPU extra installed and tested in a new environment |

The numerical parity result uses the recorded acceptance criteria, including mixed-precision detection parity; 10 mixed-precision raw FP32-tolerance diagnostics failed as documented in the technical analysis. This is not a dataset-level accuracy test. The smoke tests check functional contracts, not parallel throughput or sustained VRAM use. CI is configured for Windows and Ubuntu, Python 3.12/3.13 unit tests, synthetic ORT CPU integration, and package validation. The [first hosted CI run](https://github.com/AbbasJ1993/edge-ai-inference-optimization/actions/runs/49850610678) passed all seven job instances (commit `7da0043`, 43 seconds, seven artifacts). This includes synthetic ORT CPU integration on both operating systems and package build, validation and isolated import on Ubuntu. On 2026-12-17, all seven real-model smoke cases also passed using the rebuilt development wheel installed in five dedicated environments, with isolated execution outside the checkout. The ORT CPU extra was installed from scratch; the other runtimes were already provisioned. The [installed-package evidence summary](docs/reports/installed_package_summary.json) records the verified wheel and model hashes, runtime versions and functional results. On the same date, all seven cases also passed on the final `1.0.0` wheel, with a new ORT CPU consumer environment and the same four pre-provisioned runtime environments. The recorded detections and model/image hashes matched the development-wheel results in every case. See [v1.0.0 package validation](docs/reports/package_validation_v1.0.0.json) and [v1.0.0 installed integration](docs/reports/installed_package_summary_v1.0.0.json). This is not a clean-install test of every GPU dependency or a serving performance test.

See [testing instructions](TESTING.md), [CI design](CI.md), [coverage evidence](docs/reports/coverage.json) and [integration evidence](docs/reports/integration_report.json).

## Repository layout

```text
edge_ai/           Reusable inference library
scripts/           Export, benchmarking and validation tools
tests/            Hardware-independent test suite
docs/             Curated benchmark evidence, figures and reports
benchmark_results/ Generated local results (ignored by Git)
weights/          Local model assets (ignored except placeholder)
test_data/        Test image and attribution, where provided
.github/workflows/ CI configuration
```

The root output directory is intentionally ignored. Published evidence under `docs/` is a preserved snapshot; new experiments should write to `benchmark_results/`, not overwrite that snapshot. See [re-analysis instructions](docs/README.md) to aggregate the published evidence without running GPU inference. Raw latency samples, full profiles and engines are not included.

## Experiment guides

| Stage | Documentation |
| --- | --- |
| 3.1 | [ONNX export and CPU smoke](STEP_03_1.md) |
| 3.2 | [CPU benchmarking](STEP_03_2_1.md), [detection parity](STEP_03_2_2.md) |
| 3.3 | [CUDA smoke](STEP_03_3_1.md), [ORT device comparison](STEP_03_3_2.md), [GPU backends](STEP_03_3_3.md) |
| 3.4 | [Graph optimization](STEP_03_4.md) |
| 3.5 | [I/O binding](STEP_03_5.md) |
| 3.6 | [TensorRT smoke](STEP_03_6_1.md), [FP32 comparison](STEP_03_6_2.md), [mixed export](STEP_03_6_3.md), [precision comparison](STEP_03_6_4.md) |
| 3.7 | Jetson deployment deferred to future work: physical hardware unavailable |
| 3.8 | [Final benchmark and analysis](STEP_03_8.md) |
| 3.9 | [Package API](PACKAGE_README.md), [tests](TESTING.md), [CI](CI.md) |

## Limitations and release status

One fixed image and one hardware platform were used for the final model-level experiments. No mAP evaluation, sustained memory profiling, Jetson deployment, HTTP load testing, or actual CUDA Graph capture/replay was measured. Cross-experiment comparisons are descriptive; use paired comparisons for speedups. The managed interface introduces validation, copying and scheduling overhead that has not been separately benchmarked. Version `1.0.0` passed archive and license validation and all seven installed-wheel integration cases. See the [release validation evidence](docs/reports/installed_package_summary_v1.0.0.json) and [GitHub Releases](https://github.com/AbbasJ1993/edge-ai-inference-optimization/releases) for distribution availability. See [CHANGELOG.md](CHANGELOG.md) and [third-party notices](THIRD_PARTY_NOTICES.md).

### Future work: NVIDIA Jetson

Jetson deployment and hardware-specific benchmarking (Step 3.7) were deferred because physical hardware was unavailable. Once a compatible Jetson device is available, the plan is to validate the JetPack/CUDA/TensorRT environment, rebuild compatible engines as needed, and evaluate numerical parity, latency, throughput, memory use, power and thermal behavior. No Jetson deployment or performance result is claimed in this release. This work is separate from the upcoming inference-serving benchmark.

## License

Copyright © 2026 Abbas Jalilian.

This project is licensed under the GNU Affero General Public License v3.0 (AGPL-3.0-only).

See the [LICENSE](LICENSE) file for the full license text.

Third-party dependencies, pretrained models, and external assets remain subject to their respective licenses. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for the distribution boundary and downstream use considerations.
