# Edge AI Inference Optimization — Python library

Reusable inference distribution for Project 3 (version 1.0.0). The repository contains benchmark
scripts, tests, and technical reports; the installable distribution contains
the reusable `edge_ai` Python modules, distribution metadata and project license/notices.

## Contract

- Static YOLO11n COCO raw predictions, batch 1, NCHW FP32 input
  `(1, 3, 640, 640)` and CPU NumPy FP32 output `(1, 84, 8400)`.
- The managed API serializes calls per instance, validates tensors, returns
  independent output arrays and supports explicit `close()` or `with`.
- TensorRT and ORT bound host mode use an owner thread. Device-resident
  benchmark paths are not part of this public host-to-host interface.
- Load only trusted model weights and engines. Models, engines, images and
  native runtime libraries are not bundled. TensorRT plans are environment
  dependent; build compatible engines on the deployment hardware.

## Installation from the repository

Python 3.12 is the reference runtime (Windows). Python 3.13 is allowed for
core/unit tests; native backend support depends on available runtime wheels.
The dependency lower bounds are API requirements, not a fully tested matrix.
The project benchmark environments and their recorded versions remain the
reference for reproducing performance results.

```powershell
python -m pip install .
python -m pip install -e ".[ort-cpu]"
```

Choose one runtime environment at a time:

| Extra | Purpose |
| --- | --- |
| `ort-cpu` | ONNX Runtime CPU |
| `ort-cuda` | ONNX Runtime CUDA (matching CUDA/cuDNN must be provisioned) |
| `pytorch` | PyTorch and Ultralytics (select CPU/CUDA PyTorch wheels first) |
| `tensorrt` | Reference CUDA 13 TensorRT and CUDA Python versions |
| `benchmark` | Additional tools for repository-only export and plots |
| `dev` | Standard build frontend (`python -m build`) |

Do **not** install `ort-cpu` and `ort-cuda` together: their distributions
share the `onnxruntime` import namespace. There is intentionally no `all`
extra. Install appropriate PyTorch/torchvision wheels from the official
index for the target device before installing the `pytorch` extra; extras
cannot choose a device-specific package index. Provision the matching NVIDIA
CUDA/cuDNN libraries for the ORT GPU wheel and the required driver for GPU
backends. The ORT CUDA extra alone does not provision every native library.
Use the already validated separate runtime environments when reproducing
benchmarks. To avoid updating those dependencies, install the locally built
wheel with `--no-deps` only after confirming the environment is complete.

## Public API

```python
from edge_ai.backend_adapters import create_backend_from_config
from edge_ai.config import BackendConfig
from edge_ai.preprocessing import load_image_tensor

config = BackendConfig("ort_cpu", "path/to/yolo11n.onnx", threads=4)
tensor = load_image_tensor("path/to/image.jpg")
with create_backend_from_config(config) as backend:
    raw = backend.predict(tensor)
    print(raw.shape, raw.dtype)
```

Backend names: `ort_cpu`, `ort_cuda`, `ort_cuda_bound`, `pytorch_cpu`,
`pytorch_cuda`, `tensorrt`. CUDA device 0 is used by the current adapters.
PyTorch configuration is established once in a fresh process. Matching
thread policies may be reused; conflicting policies are rejected.
No automatic backend substitution. ORT CUDA can still assign individual
nodes to the CPU execution provider; use profiling to verify placement.

## Build and inspect

From the repository root in a build environment:

```powershell
python -m pip install build
python -m build
python -m scripts.verify_package_artifacts --dist dist
```

Run the repository unit suite separately with `python -m unittest discover
-s tests -v`. The distribution excludes tests, scripts, benchmark data, the curated `docs/`
folder, generated `ci_reports/`, and model assets. Review applicable third-party/model redistribution terms before publication.

## License

Copyright © 2026 Abbas Jalilian.

This project is licensed under the GNU Affero General Public License v3.0 (AGPL-3.0-only).

The full license text (`LICENSE`) and `THIRD_PARTY_NOTICES.md` accompany the distribution in its license metadata directory (wheel) or root (sdist).

Third-party dependencies, pretrained models, and external assets remain subject to their respective licenses.
