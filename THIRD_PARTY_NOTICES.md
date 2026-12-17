# Third-party notices

This project’s original code is licensed under AGPL-3.0-only (see LICENSE). The following inventory identifies principal upstream components used by the library, optional backends, and repository tools. It is not a complete transitive-dependency SBOM or a legal determination of compatibility. Upstream license terms, notices and copyright statements remain applicable. Consult the license files supplied with the exact installed versions, including any bundled native libraries.

## Principal components

| Component | Role | Upstream license / terms | Official reference |
| --- | --- | --- | --- |
| NumPy | Core array operations | BSD-3-Clause; bundled components have additional notices | [License](https://github.com/numpy/numpy/blob/main/LICENSE.txt) |
| Pillow | Core image processing | MIT-CMU (historical PIL/Pillow permissive license); additional bundled notices | [License](https://github.com/python-pillow/Pillow/blob/main/LICENSE) |
| ONNX Runtime (CPU and GPU) | Optional inference runtime | MIT for upstream code; native dependencies may have separate terms | [License](https://github.com/microsoft/onnxruntime/blob/main/LICENSE) |
| PyTorch | Optional inference runtime | BSD-style upstream license; binary distributions contain separately licensed components | [License](https://github.com/pytorch/pytorch/blob/main/LICENSE) |
| torchvision | PyTorch environment | BSD-3-Clause; additional third-party terms may apply | [License](https://github.com/pytorch/vision/blob/main/LICENSE) |
| Ultralytics YOLO11 / Ultralytics | Model and optional PyTorch framework | AGPL-3.0 or separately agreed Enterprise terms; consult terms for code and model artifacts | [Licensing](https://www.ultralytics.com/license) |
| ONNX | Export and synthetic fixture tools | Apache-2.0 | [License](https://github.com/onnx/onnx/blob/main/LICENSE) |
| ONNX Converter Common | Mixed-precision conversion | MIT | [Upstream](https://github.com/microsoft/onnxconverter-common) |
| NVIDIA TensorRT | Optional native inference SDK | SDK software license agreement for native binaries; Apache-2.0 for upstream open-source components, not the entire SDK | [SDK 11.5 terms](https://docs.nvidia.com/deeplearning/tensorrt/11.5.0/reference/sla.html), [OSS license](https://github.com/NVIDIA/TensorRT/blob/main/LICENSE) |
| CUDA Python | Optional CUDA bindings | Apache-2.0 for upstream bindings | [License](https://github.com/NVIDIA/cuda-python/blob/main/LICENSE) |
| NVIDIA CUDA Toolkit / cuDNN | Provisioned native GPU libraries | NVIDIA SDK terms; redistribution subject to applicable conditions | [CUDA EULA](https://docs.nvidia.com/cuda/eula/index.html), [cuDNN SLA](https://docs.nvidia.com/cudnn/latest/reference/eula/) |
| Matplotlib | Benchmark figures | Matplotlib license (PSF-derived); additional bundled notices | [License](https://matplotlib.org/stable/project/license.html) |
| coverage.py | Test coverage | Apache-2.0 | [License](https://github.com/coveragepy/coveragepy/blob/main/LICENSE.txt) |
| setuptools / build | Packaging tools | MIT | [setuptools](https://github.com/pypa/setuptools/blob/main/LICENSE), [build](https://github.com/pypa/build) |

References reviewed 2026-12-17. These links describe upstream terms and do not replace the license text shipped with each specific dependency.

## Distribution boundary

The project wheel and source distribution contain the reusable Python source and project metadata/notices. They do not bundle third-party runtime binaries, CUDA/cuDNN libraries, model weights, exported ONNX files, TensorRT engines, datasets or test images. Dependencies are obtained separately. Do not treat the project license as a grant of rights to redistribute those artifacts. Retain required upstream notices and comply with the applicable terms if redistributing third-party components separately.

The repository uses a generated test image (`test_data/ai_generated_car.jpg`); see `test_data/README.md` for its provenance. Confirm the right to publish the image and any other external assets before making the repository public. Model exports and engines are derived from separately obtained models; conversion does not remove applicable model license obligations.

## Downstream use and serving

Project 4 is intended to consume this library as a separately installed distribution. Preserve the applicable license and copyright notices and review the obligations of AGPL-3.0 for covered combined or modified works, including section 13 when a modified covered program supports remote network interaction. Ultralytics publishes its own licensing policy for integrating its code and models. Review that policy before offering a closed-source service or distributing an integrated product; obtain appropriate permission where needed. Neither optional imports nor separate installation alone establish legal independence.

No third-party endorsement, full dependency license audit, or legal certification is claimed. This notice is informational and does not change any upstream license.
