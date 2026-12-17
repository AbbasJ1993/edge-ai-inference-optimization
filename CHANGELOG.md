# Changelog

## [1.0.0] — release candidate (publication pending)

### Added
- Synchronous, host-to-host YOLO11n inference contract with managed backend lifecycle, validation, serialized calls and independent FP32 outputs.
- Six backend names covering seven validated configurations: PyTorch CPU/CUDA, ORT CPU/CUDA and bound CUDA, TensorRT FP32 and mixed precision.
- Reproducible model-level benchmark tooling and curated results for eight experiments (26 configurations, 65,000 timed calls).
- Cross-platform CI (Windows and Ubuntu; Python 3.12/3.13 unit tests), synthetic ORT CPU fixture and package validation.
- Wheel and source distribution packaging with explicit optional dependencies, AGPL-3.0-only license and third-party notices.

### Validation evidence (development build)
- 155 hardware-independent tests; 87.12% combined coverage; seven successful hosted CI jobs in the first recorded run.
- 115/115 final benchmark parity acceptance records, with mixed-precision raw-tolerance diagnostic failures separately documented.
- Seven real-model installed-package cases passed on development wheel `0.1.0.dev0` on 2026-12-17; one fresh CPU environment and four pre-provisioned environments.
- Version 1.0.0 must pass its own build, archive, CI and installed-wheel checks before publication.

### Limitations and deferred work
- Fixed model shape, one reference image and hardware platform; no dataset mAP, sustained memory profiling, HTTP serving/load benchmark or CUDA Graph capture/replay measurements.
- Jetson deployment (Step 3.7) deferred until physical hardware is available.
- Model files and native runtime libraries are not distributed. See README and THIRD_PARTY_NOTICES.md.
