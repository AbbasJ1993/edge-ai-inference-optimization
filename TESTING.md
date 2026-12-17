# Testing strategy — Step 3.9.6

The library exposes a synchronous host-to-host FP32 YOLO11n contract. Testing is split into three execution layers. The original benchmark code and existing final benchmark artifacts are not changed by this step.

## 1. Hardware-independent tests

From the repository root, with NumPy and Pillow installed:

```powershell
python -m pip install -r requirements-test.txt
python -m unittest discover -s tests -v
python -m coverage erase
python -m coverage run -m unittest discover -s tests
python -m coverage report --fail-under=85
```

The 155 discovered tests cover preprocessing, postprocessing, parity, benchmark reporting, module boundaries, lifecycle/ownership, adapters, runtime policy, native API mocks and integration report validation. No real inference runtime is required. Native API mocks are not proof of actual CUDA allocation, execution or cleanup behavior. The 18 new tests consist of 10 native-boundary tests and 8 integration-runner tests.

Coverage is scoped to `edge_ai` (not the CLI scripts or native libraries). Branch measurement is enabled. The combined line/branch threshold of 85% is a proposed initial regression floor, not a quality guarantee or a native-runtime coverage measure. Do not mix in real-backend results when comparing this CPU-only baseline. To save reports:

```powershell
New-Item -ItemType Directory -Force .\benchmark_results\test_coverage | Out-Null
python -m coverage json -o .\benchmark_results\test_coverage\coverage.json
python -m coverage html -d .\benchmark_results\test_coverage\html
```

## 2. Lightweight real CPU integration (CI-ready)

Install `onnx` and CPU `onnxruntime` in a separate CPU environment, not alongside `onnxruntime-gpu`:

```powershell
python -m pip install "numpy>=1.24" "Pillow>=10" "onnx>=1.16" "onnxruntime>=1.20"
python -m scripts.smoke_test_ort_fixture
```

The script generates a temporary synthetic ONNX graph with the same static input and output shapes as the library contract. Flatten, Gather, Reshape and Expand implement an analytically checkable mapping from the first input pixel to the output. The input and horizontal flip yield 0.25 and 0.75 respectively. It tests a real ORT CPU session, input dependence, output isolation, repeated predictions from different threads, invalid input and closed-state rejection. It does not evaluate YOLO weights, NMS, dataset accuracy or latency. It does not download any models. An unavailable runtime is a failure, not a skipped passing case.

## 3. Real YOLO integration — local hardware

Run the orchestration script from the source repository root. The default paths match the established Windows environments and model artifacts; override with CLI arguments if necessary. Only execute trusted model files and locally built TensorRT plans.

```powershell
$cpuPython = (Resolve-Path '.\edge-inference-cpu-env\Scripts\python.exe').Path
& $cpuPython -m scripts.run_integration_suite --suite cpu
& $cpuPython -m scripts.run_integration_suite --suite gpu
# Or run all seven cases in one report:
& $cpuPython -m scripts.run_integration_suite --suite all
```

Each selected case starts a separate Python process, so PyTorch global policy and optional runtimes are isolated. CPU selects ORT CPU and PyTorch CPU; GPU selects ORT CUDA, ORT CUDA bound Host I/O, PyTorch CUDA, TensorRT FP32 and TensorRT Mixed. No automatic dependency installation or backend substitution. Required missing assets, timeouts, process failures, malformed JSON, mismatched model hashes and failing contract checks fail the suite. Warnings on stderr are retained in the report, not suppressed. Every case must pass for exit code 0.

Default reports: `benchmark_results/integration_tests/{cpu,gpu,all}_report.json`. For example:

```powershell
& $cpuPython -m scripts.run_integration_suite --suite gpu `
    --gpu-python '.\edge-inference-gpu-env\Scripts\python.exe' `
    --fp32-engine 'path\to\trusted-fp32.engine' `
    --mixed-engine 'path\to\trusted-mixed.engine' `
    --timeout 180
```

The suite verifies hashes against the selected local files, not a fixed published reference hash. For historical benchmark provenance compare those hashes with `STEP_03_8.md`. The reports retain absolute local paths and stderr; inspect/redact before publishing. The smoke checks repeat parity within each backend, not cross-backend numerical parity or full model accuracy. ORT CUDA provider attribution remains a separate profiling test (`scripts.verify_ort_cuda_execution`). Concurrent callers are serialized by the managed backend; this is not a load test.

The commands above intentionally write to the ignored root `benchmark_results/`. Selected historical reports are published separately in [docs](docs/README.md). Do not overwrite or regenerate those files in place.

## 4. CI and release boundaries

For standard CPU GitHub Actions runners, run layer 1 and the synthetic ORT CPU integration in layer 2. Do not report GPU integration as passed from CPU-only runners. Run layer 3 on the appropriate local hardware or separately provisioned GPU runners. Real wheel installation and inference outside the repository are checked separately in Step 3.9.8. A rebuild and revalidation are required whenever distribution metadata or library code changes.

## Reference and subsequent local validation

A reconstruction of the submitted source snapshot with patches 3.9.1–3.9.5 was tested under Linux, Python 3.13.5, coverage.py 7.13.3. The 137-test baseline yielded 78.42% combined coverage; the 155-test suite yielded 87.12% (88.97% statement coverage and 80.22% branch coverage). The suite also passed with optional-runtime imports blocked in the main test process. The real model and ORT fixture tests require local runtimes/assets and were not executed in this reconstruction. Subsequent Windows validation passed all 155 tests with the same coverage values; the seven real YOLO smoke cases also passed. See [coverage evidence](docs/reports/coverage.json) and [integration evidence](docs/reports/integration_report.json). The first hosted CI run subsequently passed all seven job instances, including the synthetic ONNX fixtures on Windows and Ubuntu (see [CI.md](CI.md)). Coverage numbers may vary with environment.

## 5. Installed-package validation (Step 3.9.8)

The rebuilt development wheel (`0.1.0.dev0`) passed all seven real-model smoke cases on Windows on 2026-12-17. All 17 installed modules and distribution metadata were checked against that wheel, using isolated workers outside the checkout. One fresh environment resolved the ORT CPU extra from scratch; four existing environments retained their already provisioned native dependencies. The checks include preprocessing, inference, postprocessing, output ownership, repeatability under serialized cross-thread calls, invalid input rejection and terminal cleanup. No sustained performance or dataset accuracy is measured.

From the repository root, after installing the validated wheel into the required environments, use:

```powershell
python -m scripts.verify_installed_package `
    --wheel "path/to/validated.whl" `
    --validation "path/to/package_validation.json" `
    --suite all `
    --output "dist/installed_package_report.json"
```

See the [curated evidence summary](docs/reports/installed_package_summary.json). The original report contains local paths and remains outside version control. The development wheel result does not validate a later release artifact: repeat archive and installed-package checks for that exact wheel.
