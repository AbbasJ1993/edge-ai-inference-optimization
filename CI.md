# Step 3.9.7 — Continuous Integration

The `CI` workflow runs on pushes to `main`, pull requests and manual dispatches. It uses standard GitHub-hosted runners and read-only repository permissions. No model weights, secrets, GPU drivers, or CUDA/TensorRT installations are needed.

## Required checks

| Job | Matrix | Gates |
| --- | --- | --- |
| Unit tests | Ubuntu and Windows, Python 3.12 and 3.13 (4 jobs) | Core dependencies only, pip check, full unittest suite, combined statement/branch coverage >=85% |
| ORT CPU fixture | Ubuntu and Windows, Python 3.12 (2 jobs) | CPU ONNX Runtime, generated synthetic model, analytic output and lifecycle checks |
| Packaging | Ubuntu, Python 3.12 (1 job) | Build sdist and wheel, validate archive/metadata, install wheel with core dependencies, pip check, isolated import from runner temp directory |

Matrix jobs use the latest patch versions of their selected Python minor series. Coverage is pinned by `requirements-test.txt`; other dependency bounds follow the package's declared support. `pip freeze` is recorded per job for diagnostics, not a fully locked or bit-reproducible environment. Official actions are referenced by major tags for readability; for stricter supply-chain control, pin reviewed full commit SHAs and use automated updates. Hosted runner images also change over time.

The `test_aggregate_requires_every_case` test now captures and asserts its deliberately simulated failure output instead of printing it alongside the unittest progress. No library source changes are included in the CI patch. The documentation publication update separately excludes `docs/` and `ci_reports/` from source distributions.

## Artifacts

Each unit job uploads `unit-<os>-py<version>` (coverage JSON/XML, test log and dependency versions). Each native fixture job uploads `ort-cpu-fixture-<os>` (fixture result and dependency versions). The successful packaging job uploads `python-distributions` (wheel, sdist, validation JSON and dependency versions). Reports already generated before a unit/fixture failure are uploaded for diagnostics. Artifact retention is 14 days. Artifacts are not published to PyPI or GitHub Releases by this workflow.

## Local preflight

From the repository root, using the existing `.venv-test` Python:

```powershell
$testPython = (Resolve-Path '.\.venv-test\Scripts\python.exe').Path
& $testPython -m coverage erase
& $testPython -m coverage run -m unittest discover -s tests -v
& $testPython -m coverage report --fail-under=85
```

Using the existing CPU runtime environment:

```powershell
$cpuPython = (Resolve-Path '.\edge-inference-cpu-env\Scripts\python.exe').Path
& $cpuPython -m scripts.smoke_test_ort_fixture
```

Run the workflow via GitHub > Actions > CI. Confirm all seven job instances pass. If a failure occurs, open the relevant step log, download available diagnostic artifacts, and fix the root cause before rerunning. Do not reduce the coverage gate merely to make CI green.

## Boundaries

The synthetic ONNX fixture is a real CPU runtime test, not a YOLO accuracy or GPU test. The seven real YOLO backend smoke cases remain local (see TESTING.md). The workflow does not benchmark latency or throughput. A successful isolated import is not proof of installed native GPU inference; installed-package runtime validation is a separate local test (Step 3.9.8). The 17 library modules and their benchmark behavior are unchanged. The curated [evidence snapshot](docs/README.md) is not required by CI; generated reports and raw benchmark outputs remain local or CI artifacts. The [first hosted CI run](https://github.com/AbbasJ1993/edge-ai-inference-optimization/actions/runs/49850610678) succeeded for commit `7da0043`: all seven job instances passed in 43 seconds, with seven artifacts. Later commits must pass CI independently. The local Windows rebuild and installed-package real-model smoke tests passed on 2026-12-17 for the development wheel (see [installed-package evidence](docs/reports/installed_package_summary.json)). This local evidence does not establish the CI status of subsequent commits or a future release wheel.

Before publishing the repository or artifacts, review licenses, model distribution restrictions, benchmark reports containing machine-specific paths, and ensure credentials, virtual environments, weights and generated engines are not committed. The workflow does not require repository publication; it works in a private repository with Actions enabled as well.
