# Published benchmark evidence

This directory contains a curated snapshot of the final model-level experiments on 2026-12-14 and subsequent software validation. The root `benchmark_results/` directory remains ignored and is used for generated output; do not overwrite this snapshot during new runs.

- [Final technical analysis](../STEP_03_8.md)
- [Full configuration summary](benchmark_results/final_summary.csv) — 26 configurations, 65,000 timed inferences represented by summary statistics.
- [Within-experiment comparisons](benchmark_results/comparisons.csv)
- [Parity summary](benchmark_results/parity_summary.csv) — 115 acceptance records; not dataset accuracy.
- [Evidence validation](benchmark_results/validation_report.json) and [pinned audit](reports/benchmark_audit.json)
- [Figure index](figures/FIGURES.md) and [figure manifest](figures/figure_manifest.json)
- [Coverage](reports/coverage.json) and [source-tree integration](reports/integration_report.json)
- [Installed-package integration summary](reports/installed_package_summary.json) — seven real-model cases; derived from the local development-wheel report with machine paths and process logs omitted.
- [v1.0.0 package validation](reports/package_validation_v1.0.0.json) and [v1.0.0 installed integration summary](reports/installed_package_summary_v1.0.0.json) — seven real-model cases; final wheel SHA256 and original report hash retained; machine paths and process logs omitted.
- [TensorRT FP32 smoke](reports/tensorrt_fp32_smoke.json), [mixed smoke](reports/tensorrt_mixed_smoke.json), [conversion](reports/mixed_precision_conversion.json)

## Re-analysis

From the repository root, using the project scripts and Python environment:

```powershell
python -m scripts.aggregate_final_benchmarks `
    --audit ".\docs\reports\benchmark_audit.json" `
    --root ".\docs\benchmark_results" `
    --output ".\benchmark_results\published_reanalysis"
```

For each run, the selected summary, metadata and parity files are preserved at their original relative paths under `docs/benchmark_results/`. Keep these bytes unchanged: the audit and validation report reference their SHA256 hashes. The individual timing samples, model weights, serialized engines and full profiling traces are not included. Aggregation checks the recorded evidence; it does not recreate measurements or validate model binaries. To rerun inference, provision the original model and compatible runtime as described in the project documentation.

The metadata and integration report contain historical local paths and machine diagnostics; these are not portable configuration paths. Review them before public distribution. A redacted copy must be explicitly identified as modified evidence; do not silently change hashed originals.

The figures are model-level sequential measurements, not HTTP throughput or deployment latency. Coverage refers to Python code, and integration tests verify functional behavior rather than model accuracy or sustained GPU performance.
