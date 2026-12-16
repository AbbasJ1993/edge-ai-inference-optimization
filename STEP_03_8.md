# Step 3.8 — Final Benchmark & Technical Analysis

**Project:** Edge AI Inference Optimization  
**Benchmark date:** 2026-12-14  
**Scope:** Sequential, batch-one YOLO11n raw inference on a Windows laptop

## 1. Executive summary

This study evaluates PyTorch, ONNX Runtime (ORT) and native NVIDIA TensorRT using a common model lineage and fixed preprocessed input. It measures the effects of execution provider selection, graph optimization, device-buffer management and explicit mixed FP16/FP32 precision. The objective is to characterize latency, tail latency, sequential throughput and output consistency, not to benchmark an HTTP service or establish dataset-level accuracy.

The final suite contains **8 experiments, 26 measured configurations, 65,000 timed inferences and 115 accepted parity records**. Each configuration has 2,500 samples. Some configurations recur in separate experiments and are intentionally retained as distinct observations.

| Key result | Observed value | Comparison boundary |
|---|---:|---|
| ORT CPU to CUDA speedup | 6.71× | Same device-comparison experiment, host I/O |
| TensorRT FP32 vs. ORT CUDA | 27.65% lower mean latency | Same FP32 experiment, host I/O |
| TensorRT mixed vs. FP32 | 30.58% lower mean latency | Same precision experiment, resident I/O |
| Lowest observed mean latency | 2.265 ms | Mixed resident I/O, preloaded input |
| Highest observed sequential throughput | 441.25 images/s | Mixed resident I/O; not service throughput |
| Serialized TensorRT engine size reduction | 47.22% | FP32 vs. mixed engine file size, not VRAM |

The most important trade-off is that mixed precision improves mean latency and throughput in the resident configuration while increasing P99 by 10.81% compared with its local FP32 baseline. I/O binding with both transfers retained also increases mean latency by 8.67%. These results show why optimization choices must be evaluated against the actual workload and target metric rather than assumed to be universally beneficial.

## 2. Experimental methodology

### 2.1 Test environment and model contract

| Parameter | Value |
|---|---|
| Operating system | Windows 11 (10.0.26200) |
| CPU | Intel Core i7-11370H (reported test machine) |
| GPU | NVIDIA GeForce RTX 3070 laptop GPU, 8 GiB reported capacity |
| GPU driver / mode | 621.40 / WDDM |
| Python | 3.12.10 |
| PyTorch CPU / torchvision CPU | 2.15.0+cpu / 0.29.2+cpu |
| ONNX Runtime CPU and GPU packages | 1.32.0 (separate environments) |
| ONNX / converter | 1.23.2 / onnxconverter-common 1.16.0 |
| CUDA UMD version reported by NVIDIA-SMI | 13.5 |
| CUDA bindings used by TensorRT | 13.5.1 |
| TensorRT | 11.5.0.63 |
| Model | YOLO11n, original ONNX and derived mixed-precision ONNX |
| Input | FP32, [1, 3, 640, 640], batch size 1 |
| Output | FP32, [1, 84, 8400] raw predictions |
| Input data | One fixed image and preprocessed tensor |
| ORT CPU thread setting | 4 where recorded; not a claim about all internal backend threads |

The CPU package versions are from the CPU experiment; the exact PyTorch CUDA package version is not exposed by the audit extract and should be obtained from the original GPU environment metadata when publishing the environment lock. The reported driver CUDA version is not a substitute for the installed CUDA runtime package version. TensorRT FP32 and mixed engines use FP32 I/O, the same recorded device ID (0), a 1024 MiB build workspace setting and disabled TF32. In the direct ORT-versus-TensorRT experiment, ORT `use_tf32` and `enable_cuda_graph` are both `0`. The FP32 engine hash is consistent across the two TensorRT experiments; the mixed ONNX model is derived from the same source ONNX model.

### 2.2 Benchmark protocol

| Setting | Value |
|---|---:|
| Warm-up iterations per configuration block | 50 |
| Timed iterations per block | 500 |
| Rounds | 5 |
| Timed samples per configuration | 2,500 |
| Total timed samples | 65,000 |
| Execution | Sequential, batch size 1; synchronized GPU measurement |

Warm-up, setup and engine build are excluded from timed inference. The final aggregation validates the actual protocol against original metadata. TensorRT configurations change execution order across rounds to mitigate order effects; this does not eliminate thermal drift or background-load variability. Earlier short runs and smoke tests are excluded from the final suite.

### 2.3 Timing scopes

| Scope | Input at start | Output at end | Per-iteration host/device transfers on GPU |
|---|---|---|---|
| Host I/O | CPU NumPy | CPU NumPy | H2D and D2H (CPU-only configurations perform neither) |
| Resident input | GPU, preloaded | CPU | D2H only |
| Resident I/O | GPU, preloaded | GPU | Neither H2D nor D2H |

All scopes exclude image preprocessing, NMS, HTTP transport, queueing, setup and profiling from latency measurements. Resident timing includes synchronized inference with host-side orchestration; it is **not** a pure GPU kernel timer. Moving a new request's input to the GPU or retrieving its output may reintroduce costs outside the resident timing boundary. Native TensorRT host mode reuses a pageable host output buffer; ORT `session.run` returns a NumPy output. This is a real implementation difference and must not be interpreted as a pure kernel-performance comparison.

### 2.4 Metrics and comparison rules

- Mean latency: arithmetic mean of timed inference samples; P50, P95 and P99 describe latency quantiles.
- Standard deviation: dispersion of timed samples, not a confidence interval of the mean.
- Sequential throughput: `samples / (wall_ms / 1000)`; wall time includes measured loop overhead and is not necessarily the sum of individual latencies.
- Mean latency ratio (speedup for same-scope comparisons): `baseline_mean / candidate_mean`.
- Latency reduction (%): `100 * (1 - candidate_mean / baseline_mean)`. A negative value denotes an increase in latency.
- P99 change (%): `100 * (candidate_p99 / baseline_p99 - 1)`. A positive value denotes worse tail latency.

Ratios are computed from unrounded source values. Each baseline is taken from the **same experiment**. The `scope_change` label identifies resident-mode comparisons with a different transfer boundary; those ratios are not pure backend speedups. Cross-experiment charts are descriptive only. Optimization percentages must not be added or multiplied across independent experiments to claim a cumulative improvement.

## 3. Final results

### 3.1 Complete measured latency and throughput

All rows use 2,500 timed samples. Values are rounded for presentation; full precision, wall time, min/max and standard deviation are retained in [final_summary.csv](docs/benchmark_results/final_summary.csv).

| Experiment | Configuration | Scope | Mean (ms) | P50 (ms) | P95 (ms) | P99 (ms) | Images/s |
|---|---|---|---:|---:|---:|---:|---:|
| CPU backends | PyTorch CPU | host | 58.292 | 58.985 | 65.685 | 68.352 | 16.97 |
| CPU backends | ORT CPU | host | 33.831 | 33.668 | 40.943 | 43.096 | 29.55 |
| CUDA backends | PyTorch CUDA | host | 10.366 | 9.650 | 14.099 | 17.959 | 96.44 |
| CUDA backends | ORT CUDA | host | 6.335 | 6.019 | 8.065 | 9.824 | 157.76 |
| ORT devices | ORT CPU | host | 44.280 | 43.391 | 52.710 | 63.650 | 22.58 |
| ORT devices | ORT CUDA | host | 6.601 | 6.072 | 9.838 | 10.718 | 151.39 |
| CPU graph optimization | Disabled | host | 60.253 | 59.120 | 68.791 | 81.061 | 16.59 |
| CPU graph optimization | Basic | host | 60.076 | 59.162 | 67.174 | 78.205 | 16.64 |
| CPU graph optimization | Extended | host | 51.923 | 51.219 | 58.448 | 67.724 | 19.26 |
| CPU graph optimization | All | host | 44.171 | 43.368 | 49.988 | 60.100 | 22.63 |
| CUDA graph optimization | Disabled | host | 7.497 | 6.999 | 9.684 | 12.458 | 133.31 |
| CUDA graph optimization | Basic | host | 7.443 | 6.980 | 9.540 | 12.376 | 134.29 |
| CUDA graph optimization | Extended | host | 6.340 | 6.036 | 8.041 | 10.253 | 157.63 |
| CUDA graph optimization | All | host | 6.392 | 6.033 | 8.194 | 10.310 | 156.36 |
| I/O binding | Session.run | host | 6.676 | 6.170 | 9.698 | 11.271 | 149.74 |
| I/O binding | Bound host I/O | host | 7.255 | 6.647 | 10.767 | 12.326 | 137.80 |
| I/O binding | Resident input | resident_input | 6.046 | 5.506 | 8.954 | 11.019 | 165.36 |
| I/O binding | Resident I/O | resident | 4.991 | 4.585 | 7.896 | 9.019 | 200.31 |
| ORT vs. TensorRT FP32 | ORT host | host | 6.622 | 6.160 | 8.865 | 11.877 | 150.98 |
| ORT vs. TensorRT FP32 | TRT FP32 host | host | 4.791 | 4.545 | 5.967 | 6.831 | 208.68 |
| ORT vs. TensorRT FP32 | ORT resident | resident | 4.708 | 4.515 | 5.928 | 7.399 | 212.36 |
| ORT vs. TensorRT FP32 | TRT FP32 resident | resident | 3.228 | 3.089 | 4.108 | 4.663 | 309.65 |
| TensorRT precision | FP32 host | host | 5.041 | 4.615 | 6.894 | 10.283 | 198.32 |
| TensorRT precision | Mixed host | host | 4.041 | 3.625 | 6.398 | 8.750 | 247.39 |
| TensorRT precision | FP32 resident | resident | 3.263 | 3.101 | 4.278 | 5.486 | 306.40 |
| TensorRT precision | Mixed resident | resident | 2.265 | 1.974 | 3.964 | 6.079 | 441.25 |

### 3.2 Within-experiment comparisons

The complete set of 16 comparisons is listed below. `Same scope` means the same timing boundary, not identical implementations or hardware. P99 change uses the sign convention defined above.

| Experiment | Baseline → candidate | Scope relation | Mean ratio | Mean reduction | P99 change |
|---|---|---|---:|---:|---:|
| CPU backends | PyTorch CPU → ORT CPU | Same scope | 1.723× | +41.96% | -36.95% |
| CUDA backends | PyTorch CUDA → ORT CUDA | Same scope | 1.636× | +38.89% | -45.30% |
| ORT devices | ORT CPU → ORT CUDA | Same scope | 6.708× | +85.09% | -83.16% |
| CPU graph optimization | Disabled → Basic | Same scope | 1.003× | +0.29% | -3.52% |
| CPU graph optimization | Disabled → Extended | Same scope | 1.160× | +13.83% | -16.45% |
| CPU graph optimization | Disabled → All | Same scope | 1.364× | +26.69% | -25.86% |
| CUDA graph optimization | Disabled → Basic | Same scope | 1.007× | +0.73% | -0.66% |
| CUDA graph optimization | Disabled → Extended | Same scope | 1.182× | +15.43% | -17.70% |
| CUDA graph optimization | Disabled → All | Same scope | 1.173× | +14.75% | -17.24% |
| I/O binding | Session.run → Bound host I/O | Same scope | 0.920× | -8.67% | +9.36% |
| I/O binding | Session.run → Resident input | Scope change | 1.104× | +9.45% | -2.24% |
| I/O binding | Session.run → Resident I/O | Scope change | 1.338× | +25.25% | -19.98% |
| ORT vs. TensorRT FP32 | ORT host → TRT FP32 host | Same scope | 1.382× | +27.65% | -42.48% |
| ORT vs. TensorRT FP32 | ORT resident → TRT FP32 resident | Same scope | 1.458× | +31.42% | -36.98% |
| TensorRT precision | FP32 host → Mixed host | Same scope | 1.248× | +19.84% | -14.91% |
| TensorRT precision | FP32 resident → Mixed resident | Same scope | 1.441× | +30.58% | +10.81% |

### 3.3 Cross-experiment overview

![Host I/O mean, P95 and P99 latency](docs/figures/01_host_latency.png)

![Resident I/O mean, P95 and P99 latency](docs/figures/02_resident_latency.png)

The host overview uses the CPU and CUDA backend comparisons for PyTorch and ORT CPU, the direct FP32 experiment for ORT CUDA and TRT FP32, and the precision experiment for mixed TensorRT. The resident overview uses the direct FP32 experiment for ORT and TRT FP32 and the precision experiment for mixed TensorRT. In particular, FP32 values in these overview figures are not the paired precision baseline; use Section 3.2 to quantify the precision effect.

The two throughput figures ([host](docs/figures/03_host_throughput.png) and [resident](docs/figures/04_resident_throughput.png)) follow the same selection and are not estimates of application FPS or HTTP requests per second.

## 4. Engineering findings

### 4.1 Execution backend and GPU acceleration

ORT reduced mean latency by 41.96% relative to PyTorch CPU (58.292 to 33.831 ms) and by 38.89% relative to PyTorch CUDA (10.366 to 6.335 ms), in their respective backend experiments. On CUDA, its observed standard deviation was 0.806 ms versus 1.899 ms for PyTorch. The ORT device comparison produced the largest directly observed same-scope speedup: 6.71× (44.280 to 6.601 ms, host I/O). These observations support GPU acceleration and backend choice as meaningful performance levers for this workload; they do not prove a universal speed advantage for all models.

ORT CPU results differ across experiments: 33.831 ms in the CPU backend study versus 44.280 ms in the device comparison, with 44.171 ms at graph level All. The second value is approximately 30.9% higher than the first. Package/environment differences, session settings, CPU clock changes, thermal state and background activity are plausible explanations, but the available records do not isolate their contributions. This is why a local baseline is necessary.

### 4.2 Graph optimization

![CPU graph optimization levels](docs/figures/05_graph_cpu.png)

![CUDA execution provider graph optimization levels](docs/figures/06_graph_cuda.png)

CPU level All yielded the lowest measured mean in its experiment (44.171 ms, 26.69% reduction relative to Disabled). CUDA level Extended yielded the lowest observed mean (6.340 ms, 15.43% reduction). All was close at 6.392 ms, only about 0.81% higher than Extended; no independent confidence intervals are available to establish a statistically reliable ranking between them. Basic had little effect on either device. Operator fusion and elimination may help explain optimization benefits, but no specific fusion is claimed to account for a measured percentage without a dedicated operator-level analysis.

ORT graph optimization levels are not CUDA Graph capture/replay. CUDA Graph capture/replay was not benchmarked in this study.

### 4.3 I/O binding and memory residency

![I/O binding and transfer scope](docs/figures/07_io_binding.png)

With host input and host output unchanged, binding increased mean latency from 6.676 to 7.255 ms (+8.67%). The binding implementation is therefore not a net improvement under the measured host-to-host contract. With preloaded input and CPU output, mean latency was 6.046 ms; with preloaded input and GPU output, 4.991 ms. The latter is 25.25% below the session.run baseline, but measures a different transfer scope. A production GPU pipeline may benefit when it can keep tensors on the device across stages. The measured ratios cannot isolate transfer cost from binding, allocation, synchronization or other orchestration effects.

### 4.4 Native TensorRT FP32

![ORT CUDA versus native TensorRT FP32 within each I/O scope](docs/figures/08_trt_fp32.png)

Compared with ORT CUDA within the direct FP32 experiment, TensorRT reduced mean latency by 27.65% in host I/O (1.382×) and 31.42% in resident I/O (1.458×). Its host P99 decreased by 42.48%; resident P99 decreased by 36.98%. Nevertheless, the maximum resident TensorRT latency reached 32.957 ms versus 8.894 ms for ORT, and resident standard deviation was 0.707 versus 0.586 ms. Lower mean and P99 therefore do not imply a guaranteed deadline or lower worst observed latency.

The original FP32 metadata records 239 CUDA node events and no CPU node events in each of the ten ORT profiling blocks, despite CPUExecutionProvider appearing in the active provider list. This supports actual CUDA execution in the profiled runs. Profiling is outside the timed interval. The results characterize these synchronized implementations; the reusable TensorRT host output buffer is a comparison caveat.

### 4.5 Explicit mixed FP16/FP32 precision

![TensorRT FP32 and mixed precision latency comparison](docs/figures/09_trt_precision.png)

The mixed engine preserves FP32 inputs/outputs and uses a mixed-precision ONNX network rather than claiming that every operation is FP16. Compared with FP32 in the same precision experiment, mixed mode reduced mean latency by 19.84% for host I/O and 30.58% for resident I/O. Sequential resident throughput increased from 306.40 to 441.25 images/s. However, resident P99 increased from 5.486 to 6.079 ms (+10.81%) and standard deviation increased from 0.555 to 0.826 ms. The earlier 400-sample precision run also showed a higher resident P99 (4.668 vs. 4.496 ms), a consistent observed direction rather than proof of a statistically significant causal effect. No kernel-level or clock-level cause is established.

This trade-off suggests a practical decision rule: consider mixed precision when mean latency and throughput dominate, and compare the FP32 option when a tight tail-latency target matters. Validate either choice against actual workload and accuracy requirements before deployment.

### 4.6 Serialized model and engine size

![Serialized TensorRT engine size](docs/figures/11_engine_size.png)

| Metric | FP32 | Mixed FP16/FP32 |
|---|---:|---:|
| ONNX bytes | 10,701,975 | 5,410,622 |
| Serialized engine bytes | 167,294,380 | 88,295,588 |
| Serialized engine MiB | 159.54 | 84.21 |
| Reported engine layers | 318 | 232 |
| One recorded build time (s) | 58.62 | 100.86 |

The mixed engine is 47.22% smaller on disk. Its recorded build took longer, but each build time is a single observation and not a build-time benchmark. Serialized size and engine-layer count are not runtime VRAM, memory bandwidth, or FLOP measurements. The ONNX conversion retains FP32 I/O and records two warnings about very small FP32 values being truncated to the configured minimum magnitude. These warnings and the raw parity diagnostics should remain part of the evidence.

### 4.7 Summary of optimization impact

![All local-baseline comparisons, with hatched bars for changed timing scope](docs/figures/10_optimization_impact.png)

Positive bars indicate lower mean latency. The negative bound-host-I/O result is deliberately retained. Improvements are relative to distinct local baselines and are not cumulative.

## 5. Numerical validation and output consistency

| Experiment | Accepted / total | Unknown | Optional FP32 diagnostics failed |
|---|---:|---:|---:|
| CPU backends | 5 / 5 | 0 | 0 |
| CUDA backends | 5 / 5 | 0 | 0 |
| ORT devices | 5 / 5 | 0 | 0 |
| CPU graph optimization | 15 / 15 | 0 | 0 |
| CUDA graph optimization | 15 / 15 | 0 | 0 |
| I/O binding | 15 / 15 | 0 | 0 |
| ORT vs. TensorRT FP32 | 25 / 25 | 0 | 0 |
| TensorRT precision | 30 / 30 | 0 | 10 |
| **Total** | **115 / 115** | **0** | **10** |

All records satisfy their experiment-specific acceptance criteria. These records are repeated output-consistency checks, not 115 independent labeled images or unit tests. The original aggregation resolves nested raw/detection pass flags for GPU backend and ORT device records rather than treating missing top-level flags as failures. Changed-input checks and stable-buffer checks in TensorRT metadata support correct buffer reuse and guard against accidentally returning stale results.

### 5.1 FP32 parity

The direct TensorRT comparison reports zero mismatches among 33,600 raw box components and 672,000 class scores for the tested FP32 cross-backend output. Raw box tolerance is `atol=0.01, rtol=0.0001`; class-score tolerance is `atol=0.0001, rtol=0.001`. The final matched detection has IoU 0.999999653, maximum absolute bounding-box error approximately 0.000110 px, and confidence error approximately 2.98e-7. The acceptance threshold is IoU >= 0.99 and absolute confidence error <= 0.0001. Host/resident FP32 outputs are identical for the recorded same-backend checks.

### 5.2 Mixed precision: strict raw diagnostic vs. detection acceptance

| Metric | Observed FP32-to-mixed result |
|---|---:|
| Maximum raw box component error | 22.978149 |
| Mean raw box component error | 0.231451 |
| Raw box components outside FP32 tolerance | 28,590 / 33,600 |
| Class scores outside FP32 tolerance | 12 / 672,000 |
| Maximum raw class score error | 0.00157219 |
| Candidates above confidence threshold (each model) | 10 |
| Confidence threshold crossings | 0 |
| Max box error in high-score candidate union | 0.516052 |
| Matched final detections | 1 / 1 (class ID 2) |
| Matched detection IoU | 0.99875053 |
| Final box error | 0.587769 px |
| Absolute final confidence error | 0.000525355 |

The largest raw box error belongs to a low-confidence candidate (approximately 1e-5), below the configured confidence threshold of 0.5. This explains why that particular large raw error does not enter the final detection output. It does not imply that raw discrepancies are universally harmless. The cross-precision detection acceptance thresholds are IoU >= 0.99 and absolute confidence error <= 0.01; NMS IoU is 0.45 and max detections is 300. The ten FP32-to-mixed comparisons fail the strict FP32 raw diagnostic but pass the defined detection acceptance. The other twenty precision-study records pass the same-precision checks, including changed-input raw comparisons.

Therefore, the explicit conclusion is **detection consistency under the defined thresholds on the tested image**, not numerical equivalence to FP32 and not unchanged mAP or general accuracy. A labeled multi-image evaluation is required to quantify precision-related accuracy loss or gains.

## 6. Reproducibility and generated artifacts

The audit records relative source paths and SHA256 hashes for each summary, metadata and parity file. The final aggregation verifies the original files against those hashes, checks sample counts and protocol, validates model/input identities, and writes the local-baseline comparison tables. The visualization tool validates the aggregated CSV/JSON consistency, recomputes comparison metrics and records source hashes in a figure manifest. It does not repeat the original evidence validation. The final aggregation report has status `passed` and marks all parity experiment rows as `source_verified`.

Run the following from the project root using an activated Python environment. The original benchmark folders must already exist, with exactly one matching final run per experiment in the audit. Keep the final audit pinned; if another final run is produced, archive or explicitly select the intended run before aggregation.

```powershell
python -m scripts.audit_benchmarks `
    --root ".\benchmark_results" `
    --output ".\benchmark_results\final_audit\audit.json"

python -m scripts.aggregate_final_benchmarks `
    --audit ".\benchmark_results\final_audit\audit.json" `
    --root ".\benchmark_results" `
    --output ".\benchmark_results\final_analysis"

python -m pip install matplotlib==3.10.8
python -m scripts.plot_final_benchmarks `
    --input ".\benchmark_results\final_analysis" `
    --output ".\benchmark_results\final_analysis\figures" `
    --formats png svg
```

These postprocessing commands require no GPU or inference backend. The benchmark execution commands and dependency environments belong to the earlier implementation steps. Do not use the aggregation script's `--snapshot-only` option to label results as fully source-verified.

| Artifact | Purpose |
|---|---|
| [final_summary.csv](docs/benchmark_results/final_summary.csv) | All 26 configurations, original relative summary paths and full metrics |
| [benchmark_audit.json](docs/reports/benchmark_audit.json) | Pinned audit and evidence hashes |
| [comparisons.csv](docs/benchmark_results/comparisons.csv) | 16 local-baseline comparisons and scope classification |
| [parity_summary.csv](docs/benchmark_results/parity_summary.csv) | Eight acceptance summaries and diagnostic counts |
| [validation_report.json](docs/benchmark_results/validation_report.json) | Protocol, evidence hashes and limitations |
| [figure_manifest.json](docs/figures/figure_manifest.json) | Figure inventory, source hashes and Matplotlib version |
| [FIGURES.md](docs/figures/FIGURES.md) | Figure index and captions |

### 6.1 Re-analyze the published evidence without rerunning inference

The root `benchmark_results/` directory is ignored by Git and remains the destination for local experiments. The [documentation snapshot](docs/README.md) contains the selected original summary, metadata and parity files, not individual latency samples or model binaries. The original relative evidence paths are resolved against `docs/benchmark_results/`. Use the pinned audit rather than regenerating an audit over the documentation directory.

```powershell
python -m scripts.aggregate_final_benchmarks `
    --audit ".\docs\reports\benchmark_audit.json" `
    --root ".\docs\benchmark_results" `
    --output ".\benchmark_results\published_reanalysis"

python -m scripts.plot_final_benchmarks `
    --input ".\benchmark_results\published_reanalysis" `
    --output ".\benchmark_results\published_reanalysis\figures" `
    --formats png svg
```

This reconstructs the aggregated analysis from published summary and parity evidence. It does not rerun inference or independently recompute percentiles from raw latency samples. The published evidence is kept byte-for-byte unchanged to preserve its SHA256 provenance; generated outputs remain outside `docs/`.

### 6.2 Final source identity

The following hashes identify the final benchmark inputs and engines. Original source run paths are available in the validation report.

| Artifact | SHA256 |
|---|---|
| Final audit | `fb5259c5d03f590fb81c0057e6ceeb7971722b439e82f541e4a159eba2f1fdf5` |
| Source ONNX | `a3f5d4e73644d1f0b8f7fc3dc589a946e43b147dffb36a1b91a9a9208a3a88ed` |
| Original PyTorch model | `0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1` |
| Input image | `af8a44ba709cd44dfe3579d11bc671afdeb78fd9c92a3ede5d032055657e69a2` |
| Input tensor | `dd7bef074fbdb392aa8543bce2b1d941c6f4c96efa921389ca88c8b9b4124551` |
| Mixed ONNX | `f3a0fac93312b71f1c0e852e5c0ad8e544ee10b9121d736776cd9b6350d9a1f8` |
| FP32 engine | `136651e27f384bb9e60b4dc6178af73166c6c6cba964983b7e60c2f18a8161d9` |
| Mixed engine | `067f3b618ab0c4e23e71136e986b2bec37953753d18edd0bac4fd465060a31df` |

## 7. Limitations and future work

- **Workload:** one fixed input, static shape and sequential batch size 1. Results do not characterize varying resolutions, scene complexity, batches or concurrent workloads.
- **Accuracy:** numerical and detection parity are not labeled-dataset evaluation. Report mAP, precision/recall and threshold sensitivity on a representative dataset before asserting accuracy preservation.
- **Timing boundary:** no preprocessing, postprocessing, NMS, queueing or HTTP in the reported latency. Resident timing preloads input and retains output on device. Application end-to-end latency and capacity remain unmeasured.
- **Statistics:** five rounds and 2,500 samples/configuration provide descriptive quantiles, not independent trial confidence intervals. More repeated runs with monitored clocks and thermal state would improve the assessment of small differences and rare outliers. P99 is not a worst-case execution-time guarantee.
- **Resource usage:** no sustained CPU/RAM, GPU utilization, VRAM, power or energy measurements suitable for a cross-backend comparison. The NVIDIA-SMI snapshots and serialized engine size cannot establish memory or energy savings.
- **Implementation:** ORT and TensorRT host output allocation differ; backend environments and independent test conditions can differ. These are implementation-level comparisons, not isolation of a single kernel optimization.
- **Deployment:** Jetson evaluation (Step 3.7) was skipped because physical hardware was unavailable and is deferred to future work. Once compatible hardware is available, validate the JetPack/CUDA/TensorRT environment, rebuild compatible engines as needed, and measure numerical parity, latency, throughput, memory use, power and thermal behavior. No claim is made about Jetson deployment or performance.
- **Additional optimization:** CUDA Graph capture/replay, dynamic batch workloads and INT8 are not evaluated. Their performance or accuracy impact is not assumed.

## 8. Conclusion and next project boundary

The measured results support ORT as an effective backend in both CPU and CUDA experiments, and native TensorRT FP32 as a faster option than ORT CUDA in the tested direct GPU comparison. Mixed precision achieved the lowest observed mean latency and highest measured sequential throughput, with a smaller serialized engine, but increased resident P99 and failed strict FP32 raw equivalence. Buffer residency improved measured latency by avoiding per-iteration transfers; binding alone did not improve the host-to-host configuration. The evidence supports a conditional backend choice rather than a universal winner.

For this project, the final benchmark and technical analysis complete the model-level performance study. The next steps are packaging, automated testing and release. A separate inference-serving benchmark should evaluate HTTP latency, throughput, concurrency limits, worker scaling, memory usage and request-level correctness with the packaged inference backends. Those measurements must be distinguished from the sequential raw inference results in this report.
