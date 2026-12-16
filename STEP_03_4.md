# Step 3.4 — ONNX Runtime Graph Optimization

Compare the four standard optimization settings (`ORT_DISABLE_ALL`, `ORT_ENABLE_BASIC`, `ORT_ENABLE_EXTENDED`, `ORT_ENABLE_ALL`) separately on CPU and CUDA. These are cumulative levels. The original YOLO11n ONNX file is never overwritten; disabling ORT optimizations does not undo export-time transformations or prevent necessary runtime graph transformations.

## Setup
Extract this additive patch into the existing project root. Activate the existing `edge-inference-gpu-env` (ORT GPU 1.32.0, NumPy 2.5.4, Pillow 13.0.0). Both CPU and CUDA experiments use this environment to hold the ORT build fixed. Do not install the `onnxruntime` CPU package alongside `onnxruntime-gpu`.

```powershell
python -m pip install onnx==1.23.2
python -m pip check
python -m unittest discover -s tests -v
```

The `onnx` package is used only for graph inspection. Expected unit test count: 56 (49 prior + 7 new). All tests passed in the development sandbox; real ORT graph serialization and CPU/CUDA execution have not been tested there.

## Run
```powershell
python -m scripts.compare_graph_optimizations --device cpu --threads 4 --warmup 3 --iterations 5 --rounds 1
python -m scripts.compare_graph_optimizations --device cuda --threads 4 --warmup 3 --iterations 5 --rounds 1
python -m scripts.compare_graph_optimizations --device cpu --threads 4 --warmup 20 --iterations 100 --rounds 4
python -m scripts.compare_graph_optimizations --device cuda --threads 4 --warmup 20 --iterations 100 --rounds 4
```

Each full experiment runs 4 levels x 4 rounds x 100 timed calls. Each level occupies each position once; each directed adjacent pair occurs once per four-round cycle. Each block runs in a fresh process. Warm-up, graph export, initial profiled prediction, and postprocessing are excluded from latency. CUDA TF32 and CUDA graph capture remain disabled (the latter by default). CPU NumPy input/output is used, including transfer for CUDA. CPU node events in CUDA profiles are reported, not automatically rejected; an entirely CPU profile is rejected. Compare within each device, relative to `disabled` in the same round. Raw and final detection parity are mandatory against `disabled` for each non-reference level in each round; no summary is published on failed parity or empty detections. No change to prior backends or model files.

## Output
`benchmark_results/graph_cpu_<timestamp>/` or `graph_cuda_<timestamp>/`:
- `summary.csv`, `summary.json`: timings, throughput, speedup relative to disabled.
- `graph_parity.json`: raw and final detection parity, 12 comparisons per full experiment.
- `graph_stats.json`: top-level serialized graph node counts and domain-qualified operator histograms, original and each block.
- `metadata.json`: versions, hashes, run order, setup time (includes graph serialization), provider options and profile counts.
- `latencies.csv`, `rounds.csv`: individual timings and per-block statistics.
- `graphs_and_profiles/`: optimized ONNX graphs and profiling traces. These can be large; do not commit them blindly. Optimized graphs may be provider/hardware-specific; do not reuse across devices without validation.

Node count does not equal GPU kernel count or latency. The optimized graph file may contain ORT-specific operators; do not interpret it as a universally portable ONNX artifact. `setup_with_export_ms` is diagnostic only and includes disk serialization, so is not a clean session startup benchmark. This is a one-image FP32 experiment, not dataset accuracy evaluation. If CUDA shows CPU node placement differences, report them when interpreting optimization speedup.

Reference: https://onnxruntime.ai/docs/performance/model-optimizations/graph-optimizations.html
