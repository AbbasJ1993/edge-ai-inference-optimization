# Step 3.5 — ONNX Runtime CUDA I/O Binding

Requires the project through Step 3.4, the existing `edge-inference-gpu-env`, the original `weights/yolo11n.onnx` and `test_data/ai_generated_car.jpg`. No dependency changes. Extract this patch into the project root. No previous files are replaced.

## Experiment

All modes use the same FP32 static model, CUDA EP, TF32 disabled, CUDA Graph disabled, ORT_ENABLE_ALL, one fresh process per mode per round, and synchronized, sequential calls. Default 20 warm-ups, 100 timed calls, 4 rounds, 4 CPU intra-op threads. Each complete round uses a balanced Latin square. Profiling ends before warm-up and timing. A strict CUDA-only profile check is performed per block. The ordinary `session.run` is the reference for raw/detection parity per round. Each bound mode checks that new input data can be uploaded and processed, restores the original input, and checks output after the final measured call. GPU buffers remain allocated until the block ends. A reused GPU output must be consumed before the next inference; this class is not thread-safe and is not a drop-in NumPy-to-NumPy backend in the resident-output mode.

| Mode | H2D per call | D2H per call | Scope |
|---|---|---|---|
| session_run | yes | yes | ordinary host-to-host |
| bound_host_io | yes | yes | preallocated device buffers, host-to-host |
| bound_resident_input | no | yes | fixed input preloaded before timing |
| bound_resident_io | no | no | fixed input and reusable output on GPU |

`update_inplace` copies new host data to the existing device buffer. `synchronize_inputs` / `synchronize_outputs` enforce completion where required; default EP synchronization remains enabled. `copy_outputs_to_cpu` downloads the result only when the mode requires it. Initial allocation, initial upload and final resident-output readback are outside timing. Only the first two modes share the same host-to-host scope; the other two provide conditional lower-cost pipeline measurements, not end-to-end speedups or pure kernel times. No CUDA Graph or pinned memory optimization is used explicitly. Single image, repeated inference, no dataset mAP, no concurrent execution, no HTTP, no preprocessing or NMS timing. Transfer flags refer to explicit input/output transfers, not every internal runtime copy. Node events are not kernel counts. For resident modes do not pass different images without updating the bound input first.

## Run (PowerShell)

```powershell
python -m pip check
python -m unittest discover -s tests -p test_io_binding.py -v
python -m unittest discover -s tests -v
python -m scripts.compare_io_binding --threads 4 --warmup 3 --iterations 5 --rounds 1
python -m scripts.compare_io_binding --threads 4 --warmup 20 --iterations 100 --rounds 4
```

Run the full benchmark only if the short run passes. Results are saved in `benchmark_results/io_binding_<timestamp>/`: `metadata.json`, `io_parity.json`, `summary.csv`, `summary.json`, `rounds.csv`, `latencies.csv`, and `profiles/`. Failed parity prevents publication of the summary; inspect metadata and partial latencies if a failure occurs. The summary records transfer scope and latency ratios versus `session_run`; only the equal-scope ratio is a direct host-to-host speedup.

Documentation: https://onnxruntime.ai/docs/performance/tune-performance/iobinding.html and https://onnxruntime.ai/docs/api/python/api_summary.html
