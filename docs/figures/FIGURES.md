# Benchmark figures

### Host I/O | Inference latency

![Host I/O | Inference latency](01_host_latency.png)

Cross-experiment overview; separate runs, not a fully controlled comparison. GPU transfers included.

### Resident I/O | Inference latency

![Resident I/O | Inference latency](02_resident_latency.png)

Cross-experiment overview; separate runs, not a fully controlled comparison. Preloaded device input and device output.

### Host I/O | Sequential throughput

![Host I/O | Sequential throughput](03_host_throughput.png)

Cross-experiment overview; separate runs, not a fully controlled comparison. Throughput from recorded wall time, not HTTP load.

### Resident I/O | Sequential throughput

![Resident I/O | Sequential throughput](04_resident_throughput.png)

Cross-experiment overview; separate runs, not a fully controlled comparison. Throughput from recorded wall time, not HTTP load.

### ORT CPU | Graph optimization

![ORT CPU | Graph optimization](05_graph_cpu.png)

Within-experiment comparison; host I/O. Graph optimization levels, not CUDA Graph capture.

### ORT CUDA | Graph optimization

![ORT CUDA | Graph optimization](06_graph_cuda.png)

Within-experiment comparison; host I/O. Graph optimization levels, not CUDA Graph capture.

### ORT CUDA | I/O binding and transfer scope

![ORT CUDA | I/O binding and transfer scope](07_io_binding.png)

Within-experiment comparison; transfer scope changes. *No per-iteration H2D/D2H; input preloaded.

### ORT CUDA vs. TensorRT FP32

![ORT CUDA vs. TensorRT FP32](08_trt_fp32.png)

Within-experiment comparison; compare only within each I/O scope. TRT host reuses pageable output.

### TensorRT | FP32 vs. mixed FP16/FP32

![TensorRT | FP32 vs. mixed FP16/FP32](09_trt_precision.png)

Within-experiment comparison; FP32 I/O in both engines. Compare only within each I/O scope.

### Optimization impact | Relative to local baselines

![Optimization impact | Relative to local baselines](10_optimization_impact.png)

Within-experiment baselines; not cumulative. Hatched bars indicate a changed transfer scope.

### TensorRT | Serialized engine size

![TensorRT | Serialized engine size](11_engine_size.png)

47.22% smaller serialized engine; this is not runtime VRAM usage.
