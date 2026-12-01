# Experimental texture streaming

The renderer has an independent Direct3D 12 tile allocator, immutable staging, exact native-generation and fence ownership, budget accounting, predictive texture scheduling, and idle mip retirement. The ordinary texture path remains the fallback. Reserved texture admission is deliberately blocked (`RESERVED_VIEW_ADMISSION = false`); a request is not evidence that sparse resources are active. Native title-buffer admission is also unchanged and blocked.

## Current benchmark: policy only

Use the same diagnostics build and fresh process for each run. Keep settings, resolution, camera route, content, warmup, ray tracing, presentation mode, frame generation, and background activity matched. Keep all other switches identical. Do not change allocation or queue settings between runs.

| Setting | Baseline | Candidate |
| --- | --- | --- |
| VICTORY_VIRTUAL_TEXTURE_BENCHMARK | 1 | 1 |
| VICTORY_POOL_FENCED_RECLAIM | 1 | 1 |
| VICTORY_UPLOAD_AHEAD | 1 | 1 |
| VICTORY_LEVELS_ON_DEMAND | 0 | 0 |
| VICTORY_VIRTUAL_TEXTURE_STREAMING | 0 | 1 |

Capture the renderer diagnostic log separately for each process. Choose inclusive present-sample ranges for matched steady-state scenes. Example analysis command (does not launch an application):

```sh
python scripts/virtual_texture_benchmark.py baseline.log candidate.log --disabled-range 1001:4000 --enabled-range 1001:4000
```

Average FPS is sample count divided by elapsed presentation time; 1% low FPS is the reciprocal of the mean of the slowest 1% of intervals. Report median, p95, p99 and maximum frame intervals. CPU preparation times are renderer instrumentation, not total process CPU utilization. DXGI memory values are sampled means and maxima, not continuous peaks. Prepared bytes are CPU-side preparation; logical texture copy payload counts submitted or completed staging copies, not measured PCIe traffic. Counter windows without a preceding baseline are omitted. Unmeasured copy boxes and unrelated GPU transfers are not included. Submission and completion counters may differ near window boundaries. Inspect visual equivalence separately, including mip selection, explicit loads, filtering, shadows, reflections, and ray-tracing effects; never infer correctness from FPS.

Sparse benchmarking requires a later validated admission path. Do not bypass the admission gate to obtain measurements. Compare matched ordinary and sparse runs only after validating exact descriptor lifetime, fallback, partial writes, and supported resource shapes. No performance improvement is asserted by these synthetic tests.

## CPU validation

```sh
cargo test --offline --locked -p victory-gpu --lib --features diagnostics virtual_tile_ -- --test-threads=1
python -m unittest discover -s scripts -p test_virtual_texture_benchmark.py -v
cargo check --offline --locked -p victory --features diagnostics
cargo check --offline --locked -p victory
```

Do not run arbitrary GPU-backed tests as CPU-only tests. Physical Direct3D validation is separate.

## Remaining admission requirements

- Every static, dynamic, and bindless consumer must retain exact initialized range coverage or use a correct ordinary fallback. A LOD clamp cannot prove explicit loads safe.
- Partial GPU copy and resolve writes need ordered initialization and failure-safe publication; failed staging cannot publish a reserved descriptor.
- Array tile geometry is validated, but array source uploads and array/cube views are not admitted.
- Idle unmapping is conservative; active referenced textures cannot be unmapped. Reserved upload work uses the ordinary direct-queue prelude; speculative copy-worker jobs use existing committed resources only.
- Physical GPU validation and matched visual/performance measurements remain necessary.

## References and licensing

Independent implementation using documented Direct3D 12 interfaces. No NVIDIA SDK source is bundled, downloaded by the build, or linked. RTXTS and RTXTS-TTM are reference material; their separate license terms must be respected. The renderer retains its existing license.

- https://learn.microsoft.com/en-us/windows/win32/direct3d12/tiled-resources
- https://learn.microsoft.com/en-us/windows/win32/api/d3d12/nf-d3d12-id3d12commandqueue-updatetilemappings
- https://learn.microsoft.com/en-us/windows/win32/api/d3d12/nf-d3d12-id3d12device-getresourcetiling
- https://github.com/NVIDIA-RTX/RTXTS
- https://github.com/NVIDIA-RTX/RTXTS-TTM
