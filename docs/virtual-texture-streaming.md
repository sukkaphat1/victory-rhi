# Experimental texture streaming

The renderer has an independent Direct3D 12 tile allocator, immutable staging, exact native-generation and fence ownership, budget accounting, predictive texture scheduling, and idle mip retirement. Descriptor range pins retain the exact texture and mip ownership through the recording lifetime. Array and block-compressed immutable staging covers every slice; GPU copy and resolve initialization is ordered at actual queue submission. A separately gated COPY-queue transfer prepares private command lists and orders its mapping, aliasing, copy, and consuming direct queue through fences. The ordinary texture path remains the fallback. Reserved texture admission and its COPY-queue path are deliberately blocked (`RESERVED_VIEW_ADMISSION = false`, `RESERVED_COPY_QUEUE = false`); a request is not evidence that sparse resources are active. Native title-buffer admission is also unchanged and blocked.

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

Sparse benchmarking requires a later validated admission path. Do not bypass the admission gate to obtain measurements. Once admitted and runtime testing is authorized, use the same executable and both runs with `VICTORY_VIRTUAL_TEXTURE_STREAMING=1`, differing only in `VICTORY_LEVELS_ON_DEMAND` (0 baseline, 1 candidate). Pass `--mode sparse` to the analysis command. The parser rejects an enabled switch without actual admission and reserved allocations with completed descriptor-coverage evidence. Tile lease bytes include pending retirement; the cumulative count of completed-coverage descriptor pins does not prove shader execution. Confirm actual GPU execution and visual parity separately. No performance improvement is asserted by these synthetic tests.

## CPU validation

```sh
cargo test --offline --locked -p victory-gpu --lib --features diagnostics virtual_tile_ -- --test-threads=1
cargo test --offline --locked -p victory-gpu --lib --features diagnostics cpu_reserved -- --test-threads=1
cargo test --offline --locked -p victory-gpu --lib --features diagnostics cpu_sparse_descriptor20_ -- --test-threads=1
cargo test --offline --locked -p victory-gpu --lib --features diagnostics cpu_descriptor_pin20_ -- --test-threads=1
python -m unittest discover -s scripts -p test_virtual_texture_benchmark.py -v
cargo check --offline --locked -p victory --features diagnostics
cargo check --offline --locked -p victory
```

Do not run arbitrary GPU-backed tests as CPU-only tests. Physical Direct3D validation is separate.

## Remaining admission requirements

- Known graphics and compute tables retain exact native identity and initialized mip-range pins; arbitrary bindless/static consumers still need immutable lifetime and content coverage. A LOD clamp cannot prove explicit loads safe.
- Shared heap recording epochs now retain displaced native resource, texture and upload-range owners through recorded, submitted and repeated list lifetimes. This does not make mutable shader-visible slots immutable. Globally unavailable sparse mode preserves baseline ordinary layout and descriptor policy.
- GPU copy and resolve writes have submission-ordered group initialization, but allocation refusal and unavailable source data still need recovery before an incompatible native identity reaches a recorded consumer. A terminal refusal is not a production fallback.
- Required multi-mip mapping reserves every missing group and array slice before any mapping command; refusal rolls back every new lease and does not change the prior native mapping. Ordinary texture creation distinguishes exact memory exhaustion (retryable in the experimental policy or recovery), unsupported creation, and device loss. Sparse source capture can refuse memory growth without disturbing live data.
- Frozen reserved uploads reserve their physical groups before the prelude is closed; an abandoned reservation returns only unissued leases. Same-native, same-held-range follow-up uploads in a serialized batch reuse the ordered mapping predecessor, and identical captured bytes avoid another upload. A changed held range in that batch is conservatively deferred. This still does not establish pre-recording replacement/fallback for arbitrary required consumers.
- Array source uploads, compressed block footprints and array/cube view range proofs have CPU fixtures. Actual reserved array admission remains closed; the new COPY path only accepts a full single-layer, single-plane immutable source with an exact refresh permit.
- Idle unmapping is conservative; active referenced textures cannot be unmapped. Reserved COPY execution and its ordinary direct fallback are prepared but not physically validated. Speculative copy-worker jobs use existing committed resources only.
- Physical GPU validation and matched visual/performance measurements remain necessary.

## References and licensing

Independent implementation using documented Direct3D 12 interfaces. No NVIDIA SDK source is bundled, downloaded by the build, or linked. RTXTS and RTXTS-TTM are reference material; their separate license terms must be respected. The renderer retains its existing license.

Sampler feedback requires explicit shader feedback writes and appropriate feedback resources. Until the renderer has a validated feedback-aware shader interface, use conservative known descriptor demand instead of assuming a feedback tier alone proves coverage. DirectStorage GPU decompression requires a supported encoded input (such as GDeflate); an existing block-compressed texture is not necessarily a GDeflate stream. Keep the independent detiling and immutable upload path as the baseline, rather than adding a decompressor for unknown input.

- https://learn.microsoft.com/en-us/windows/win32/direct3d12/tiled-resources
- https://learn.microsoft.com/en-us/windows/win32/api/d3d12/nf-d3d12-id3d12commandqueue-updatetilemappings
- https://learn.microsoft.com/en-us/windows/win32/api/d3d12/nf-d3d12-id3d12device-getresourcetiling
- https://learn.microsoft.com/en-us/windows/win32/api/d3d12/ns-d3d12-d3d12_packed_mip_info
- https://learn.microsoft.com/en-us/windows/win32/api/d3d12/ne-d3d12-d3d12_sampler_feedback_tier
- https://learn.microsoft.com/en-us/windows/win32/dstorage/dstorage/ne-dstorage-dstorage_compression_format
- https://github.com/NVIDIA-RTX/RTXTS
- https://github.com/NVIDIA-RTX/RTXTS-TTM
