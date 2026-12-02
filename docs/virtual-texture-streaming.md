# Experimental texture streaming

The renderer has an independent Direct3D 12 tile allocator, immutable staging, exact native-generation and fence ownership, DXGI budget accounting, predictive texture scheduling, and pressure-driven mip retirement. Descriptor range pins retain the exact texture and mip ownership through the recording and submitted-list lifetime. Array and block-compressed immutable staging covers every slice; GPU copy and resolve initialization is ordered at actual queue submission. A separately gated COPY-queue transfer prepares private command lists and orders its mapping, aliasing, copy, and consuming direct queue through fences. The ordinary texture path remains the fallback. Reserved texture admission is **hard blocked** (`RESERVED_VIEW_ADMISSION = false`), even if requested by the environment. The independent reserved COPY-queue path remains closed (`RESERVED_COPY_QUEUE = false`). Native title-buffer admission is also unchanged and blocked. B81 is an implementation checkpoint, not production admission.

The gated first-residency candidate captures a complete immutable source but maps and copies only the demanded whole mip groups plus the coarsest group, including all packed siblings and array slices. Its compact upload footprint retains the true native subresource indices and alignment. Private DIRECT queue completion, a final COMMON transition, and a fresh matching full-source digest are required before publication. An ordinary generation is kept available while speculative work proceeds. Missing detail can request a new independently initialized sparse generation, published only when the previous sparse generation is unowned apart from the resource and the validation snapshot. Under pressure, the new candidate does not add unrelated previously resident mips. Partial-source textures remain ordinary. This is replacement-based restoration, not in-place restoration, and the full-source capture still has CPU cost.

With virtual streaming and the existing ahead-upload policy enabled, the independent ordinary COPY worker also accepts full single-plane 2D array chains (up to 64 slices and 16 mips), using the same checked footprint recorder and strict source identity as restoration. The baseline still restricts this worker to single-slice textures. Pooled placements, partial chains, incompatible layouts and unsupported shapes retain their ordinary path. Optional source capture is fallible and bounded by the staging allowance; completion revalidates the source before publishing. A refused worker capture uses the existing ordinary recovery contract. These are CPU-validated changes, not measured GPU improvements.

B80 introduces separate ordinary and sparse native generations. Sparse publication requires an independently committed, full-chain ordinary generation that is ready first; generic acquisition, ordinary descriptor readiness and upload jobs keep using the ordinary identity even when a sparse generation exists. A published sparse generation owns its own immutable source geometry, separate from the ordinary upload cache. Its retained full-source digest and completed, currently mapped mip coverage are checked independently: after retirement, surviving groups may still qualify, but missing groups never qualify as a completed upload. Sparse shader reads bypass ordinary alias/twin/upload preparation and use the exact range-pinned native owner. The first shader consumer is deliberately narrow: a complete single-program static root-table SRV proof for texture sample/gather/load instructions, with exact per-access descriptor source and stage metadata. Root-constant indexing, per-lane/fetched descriptors, bindless/resource heaps, CBV/UAV/RT/BVH and unproved descriptor ranges remain ordinary-only. Graphics stages must all independently qualify. Changed or incomplete source, missing range, aliases and unsupported resources remain ordinary. The earlier quiescent whole-generation replacement helper remains experimental; it is not a completed partial-mip restore path. If source changes after recording, submission attempts to rewrite all matching sealed private slots to the retained ordinary generation and prepare the exact ordinary upload before the main list. If this cannot be made ready, the experimental list is refused, not treated as a successful fallback. Repeated and overlapping recordings still need complete progress/lifetime proof. Dual-generation coexistence can increase memory use; it is not a measured VRAM reduction. These changes have selected CPU coverage, not physical GPU proof. No physical array validation has been performed.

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

Sparse benchmarking requires a later validated admission path and separate physical-testing authorization. Do not bypass the hard admission gate or attempt a sparse A/B run on this checkpoint. The planned matched comparison differs only in `VICTORY_LEVELS_ON_DEMAND` (0 baseline, 1 candidate), with virtual streaming and fenced reclaim enabled in both, after the exact admission procedure is accepted. Pass `--mode sparse` to the analysis command only for genuinely admitted runs. The parser rejects an enabled switch without actual admission and reserved allocations with completed descriptor-coverage evidence. Tile lease bytes include pending retirement; the cumulative count of completed-coverage descriptor pins does not prove shader execution. Confirm actual GPU execution and visual parity separately. No performance improvement is asserted by these synthetic tests.

## CPU validation

```sh
cargo test --offline --locked -p victory-gpu --lib --features diagnostics virtual_tile_ -- --test-threads=1
cargo test --offline --locked -p victory-gpu --lib --features diagnostics cpu_reserved -- --test-threads=1
cargo test --offline --locked -p victory-gpu --lib --features diagnostics cpu_sparse_descriptor20_ -- --test-threads=1
cargo test --offline --locked -p victory-gpu --lib --features diagnostics cpu_descriptor_pin20_ -- --test-threads=1
cargo test --offline --locked -p victory-gpu --lib --features diagnostics cpu_copy73_ -- --test-threads=1
cargo test --offline --locked -p victory-gpu --lib --features diagnostics cpu_b73_active21 -- --test-threads=1
cargo test --offline --locked -p victory-gpu --lib --features diagnostics cpu_sparse_initial_publication -- --test-threads=1
cargo test --offline --locked -p victory-gpu --lib --features diagnostics cpu_b74_restore21 -- --test-threads=1
cargo test --offline --locked -p victory-gpu --lib --features diagnostics cpu_residency74_ -- --test-threads=1
cargo test --offline --locked -p victory-gpu --lib --features diagnostics cpu_private74_ -- --test-threads=1
cargo test --offline --locked -p victory-gpu --lib --features diagnostics cpu_indirect74_ -- --test-threads=1
cargo test --offline --locked -p victory-gpu --lib --features diagnostics cpu_b76_committed_array_replacement -- --test-threads=1
cargo test --offline --locked -p victory-gpu --lib --features diagnostics cpu_b78_predictive_ -- --test-threads=1
python -m unittest discover -s scripts -p test_virtual_texture_benchmark.py -v
cargo check --offline --locked -p victory --features diagnostics
cargo check --offline --locked -p victory
```

Do not run arbitrary GPU-backed tests as CPU-only tests. Physical Direct3D validation is separate.

## Remaining admission requirements

- Known graphics and compute tables retain exact native identity and initialized mip-range pins; arbitrary bindless/static consumers still need immutable lifetime and content coverage. A LOD clamp cannot prove explicit loads safe.
- The new shader proof intentionally admits only exact base-offset static table entries in a single native program. Interior descriptor-range offsets, duplicate native stages, root-constant indexing and per-lane selection are conservative refusals. Multi-program FSSM containers now select the requested VS/PS/MS/CS stage separately and include stage in both memory and disk cache identity; multi-program contracts remain sparse-ineligible.
- Shared heap recording epochs now retain displaced native resource, texture and upload-range owners through recorded, submitted and repeated list lifetimes. This does not make mutable shader-visible slots immutable. Globally unavailable sparse mode preserves baseline ordinary layout and descriptor policy.
- Copied descriptor records validate extents and generations, overlapping scatter copies capture original bytes, list-local cache hits revalidate native owners, and reusable synchronous recordings hold dynamic tables until reset. Successfully constructed private root/table spans (excluding intentionally submission-patched constant views) receive exact recording-owned versions, reject stale or partial release, and validate version on reuse. Generic descriptor constructors remain ordinary-only; new sparse-related static preflight and indirect restrictions are conservative protections, not a proof of arbitrary shader footprints. Arbitrary static heap mutation, unknown RT consumers and raw descriptor-address lifetime remain outside the proven contract.
- GPU copy and resolve writes have submission-ordered group initialization. Sparse binding first establishes the exact ordinary fallback state while the list is open; failed sparse preflight retries ordinary construction. Sparse-source changes discovered at submission attempt a strict ordinary-generation prelude rewrite across all matching private spans. Repeated sparse-bearing executions use serialized occurrence submission and confirmed landing rather than rewriting in-flight descriptors. Previously submitted authoritative ordinary writes are preserved. A failed late rewrite still refuses the list. CPU orchestration tests do not establish physical replay correctness; the serialization also incurs overhead.
- Required multi-mip mapping reserves every missing group and array slice before any mapping command; refusal rolls back every new lease and does not change the prior native mapping. Ordinary texture creation distinguishes exact memory exhaustion (retryable in the experimental policy or recovery), unsupported creation, and device loss. Sparse source capture can refuse memory growth without disturbing live data.
- Frozen reserved uploads reserve their physical groups before the prelude is closed; an abandoned reservation returns only unissued leases. Same-native, same-held-range follow-up uploads in a serialized batch reuse the ordered mapping predecessor, and identical captured bytes avoid another upload. A changed held range in that batch is conservatively deferred. This still does not establish pre-recording replacement/fallback for arbitrary required consumers.
- Array source uploads, compressed block footprints and array/cube view range proofs have CPU fixtures. The gated first-initialization now packs selected complete mip groups across all slices into a compact upload allocation; the separate COPY path supports full array/mip footprints on a single plane. Actual reserved array admission remains closed.
- Pressure retirement is issued at the serialized ordinary submission boundary, not an unlocked sweep. It captures source proof outside the native identity lock, then checks the exact generation, external native/recording references and raw-borrow age again before unmapping. It retains the coarsest group and returns physical leases only after the exact unmap fence. Retirement of sparse groups no longer invalidates the separate ordinary staging cache. The current hook is restricted to quiescent live resources, not actively referenced textures. In-place partial-mip restoration, pressure-aware retirement of the coexisting ordinary allocation, arbitrary consumer coverage, physical ordinary array fallback validation and required-draw progress after a refused replacement are not yet established.
- Physical GPU validation and matched visual/performance measurements remain necessary.

## Runtime validation procedure (not authorized yet)

After separate authorization, run on a supported physical adapter with the debug layer and the same locked build. First run the existing independent physical fixtures individually, with `--exact --ignored --nocapture --test-threads=1`: `tiles::tests::native_clone_keeps_mapped_tiles_until_final_release`, `tiles::tests::levels_on_demand_on_the_card`. A skipped adapter/debug-layer check is not a passing hardware validation. Do not alter the production admission constants merely to execute these tests.

The ordinary predictive array path has a separate ignored physical fixture, `texture::ahead::tests::predictive_array_every_slice_and_mip_readback`. Run in a fresh diagnostics test process with `VICTORY_D3D12_DEBUG=1`, `VICTORY_D3D12_WARP=0`, `VICTORY_POOL_FENCED_RECLAIM=1`, `VICTORY_VIRTUAL_TEXTURE_STREAMING=1`, `VICTORY_UPLOAD_AHEAD=1`, `VICTORY_LEVELS_ON_DEMAND=0`, and `VICTORY_TEXTURE_POOL=0`. It requires a hardware adapter and debug interface, coalesces two requests for one actual worker job, waits for completion, and reads back every BC7 block row of all 36 subresources. This fixture has been compiled but not run.

Before admitting sparse production mode, add and run an authored fixture for private initial publication and failure, array/BC sampling (explicit and filtered mip selection, wrap/clamp, cube edges), pressure retirement and restoration, static descriptor copies across overlapping recordings, and DIRECT/COPY handoff. Compare readback against the ordinary texture path for every mip and slice. Require clean debug validation and exact fence evidence; device removal, missing coverage, or a skipped test fails the corresponding validation requirement. Use the benchmark settings above for matched scene measurements only after all supported consumers qualify. Record actual DXGI budgets, driver/adapter, resolution, settings, executable identity and fixed scene route; capture aligned frames and inspect image differences, not only timing. Repeat warm and cold runs. Budget caps can test policy response but cannot substitute for physical tests on different VRAM capacities.

## References and licensing

Independent implementation using documented Direct3D 12 interfaces. No NVIDIA SDK source is bundled, downloaded by the build, or linked. The [RTXTS license](https://github.com/NVIDIA-RTX/RTXTS/blob/main/license.txt) and [RTXTS-TTM license](https://github.com/NVIDIA-RTX/RTXTS-TTM/blob/main/license.txt), in particular section 4(e), prohibit subjecting the SDK to an open-source license. Do not import either SDK into this GPL-3.0 renderer. The renderer retains its existing license.

Design references (documentation only): [RTXTS integration guide](https://github.com/NVIDIA-RTX/RTXTS/blob/main/docs/Integration.md), [D3D12 residency](https://learn.microsoft.com/windows/win32/direct3d12/residency), [multi-engine synchronization](https://learn.microsoft.com/en-us/windows/win32/direct3d12/user-mode-heap-synchronization), [sampler feedback specification](https://microsoft.github.io/DirectX-Specs/d3d/SamplerFeedback.html), [virtual-texture memory pools](https://dev.epicgames.com/documentation/en-us/unreal-engine/virtual-texture-memory-pools-in-unreal-engine), and [DirectStorage developer guidance](https://github.com/microsoft/DirectStorage/blob/main/Docs/DeveloperGuidance.md). Native reserved resources preserve conventional texture addressing without an atlas/page-table shader rewrite; conservative demand must cover all possible accesses until feedback-aware shaders are supported.

Sampler feedback is not implemented. It requires explicit shader feedback writes and appropriate feedback resources. Until the renderer has a validated feedback-aware shader interface, use conservative known descriptor demand instead of assuming a feedback tier alone proves coverage. DirectStorage GPU decompression requires a supported encoded input (such as GDeflate); an existing block-compressed texture is not necessarily a GDeflate stream. Keep the independent detiling and immutable upload path as the baseline, rather than adding a decompressor for unknown input.

- https://learn.microsoft.com/en-us/windows/win32/direct3d12/tiled-resources
- https://learn.microsoft.com/en-us/windows/win32/api/d3d12/nf-d3d12-id3d12commandqueue-updatetilemappings
- https://learn.microsoft.com/en-us/windows/win32/api/d3d12/nf-d3d12-id3d12device-getresourcetiling
- https://learn.microsoft.com/en-us/windows/win32/api/d3d12/ns-d3d12-d3d12_packed_mip_info
- https://learn.microsoft.com/en-us/windows/win32/direct3d12/user-mode-heap-synchronization
- https://learn.microsoft.com/en-us/windows/win32/direct3d12/using-resource-barriers-to-synchronize-resource-states-in-direct3d-12
- https://learn.microsoft.com/en-us/windows/win32/api/d3d12/ne-d3d12-d3d12_sampler_feedback_tier
- https://learn.microsoft.com/en-us/windows/win32/dstorage/dstorage/ne-dstorage-dstorage_compression_format
- https://github.com/NVIDIA-RTX/RTXTS
- https://github.com/NVIDIA-RTX/RTXTS-TTM
