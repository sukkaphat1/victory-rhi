# Experimental texture streaming

The renderer has an independent Direct3D 12 tile allocator, immutable staging, exact native-generation and fence ownership, DXGI budget accounting, predictive texture scheduling, and pressure-driven mip retirement. Descriptor range pins retain the exact texture and mip ownership through the recording and submitted-list lifetime. Array and block-compressed immutable staging covers every slice; GPU copy and resolve initialization is ordered at actual queue submission. The ordinary texture path remains the fallback. Reserved texture admission is **hard blocked** (`RESERVED_VIEW_ADMISSION = false`), even if requested by the environment. The independent reserved prelude COPY-queue path remains closed (`RESERVED_COPY_QUEUE = false`). Native title-buffer admission is also unchanged and blocked. B95 is an implementation checkpoint, not production admission.

The gated first-residency candidate captures a complete immutable source but maps and copies only the demanded whole mip groups plus the coarsest group, including all packed siblings and array slices. Its compact upload footprint retains true native subresource indices and alignment. A bounded worker accepts at most eight queued requests and four active private flights, coalescing demands for the exact current and ordinary generation. Private DIRECT completion or (with the additional default-off `VICTORY_VIRTUAL_TEXTURE_PRIVATE_COPY=1` experiment) COPY completion after the direct mapping and alias fence, and a fresh matching full-source digest are required before publication. A failed cross-queue handoff retains uncertain owners instead of retrying after a partial send. The worker refuses speculative growth without current DXGI headroom after required renderer reserves; full capture and digest checks still have CPU cost.

B83 attempts same-native mip restoration for a quiescent read-only sparse owner with completed source-backed coverage. It takes an exclusive permit before allowing new sparse readers, maps the missing whole groups, and reinitializes the entire mapped union on a private DIRECT queue, returning to the previous tracked shader-read or COMMON state. Reuploading the union avoids assuming that unchanged texels inherit through alias activation; only new tile leases are charged. The exact fence and fresh full-source digest precede publication. A failed or stale post-mapping transfer cannot publish coverage; pending or uncertain flights retain the native owner and exclusion. A replacement-based path remains available when the previous snapshot cannot support restoration. Partial-source textures remain ordinary. No physical validation of this path has been performed.

B84–B85 add exact live/pending byte accounting to the shared tile pool and pack allocations into the fullest heap that can satisfy a request when virtual streaming is enabled. Candidate admission now requires an observed qualified private SRV demand, refuses a full-chain or non-beneficial expanded native allocation, and excludes new duplicate native copies while the ordinary identity has external owners. Predictive requests follow recent exact generation-qualified demand rather than a guessed mip and occupy at most two worker slots. Separate sparse-use age permits retiring an unused sparse duplicate even when ordinary consumers remain active. Existing ordinary fallback ownership remains necessary; these policies reduce avoidable duplication, not the guaranteed peak allocation. Same-native refresh now also handles changed contents with no missing mip groups: it keeps the exact physical mapping, reuploads the resident union without an alias activation, and skips the transfer if a fresh source capture matches the prior digest. Missing-group restoration still reinitializes the union and uses the alias barrier. Neither path may mutate pinned or uncertain native data.

Late ordinary fallback first inspects every affected sealed private span without discarding sparse ownership, validates the exact paired ordinary native geometry and SRV range, and prepares the required ordinary upload before rewriting slots directly to that owner. Sparse private recordings also retain the guest heap wrapper through dynamic slot release, not only the native heap. This addresses preventable failure and lifetime issues without promising success for unsupported or unproved late substitutions.

B86 records per-mip source-block hashes from the exact full private capture, across every array slice. Console-packed siblings share one source hash block; native packed groups remain indivisible for physical allocation and reclamation. A qualified view revalidates only the source blocks it can access, refusing missing or changed requested blocks. The old full-chain check remains the fallback when private per-mip evidence is unavailable. With unchanged physical mapping and completed prior content, exclusive refresh uploads only changed resident mips; changes confined to nonresident source blocks can update source lineage without a GPU transfer after fresh revalidation. If mappings change, the entire mapped union is still initialized rather than assuming data inheritance across alias activation. See [D3D12 memory aliasing and data inheritance](https://learn.microsoft.com/en-us/windows/win32/direct3d12/memory-aliasing-and-data-inheritance). These are conservative implementation decisions, not physical validation results.

Private sampling now acquires its exact tile range pin before returning the native owner. Generic resource lookups stay ordinary-only. At the serialized submission boundary, a private sparse generation with exact ordinary fallback provenance and independently recoverable source may retire unpinned groups even while other ranges remain owned by recordings. Packed siblings, recorded range pins, writes, active restoration and mapping reservations are excluded. The retired physical leases are held until the actual unmap fence lands. Entire-generation demotion still requires complete exclusion. Submission preparation also checkpoints reserved upload plans per serial; if a later unsent reserved intent fails, its earlier frozen occurrences are dropped and only its plan entry is restored. Every required ordinary replacement upload must pass preparation before sealed descriptors are rewritten. This does not prove arbitrary raw, bindless, native-write or ray-tracing consumers can share the sparse identity.

B87 separates physical completion of an in-place restoration from current guest source validity. A completed, successfully signalled exact restore can retain proof of the bytes it actually copied, including after a worker timeout. It does not establish that those bytes still match the guest source. A subsequent private read must revalidate exact source blocks, native ownership, and residency before admission; a subsequent refresh can reuse the existing allocation. Failed signals, device removal and native writes cannot establish the completed-content proof. Remapping still initializes the full mapped union; the documented Direct3D aliasing rules do not establish missing-only restoration for every supported resource configuration.

The paired fallback state is now a logical shader-read reservation until an actual native command uses the ordinary allocation. A subsequent ordinary transition materializes that initial state and records the required barrier at its original command position. If no native command used the ordinary allocation, late fallback installs submission-only state metadata after preparing the required upload and rewriting the private descriptor; it does not modify the closed command list. Existing real first/last states and repeated execution remain tracked. This eliminates an unnecessary state dependency but retains the guaranteed ordinary owner.

A separate, hard-closed `SINGLE_NATIVE_ADMISSION = false` candidate implements an exact ownership migration for a qualified full-chain request. It requires completed full reserved coverage, exact ordinary identity and completed source/fence proof, exclusive owners, and no previous raw ordinary exposure. The fully initialized reserved candidate can become the sole private owner, with its existing serial; lazy independent ordinary allocation preserves that owner on refusal, uses the strict recovery path, and retires the private owner only after ordinary recovery and complete exclusion. Its dedicated full-chain pinned acquisition has no current recording consumer. Full residency is not a demonstrated memory saving. The closed-list stale-source recovery and required ordinary/raw consumer contract must be completed before this path can be admitted, and no runtime gate may be opened based on these CPU tests.

B88 connects that still-hard-closed acquisition to qualified private SRV recording. The sole-owner demand is separate from paired speculative work; a first-unused resource may publish a private candidate only if no ordinary generation was published during the flight, and the exact candidate's completed source and coverage are validated. The recording acquires a full-chain lease, checks its exact native view geometry and retains the live guest identity without acquiring an ordinary owner. A stale source or later ordinary coexistence triggers exact ordinary recovery preparation, all-span descriptor preflight and late SRV state installation before the recorded consumer can run. The source and allocation may still refuse recovery; preserving the private owner and explicitly refusing an unproved submission is not a guarantee of required-draw progress or recovery from out-of-memory. Full-chain coverage and leases remain mandatory for the sole-owner path; no net VRAM or speed improvement has been established.

Cross-queue tile mapping now refuses a new mapping for the same native resource until earlier mapping operations on other queues have physically completed. Same-queue order remains sufficient for ordered mapping operations with a valid signal; an uncertain or removed-device predecessor refuses reuse. Exclusive restoration also checks all exact native mapping predecessors, including when no new mapping is required. Unrelated resource flights do not block the operation.

B89 supersedes the full-chain-only sole-owner limitation of B87–B88. Private SRV creation derives its exact mip demand from guest geometry and verifies it against the acquired native geometry, keeping only the requested mip lease. Initial creation and quiescent migration can map and initialize less than the full chain; packed and coarsest groups remain indivisible where required. A sole private owner can receive another bounded restoration demand without an ordinary allocation or a second native resource, provided every earlier native user is excluded. A missing-mip mandatory recording can still lose this asynchronous race and create an ordinary fallback, so this is not yet guaranteed partial-residency progress.

For stale content in already mapped mips, an exact sealed private recording can refresh the same allocation without discarding its descriptor pins. This is restricted to one serialized non-late submission with native title use and two-queue operation excluded, the host submission lock retained, the actual predecessor fence confirmed and the logical predecessor landed. A dedicated permit blocks new pins, eviction and independent restoration during the refresh. B89 restricted this permit to unchanged mappings. The bounded private transfer uploads only changed resident source groups, waits for the exact private fence and revalidates all requested source ranges before the main list. An uncertain issued transfer refuses the main submission; a refused preparation may still attempt ordinary recovery.

B90 connects missing-mip recovery to both immediate quiescent acquisition and the settled sealed private submission. A quiescent sole owner can restore the requested range synchronously under exact identity and native-owner exclusion; no resource lock spans the transfer wait. If recorded consumers retain the owner, a distinct pending demand lease protects the requested groups but is not a sampleable pin. The exact private descriptor slot is initially a typed null SRV. A serialized, settled occurrence can expand the mapped union while preserving every earlier mapped group, reinitialize the union after alias activation, and wait for exact completion. All affected sealed spans are preflighted, then promoted to actual SRVs with fresh sampleable leases and current source proof; no main execution can retain a pending slot. Required transfer charges are separately bounded from speculative charges, but all new tile allocations retain existing pool cap and growth checks. Ordinary fallback replays now revalidate exact native identity, guest backing and full geometry rather than inheriting an earlier recording's proof.

Required restoration can still refuse because of insufficient memory, unavailable backing, contention, or unsupported queue/consumer paths. An uncertain issued mapping or copy is not a successful fallback; it refuses execution and retains uncertain ownership. Full-union reinitialization on remapping and synchronous waits may be expensive. No safety gate was opened, and no hardware or performance result is established.

B91 adds one bounded required allocation retry at the settled private submission boundary. It distinguishes an unissued tile allocation refusal (all reserved leases rolled back) from a queue preflight refusal or uncertain issued operation. Before retrying, it can reclaim source-backed, unrequested whole groups of the exact sole-native target, preserving all sampleable and pending demand pins, the current requested mask, and the coarsest group. The target's own mapping fence and completed lease-return counter must establish reclamation; unrelated progress cannot authorize the target's remapping. Other aged paired sparse owners with an independently ready exact ordinary fallback can supplement this relief, but unrelated sole owners are excluded. Issued bytes bound work, not available memory. The retry captures source again and repeats the real allocation and initialization checks. Relief is capped at 16 MiB per request and 64 MiB per settled occurrence; explicit reclaim waits are bounded to 16 ms per request. New tiles still obey the existing texture cap and heap-growth checks. A CPU regression models full pool exhaustion, protected groups, exact fence retirement, rollback on queue refusal, renewed allocation and fresh initialization.

General sole-owner active eviction remains deliberately withheld pending recovery validation. A failed mandatory allocation can still exceed the reclaim allowance, lack unprotected groups, lose a concurrent capacity race, or require an ordinary fallback. Pool tile returns are not evidence that a separate committed texture allocation will succeed. Physical GPU behavior, progress under real memory pressure, and performance remain unverified.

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
- GPU copy and resolve writes have submission-ordered group initialization. Sparse binding first establishes the exact ordinary fallback state while the list is open; failed sparse preflight retries ordinary construction. Sparse-source changes discovered at submission attempt a strict ordinary-generation prelude rewrite across all matching private spans. Repeated sparse-bearing executions retain the original closed recording, dynamic descriptors, uploads, and cut waits until reset and the last submitted occurrence retires. They use serialized occurrence submission and confirmed landing rather than rewriting in-flight descriptors. Whole native writes use independent per-occurrence publication tokens with exact recorded epoch, guest identity, backing geometry and native identity checks. A failed late rewrite still refuses the list. CPU orchestration tests do not establish physical replay correctness; serialization and retained recordings incur overhead. Thin replay and other unproved consumers remain outside sparse admission.
- Required multi-mip mapping reserves every missing group and array slice before any mapping command; refusal rolls back every new lease and does not change the prior native mapping. Ordinary texture creation distinguishes exact memory exhaustion (retryable in the experimental policy or recovery), unsupported creation, and device loss. Sparse source capture can refuse memory growth without disturbing live data.
- Frozen reserved uploads reserve their physical groups before the prelude is closed; an abandoned reservation returns only unissued leases. Same-native, same-held-range follow-up uploads in a serialized batch reuse the ordered mapping predecessor, and identical captured bytes avoid another upload. A changed held range in that batch is conservatively deferred. A failed unsent reserved serial rolls back its own frozen work and plan before ordinary fallback; canceled source scratch can remain recording-owned until reset. This still does not establish pre-recording replacement/fallback for arbitrary required consumers.
- Array source uploads, compressed block footprints and array/cube view range proofs have CPU fixtures. The gated first-initialization now packs selected complete mip groups across all slices into a compact upload allocation; the separate COPY path supports full array/mip footprints on a single plane. Actual reserved array admission remains closed.
- Pressure retirement is issued at the serialized ordinary submission boundary, not an unlocked sweep. It captures full source proof outside the native identity lock and rechecks the exact private sparse/ordinary pair before unmapping unpinned complete groups. It retains the coarsest group and returns physical leases only after the exact unmap fence. For aged, exclusive small sparse duplicates it may instead retire the entire extra sparse generation and promote the exact existing ordinary generation, retaining ordinary staging. Neither request counts as actual reclaimed VRAM until ownership lands. In-place restoration remains restricted to quiescent read-only sparse owners. Retiring a needed full ordinary fallback, arbitrary consumer coverage, physical live-range eviction and ordinary array fallback validation, and guaranteed required-draw progress after a refused replacement remain unresolved.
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

B92 protects the settled mandatory pressure retry with a scoped optional-allocation lane. While held, background tile allocations refuse, landed empty heaps remain reusable, and legacy required writes retain their existing priority. The retry still checks the existing texture cap and physical heap growth budget; no capacity is credited before fence completion. The lane is released on refusal, cancellation, or after issuing the retry, before waiting for upload completion. This is not an exclusive physical capacity guarantee against required writers, a bound on source capture time, or a solution for all-pinned working sets. General sole-native eviction remains withheld; all admission gates remain closed. CPU regressions cover lane exclusion and landed heap retention; physical validation remains outstanding.

B93 replaces cumulative native retirement credit for newly issued mandatory pressure relief with an exact per-unmap receipt. A receipt is pending until the mapping fence lands and every exact lease is accepted by the pool. Partial returns, failed signals and detected device removal are sticky uncertainty; an earlier return from the same native owner cannot complete a new receipt. The target still requires native mapping idle and fresh owner/source validation. Paired relief waits for all of its exact issued receipts within the shared bounded wait, otherwise refuses or propagates uncertainty. Prior already-completed unrelated pool returns remain only an opportunistic retry trigger, with full allocation checks. This deliberately prefers refusal over guessing that a pending or failed operation landed. B92 scoped optional allocation priority and all hard gates remain. No physical validation or performance result.

B95 integrates a bounded cold sole-native eviction/recovery lifecycle. Optional sparse allocations leave up to 16 MiB of physically reusable free tiles in existing heaps and preserve the corresponding texture-cap headroom; required private restores may consume that reserve without the legacy required-write cap bypass. New heap creation still obeys DXGI growth and renderer reserves, and no reserve-only heap is preallocated. Whole free heaps may still be trimmed under pressure, and required writers or a reduced budget may exhaust recovery capacity. The existing scoped B92 retry lane and exact B93 retirement receipts remain. The occurrence allowance is rounded to 4 MiB units with a 64 MiB total ceiling rather than a fixed 16 MiB per request, retaining one retry and 16 ms explicit reclaim wait. Admission and unrelated sole victims require worst-case full-chain tile plus upload geometry within the existing 64 MiB required restore limit, bounded source capture and current staging headroom. Required recovery prefers target groups, then independently ready paired owners, then aged source-backed sole owners with exact ownership, no claims or alias/write/raw exposure and preserved coarse/pinned/pending groups. Periodic cold sole eviction runs only after mandatory prelude recovery at a settled private occurrence, excludes every pin or pending demand, checks native mapping idle and uses the existing periodic pressure allowance (16 MiB and two proofs per occurrence). It does not force a drain or credit an issued mapping. Failed ordinary allocation no longer sets the sticky fallback flag until an exact candidate is installed; the existing retry deadline remains. All three virtual admission gates remain closed. These are software lifecycle changes, not physical GPU proof or an unconditional progress guarantee under exhaustion.

B96 coordinates late ordinary committed fallback allocation and source staging at the settled private occurrence. A known DXGI deficit and the native ordinary allocation footprint determine how many wholly idle 64 MiB sparse heaps to release before allocation. A shared two-heap (128 MiB logical) occurrence cap and optional-tile recovery lane prevent repeated speculative allocation during the trim/attempt. Actual E_OUTOFMEMORY may trigger one exact identity/cooldown retry only after more idle heap owners were released. No newly queued mappings, live leases, pending returns or source bytes are sacrificed; heap removal is not proof of available physical VRAM. Required sole fallback upload first reuses age/fence-qualified staging without growing the pool or changing its cooldown. Otherwise it may attempt an exact committed upload, charged in 64 KiB units against a separate 64 MiB occurrence cap and a fresh OS commit sample preserving at least 1 GiB after allocation. Global OOM backoff is not cleared and optional work cannot use this permission. Descriptor/source proof and fallback admission gates remain unchanged. Exhaustion or invalid source may still refuse the draw safely. Physical memory progress and performance remain unvalidated.

B99 adds a separately hard-closed same-native restoration COPY path (IN_PLACE_COPY_QUEUE = false). All objects and transfer lists are prepared before mapping. The serialized private DIRECT queue maps exact groups, activates aliases where necessary and transitions the destination to COMMON. The dedicated COPY queue waits for that exact signal, copies using COMMON promotion/decay, and signals the DIRECT queue to restore the original tracked state. All three exact fence observations and successful signals are required for completion. Source, destination, permits, tile ownership, lists, queues and fences survive uncertain issuance; no post-issue fallback is allowed. The mandatory consumer still waits for completed initialization and fresh source validation before descriptor publication. Nonblocking mandatory submission needs additional retained cross-queue publication/state contracts. The new gate and all prior admission gates remain closed.

B102 replaces the paired prediction mask's shared timestamp with exact
per-mip recency for the current generation pair. History allocation is
fallible and needed only after real qualified demand; prediction expires
each mip independently after five seconds. A coarse request cannot
extend an old fine mip's speculative lifetime. Required demand replaces
a queued speculative mask; later speculation cannot widen mandatory
work. Before optional native work, intersect the claim with current
history and require actual missing residency, skipping already covered
requests without a redundant source capture. Completed optional
replacement publication rechecks recent missing coverage; an already
issued same-native restore still completes its exact ownership proof.
Required source freshness checks remain intact. The native admission
gates remain closed; this is CPU-validated scheduling, not measured
streaming performance.

B104 allows mandatory same-native restoration to reuse a fence/age-qualified
staging slice even during speculative allocation cooldown. The independent
64 MiB in-flight charge remains; fresh committed upload attempts require
real OS commit headroom and spend the settled occurrence staging allowance.
Compact copy footprints are rebased to the exact 512-byte-aligned slice
offset and validated against native resource width before any mapping.
The private flight (including quarantine) retains the slice until exact
private completion, not merely ordinary submission completion. New sole
owner eviction still requires current ordinary growth headroom. Both
DIRECT and hard-closed COPY paths use the same source lifetime.

B106 separates required restore issuance from exact completion. A
settled private occurrence can prepare up to four independent serials
while earlier private queue transfers run, only when both
BATCH_SUBMISSION_RESTORE and IN_PLACE_COPY_QUEUE are explicitly admitted
(both remain hard false). The normal path uses groups of one. Pending
attempts and outcomes borrow the exact settled submission proof and
retain the guest identity. No ordinary consumer sees an uncompleted
native mutation. After all first attempts in a group settle, a charge
refusal can retry once, or a real tile allocation refusal can use the
existing bounded pressure recovery. Any uncertain issue or completion
refuses submission; dropping issued attempts preserves their exact
owners in quarantine. The same three-fence COPY protocol may also
serve a quiescent exclusive restore permit; DIRECT remains the
pre-issue fallback. Final source and descriptor checks still precede
rendering. This overlaps CPU preparation with private transfers, not
unproved drawing with unfinished texture initialization.

B107 coordinates required host commitment recovery across both compact
same-native restoration and ordinary fallback staging. One settled
occurrence can spend a single emergency sweep: release completed send
owners, at most one wholly idle staging block and one native upload
heap, and eligible cold private CPU pages. Pool returns must satisfy
their existing rest and completion watermarks. The emergency pool
scan is bounded to 256 return records per pool and does not allocate a
temporary pending list. Native owners are released outside pool locks.
Required growth still spends the existing 64 MiB aligned occurrence
allowance and must preserve the fresh 1 GiB OS commit floor. A genuine
native E_OUTOFMEMORY may use the unused sweep and retry exactly once
before GPU issue; both allocation attempts spend the same allowance.
The removed logical owners are not a physical memory receipt. A new
OS sample, successful allocation and existing exact source/descriptor
proofs are required. Failed recovery remains fail-closed, and the
global speculative upload cooldown is never cleared.

B108 separates the final DIRECT state-restoration queue from the DIRECT
mapping/preparation queue when the grouped COPY path is admitted. This
removes the explicit wait on the prior COPY operation from subsequent
independent preparation work. Each transfer retains all three queues,
command lists, mapping permit, immutable source and three exact fence
proofs through completion or quarantine. All queue creation occurs
before mapping; DIRECT fallback remains pre-issue only. The existing
exclusive native permits prohibit overlap on the same owner. The
grouped and COPY admission constants remain hard false; CPU coverage
checks issue ordering and queue routing, not actual hardware overlap.
B109 holds the settled mandatory tile recovery lane during the initial
required capture, staging allocation and exact reservation/issue, rather
than only the pressure retry. Newly admitted private candidates and
speculative bindless staging defer while the lane is observed; the
authoritative tile-pool admission checks remain under the pool lock.
Previously admitted work may finish, and legacy required writers remain
eligible. Exact unissued rollback preserves reusable empty heaps while
the lane is held. It is released before GPU completion waits. This is
priority for required work, not a physical capacity reservation or a
guarantee against other required allocations.
B110 replaces the FIFO sparse worker channel with a bounded priority
queue retaining the existing eight queued and four active flight limits,
and the two predictive claim cap. Required claims (including upgraded
queued predictions) are selected before purely predictive claims when
their live priority can be observed without blocking a producer. Native
flights already issued are never interrupted. The worker defers new
preparation while the mandatory lane is active. Completed replacement
publication keeps the existing pressure/budget/source/owner checks but
does not treat the transient allocation pause as proof of insufficient
capacity. Queue closure drops queued identity claims outside the queue
lock, and a closed or full queue rolls back an unissued claim. CPU tests
exercise real guest identity retention, upgrade, dequeue and cancellation
without a native device. Physical timing and starvation under sustained
required workloads still require validation.

B111 groups source validation by exact native serial in the submission
prelude, after a required refresh, and at the final private readiness
boundary. Each group must retain the same guest identity and native
owner, the same sole/paired contract, and exact sampleable or pending
leases. Only then is the requested mip union re-read and checked.
Packed console source ranges shared by several SRVs are read once per
slice rather than once per view. Missing source, differing owners,
incomplete coverage or mismatches refuse the whole serial; existing
ordinary fallback and descriptor promotion checks remain. No proof
is cached across separate validation stages or submissions. CPU
coverage verifies per-mip digest equivalence, shared-tail coalescing,
changed source and refusal on a missing array slice.

B112 reports the tile-pool partition as one coherent diagnostic sample:
owned heap capacity equals live reservations plus fence-pending returns
plus free reusable bytes. Mapping-flight leases remain live until their
return is accepted. Busy locks or inconsistent totals produce an invalid
sample, not a zero-memory sample. The benchmark rejects malformed valid
partitions and keeps these logical allocator totals separate from DXGI
residency and process commitment. Native tile-heap E_OUTOFMEMORY failures
under the virtual policy now feed the existing speculative upload-growth
cooldown; required recovery still uses its separate admission checks.

B113 replaces the detached eviction mask with a full backing capture
bound to the exact native tile owner. Compare its full-chain digest
and, when available, per-mip digests against the current completed
snapshot under the tile lock immediately before selecting groups.
A changed unrelated mip no longer prevents retiring an unchanged
source-backed group. Missing proof, incomplete backing, changed
candidate bytes, pins, pending demand, packed siblings and the
coarsest group still exclude reclamation. No partial chain is accepted
as evidence of future whole-chain reconstruction. The sole-owner
reconstruction check uses fresh host commit headroom for the rounded
worst-case upload rather than refusing merely because a failed heap
allocation started the speculative cooldown. This does not promise
future commit or physical tile availability; all existing gates remain.

B114 separates the mandatory recovery issuance budget from the scan
budget. An occurrence still permits at most 64 MiB of newly issued
retirement work and at most sixteen recovery scans. A scan reserves
its rounded allowance, charges only exact newly issued retirement
bytes, and returns unused allowance when it finishes. A mapping issue
with uncertain size or completion forfeits its remaining allowance.
An already issued operation that times out is not refunded. No scan
or timeout can turn the reserved allowance into allocation credit;
the same exact fence/receipt and fresh allocation checks remain.

B117 extends allocation priority to exclusive quiescent mandatory
restoration before a recording can use the sole native owner. A settled
submission may claim its higher-priority lane even while a quiescent
preparation is active. Subsequent quiescent reservations then refuse;
already reserved or issued work is not revoked. Both lanes pause new
speculative admission and preserve free heaps, and dropping either
token cannot resume speculation while the other remains active.
Only the settled lane can trim heaps for a committed fallback or
initiate mandatory victim retirement. Legacy required GPU writes
retain their existing admission. CPU tests exercise both release
orders, priority overlap, and pending-to-free heap retention.

B118 speculative candidate admission charges all live reservations
and fence-pending returns, not only mapped-byte statistics. Busy pool
sampling refuses new speculative admission rather than assuming room.
Advisory retirement uses the same ledger when available, with the
issued-byte lower bound as a nonblocking fallback. Exact reservation
still rechecks the cap under the allocator lock.

B119 adds a whole-heap goal to mandatory pressure relief for an
independently committed ordinary fallback. After a real allocation
failure, first trim any already empty heaps. If none can be removed,
and the occurrence has trim and retirement allowance remaining, scan
the same bounded, source-proved cold paired or sole-native victims
(never the fallback target). Select only complete eligible groups
whose exact live leases plus currently free runs could empty one
heap. Charge every selected group's full cross-heap cost, reject
pending returns or other owners of the proposed heap, and choose the
least-cost eligible combination within one victim. At most one such
retirement is issued for this attempt. No physical budget credit is
inferred from the selection or the fence: the exact receipt must land,
then the allocator must actually remove a wholly idle heap. Only then
retry the exact failed ordinary allocation once. Existing pinned,
packed, coarsest and backing-source protections remain. A concurrent
required writer can still prevent the trim. Multi-owner heap
compaction is not attempted.

B120 lets the bounded emergency upload scan resume past unfinished
returns. Each scan checks up to 256 records and retains exact age
and fence checks. Required staging reuse takes a qualified slice
before periodic spare trimming can discard its containing block.
It still cannot grow the pool or reset allocation backoff.

B122 prevents sole-native ordinary recovery while a private restore
holds the owner, including after the transfer enters quarantine.
Pending ownership is held until all applicable fences prove completion.
A failed signal or observed device removal permanently invalidates the
affected restore owner on both the DIRECT-only and COPY handoff paths.
The quarantine collector retains the exact transfer objects and can
record late completed contents only for a successfully signalled flight.

B123 gives a required recording-time restore the same bounded host
commitment recovery as a settled restore. Committed staging growth
and any pre-issue out-of-memory retry spend one aligned 64 MiB
allowance for that exclusive preparation, with one relief sweep and
a fresh OS headroom check after release. A higher-priority settled
restore can stop new recording-time growth. Staging reuse still comes
first, and return collection no longer builds a temporary list of
pending staging and pool returns.

B125 applies the same sole-native recovery exclusion to generic
texture lookup and submission-time descriptor recovery. If an issued
mapping reports unexpected coverage or a wrong mapping-change status,
the restore invalidates the prior contents and retains failed ownership
instead of making the discrepancy eligible for ordinary fallback.

B127 requires the shared residency probe to observe its exact,
successfully signalled fence before releasing the waiting texture or
reusing its copy list. Failed signal and device-removed states retain
the probe objects. A late exact completion after a wait failure permits
reuse. Probe OOM stays separate from a failed texture allocation when
deciding whether to retire sparse mips for an ordinary fallback.

B128 limits the residency probe's explicit wait for a mandatory
ordinary fallback to one two-second budget and refuses a busy probe
without waiting on its mutex. Timeout defers the texture without
retiring extra mips. The issued list and its resources remain with the
probe until exact completion. Native driver calls retain their own
timing, and other probe callers retain the existing wait policy.

B130 uses fixed-capacity stack storage for bounded active and mandatory
pressure scan candidate pins and retirement receipt references. This
removes temporary list growth while memory is scarce without increasing
scan or proof limits. Every expected receipt must still complete exactly;
a missing receipt in the populated prefix is uncertain. This is not a
claim that source capture, tile retirement, or driver calls are entirely
allocation-free.

B131 makes mapping queue and flight-record growth fallible before any
mapping command is issued. Completion detaches at most 32 landed
flights per collection into stack slots, then returns their exact
leases and releases native owners outside the mapping mutex.
Additional landed flights remain queued with their receipts, and
pending/failed fences retain the previous quarantine semantics.
This avoids temporary collection growth without treating deferred
returns as available capacity.

B132 replaces the allocation-heavy sorted free-run list of each 64 MiB
tile heap with a fixed 128-byte bitmap. It retains ordered first-fit
tile runs, exact lease IDs, pending fence returns and whole-heap
eligibility. Live ledger storage, future pending slots, both immutable
run records and new heap slots are reserved fallibly before committing
their ownership changes. Landed returns set bits directly without
allocating or sorting. The CPU fixture covers cross-word ranges,
maximum fragmentation, pending fence exclusion and complete reclamation.
The existing GPU admission and source-retention rules are unchanged.

B133 preflights storage for all newly issued native tile leases in
both required and legacy mapping paths. Failure rolls back unissued
reservations before queue mutation. Group/slice/part preparation uses
fallible capacity reservation, and both paths share the same mapping
recorder with bounded stack scratch for D3D12 range arrays. An issued
mapping with an uncertain signal still transfers its exact leases to
the native owner; no allocation of lease-vector capacity is required
after issue. Native driver calls remain outside this guarantee.

B134 reserves retirement destination storage before queue admission,
then transfers the original lease records and run buffers to the
mapping flight only after its fence/owner preflight succeeds. Refusal
does not change the native owner's lease vector; an uncertain signal
retains the transferred leases in quarantine. Group selection and
duplicate/whole-heap validation use fallible scratch reservation,
with deterministic heap selection on equal costs. Retirement receipt
creation and native driver calls still have allocation dependencies.

B135 replaces dynamic retirement receipt allocation with a bounded
128-slot static pool. Each slot remains assigned until the last handle
is dropped; failed flights retain their handles. A full pool refuses
before changing mapping or logical ownership, and new assignments
start with no completion credit. Periodic trimming detaches at most
16 idle native heaps per tick; required relief uses two stack slots,
preserving the existing occurrence budget. COM owners are dropped
outside the pool lock. Scratch preparation and driver allocation can
still refuse; arbitrary exhaustion recovery is not guaranteed.

B136 validates fragmented tile returns against a fixed scratch bitmap
instead of comparing every run with every previous and pending run.
The exact live lease is validated once before transfer. Completed
pending returns are revalidated before removing the charged owner;
an inconsistent return retains its pending record and supplies no
allocation credit. The CPU fault-injection fixture verifies this
accounting behavior, not recovery from arbitrary ledger corruption.
The test-only whole-heap trim adapter now exercises the production
bounded detach implementation.

B149 prepares all ordinary descriptor replacements and retains displaced pins before mutating any sealed span. Submission reserves state/pin ledger capacity, checks exact membership and every planned slot across the replacement set, and transfers the ordinary identity while retiring the previous native state outside the recording mutex. A late invalid span is refused before the first rewrite. The existing sealed-recording serialization is still required, and a contradiction during the actual rewrite refuses submission rather than replaying modified state. This is not physical sampling proof, full arbitrary static descriptor coverage, or an unconditional allocation-success guarantee. All five native gates remain closed.

B151 extends transactional descriptor promotion to restored single-native textures. It checks every sealed span and reserves both pin ledgers before the first pending-SRV rewrite, distinguishes copied pins from duplicate physical slots, retains the old demand pins and installs independent sampleable leases. The final submission guard still checks the current source and required mip coverage. The frozen reserved upload now retains its exact ring reservation in addition to the source resource. Each candidate COPY handoff checks the actual immutable UPLOAD heap, buffer shape and aligned source extent before issue. Private initial and in-place restore flights accept only their exact fence values and successful queue signals for retirement; failed or impossible completion retains the owners in quarantine. The grouped restore path still requires each private copy and DIRECT restoration to land before its consumers can submit. Mapping changes still initialize the full mapped union, and ordinary preparation remains the fallback for unissued refusals. These ownership checks do not establish physical GPU correctness, guarantee allocation under pressure, or admit arbitrary static descriptors. All five native gates remain closed.

B153 allows an exact single-native pending SRV to retain a null demand lease during an already admitted in-place restore. The existing permit retains exclusive mutation ownership: the new demand cannot sample, modify the issued copy mask, or start a competing quiescent restore. At the settled submission boundary, the consumer joins that exact owner for at most the existing two-second restore interval; quarantined or unresolved work refuses submission. Once the permit retires, the exact held demand and current initialized source range are checked before allocating another transfer. If the demanded range is already current, unrelated changed mips do not cause an upload. Otherwise the existing settled refresh/expansion and pressure-recovery transaction handles the new demand. Mandatory completion records the actual copied contents and revalidates the requested source range rather than rereading the entire chain before that same check. A null slot still requires transactional promotion and the final source/coverage guard before native draw. Remapping continues to initialize the entire mapped union: [D3D12 aliasing rules](https://learn.microsoft.com/en-us/windows/win32/direct3d12/memory-aliasing-and-data-inheritance) allow architecture-specific texture metadata, so preserving untouched contents across every alias activation is not established by the current native proof. The five gates remain hard false; physical GPU behavior, unrestricted descriptor admission and nonblocking mandatory recovery are not established.

B154 closes additional descriptor admission gaps at the actual send boundary. The final occurrence guard scans every recorded sealed sparse slot, verifies its native resource and rejects null pending descriptors, missing or unregistered leases and duplicate physical slots. Distinct slots may retain the same pin. The observed owners must exactly equal the recording ledger, and both paired and single-native groups must revalidate their union of requested source ranges after deferred preparation. Paired consumers also require their exact ordinary fallback owner and a compatible read-only state contract. The shared static preflight now attempts to mirror sparse-related raw records even if their ordinary partner meant they were never marked blocked, and checks the actual ordinary descriptor key, serial, native resource and current guest record before admitting that slot. Raw resource borrowers, static publication and sole sparse retirement require a recovered ordinary generation with nonzero, completed recovery and snapshot receipts. This does not prove arbitrary GPU-generated heap indices stay inside the static region, prevent all concurrent raw guest descriptor changes, or establish physical native COPY queue correctness. The five native admission gates remain hard false.

B155 makes the issued restore flight and its exact tile permit the sole authority for uncertainty and retirement. A worker timeout no longer permanently poisons a sole-native generation through a second resource-level flag: the pending flight retains its source, queues, lists, destination and exclusive permit until the exact chain lands, while a failed signal or contradictory native proof invalidates the tile owner. Normal completion, mandatory completion and abandonment now use the same receipt-based retirement path. The completed transfer must restore the same qualified tracked state and establish the exact initialized coverage; a failed structural proof cannot be treated as an ordinary allocation refusal. The tile snapshot entry points also require the actual single-use private fence value of one, rather than a general monotonic fence comparison. Initial candidate publication repeats the completion check after source capture while still retaining the flight. A late physically completed timeout may retain its actual copied contents, but source validity and descriptor admission still require fresh proof. Remapping retains full mapped-union initialization because untouched content inheritance across alias activation remains unproved; no native gates are opened.

B156 background same-native restore completion revalidates the exact mapped union against the per-level source proof retained by its exclusive flight, instead of rereading the complete logical chain. Changes or unavailable pages belonging exclusively to nonresident source blocks no longer invalidate a completed mapped union. Packed source siblings and all array slices are still included in the conservative source-block proof; a failed selected read cannot fall back to an unrelated full digest. If per-level evidence is unavailable, the original full-chain check remains required. The actual copied-byte proof and exact native receipt remain independent of source currentness, and every descriptor admission still checks its own requested range. Initial capture, no-copy lineage updates and remapping uploads retain their existing full-source contracts. No gate is opened and no physical GPU behavior is established.

B157 also reduces the source read at same-native restore issue. When a partial mapped union has a retained complete per-level source proof, the exclusive permit captures just the union's canonical blocks, including newly mapped groups, every array slice and the full shared console tail block. Only an exact match to the historical per-level evidence permits reuse of the historical full digest and level proofs; the upload is detiled from those same freshly captured bytes. No digest is fabricated from zero-filled gaps and no currentness is inferred for unmapped mips. A selected-block mismatch requires the original complete capture; an unreadable selected block refuses before native mutation. With unchanged mapping and identical selected bytes there is no transfer or lineage change. Remapping still reinitializes the entire mapped union. Initial publication, reconstruction bounds, pending admission and eviction remain conservative; the logical-addressed scratch is still allocated and zeroed at full size. All existing native gates remain closed.

B158 replaces the selected restore's logical-sized scratch request with the exact sum of its disjoint canonical source blocks. The plan retains checked original logical ranges, compact offsets and selected mip masks; each console tail is captured once per slice, and no unselected sibling is authorized merely because its tail bytes were captured. Per-level hashes and upload detiling use the same bytes. The shared texture walker now supports an exact canonical thin 2D source block, rebasing native source reads and checking row bounds while retaining the ordinary full-buffer path. The selected capture refuses changed source geometry/eligibility, missing blocks or invalid ranges before native mutation. Mismatched retained bytes still require full capture, and initial admission and remapping retain their prior conservative contracts. A previously allocated larger thread scratch may remain cached under existing retention policy, but the selected operation requests and fills only compact bytes. No GPU validation or gate opening is implied.

B159 permits changed selected-source bytes to use the same compact issue path. The issued restore carries either a genuine full capture or an exact selected coverage and per-level capture, never a fabricated whole digest. At exact native completion, the exclusive permit merges only the selected levels into retained historical lineage; its last real full digest is preserved but explicitly marked incoherent with the updated native contents if selected levels changed. Reuse, full-digest sampleability, replacement, eviction's full-digest fast path and subsequent restore copy decisions must respect that distinction. Selected descriptor checks still require current exact levels and completed native coverage, including every slice and shared source-tail block. A later genuine full capture can reestablish coherent lineage, whereas eviction or another selected capture cannot. Mapping changes still upload the full mapped union; unchanged mapping copies only changed selected levels. Missing selected bytes refuse; admission and eviction still require conservative backing/complete capture checks, and no source-removal or alias inheritance is assumed. Gates remain closed.

B160 preflights the pending null descriptor's source commitment using the exact restore union derived from the native owner's completed mapping and demanded mips. With retained per-level lineage and partial coverage, it checks only the canonical source ranges of that union, including all array slices and each shared packed source block. It retains the whole-footprint check for legacy snapshots, full coverage, and active restores whose completed snapshot may be temporarily unavailable. The null demand is pinned before the check; the scope is rechecked after the memory query, refusing invalidated or expanded requirements not covered by the check. Neither commitment nor the pending pin proves source bytes, native initialization, or submission readiness: submission still independently captures and verifies the actual restore union and owner. Eviction and original-memory ownership/decommit remain unchanged; gates stay closed.

B161 routes periodic paired/sole, mandatory paired/whole-heap, and mandatory self-pressure retirement through the typed full-or-selected source evidence. With an exact completed partial resident snapshot and retained per-level lineage, the source capture hashes only the resident canonical mip blocks, across every slice and the complete shared console tail. No unresident block is read, and no whole digest is assigned to selected bytes. Scope and backing identity are checked again after capture, and the exact native owner compares the selected coverage and current per-level evidence under its retirement lock. Changed or unproved groups are excluded; changed resident coverage refuses the stale selected proof. Native packed-group atomicity, existing pin protection, coarsest-group retention, allocation/reconstruction bounds and exact unmap receipts remain in force. Legacy or fully resident snapshots retain the real whole-source capture; unreadable selected blocks refuse without speculative fallback. This does not change original guest memory ownership, permit decommit, or open any GPU gates.

B162 gives the issued sole-native background restore a shared retirement slot with an exact weak registration on its exclusive tile permit. The mandatory settled reader can join the exact resource/native generation and consume the actual completed transfer itself instead of waiting for the worker to recapture source bytes. The worker observes the same terminal result; no second retirement or queue receipt is manufactured. Pending work retains all native, upload, queue and permit ownership, and failed/expired transfers follow the existing exact retirement or quarantine path. The permit clears its registration on release. A joined transfer (or a pending null demand) avoids the worker's redundant union source check; physical coverage may inform coalesced scheduling but cannot certify source-current descriptors or refresh the worker's use age. Mandatory readers still independently validate their exact demanded source and owner at submission. Paired restoration, allocation and COPY/async feature gates remain unchanged.

The mandatory join uses a nonblocking landing-slot acquisition; a busy
slot returns to the existing bounded retry loop, a poisoned slot refuses.
The worker consumes the same terminal result and performs no second
retirement. CPU fixtures cover contended, pending, completed, repeated
and uncertain slot outcomes. Native driver destruction latency remains
unbounded by this CPU proof.

B164 binds a frozen ordinary reserved-upload mapping to the exact native
DIRECT queue retained when its tiles were reserved. Both actual host
submission paths pass their consumer queue through the mapping callback,
which refuses a mismatched queue before consuming the reservation. The
reserved COPY occurrence likewise checks that queue and requires exact
full mip coverage before issuing alias activation, mapping signal, COPY
wait, copy, COPY signal and consumer wait. It no longer records a DIRECT
full-upload retry for a contradictory incomplete mapping; that case is
terminal, and ordinary DIRECT preparation remains available before
transfer selection. The source, destination, fences and closed lists are
still retained through the transitive consumer completion. CPU fixtures
exercise exact queue/coverage admission and every failed send step.
This change does not establish driver-level queue or alias correctness
and does not open any native admission gate.

B165 makes the actual same-native restore a single retained queue receipt.
Both the DIRECT fallback and optional prepare/COPY/restore chain retain
the mapping device and exact DIRECT queue; queue type and parent device
are checked before issue. The optional chain also requires distinct COPY
ownership, the selected same/separate DIRECT restore queue, and three
distinct private fences. The exclusive permit binds that receipt before
native mapping, consumes the mapping phase once, and refuses issue until
the exact mapped union is established. Only that receipt can issue the
closed command lists, route the final restore to the retained queue, and
publish the final fence after successful issue and all exact observations.
The mapping ledger still owns any queued or uncertain native mappings;
an uncertain mapping invalidates previous initialization and cannot
issue a transfer. A partial command issue still retains all owners in
quarantine. Source proof and full-union copy on alias activation are
unchanged. CPU fixtures cover role and fence identity, one-use mapping
and issue, refusal, and failed transfer/mapping. Physical native behavior
remains unproved; no admission gate is opened.

B166 binds the unpublished initial native generation to one retained
queue receipt before mapping. The initial tile ledger refuses existing
mapped contents, other mapping receipts and prior consumers; it binds
a weak reference to the exact occurrence without a native ownership
cycle. The receipt retains the actual destination, mapping device and
DIRECT queue, optional distinct COPY queue, closed lists and exact
mapping/final fences. Source and destination parent devices and queue
roles are checked before mapping. Only exact newly mapped coverage
advances the one-use issue phase. Initial publication requires the same
bound receipt, native identity, complete mapped coverage, successful
issue and all exact fences, plus existing full-source revalidation.
Ordinary committed replacement also uses the one-use receipt without
tile mapping. Refused publication keeps the flight in its wrapper so
pending or uncertain native ownership follows quarantine. The existing
mapping registry retains uncertain mapping leases; no transfer is sent
on a contradictory mapping. Packed-tail and all-slice initialization
remain unchanged. No native admission gate is opened.

B167 makes the actual private static SRV source check acquire a
short-lived native mapped-union read guard. It derives each exact
view's mip demand again from the retained native geometry, checks
completed alias activation and read-only state, and refuses a pending
mapping or incomplete physical initialization anywhere in that union.
The guard pins all mapped groups and excludes the settled restore lane
as well as quiescent mutation while source bytes are checked outside
the tile owner lock. Source capture covers the union of demanded mips
and all their native packed siblings; unrelated mapped mips need not
be recaptured. Before returning, it rechecks the exact native owner,
snapshot, private completion fence and mapped union. Existing per-view
pins survive the check and submission; pending null descriptors retain
their existing promotion/fallback contract. Ordinary mapping reservation,
commit, card-write and unmapping boundaries refuse a live reader guard;
an unexpected native-write completion invalidates the proof rather than
concealing an already-issued operation. Reader counts and whole-union
pins are acquired and released transactionally. This is an admission
dependency, not physical driver proof. No hard gate is opened.

B168 transfers the B167 mapped-union guard out of final static SRV
validation into the actual native submission. Every exact sealed
descriptor group retains its recorded pins, native texture and
whole mapped union until the consumer's DIRECT queue signal lands.
The occurrence verifies the queue, fence and texture parent device,
rechecks the exact mapped proof before native issue and excludes
conflicting reserved mapping callbacks. Successful issue, signal and
completion are separate phases; repeated timed synchronous groups
must each use a new fence value. The late path moves the same owner
into its flight, and both native landing lanes retire it before table
release. An unexpectedly dropped, unproved issued reader deliberately
leaks its actual owners on the terminal failure path instead of unpinning
storage. This is not a recoverable quarantine; normal landing releases
the ownership after exact completion. No title-memory
mapping lock is held across a fence wait. This does not make the guest
source immutable or qualify runtime alias/COPY behavior. The original
fallback and hard gates remain unchanged.

B169 replaces the B168 unexpected-drop leak with a pre-reserved
reader retention slot using the existing transfer quarantine mechanism.
Admission reserves before native issue, with at most 256 live reservations
and parked occurrences combined. A successful exact queue signal can be
reaped after its retained native fence completes; an unconfirmed issue
has no valid retirement target and remains retained, even if an unrelated
later fence value appears sufficient. Removed-device values never certify
completion. Collection is part of the ordinary correctness sweep, not
the optional cache sweep, and drops owners outside the quarantine lock.
This is a bounded occurrence count, not a bound on total retained texture
bytes. Exhausted admission fails closed before issuing the new occurrence.
The original terminal send/wait failures remain terminal. This does not
establish general native COPY admission or physical runtime parity.

B171 ties the final private static reader source check to the actual
native submission. A group records the completed title mapping epoch
and the write-invalidation generation of its exact sparse copy and
retained paired ordinary copy before source capture. After capture it
rechecks those observations, the live guest/native generation, paired
ordinary readiness and the mapped-union proof. All groups in an
occurrence must have the same completed mapping epoch. The actual
queue issue repeats identity/state validation before taking a
nonblocking read lease for that epoch, and checks the atomic generation
observations under the lease. Section-backed issue shares the lease
when its epoch agrees; it does not acquire a recursive mapping lock.
The lease is dropped after native issue/Signal and before callbacks
and GPU waits. The entire native mapped union and descriptor pins
remain retained independently through exact fence completion.

At this stage private static submission is limited to callback-free
native issue. The final occurrence scans every recorded list for
native writes and state changes to either the sparse or paired
ordinary identity, rather than relying on each reader's own list
alone. A conflicting occurrence or changed mapping observation
refuses before the new native issue, not after replay. Unrelated
registered remaps can conservatively cause refusal too. The lease
does not prevent ordinary unsynchronized CPU stores, prove alias
registry mutation exclusion, or certify raw descriptor consumers.
Mixed reserved mapping callbacks require a separate proof. CPU
tests exercise exact epoch and generation matching, a real mapping
writer excluded until lease release, and stale epoch refusal.
No hard gate is opened; native driver behavior is unvalidated.

B173 extends occurrence-wide mutation exclusion. The texture-write
region cache is intentionally cleared by a subsequent title-memory
write, but this does not remove the native GPU commands already recorded.
Retain a separate recording-lifetime native serial set while private
view admission is enabled. The final check also includes immutable
host-write recipes, the actual chosen prelude upload and reserved-write
destinations, both sides of planned twin synchronization, and initial
and final native states, even when no in-list transition was recorded.
Compare actual native resource identities for retained copies and
serials for the recording ledger. Prelude receipts are per occurrence;
they do not accumulate on a reusable closed list. Recording reset
retires the serial set. Earlier local fallback checks also consult it.
This is conservative exclusion, not a rewrite of a closed command list
or proof of arbitrary raw descriptor/CPU-store coverage.

B174 separates sparse source ownership from the format-compatible
ordinary alias-copy table. Under private admission, each actual guest
resource registers a checked virtual address interval (all buffers and
textures, including possible copy destinations). Unsupported texture
layout extents and overflow are unknown, not an approximate no-alias
proof. The index keeps independent owner identities at identical starts,
rejects contained and partially overlapping ranges, and is not cleared
by ordinary alias invalidation. Native texture generations and twins
retain the same guest span token until their actual lifetime ends;
buffer shadows, including raw windows, register their own retained
interval. Final private read identity must name the only exact native
generation, or exact sparse/ordinary pair, of that guest owner.

An untracked native texture borrow permanently marks its span uncertain,
including after the last known native owner leaves. This retains only
metadata, never a texture allocation, and deliberately refuses reuse
until a future exact raw retirement contract exists. The index is bounded
to 65,536 entries; exhaustion or generation wrap seals private admission
instead of silently omitting an owner. With the existing private gate
closed, there is no new allocation or interval census in ordinary mode.

An occurrence captures the alias generation before validating its source
bytes, checks it again after capture, and holds the nonblocking exact
alias lease through the real native issue and Signal alongside the
mapping lease. All groups must agree. Section validation runs before
the leaf alias lock; clock publication is outside it for private issue.
The index never calls the driver, resource/descriptor registries, or
callbacks while mutating. This conservative global generation may refuse
on unrelated creations/retirements. It proves virtual spans of tracked
owners, not arbitrary physical aliases, unregistered raw buffer borrows,
unsynchronized CPU stores, or general native queue parity. No hard gate
is opened. CPU fixtures cover actual guest address wrappers, partial
overlaps, raw uncertainty, retained native ownership, replaced native
generations, and a concurrent registration blocked through an exact
issue lease.

The pinned Hydra resource implementation at
`60d36c72792e60643b6905947444af4ea98c0c58` (GPL-3.0-or-later)
was also reviewed: its `TARGETS_AT` maps a start address to a single
owner and `alias_with` / `is_aliased` establish a live, compatible
ordinary alias, not arbitrary disjoint spans or retired native ownership.
Do not substitute it for this exclusion or use a miss to release source
memory. No Hydra alias code was imported in B174.

B175 narrows private sparse captures to real committed private pages,
excluding registered physical views (including logical soft views) and
native MEM_MAPPED pages. The capture lease is nonblocking and never calls
materialization, soft-view reads, or ordinary fault-copy helpers. Scratch
growth and descriptor judgement happen before the lease; only exact
selected blocks are read using checked full kernel copies. The selected
digest reserves the largest requested block once, not a full chain or
an allocation for each mip/slice. The full initial capture still
requires every canonical block; partial restore/eviction need only
the exact retained groups. Recheck judgement, mapping epoch and the
independent alias receipt after capture. No source data is discarded.
Ordinary replacement and the normal renderer retain their original
mapped/soft-view support. This is not admission of arbitrary shared
physical source pages; those stay on the ordinary path pending a
complete retained physical alias contract.

The B174 native count now retains actual COM lifetime. Each native
texture has an independent weak generation token; the D3D12 object
retains a unit-Arc IUnknown notice alongside the Rust wrapper. Last
native release can expire the token without acquiring the alias index
or running resource callbacks under the issue lease. Unknown attachment
failure marks the ordinary owner uncertain; private admission refuses.
Direct private buffer placement retains the complete aligned native
range (including padding) through both buffer and heap COM notices
before publication, refusing the placement if attachment fails. Owned
native title allocations reuse the existing mapping-notice lifetime,
including the actual unmap, rather than retaining another resource.
Expired metadata is ignored and pruned before index capacity exhaustion.
New owners and generations still advance the exact issue epoch; a
retirement can only remove a conflict. Raw unproved borrows remain
sticky. CPU tests use real private and mapped pages, a registered
physical-view exclusion, actual IUnknown refcount lifetimes and a
release under the issue lock. No physical GPU claim or hard gate change.

Hydra's pinned GPL-3.0-or-later source
`60d36c72792e60643b6905947444af4ea98c0c58` was reviewed for
`texture::committed`, `refresh_unlocked` and `inplace::place_part`.
Its ordinary soft-view/materialization and unlocked refresh behavior is
not an immutable sparse-source proof; the checked native placement
extent and callback-free capture here are independent adaptations,
not a blanket merge or removal of ordinary source storage.

B176 retains ordered native section conflict metadata for the actual
secondary mapping lifetime, not merely the current address lookup
entry. The bounded physical ledger stores the section byte extent and
the existing heap-notice weak token. A descriptor-only COM reference,
or a queued/failed unmap, therefore keeps the independent-mirror
exclusion active even after the cache forgets a region. Publish the
receipt and sticky ordered-use flag before exposing the native buffer;
refuse a second canonical owner for the same numeric handle while the
old mapping is retained. Handle reuse can conservatively refuse, not
establish new ownership. The ledger never owns the allocation or
calls the driver, and its lock is released before taking the view
registry. A CPU regression uses two real Windows section views and
the actual IUnknown notice/collection path. Ordinary nonordered
placements and all sparse shared-source admissions remain unchanged.

Reviewed the pinned GPL-3.0-or-later Hydra `port.rs` region creation,
address-based cache lookup and remap-forget paths at
`60d36c72792e60643b6905947444af4ea98c0c58`. They do not by themselves
prove retirement of descriptor-only references or current physical
identity. This is an independent adaptation of the existing replacement
renderer, not a wholesale import of Hydra's address-based cache.

B176 also binds in-place restoration to the exact native destination,
pre-map and final coverage, copied mask, and successful COPY signal.
When COPY and its predecessor have positively landed, a retiring or
quarantined flight can release the staging slice and its exact charge
while retaining the destination, mapping permit and final transition
contract. Live pending ordinary flights still retain their upload.
No shared-source admission, arbitrary CPU-store exclusion, hard gate
change or measured memory saving is claimed.

B177 replaces the global alias epoch equality requirement with exact
owner receipts and a bounded 1024-entry mutation history. The initial
receipt still requires positive exclusion of every live overlapping
or unknown virtual extent and, where specified, the exact native
generation count. Subsequent checks accept only a complete history of
disjoint mutations; an overlapping allocation that appeared and then
vanished, an own native generation change, unknown extent, overwritten
history, capacity refusal or epoch exhaustion invalidates the receipt.
Retirement of a weak native token can only remove a conflict.
Sparse initial capture, restore, eviction and selected-source checks
retain their original owner receipt across the capture. Static reader
groups may now have different alias history positions, but the final
native issue takes one leaf index lock and validates every retained
receipt before Execute/Signal. Mapping epoch and native identity
checks remain unchanged. This avoids global false invalidation by
unrelated address churn without accepting unproved physical aliases.
CPU regressions cover disjoint/overlapping temporary allocations,
unknown extents, exact history capacity, native generation changes,
wrong owners and combined distinct receipts. No gate is opened.

B178 extends physical section identity through the actual HLE section
registration, view registration, alias page lists, native region lookup,
and retained canonical backing ledger. Allocation generations are
monotonic and checked; an overlapping registration or exhausted
generation counter cannot certify a new allocation. View records carry
their generation directly, and page aliases are keyed by that same
identity, not just the recycled handle number. An old view cannot
inherit a new section's capacity, beside mapping, native heap, or
command-position producer proof. The physical conflict scan treats
unknown generations conservatively. New canonical allocations with a
positively distinct generation can coexist with retired native mappings
without waiting for the old mapping to unmap. Opening a secondary
native mapping rechecks the exact registration and extent under the
section registry read guard, retaining the correct commitment owner.
The existing nonordered region lookup also checks the generation before
reusing a heap. This does not authorize ordinary mapped texture sources
for sparse admission.

Reviewed the pinned GPL-3.0-or-later Hydra implementation at
`60d36c72792e60643b6905947444af4ea98c0c58`: its actual
`inplace::Views`, section registration and `native_stretch` use
generation-aware native import evidence. The replacement adapts that
principle to its existing retained mapping/commitment contracts and
watcher aliases, with checked nonwrapping generations rather than
wrapping reuse, inline view identity rather than a second per-view map,
and exact registration locking at MapViewOfFile. No authoritative
texture bytes are removed. CPU regressions exercise synthetic handle
reuse, duplicate registration refusal, watcher alias separation,
retained canonical lifetime admission and a real Windows section map.

The B178 live restore source owner extends B176's positive COPY
retirement into pending flights. A bounded weak registry and per-flight
poll can release the exact exclusive staging allocation and split
upload charge after successful predecessor/COPY completion even while
the final DIRECT transition remains pending. The pool returns only that
proven slice immediately, preserving the block reuse history; ordinary
submission watermarks and age requirements remain unchanged. Source
collection does not retain retired flights or release the destination,
mapping permit, final receipt or command ownership. Saturation falls
back to the flight's own polling; direct-only transfers still require
full-fence retirement.

Hydra's `alias_rt.rs` was also inspected at the same pinned revision:
`OwnerTable` and heap chunk lookup are keyed by numeric section handle,
`section_gone` removes the table/chunks, and `try_create` maps reserved
textures onto Tier-2 heaps from title physical pages. A handle-only
owner table and logical section closure cannot replace our retained
native-generation, exact COPY/DIRECT receipt and memory-budget
contracts. Keep this technique unmerged until physical aliases,
per-resource usage/barriers and lifetime-accounted heap retirement
are jointly proven. Its source is GPL-3.0-or-later; no measured savings
or compatible render-target admission are inferred from source review.

B179 extends the retained physical-section ledger from canonical
whole-section resources to every secondary section heap opened by the
existing memory port. Each entry describes the actual imported extent,
allocation generation, canonical/nonordered mode and weak mapping
lifetime. The heap's private-data notice retains that lifetime through
the last native reference and successful unmap, including queued or
failed unmaps. Publication precedes native resource exposure; bounded
registry failure refuses the new import rather than dropping evidence.

When opening a new nonordered region, the actual aligned request is
resolved against this ledger. If previously imported pages intersect
the surrounding stretch but not the request, import only the available
contiguous gap containing the request. If the request itself overlaps a
retained heap, preserve its legacy eligibility but import only the
explicit requested aligned range. The virtual base is translated by the
same physical offset, so the existing placement/descriptor bias remains
unchanged. Canonical admission excludes all retained heaps of the same
allocation; ordered conflict snapshots still contain only canonical
owners. Do not treat nonordered imports as GPU producer proofs or enable
mapped sparse sources on this basis.

Hydra's pinned GPL-3.0-or-later port implementation was reviewed again:
its Region cache identifies virtual stretches and opens a secondary
view of the stretch. This adaptation uses our generation-aware mapping
lifetime and bounds new imports by actual retained physical extents
instead of copying its virtual-only cache or creating additional shared
allocations. The CPU regression exercises a real Windows file mapping,
descriptor-only notice ownership, queued unmap, disjoint gaps, requested
overlap, and canonical exclusion. Physical memory or FPS savings remain
unmeasured.

B180 tracks HLE DirectStorage physical producers separately from virtual
memory writes. A resolved WriteTarget retains exact allocation-generation
byte ranges through cloned targets, short prefixes, windows, partial
failures, retries and notification. The registration holds metadata only:
no section registry lock, mapping lease or native heap is held over the
actual write. Unrecognized ranges, pressure beyond 4096 active spans, or
registration errors fail closed for tracked source capture. A bounded
1024-entry mutation history detects transient overlapping producers even
after their registrations retire; disjoint activity need not invalidate
the receipt. Capture also checks the mapping epoch and view revision.
Ordinary committed replacement capture checks this receipt across the
actual read and canonicalization. Production tracking follows the
existing sparse admission policy; with the hard gate closed it adds no
registration allocation. This is not a proof of arbitrary raw CPU/GPU
writes, nor does it admit shared physical sections to sparse sampling.

Frozen reserved uploads now have a single exclusive source owner rather
than duplicating ownership in the replayable list scratch. The ordinary
fallback retains that owner until its list retires. An independently
submitted COPY occurrence may relinquish the source only on exact
successful mapping and COPY fence receipts, while keeping the native
destination, occurrence identity, command and fence owners alive.
The bounded weak collector does not extend transfer lifetimes. On
incomplete or invalid completion, no source is recycled early. Dedicated
native upload pooling may still retain its own conservative reuse delay.
All existing hard sparse admission gates remain closed.

B181 unifies the capture exclusion of physical DirectStorage producers,
renderer-owned title-memory writes, and native section imports. A
capture resolves exact allocation-generation physical intersections,
coalescing contiguous physical ranges and refusing unknown identities
or excessive fragmentation. Its mapping and view-registration receipt
also changes on duplicate or retired section registrations. All native
section imports (canonical and nonordered) publish an exact physical
extent before exposing a resource; the bounded 1024-entry import
history detects overlapping imports that appear and retire during
capture. A retained heap or pending unmap cannot masquerade as an
unowned source merely because its virtual cache entry disappeared.

The existing producer index now also records renderer-owned virtual
write extents and their corresponding physical ranges. Kernel-write
guards, actual title-destination copies, direct readback merges,
guarded beside stores, and beside landing batches retain registration
through the write (and deferred beside notifications). Virtual writers
whose mappings change during their lifetime lose disjointness proof.
An unstable hidden view is an unknown writer, not a guessed address.
Private-only selected capture now checks the same active/transient
producer receipt before accepting bytes; ordinary replacement capture
also checks retained native import history. Registration and capture
locks are metadata-only and never held over writes or materialization.
The final static private reader now retains a producer receipt obtained
before its digest. At callback-free native issue, it takes one
nonblocking producer-index lease covering every exact group, after
the title mapping lease and before the alias index. The short leaf
lease prevents new registered producer writes until Execute and Signal
have returned. The general view registry is not held across the driver
calls, and no writer lock survives the GPU wait. This still does not
prove arbitrary raw CPU stores; shared physical sources cannot enter
the sparse private path.

B182 ordinary committed replacement captures raw bytes into the existing
accounted per-thread buffer, hashes them, then canonicalizes that same
buffer. The exact standard mip ranges form a contiguous suffix per
slice, and the packed tail is a prefix. Only their proven gap is zeroed;
the raw and canonical digests are identical when there is no gap.
Full coverage, all slices, exact descending mip geometry and the same
descriptor judgement are required before mutation. The former second
full-size allocation and copy are unnecessary.

The speculative replacement reader now uses a nonblocking mapping
lease and a complete native kernel read. Registered MEM_MAPPED ranges
must have current physical generation provenance; independent private
ranges cannot intersect a logical section view. The HLE soft-view
callback reads only an existing committed section window with a
nonblocking LAZY lookup and a retained slice owner. It cannot allocate
a window, commit pages, materialize a view, or wait for PHYSICAL. This
adapts the existing Hydra-style logical view/section ownership model
without making soft pages real merely to speculate. If backing or
producer proof is unavailable, the replacement is refused and the
existing live ordinary copy remains. These are snapshot optimizations,
not permission to expose shared physical sources as sparse SRVs.

B183 closes the registered CPU protection-transition gap in the final
static private-reader proof. The exact selected canonical source ranges
(all slices and complete console-packed blocks) must be real committed
MEM_PRIVATE/PAGE_READONLY before the fresh digest and still so under the
mapping and producer leases at native issue. Omitted mip pages need not
be committed. Adjacent ranges are coalesced; no protection is imposed
by capture. Guard opening, re-protection and restoration, title
VirtualProtect/VirtualProtectEx, and the available NtProtectVirtualMemory
import register before native protection mutation. Byte ranges expand
to native pages; NT in/out slots are conservatively unknown rather than
probed and assumed immutable. Existing producer history catches a
transient writable transition even if the page is read-only again.
The actual native protection arguments, results and error state are
preserved; no general view or guard lock is added to native issue.
Ordinary soft capture also matches the HLE-retained section handle and
exact byte offset against current generation-qualified GPU view metadata
before copying from its alternate window VA.

The pinned Hydra implementation's explicit graphics-read-only flags
are GPU access hints, not evidence of CPU PAGE_READONLY; its separate
shader write clipping mechanism is not imported as a CPU immutability
proof. The remaining untracked native allocation/protection paths,
direct syscalls, physical aliases and arbitrary writable CPU sources
are still outside this contract. Known permission transitions alone
cannot justify opening the sparse admission gates.

B184 extends that actual source capture and final issue path to known
physical sections, without treating a second virtual address as a
different allocation. The exact registered section generation and
physical byte intersections are projected onto every current title
view, including the original view. Resource-owner exclusion and its
mutation history compare all those projected ranges; a transient owner
at a different VA still invalidates the receipt. View revision and
mapping epoch bind it to that occurrence. Private-only sources avoid
scanning the physical aliases; bounded scan or allocation failure
refuses rather than truncates proof.

Selected section-backed source blocks may be captured from a real
committed native mapping only when every registered overlapping title
view is also committed MEM_MAPPED/PAGE_READONLY. Unselected mip pages
need not be committed; a soft placeholder, writable alias, unknown
generation, or unregistered mapped memory is not sufficient. The
existing producer history covers physical writes and native permission
transitions, including the HLE's previously unregistered transition
from a lazy view to an actual writable mapping. At final native issue
the producer lease also retains the physical import-ledger leaf, checks
the accepted source spans against its mutation history and live native
owners, and prevents new overlapping heap publication until issue and
Signal return. No view registry writer or resource lock is held across
those calls.

Hydra's pinned `shown_elsewhere_in` and `views_of_section` are useful
batched view queries for watch/landing work, but deliberately skip very
high alias counts. They cannot serve as complete exclusion proof.
Its lazy materializer also publishes the new writable mapping before
notifying the GPU. Adapted the existing generation-qualified mapping
registry and producer lease instead; no independent physical mirror.
This is a CPU-validated path for known real read-only section-backed
sources, not proof for arbitrary native mappings, soft source pages,
untracked native VM transitions, or all GPU/CPU consumers. The seven
admission gates remain closed pending the remaining contracts and
physical validation.

B185 extends qualified physical capture to actual HLE soft views.
The existing strict reader and a metadata-only source probe share the
same nonblocking lookup and exact section/offset validation. A logical
run must still be an inaccessible native reserved range; the retained
hidden section window must be committed, mapped and readable for every
requested byte. Missing backing, conflicting metadata, a writable
native alias, or an unavailable registry refuses the speculative path.
Neither probe nor capture can allocate, commit or materialize pages.
The reader retains the actual Slice through the kernel copy; final
issue rechecks all projected source ranges while holding the existing
physical writer and import receipts. This permits known soft aliases,
not arbitrary writable mappings, and does not change any hard gate.
The HLE materialization registration introduced in B184 remains the
transition boundary before a logical address can become writable.

Reviewed the pinned GPL-3.0-or-later Hydra `soft_read` implementation:
it retains the section owner but calls `Section::window` (which may
commit) and can materialize on failure. B185 reuses the existing
section-window mechanism without those speculative side effects.
CPU tests cover real HLE placeholder/window qualification, exact
offset refusal, registry contention and subsequent materialization,
and a GPU test provider with real backing exercises the actual capture,
physical producer and native-import issue path. Arbitrary direct
native VM calls and untracked writes remain outside the proof.

The existing Win32 and NT allocation/free imports are now also
available when source protection tracking is requested without the
independent memory-accounting diagnostic. Their actual native call is
bracketed by the source producer registration. An exact current-process
commit/decommit request can use its page-rounded range; reserve,
release, unknown process scope and NT in/out slots use an unknown
producer instead of assuming the kernel's returned extent. A known
other-process operation does not register a local write. Native
arguments, return values and thread errors are preserved, and the
source-only route does not populate the accounting ledger. Existing
free mapping notifications remain separate. These imports do not
establish coverage of direct syscalls or arbitrary unhooked VM APIs.

### B186: exact ordered buffer descriptors and callback destinations

Under the existing native-title/section-order opt-in, SRV/UAV table
recording uses fresh dynamic spans for resource tables. Capture each
record's words and native generation, retain the actual named Resource
or a unique live placed-buffer owner, and revalidate the recorded
identity before descriptor construction. The strict builder keeps its
resolved Shadow; it cannot choose a second window/mirror to fix an
alignment mismatch. Check both logical bounds and the final native
descriptor byte geometry, including an exact raw twin when present.
Counter-backed UAVs, ambiguous placed owners, retired generations,
unproved in-place backing, and unsupported geometry refuse this path.
Refresh and GPU-write declarations use the same Shadow and exact
logical range returned by the actual builder. Retain the reference
and Shadow in the recording, bypass reusable table cache entries,
and refuse nonzero expired records instead of substituting null.
The default ordinary descriptor route remains unchanged apart from
checked extent arithmetic. The narrow CPU tests exercise the actual
Resource registry, retained references, stale descriptor records,
malformed extents and geometry. Native descriptor creation, arbitrary
bindless accesses outside these captured table spans, dynamic-table
pressure and general command-position synchronization still require
validation. This does not open reserved texture admission.

The pinned GPL-3.0-or-later Hydra descriptor implementation at
60d36c72792e60643b6905947444af4ea98c0c58 also performs separate
extent-based Shadow lookup for buffer construction and preparation,
including an alternate view-sized mirror for off-element views.
Reuse the existing buffer storage and lifetime machinery rather than
importing another mirror or that independent lookup into ordered mode.

Bottom-of-pipe value/timestamp and query-result stores now retain an
exact Resource or native allocation lease, destination ticket and
mapping epoch in the existing ordered opt-in. Exact stores require
strict wait evidence and a real recording cut; the synchronous native
occurrence advertises its CPU landing ranges until all callbacks have
actually completed. Recheck the destination before preparation and
after the kernel-write guard; never publish completion after refused
landing or fall back to an invalidated address. The ordinary legacy
route keeps its historical behavior and registers its actual write
with the sparse-source producer tracker. General late shader merge,
unknown raw ownership, and external title polling remain unproved.

A failed final Signal of a private DIRECT initial or restore transfer
can use a distinct precreated fence on the exact same queue to prove
physical retirement of that occurrence. The independent marker must
have been accepted, observed at exactly one, and the device must be
healthy; contradictions and regressions refuse. It never publishes
failed texture contents, replays commands, or turns the original
receipt into a successful one. If the marker cannot be allocated or
signalled, the existing quarantine remains. Multi-queue failure,
device-removal teardown and physical driver validation remain open.

### B187: failed private COPY handoff retirement

Reserve a distinct failure marker before issuing the private multi-queue
mapping/alias/COPY/restore chain. Stop at the first failed Signal or Wait;
the failure identifies the last attempted queue, accepted predecessor
signals, and the only original fences that could have been touched.
Signal the marker once on that exact queue, without replaying work or
issuing any new waits. Even a failed Wait may have reached its target,
so require physical completion of the target marker and every accepted
predecessor. Reject removed devices, impossible or regressed values,
and nonzero unissued fences. The failed generation remains unpublished.
An accepted earlier COPY signal may independently retire the immutable
upload source, but a failed COPY signal cannot. Refused marker allocation
prevents the multi-queue candidate from issuing; failed marker submission
keeps unproved owners quarantined. This is CPU-tested failure-path
ownership, not physical driver validation or device-removal teardown.
Admission gates remain unchanged.
