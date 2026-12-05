# Coordinated renderer memory integration and validation

This checklist does not authorize launching the game, WARP or a physical
adapter. Native sparse admission constants remain closed. The memory
feature branch must not overwrite the original replacement branch.

## Integration acceptance

1. Record the validated renderer-development and feature branch tips,
   compare their merge base, changed paths and queue/descriptor contracts.
   If the main tip changes, reconcile on a separate integration branch,
   preserving both agents' work. Repeat locked compilation and the explicit
   CPU-only regression allowlist before proposing integration.
2. Require exact guest/native identity, descriptor and upload lifetime
   through final submission retirement, source validation, no unproved
   sparse accesses, and preserved ordinary fallback semantics. Review
   static/raw consumers, writeback, memory limits and queue completion jointly.
3. Obtain separate authorization for the two corrected indirect fixtures,
   physical array readback, sparse lifecycle fixtures and scene validation.
   A skipped fixture does not pass. Source completion is not hardware admission.

## Installation preparation

The existing launcher invokes the victory CLI from its packaged executable
or target/release/victory.exe. Prepare the locked Windows release and
diagnostics CLI separately from the game dump; preserve the working
launcher/executable and configuration. Record source commit, build flags,
binary hash and dependency versions. The existing game directory is supplied
through VICTORY_GAME_DIR; no game files need replacement. Do not deploy,
change the live launcher, launch the title, bundle game assets, or switch
experimental defaults during preparation. A later authorized integration
package must confirm actual launcher artifact selection and rollback with
the original 18-milestone replacement work.

## Matched benchmark protocol (future authorized runs)

Use the same executable, settings, resolution, route, driver, clocks,
presentation mode and background activity. Disable frame generation and
keep upscaling identical. Record actual DXGI budgets and available host
commit. Test the RTX 3060 12 GB first; budget caps explore policies but
cannot substitute for different physical capacities. Run each scenario
at least three times per condition, alternating order. Keep separate
cold-cache and warmed-cache runs with equivalent startup and scene state;
do not delete existing user game or cache files.

| Scenario | Reproducible boundaries | Evidence |
| --- | --- | --- |
| Cold scene load | Same saved state, process start to stable scene, fixed initial route | Load time, process commit, DXGI usage, frame tails |
| Streaming traversal | Same recorded route and camera movement for 120 s | Texture copy bytes, CPU preparation, visual parity, frame tails |
| Warm revisit | Repeat route in same process after fixed pause | Duplicate upload traffic, residency reuse |
| Sustained pressure | Fixed route at documented supported budget for 10 min | Refusals, reclaim/restore receipts, retained resources, stability |
| Mip correctness | Matched authored readback fixtures and aligned scene frames | Each mip/slice, BC blocks, filtering, explicit loads, cube edges |

Change exactly one policy per isolated comparison: ordinary virtual
policy, strict mirrorless texture cache, private CPU backing, remap history
or completed-send reclamation. Record both configured switches and
observed eligible-path activity. A requested switch alone does not prove
actual use. For sparse/COPY comparisons follow later accepted admission
procedures; do not open compile gates solely for benchmarks.

Analyze presentation logs with scripts/virtual_texture_benchmark.py for
supported policy or sparse modes. For other experiments use its summarize
function independently on matched present-sample intervals, verifying
configuration and path activity in the logs; do not call this an admitted
sparse comparison. Report native average FPS, 1% low, p95/p99 frame times,
load time, valid OS commit/working-set and DXGI local/nonlocal samples,
logical staging/pool capacity, private CPU commit, logical copy traffic,
and recovery failures. Never sum overlapping accounting domains or
describe logical prepared bytes as PCIe counters. Inspect image parity,
debug-layer messages, device removal and recovery progress before accepting
performance results. No gameplay measurements have been collected.

With the title memory diagnostic and presentation benchmark both
enabled, the parser reports valid guest ownership spot samples within
the selected present range. The title's regular statistics call samples
the ledger. The parser includes samples within a single observed
presentation interval that also has a closing present. Use the sample
count with its committed, reserved,
default heap and tracked subtotal fields. Process and adapter memory
remain separate measurements.

## Reproducible CPU-only validation

From the source checkout, with the pinned Rust toolchain and dependencies
already installed, run the PowerShell script
`scripts/test_memory_cpu.ps1` (optionally pass `-Cargo` and `-Python`
with local executable paths). Set CARGO_TARGET_DIR to a build directory
with sufficient free space. The script checks normal and diagnostics
configurations, compiles the four library test executables with
`--no-run`, verifies every exact test name against
`scripts/memory_cpu_allowlist.json`, and executes only that explicit
selection, in small groups with one test thread. It also runs the
synthetic benchmark parser regressions. All cargo commands are locked
and offline. B146 validated 449 selected Rust tests and 17 parser tests.
The native GPU suite requires separate validation.
Do not broaden the selection by substring, module prefix or blanket
test execution. Any new test must be reviewed for indirect native GPU
initialization before adding it to the manifest.

## Current integration and admission boundary

The published renderer-development snapshot
`8d8025097ceefb88aca0fec5e872d5a028f9ec1a` is an ancestor of the
memory feature branch at B117; no merge is required for that snapshot.
Do not infer the other agent's unpublished milestone progress from
this ancestry. Recheck the actual remote and reconcile later changes
on a separate branch.

| Area | Implemented source | Outstanding admission requirement |
| --- | --- | --- |
| Sole-native allocation, eviction and restoration | Exact owner/range leases, bounded recoverable mip retirement, mandatory and ordinary fallback, protected tile/staging allocation | Real reserved texture mapping, readback and descriptor parity; verify every unsupported consumer remains on ordinary fallback |
| Hydra memory | Strict mirrorless uploads, private baseline backing, demand commit, uniform/run-encoded cold pages, remap journal, completed send and capture trimming | Verify actual writeback, page pressure and savings; arbitrary noncompressible historical data must remain owned |
| Severe pressure | Bounded host and tile relief, exact retirement receipts, real OS/DXGI budget checks and priority lanes | Sustained concurrent workloads, failed native allocation and exhaustion; a pinned working set or vanished title backing may still refuse safely |
| Asynchronous transfer | Private DIRECT/COPY/DIRECT handoff and grouped preparations, exact per-flight fences, quarantine | Debug-layer/state/alias validation, queue overlap, timeout/device removal and final consumer promotion |
| Indirect allocation/budget | B98 fixture corrections and CPU cost-model tests | Separately authorized reruns of host_list_budget_starts_empty_at_each_submission and warp_batch_charges_every_execution; not runtime verified |

RESERVED_VIEW_ADMISSION, SINGLE_NATIVE_ADMISSION, RESERVED_COPY_QUEUE,
IN_PLACE_COPY_QUEUE and BATCH_SUBMISSION_RESTORE remain hard false.
No benchmark or CPU test authorizes changing them. Do not describe the
subsystem as production-ready, or guarantee recovery from arbitrary
exhaustion, until the relevant native paths have demonstrated correct
behavior under the agreed physical validation protocol.

## B144 integrated ownership changes

The original close-ring drain and submit enqueue candidates preserve the
two credit domains, wrapped packet range, fence serial and callback order.
The original submit consumer still executes and retires the packets. Both
new hooks are default-off; an inconsistent full-ring credit remains a
refusal, not proof of submission or a recovery path.

Private initial and restore transfers reserve quarantine ownership before
mapping or issuing work. Failed signals retain the exact native owners;
retirement drains bounded groups outside the quarantine mutex. Private
initial COPY completion checks both the mapping and final-copy fences.
Initial and optional restore uploads may reuse an exclusive existing
staging slice, with checked rebased footprints and lifetime through the
private queue receipt. No sparse admission constant was changed.

Guest Ex/Alloc2, NtAllocate/NtFree and UCRT duplication wrappers extend
the existing private-reservation and logical-heap ledgers. Unknown or
ambiguous successful mutations invalidate the relevant observation.
These are diagnostic ownership domains, not additive physical commit
and not authority to change the guest-facing budget. NtAllocateVirtualMemoryEx,
unobserved imports, aliasing, and complete overlap reconciliation remain
open. The physical validation and release/install boundaries are unchanged.

## B145 original submit consumer

The checked submit-thread entry now has a complete source candidate for the
close-ring records, the directly submitted present and frame-control records,
and shutdown. It keeps separate the 96-record queue's free/ready credits and
the close-ring packet-range credits. A record is copied before the former is
returned; packet credits are returned only after the queue calls and exact
retirement callbacks, with the native queue signal and issued serial following
in original order. Neither credit nor the issued serial is a GPU completion.
Native allocator and recording owners retain their existing landing proofs.

The replacement is opt-in (`VICTORY_HOOK_TRACK_SUBMIT_CONSUMER=1`) and uses
the existing frame pacing and device/queue ABI. Unproved records are handed
back at a record boundary with their exact ready credit restored and their
queue head and count untouched, never replayed after consumption. In particular
the original retry branch can revisit a stamped callback-only packet while
flushing a previous batch; idempotence of a non-null retirement callback there
has not been established. This causes a permanent handoff to the original
thread, not a reported replacement success. Contradictory queue counts are
terminal invariant failures rather than silent lost submissions. The actual
present/queue/callback and original-versus-replacement equivalence contracts
still require separately authorized native validation.

## B146 shared pressure and retirement

Actual Windows system commitment-limit failures now feed the existing
upload refusal cooldown, without rewriting the guest working-set budget.
A fresh bounded OS sample is required for speculative admission. The
ordinary ahead-copy worker reserves batch and quarantine ownership before
submission, uses bounded stack collection for exact landed fences, and
retires retained charges only after native completion. A removed device
or unproved signal does not grant a completion. Queued cancellation
transfers the existing queue without allocating a second collection.

Late ordinary recovery of a sole sparse generation can be finalized at
the ordinary lookup or by the bounded periodic sweep, independent of
whether the texture is hot or accessed again. Both paths use the same
generation, alias, completed-initialization and old-owner exclusion
requirements. The replacement is retained intact; no memory credit is
asserted merely because retirement was requested. This path remains
behind the existing closed single-native admission gate. Native sparse
sampling, original ring relocation, strict all-busy progress, and
physical performance and image equivalence remain open.
