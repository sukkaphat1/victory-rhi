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
