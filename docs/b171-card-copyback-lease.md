# B171 private card landing lease

B170 captured a synchronous GPU write declaration epoch and recognized positive
private-free receipts at card copyback. That check did not exclude another
remapping between classification and the actual title-memory access.

B171 retains the B170 admission boundary. For an exact, bounded card writeback
with a receipt, `watch::card_destination` acquires a nonblocking mapping read
lease, classifies positive retired intersections and admits a live direct
destination only if the complete history is disjoint and VirtualQuery confirms
committed private pages throughout. Unknown history is not retirement.

The first kernel read detects whether landing is needed. Guard opening and
descriptor notification occur outside the lease. After that operation, the
destination is classified again; a new retirement splits out only its exact
intersection and updates the historical CPU baseline without accessing the
replacement title address. For a still-admitted live range, a fresh kernel read
and the actual kernel writes run under the same lease. No materialization,
guard, descriptor or view callbacks occur under that lease. The merged bytes
use the current title value wherever the GPU did not modify its old baseline.
Only differing dword runs are written. Failed runs alone are retried with new
identity checks; successful neighboring runs are not replayed. The existing
card dirty publication remains after all parts finish.

The direct route is bounded to at most 32 runs per changed piece to avoid
unbounded kernel-call amplification. It retains the existing exact/direct
write switches. Missing or contended history, non-private or uncommitted
views, busy mapping writers, scattered runs, disabled exact/direct writes and
persistent kernel failures retain the existing materialization-capable path
with another positive retirement check. This path still has an unresolved
classification-to-write interval; no full ownership proof is asserted for it,
the CPU-backed copyback, multi-list submissions, combined late or relay fetches,
or mappings outside the runtime's mapping writer contract.

CPU regression tests allocate actual Windows private pages. They exercise a
decommit/recommit in the publication interval, preserve an adjacent live
title write, and verify a held direct admission excludes a mapping writer.
No physical GPU or title validation, performance result or gate change is
claimed.
