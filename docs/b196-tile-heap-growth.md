# B196: native tile heap growth outside the ownership ledger

Baseline: c2cd877f57f97b8f0d00df6507c01be35f5c51f9.

The tile pool previously held POOL across the native CreateHeap call.
During a slow speculative allocation, a completed unmap could not return
its exact physical runs and the required recovery lane could not begin.
The native growth mutex now serializes new heap creation separately from
the pool ledger. Existing free-run allocation, mapping-flight return,
and recovery admission can proceed while the driver allocates a heap.

The initial lane, logical texture cap, existing free runs, recovery
reserve, and full-heap DXGI budget checks remain in effect. Budget and
reserve queries occur outside both locks. Before calling CreateHeap, the
growth owner reserves a record slot and publishes an in-flight marker.
On success it rechecks the live lane, cap and free capacity under POOL:
a now-available landed range is preferred, an optional grant is refused
if a required recovery owns the lane, and the recovery reserve is
recomputed from current free runs. An unused heap is dropped outside
POOL. If preparation of the first physical lease fails, the unpublished
heap is removed and dropped outside POOL without changing lease identity
or mapped coverage. Cumulative creation bytes include successful native
allocations that were discarded; current pool heap bytes count only
published heaps. Private candidate headroom refuses an in-flight or
racing growth observation rather than counting it as free budget.

Legacy required writes still serialize blocking heap creation; budget-
checked restoration/speculation refuses a busy growth owner unless
already landed free runs satisfy the request. No queue mapping is issued
by the growth path. Existing exact lease IDs, immutable run ownership,
retirement receipts, mapped/initialized masks, retained source lineage,
recovery priorities and admission gates remain unchanged.

Reference inspected: public Hydra 60d36c72792e60643b6905947444af4ea98c0c58,
GPL-3.0-or-later workspace and GPLv3 LICENSE. Its tiles.rs take() still
holds the pool mutex across CreateHeap; its residency.rs includes
estimated pagefile growth in available commitment. Neither is adopted as
authority for a new allocation. This is an independent improvement to
the existing B195 ownership path.

CPU regression coverage exercises the actual grant planner before and
after a pending physical return lands, including quiescent/settled lane
priority, exact lease identity and the optional reserve. Driver behavior,
latency, real DXGI sampling and physical residency are not established by
CPU checks. Existing automatic empty-heap destruction from the return
path can still occur under POOL; the new allocation path does not claim
to eliminate every native lifetime stall.
