# B197: physical tile heap retirement

The tile pool now detaches exact idle heap owners before native Release,
including automatic retirement on completed returns, explicit pressure
trim and rollback paths. A detached owner remains charged until its
Release call returns. It supplies neither reusable tiles nor fresh
growth allowance. Existing landed ranges remain available during the
release. Optional growth can refuse while retirement is outstanding;
required growth waits without holding the pool ledger.

The existing lease IDs, mapping receipts, recovery lanes and source
lineage remain authoritative. The allocator can reuse a genuinely
landed free range instead of retiring its owner, and the pending
automatic retirement request is cancelled by that lease.

The two CPU fixtures exercise the charge and retirement transition and
the recovery lane's exact reuse and relief allowance. COM release is
not a physical residency receipt. Actual native driver latency, VRAM
budget behavior and GPU compatibility remain unvalidated. All hard
admission gates remain unchanged.
