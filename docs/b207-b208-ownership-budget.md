# B207/B208: exact retirement, sealed callback roots and reusable capacity

Combined review of worker commits `26bbb45`, `74820d9`, `bca79dd`
and the lead's `3682907`. The bounded recovery scan preserves the
normal completion sweep trigger for additional whole matured heaps;
detached owners still release outside the lock and remain charged
until release. No retired or previously issued native range becomes
fresh by this change.

Initial private uploads now use the same exclusive unissued staging
owner as restores through validation, command recording and mapping.
Mapping alone does not read the upload source. Refusal before issue
returns the private slice without an unrelated ordinary watermark;
after transfer to the issued owner, existing exact completion and
quarantine rules remain. The native source reference is released
before publishing the free pool slice, with its charge retained until
the return completes. No source lineage or mapping proof is relaxed.

The depth-zero pending-only resolver can recursively close an existing
fix-up even when both packet chains are empty. Bind this path to the
existing sealed arena and disjoint packet topology without freezing
late-read owner/retirement/callback fields. Admitted roots are checked
before callback reads and across the original flush/invoke boundaries
before releasing the root. Ordinary nonpending untracked roots retain
their original caller-owned contract; no universal lifetime pin or
replacement of native begin/close is claimed.

Texture budget credit now comes from reusable free ranges, with a
cached byte sum maintained by the allocator's cut/merge operations.
Reservations and resting returns are excluded before native attachment
and until qualified age/fence completion. This adapts actual free-range
accounting from GPL-3.0 Victory-Hydra, pinned at
`60d36c72792e60643b6905947444af4ea98c0c58` (pool.rs).
DXGI sampling remains separate; the free-range sum is not a new
commitment guarantee or arbitrary placed-resource alias proof.

Five new exact CPU regressions are audited in the manifest. The full
combined revision must pass CPU, source policy and candidate integrity
before publication. Seven admission gates remain false; no physical
GPU validation, measured savings or newly accepted milestone.
