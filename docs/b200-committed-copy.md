# B200: typed committed-memory fallback

The production `CopyMemoryToMemoryX` CPU fallback no longer hides its
source and destination in an opaque callback. It records a distinct
committed-only copy with checked extents and existing native and ring
endpoint ownership. When tracking is active, both endpoint receipts
are captured together and the existing checked title-to-title copy is
used at execution. An invalid tracked endpoint never falls through to
the raw legacy pointer path. The legacy path retains its two committed
checks and overlapping memmove semantics, rather than using partial
mapped copies.

The typed operation remains a card-planning barrier, replay refusal,
join boundary, strict landing boundary and conservative global texture
invalidation. Its exact source is visible to placed-copy dependency
checks; no relaxed general alias or GPU command-position contract is
claimed. The native CPU conflict check also retains the previous
unknown-access refusal. The existing tracked-copy snapshot size limit
and mapping/publication refusal policy remain in force.

CPU regressions cover both committed checks, empty ranges, overlapping
copies, actual recorded execution in default and tracked modes,
submission-time bytes and retirement of retained receipts. Native GPU
execution and arbitrary external mapping mutation are not verified.
No hard gate or default opt-in changes.
