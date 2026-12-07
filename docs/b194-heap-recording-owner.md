# B194: heap wrapper lifetime across real recording and submission

The native descriptor heap COM reference does not keep the guest Heap
wrapper or its Rust slot metadata live. In particular, the actual
card-steps constant-slot patch looks up the wrapper at submission,
and the ordinary dynamic allocator returns reservations through the
same registry. Previous explicit wrapper ownership covered only the
private sparse fallback path.

State now pins the current live shader-visible heap binding at its
actual setter (or the borrowed view heap at bind). Every dynamic
allocation, including ordinary constant tables and root SRV/UAV
slots, retains that same wrapper owner before reserving slots.
Rebinding retains prior dynamic owners until the recording releases
their reservations. The current binding and dynamic owner share one
title reference rather than adding a reference per descriptor.
Detached and cut recording state already moves with the actual host
recording. Synchronous state retains its current binding for replay.
Missing live owners refuse binding instead of using a replacement.

This does not freeze title descriptor writes or prove arbitrary placed
descriptor page mappings. The card-steps patch itself still needs a
complete exact writable-slot receipt. Retaining a previously released
guest heap until its real recording ends can keep its existing
allocation resident longer; no heap or resource payload is duplicated.
No safety gate changes, no native GPU validation, and no measured
performance claim.
