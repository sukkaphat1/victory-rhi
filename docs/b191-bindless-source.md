# B191: bindless buffer refresh provenance

The ordinary heap-wide buffer sweep previously called `mirror` and then
`buffer_copy`. The latter repeats the address/extent lookup, which can
resolve a different shadow (including an exact-element shadow) than the
one used to build the native SRV/UAV. A diagnostics comparison counted the
mismatch but did not stop the wrong refresh.

The actual native SRV/UAV construction now returns its selected shadow
and logical range to the static-slot publication path. A sparse lazy
heap-local map records the descriptor generation and a weak reference to
that exact shadow, not another strong resident mirror or payload. Native
slot writes invalidate this metadata. The sweep requests the captured
binding, checks the current descriptor generation and native resource
identity, and refuses an expired, malformed or stale binding instead of
looking up a replacement address. A missing or expired capture causes
the existing mirror path to rebuild the descriptor on a subsequent
lookup; an explicitly refused/null descriptor remains a null capture.
Cached refresh spans must still match the published shadow and range.
Retired ring publications are rejected even if the descriptor generation
did not change. Old cache owners are dropped outside the metadata lock.

This is a refresh-source identity improvement, **not** a proof that a
mutable bindless heap is immutable between recording and execution.
Arbitrary computed heap indices, rewrites after preparation, frame/list
sweep shortcuts, complete shader UAV writeback and source lifetime for
unowned ordinary addresses remain separate contracts. The private-table
ordered binding route is unchanged. No admission switch is enabled.

The sparse metadata map adds bookkeeping and a sweep validation pass;
its native CPU cost and memory cost must be measured. There is no
duplicate texture/buffer payload, and no claim of measured FPS, VRAM or
RAM improvement. Native driver and title validation are not performed by
the CPU tests.
