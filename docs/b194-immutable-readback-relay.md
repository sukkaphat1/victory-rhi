# B194 — immutable recorded readbacks through the strict relay

The relay's delayed shared shader-shadow fetch still cannot reconstruct
arbitrary command-position values. But explicit texture-to-buffer copies
already write an exclusive native readback buffer at the actual command,
and selected shader texture readbacks write a separate buffer at list close.
These buffers need no extra payload or later fetch from a mutable mirror.

Under the existing strict wait policy and relay mode, admit only a single
move-owned detached recording with exact private destinations and no shared
shader write, picked writer, native/section access, replay/cut ownership,
opaque CPU effect, reserved/private mapping work or deferred store. The
actual submit entry checks this contract again. A strict late submission
cannot turn into a shared shader fetch after preparation. The recording,
source and readback allocations remain owned until the actual callback
returns; the host fence observed when dequeuing is checked again before
and after the callback for healthy monotonic completion.

Reserve the occurrence's exact pending CPU ranges before native issue,
under the line lock. A concurrent older relay prefix may finish while
the new native command has already been issued but its Flight has not
been appended. The reservation survives that prefix's recomputation and
is transferred to the matching accepted flight without clearing the
pending bytes. Strict synchronous CPU callbacks also use the existing
pre-issue landing registration. Wait observation cannot consume the
prior value from the issue-to-append interval.

Only another qualifying immutable readback may prepare while one is
pending, and only if its destinations and annotated CPU preparation
are disjoint. Current private backing is required, with no soft-view
provider or section alias. Other strict submissions settle pending
callbacks before preparation. Same-queue waits/signals still use the
existing exact landing receipt; the relay publishes callbacks in flight
order, before the receipt and allocation reuse. Explicit buffer callbacks
run before list-end texture callbacks in a strict occurrence.

The explicit ordinary texture-to-buffer route selects exact ownership
under the strict policy too, reuses B193's generation-qualified physical
destination receipt, retains the actual native source and validates the
whole native single-plane 2D subresource footprint before recording.
Unsupported partial or mismatched ordinary copies fail instead of
publishing untouched scratch rows. Native shared-buffer copies keep
their existing command-position route. Default compatibility still uses
its original optional callbacks and landing order.

The CPU tests exercise a genuine pending-range issue/append/prefix race
through the actual wait reader, exact occurrence mismatch, disjoint and
overlapping preparation/destinations, and the strict callback order.
There is no new GPU payload, admission constant change or GPU/title
execution. This does not prove arbitrary shader writes, shared-mirror
immutable snapshots, mixed shader/CPU intra-list dependencies, section
destination relay, replayed readback buffers or runtime performance.
