# B192 — exact original close-packet occurrences and ordered preparation

The documented graphics close dispatcher (0x2A42D0) resolves chain A,
including recursive fix-up close, before publishing the dependent packet,
then publishes chain B's final state. The original submit loop (0x2481E90)
consumes the resulting ordered ring slots, groups ordinary command lists
into ExecuteX (queue slot 0x118), returns the cache entries by callback,
returns packet credits and then publishes the queue fence signal/serial.
The alternate class dispatcher (0x607530) has no graphics A/B resolve
steps; it tags the ordinary packet serial with its selected ring class.
See rhi-map.md section 12.3 and the class-selected caller at the end of
that map. Existing checked ring-lazy source publishes the actual COM list
at packet +8, the cache entry at +0x10 and its return owner at +0x18;
the entry's first word names that same list (ring_lazy.rs and
tracker_submit.rs's pending_cache_return).

The replacement submit loop previously checked only nonzero tuple fields
and accepted a changed but nonzero list/cache owner after the original
stamped retry. Its ordinary type-zero occurrence now retains the exact
slot, kind, list, cache entry, return owner, callback slot and class-tagged
serial. A fenced close range must match its separately carried low-56-bit
serial. An unfenced range does not acquire a completion claim; its
ordinary packets must still agree on class and serial. The checked
cache entry must name the actual list and a readable, nonzero callback
must exist. Repeated live lists or identical owner/entry returns in one
still-published range are unsupported. The existing original fallback
is used only with the unadvanced FIFO head and restored READY credit.

The admitted occurrence is revalidated before dequeue, before actual
ExecuteX, before each actual retirement callback and after a stamped
flush/retry. The stamp itself remains live, as in B151: the original
flush may change it. A different list, cache entry, owner, return target
or serial is not a legitimate stamp retry. Contradictions after dequeue
return a terminal refusal to the production entry, which aborts without
returning the packet credit or replaying any original packet callback.
The ordinary cache return uses the exact checked callback target rather
than a fresh unchecked lookup. The two credit domains and original
marker/batch/special ordering remain distinct. Type-one non-null
failed-Close records still obey the prior restriction on stamped retry.
The special packet payload contract is otherwise unchanged.

Even with ordered packets, grouped host preparation could run all
lists' CPU preparation before the first list issued. In strict mode the
actual detached Host::execute_parts consumer now uses the existing
synchronous per-occurrence path whenever its order names multiple lists.
Each native fence and its CPU effects are confirmed before the next
list's preparation. Thus a preceding fix-up list in the original
ExecuteX group cannot have its later preparation hoisted across it.
The title-facing ExecuteX batch and its cache callback sequence are not
split or replayed. Single-list late submissions keep their existing
strict eligibility and independent relay ownership. No default
compatibility behavior or hard admission gate is enabled.

This is a supported original ordinary packet occurrence contract, not
full original equivalence. It relies on the original published range
and cache owners retaining their lifetime until the callbacks, not on
memory probes as lifetime proofs. Unknown producer/return classes,
arbitrary concurrent writers, exact chain-A/chain-B owner validation
through every recursive dispatch, failed-Close retry variants, complete
command-position state/barrier and descriptor resolution, and physical
GPU validation remain open. Strict grouped serialization can reduce
native batching and overlap; no performance gain is claimed.

The CPU-only tests use the real receive/consume functions with an
audited fake native receiver. They cover serial/class/entry mismatch
before dequeue, changed identity after the original retirement retry,
and revalidation of the second cache entry after the first callback.
Post-pop refusal is observed before invoking the terminal handler, so
tests neither abort the process nor execute a native GPU command.
