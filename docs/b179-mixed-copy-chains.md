# B179 command-position chains through ordinary buffer owners

The explicit CopyBufferRegion and buffer CopyResource entry points in
list.rs first call place_native_copy. Previously that path returned
false if neither endpoint was directly native or an ordered canonical
section. A later ordinary-to-ordinary copy of a mixed producer's
destination therefore became a legacy Copy/Placed CPU preparation
step, although the first copy had not executed yet. native_cpu_conflict
correctly refuses that ordering. The destination of an ordinary copy
can also be an input of an earlier mixed command; overwriting it during
CPU preparation is not a valid substitute for its later GPU write.

B179 admits the specific continuation where an earlier emitted mixed
write overlaps the source, or an earlier emitted mixed read/write
overlaps the destination. It checks both exact Resource-keyed Shadow
owners, logical/physical extents, ordinary backing, canonical physical
exclusion and publication eligibility with the existing mixed-copy
contract. The recording's prior endpoint sets must identify the same
owners at overlapping bytes, with no conflicting mirror, and same
native-buffer identity must agree with same Shadow identity.
Unrelated copies are not materialized by this new probe. A source
which only partly overlaps a previous producer still uses the same
whole GPU shadow: the normal refresh supplies the remaining title
bytes and avoids overwriting pending GPU-write ranges.

The admitted path uses the existing direct or direction-sensitive
staged native copy recorder, with enhanced barriers required for the
new chain. Both guest Resource references are pinned before recording.
There is no early CPU Copy or Placed publication. The existing
GpuWrite declaration and normal landing own the result, and the
emitted source/destination endpoints are added to the existing
recording-local mixed sets for subsequent chains and constant views.
Small ordinary chain producers also keep their private intermediate
for the existing immediate exact-ticket constant consumer. Same-owner,
same-offset self copies remain noops; overlapping self copies use the
existing bounded scratch chunks in the required direction.

The prior conflict pass, mapping validations, fallback/refusals and
mode switches remain unchanged. The new route does not prove aliases
between independently mirrored physical allocations, admit unknown
raw CPU callbacks, or resolve general multi-flight/relay provenance.
It requires enhanced-barrier support, positive exact endpoint ownership,
and a destination with a GPU writeback contract. Physical execution and
performance are not validated.

Two audited CPU regressions exercise the production chain admission,
partial overlap and read-before-overwrite, transitive endpoint tracking,
identity/extent rejection, overlapping self-copy chunk order, and the
exact small constant ticket's GPU bytes rather than stale CPU bytes.
No native GPU/title execution is performed.
