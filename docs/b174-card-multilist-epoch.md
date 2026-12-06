# B174 synchronous multi-list card destination identity

The real held queue path (`queue.rs`) passes the ordered host lists to
`Host::execute` when late execution is disabled. Recordings requiring
serialization continue to be submitted one by one; the other path calls
`submit(runs, &[], false)` with the entire occurrence.

The submission mutex covers preparation, native issue, the fence wait and
card fetch/merge. Earlier flights are settled before preparation. No card
steps are taken ahead for synchronous submissions. All lists share one
`Batch`, and every recorded `Step::GpuWrite` goes through
`run_deferred` (only Copy and Fill steps can be taken off it). Its epoch
observation brackets the real shadow write declaration. Cardedness is an
immutable property of the shadow. The declared card ranges are deduplicated
and unioned by shadow in `declared_writes` and `card_before`; overlapping
declarations are not treated as independent readbacks.

Without individual list timing, the native group spans all main/prelude
lists and the appended card comparison. Reserved mapping callbacks are
excluded. The dirty card upload prelude, if present, precedes those lists
on the same queue as before. The actual native ExecuteCommandLists and
following successful Signal are bracketed by the same even mapping epoch
as every declaration. This supplies a shared occurrence identity for
the eventual combined card fetch; it does not assume that individual
list contents or outputs are equivalent. B171/B173 then recheck exact
destination history and take short leases at CPU writeback.

B174 removes the single-title-list restriction on receipt collection.
The final admission is still one native group, no picked writes,
no reserved maps, no section-backed occurrence, no separate queues,
no late execution. Any different or odd declaration/issue epoch rejects
the whole receipt. No change to native sends, waits, dirty publication,
per-list callbacks, or fallback behavior. No new mapping lease is
introduced at submission. A CPU test uses the actual admission helper
and checks the positive multi-list receipt plus all exclusions, mutation
and unobserved cases.

Late non-relay settlement fetches after the last queued fence and may
merge several flights with one deduplication set. Relay fetch can run
behind submissions sent in the meantime. Neither has a proof that its
bytes are exclusively from an earlier declaration epoch. Both remain
unadmitted. Separately timed groups, mixed mapping histories, CPU-backed
copyback, and untracked destination remaps likewise remain unresolved.
No physical GPU behavior or performance has been measured.
