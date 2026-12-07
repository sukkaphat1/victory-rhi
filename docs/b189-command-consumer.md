# B189 — exact split and joined submission consumers

The detached submission consumer used to discard the receipt of the first
half of a split. Its title queue retained only the numerically newest receipt,
even when callbacks returned to the consumer out of order. Neither a later
receipt nor a reused number is evidence that a distinct earlier occurrence
has landed.

The actual recursive split now returns a composite of its prefix and suffix
receipts. The composite only observes the exact native leaf receipts; it
cannot itself be completed by a native marker, and strict split admission
requires both nonempty halves to return distinct, ordered submission
identities. Each serialized synchronous occurrence is checked for its own
completed receipt before the next occurrence is prepared.

The real queue consumer now retains every unfinished receipt by retained
Arc identity. It discards only observed completed receipts and duplicate
references to the same receipt. The queue's strict fence, value and present
predecessor checks consequently require every registered obligation to land.

Strict detached execution validates every owner index and the original
joined part boundaries, including legitimate empty parts. It recursively
splits at original nonempty submission boundaries before preparing native
work, even if a join heuristic had accepted the group. A mandatory split
that would divide one owner across both halves refuses instead of silently
falling back to a merged preparation. Lists with before/after-submit
callbacks, recorded host-write baselines, or dynamic CPU Host/Run steps use
the existing isolated fence-confirmed occurrence route. This prevents a
later recording's preparation from preceding an earlier one's publication.

These checks apply when strict wait evidence is selected; no admission
constant is changed. Optional host-written cache evidence still may be
declined without claiming that an invalid baseline is usable. Compatibility
joining remains unchanged. Concurrent title calls in the interval before a
host receipt is registered, full original packet/fix-up equivalence, and
immutable asynchronous shader snapshots remain separate closure blockers.
Strict splitting and callback isolation may reduce batching; CPU tests do
not establish GPU performance or gameplay correctness.
