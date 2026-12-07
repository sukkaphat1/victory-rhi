# B192: successful private transfer completion evidence

The initial sparse upload, private in-place restore, and reserved
ordinary-to-COPY prelude previously recognized bounded private fence
values without a common sticky observation of device health and
monotonicity. The restore's independent source-release check and
the final publication check could observe the same chain independently.

The actual accepted transfer paths now share an occurrence-local
observation. DIRECT requires its exact final signal. COPY additionally
requires the accepted mapping/preparation predecessor; restore
publication requires the final state-restoration signal as well.
An independent restore source may return after the accepted COPY
prefix completes, without waiting for the final restore. Observations
read final-to-earlier fences under a small mutex, then check device
health. Impossible values, removed-device results or a regression
are terminal for that receipt; subsequent observations cannot
resurrect it. Unaccepted signals never use this success path.
The existing independent failed-handoff drain remains separate.

The reserved prelude's fence-only tile ledger and upload-source
collector share the same observation, without retaining the
destination or transfer in the ledger (which would create a cycle).
No payload is duplicated. Uncertain owners remain retained under
the existing quarantine/failure rules. The small synchronization
and device-health query cost has not been measured.

Reviewed the pinned public Victory-Hydra source
`60d36c72792e60643b6905947444af4ea98c0c58`, GPL-3.0-or-later,
including its ahead worker's original private COPY design. That
path does not establish our additional reserved mapping and
restore receipt contracts; no upstream code was imported here.

No admission constant changes. This strengthens actual retirement
and publication prerequisites; driver execution, full device-loss
recovery, and end-to-end safe admission remain unvalidated.
