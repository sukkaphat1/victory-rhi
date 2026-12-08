# B212: source validation across the complete pending promotion plan

Pending sparse SRV promotion previously read each old demand's source,
read the new sampleable owner's same source again, and repeated that
read for every slot before rewriting. Copied descriptor pins and
multiple views of one native allocation repeated the work.

The planner now checks the old demand's exact structural lease and the
new sampleable lease before retaining each slot. The complete planned
set is checked for unique physical slots and recording ownership, then
sorted by native serial. Each group uses the existing exact source
group validator, which rejects differing resource/Arc identities or
invalid leases and verifies the union of requested source mips while
holding the mapped physical union. Every group must pass before any
descriptor rewrite.

The preflight still does not substitute for the independent final
occurrence guard. Sealed-span rechecks, old/new ownership retention,
ledger reservations, final source validation and native issue/landing
contracts are unchanged. No arbitrary static descriptor lifetime is
proved and no admission gate is opened.

The new CPU fixture verifies grouping of copied slots, union coverage,
and refusal of a later source group. Existing exact lease, span
transaction and tile-union regressions remain selected. The reduced
read duplication is a source-level improvement, not a measured frame
time or RAM result.
