# B209: scratch admission and sampled pool credit

Private initial-candidate capture and optional in-place restore capture
previously used the existing-required scratch-growth policy even when
their native upload was speculative. The same real commitment admission,
cooldown and mandatory recovery priority now apply to new optional scratch
growth. Full and selected captures keep identical source validation and
detiling; already allocated scratch capacity remains reusable. Required
restore capture retains its prior required allocation policy. Completion
publication of an already charged candidate still uses the existing
verification policy rather than treating it as a new speculative upload.

Texture budget evaluation now pairs the DXGI observation with a pre-query
pool topology revision and reusable-byte count. The query runs unlocked.
At evaluation, topology changes discard pool credit; otherwise the credit
is bounded by the smaller of the pre-query and current reusable counts.
The same observation is carried through the existing room, idle-eviction
and diagnostic consumers. This prevents crediting a newly added heap
against an older usage sample without claiming DXGI residency is exact.
Explicit limits, budget floors and ordinary fallback are unchanged.
Existing GPL Hydra attribution is retained; its independent raw budget
sampling is not adopted as a stronger ownership guarantee.

New exact CPU regressions cover capture priority/reuse and topology/sample
consistency. No previously issued native hole is admitted for reuse, no
source ownership is weakened, and all seven admission gates remain false.
Physical performance and graphical equivalence remain unvalidated.
