# B201: independent ring and allocator-class obligations

The source map §11.2 describes a common ring block selector with a
two-visited-node reserve. Graphics and compute use distinct allocator
pool identities and the selected block's complete old serial chain
must retire before new ownership. Independent class-slot retirement
(`retire_for_pool`) does not acquire or unlink a block.

B199 incorrectly retained the requirement that a possible later
selected block contain the requested class's unretired serial when
no earlier node passed its fence. B201 separates these obligations.
Before waiting for any selected/possible-selected chain or reserve
fence, an empty requested-class head requires independent proof on
the validated linked ring: an exact current, unretired slot of the
requested class with its own ready or independently landing host
epoch, and a passed ordinary node fence or its actual independently
landing receipt. A slot on a different node, including either of the
first two visited nodes, is admissible. The whole selected chain
remains mandatory. Partial but structurally proven pool records can
support the class slot only, not node reuse. A stale/foreign serial,
unknown pool, exceptional token or unproved fence cannot supply it.

These proofs are observations, not reservations. Drop all guards
before waiting; retain the shared two-wait/two-millisecond deadline,
nondefault scheduler grant, original plan and both pool-generation
checks. Re-observe the actual selector and class obligation after a
wait. A ready independent slot must pass actual retirement and yield
a real published free head before retrying the original selection
and exact slot CAS. Never infer free credit from a fence receipt.

The CPU fixtures exercise both class directions with disjoint
reserve/slot nodes, no initially eligible node, subsequent earlier
selection, and missing/unknown class proof. They retain the original
topology until the actual ownership transaction. No new forced
closure, native wait, gate or arbitrary all-busy guarantee.
