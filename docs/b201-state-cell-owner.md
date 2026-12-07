# B201: exact resolver state store after emission

The optional scoped default-context state leaf computes a cell before
emitting its barrier. The enclosing resolver checks the node after the
whole child, but that is too late to prevent a store through an identity
that changed during emission. Retain the original texture ID, record,
subresource count, column/index and epoch; after emission, revalidate the
scoped occurrence, live table entry, default context, column, state epoch,
old state word and writable cell before the actual store.

Mode remains live: the emitter may change it, and the original
post-store publication decision reads that mode. A contradiction after
the barrier is terminal rather than replaying the original tracker.
Probe and no-transition paths retain their existing behavior. No new
native calls or allocations are introduced; the checks add CPU memory
probes in the already opt-in state leaf.

The exact CPU fixture injects a changed context epoch during emission
and verifies that neither the old cell nor B publication is touched.
It also checks changed word and column identity; previous mode-change
and transition tests remain required. This is defensive revalidation
under the existing exclusive original owner, not a proof of arbitrary
callback lifetime or same-address ABA. No hard gates are enabled.
