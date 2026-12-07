# B202: first-use packed entry ownership between callbacks

The scoped A-node resolver captures its packed range shape before
walking the original live ten-bit entries. The existing outer
post-child validation could detect a rebind only after the entire node,
including subsequent unguarded payload reads. The production entry
loop now checks its exact scoped packet/node/record receipt, default
context and the five texture geometry fields used to derive the range
after each actual probe, begin and recording callback. A mismatch
stops before the next callback or packed payload read.

The live usage bits are deliberately still read in original order,
not copied at admission. Context mode and the actual state column may
change during legitimate fix-up initialization; they are not frozen
by this node-geometry receipt. The B201 state-store check separately
protects the cell after emission. Standalone non-scoped compatibility
continues to use the original caller-owned lifetime assumption.

The CPU fixture exercises the actual entry loop with changes after
each of the three callbacks, plus a complete valid multi-entry walk.
This adds memory probes to the opted-in path and is not a proof of
arbitrary external mutation, callback ABI equivalence or same-address
ABA. No hard gate changes.
