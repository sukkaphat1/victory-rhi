# B188 — relay source and command occurrence ownership

The relay historically allowed a fetch on the direct queue to observe later
flights, or a copy-queue fetch to race a later producer. Its joined bytes
cannot establish the result of an earlier occurrence at its callback or
signal. A range's old anonymous flight count could also be decremented by a
duplicate or unrelated completion.

The real shadow pending table now retains each declaring submission number
per exact range. Only retirement of that number removes its ownership; an
unknown or repeated receipt cannot release another flight's baseline. Both
relay and non-relay combined landing retire original per-flight declarations
after the shared merge, not a synthetic union owner.

Before a relay fetch, the flight's retained shadow owners must still own
every declaration. Every non-diagnostic card compare range must be covered
by the union of that same retained shadow's original declarations and have
the exact card-span geometry. A replacement shadow at the same title address,
a gap in the declarations or a changed span cannot supply that proof.

Strict wait evidence now routes shader-write declarations, marked picked
writers, texture/buffer readbacks and deferred stores through one synchronous
occurrence at a time. The actual submit entry rejects a strict boundary on
the late/grouped path. The host's logical FINISHED publication and burial
are after copyback and CPU callbacks; detached owners and their receipts
follow existing fence-confirmed completion. Texture readback destinations
also participate in the CPU landing conflict checks.

This does not create immutable per-flight GPU snapshots or establish exact
destination mapping generation for arbitrary shared mirrors. The legacy
relay's final-state coalescing and picked-write heuristics remain compatibility
paths and do not prove command-position bytes. Strict isolation can cost
parallelism; no GPU or gameplay performance claim follows from CPU testing.
No renderer milestone or admission gate is opened by this change.
