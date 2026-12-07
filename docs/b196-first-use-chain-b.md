# B196: mode-2 first-use chain B

B194's scoped default-context state step still called the original
0x4DBE2F0 after the barrier and state dword were written. B196 replaces
that actual call for the supported mode-2 recording path. This is
not a new allocation, submission or ownership API. The original layer
tracker and range comparison modes remain authoritative; the existing
B-entry, B-node and range helper entry bytes must match before this
path is enabled under the existing sealed resolver opt-in.

Admission is rederived after emission and the state write. In
particular a native overflow callback can change the active arena,
mode or epoch; no earlier plan is reused. Suppression by the native
no-chain-B byte needs no allocation. Otherwise the live default
context must have a supported slot and a valid current record and
single-subresource selection. The target is the default context's
**open recording section**, not the sealed input arena whose A chain
is being resolved.

The open section proof uses the documented arena base/capacity,
start, cursor, writer generation and atomic reclaim frontier. It
requires the zero section header, exact root, zero root token and
untransferred packet chains. Pending A/B heads and tails are walked
in allocation order; each node must belong to the occupied interval,
name its actual current record and slot at the current epoch, and
have an exact, disjoint packed extent. Foreign, cyclic, stale or
overlapping nodes and disconnected tails refuse. This does not
copy the payload or introduce a competing owner table.
Opaque non-tracker sidebands retain the native recording owner's
existing separation contract; their payloads are not decoded here.

A current B node is reused only when the record points to that exact
pending node. Otherwise the aligned direct reservation must satisfy
the existing pool fast-path rule, have room before the oldest
outstanding header and retain the native four-byte reservation
suffix. The cursor consumes only the node size. The shared model
initializes the node, publishes the B slot, clears the stale A slot
and updates the record epoch only on epoch change, appends the node
to the exact pending tail, and writes the actual nine-bit packed
entry. A current A node is not cleared. The same model's qword RMW
preserves adjacent packed entries and the node header. All write
destinations and the RMW extent are checked before the first B write.

If the reservation would need a wrap, wait, reset or a different
owner, the original B entry retains that whole operation. If
admission fails after an earlier barrier/state write, only the B
entry runs; the tracker step is not replayed. Native sealing,
retirement, slow allocation, fix-up begin and close are untouched.
No hard admission gate or default hook switch changes.

CPU fixtures exercise the actual direct reservation/link and packed
update against the existing model over complete context, arena and
record bytes, including stale and current epochs, existing A/B
nodes, no-chain suppression, pressure, stale/disconnected/cyclic
and cross-chain node ownership. This is CPU-model equivalence,
not title or GPU execution.

Remaining acceptance dependencies: native B publication for
transferred or unsupported recording shapes and slow allocation;
fix-up initialization/close and recursive enqueue, graphics
overflow/pressure/retirement, unsupported alias/state transitions,
and physical command-position barrier/descriptor equivalence.
The full pending-chain audit adds CPU work; neither coverage nor
performance improvement has been measured, and no milestone is
claimed complete.
