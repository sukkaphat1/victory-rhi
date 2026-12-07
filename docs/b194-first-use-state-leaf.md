# B194: sealed graphics first-use state transition

B150 replaced the chain-A node walk and fix-up sequencing, but every
probe and record still went through 0x4DBD6C0. With the independent
tracker layer disabled, that was the original native tracker core.
B193 proved the sealed packet and node occurrence at the graphics
dispatch boundary. B194 uses that admitted scope to replace a concrete
state operation, rather than add another receipt around the call.

When TRACK_RESOLVE_A and TRACK_DISPATCH are installed and the main
tracker layer is off, a supported single-entry transition can use
the Rust decision and state write. Installation requires the existing
resolver dependency checks (including the original tracker entry)
and the already documented tracker core, graphics emit thunk/body,
and chain-B entry byte checks from layer_tracker. The tracker layer's
on and comparison modes keep their existing paths.

The default graphics context and its current column identify the
state cell. Supported inputs are a single-subresource full sentinel
or an exact one-mip, one-slice texture selection; the latter is narrowed
exactly as tracker_model::track does. The existing range selector,
plane mask, usage normalization, state-word flags, and need-barrier
predicate are shared with the ordinary tracker model. Normalization
changes the new state, not the original usage supplied to the
compatibility predicate. A forced transition still reaches the emit
leaf, even when its state word would be unchanged.

The probe never emits or writes. If the original resolver begins a
fix-up, the subsequent recording call reads the current mode, column,
state and usage table again. Record order is the checked native
graphics emit at 0x4DBE2C0 (using the existing list-relative ABI),
one state dword write preserving the epoch, then the live mode
test and the existing chain-B entry at 0x4DBE2F0 if mode is 2.
Native emit retains its original barrier append, flush and scheduler
pressure semantics; native B publication retains its own allocation
and chain suppression rules. Neither leaf is replayed after emission.

Unsupported classes, invalid IDs or shapes, unknown epochs, alias
exits, and usages outside the documented table go through the original
tracker before this transition mutates anything. The whole node is
never replayed after processing a supported entry. No additional
owner, credit, queue or allocator ABI is inferred. The default-off
behavior is unchanged and no hard admission gate is opened.

The CPU tests exercise actual state-step planning against in-process
fixture memory, the resolver's probe/begin/record loop with live state
changes, exact emission/store/B ordering, no-op and forced cases,
concrete range narrowing and pre-mutation refusals. A separate
table-driven comparison uses the existing tracker model's virtual
emitter and verifies its state write and exact range for single
entries across modes, flags, state kinds and usages. No title or GPU
execution is involved.

Remaining original acceptance dependency: the native graphics emit
and mode-2 B publication still own their real barrier-array and pool
lifecycle, alias-member transitions and unsupported shapes still rely
on the original tracker, and the fix-up begin/close lifecycle still
uses native helpers. CPU model equivalence is not independent native
execution equivalence or command-position GPU barrier/descriptor
validation. The new checked reads add CPU overhead and no performance
gain or milestone closure is claimed.
