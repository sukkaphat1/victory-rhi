# B188 — root buffer owner and shader bias

The ordered/native-title recording path previously resolved the translated
`USER_VIEW_BIAS` word independently of the raw SRV/UAV descriptor. A cached
root slot could still name the earlier Shadow while a fresh lookup found
a different one. The default compatibility path is unchanged.

The ordered path now captures an exact BufferKey from the actual root
setter (synchronous) or the existing owned thin packet. The synchronous
recording retains one Resource reference per key. A plain thin packet
whose recording could not establish an owner remains explicitly unowned;
translation never reacquires a newer allocation at the same address.
Nonzero unowned ordered SRV/UAV roots are refused.

The binding retains its exact registered Resource, native/section Shadow,
logical remaining extent and checked native GPU geometry. Before emitting
stage user data it captures the same binding used by the raw descriptor,
direct root address, refresh and writable range. Raw prefixes must remain
within the logical allocation; dword count, native width and alignment
are checked without truncation. A cached bounded slot must match both
the exact Shadow Arc and the raw geometry, not simply the address or slot
version. The host list retains the binding through its existing descriptor
pin lifetime. Per-recording captures use keyed registry checks rather
than a linear resource search or creating another mirror to test identity.

Reviewed pinned public Victory-Hydra revision
`60d36c72792e60643b6905947444af4ea98c0c58` (Cargo.toml:
GPL-3.0-or-later). Its draw.rs root bias code also explicitly documents
the independent lookup, and its root SRV/UAV paths cache host copies.
Those shortcuts were not imported; the existing no-duplicate native
Shadow architecture is retained. No proprietary source was used.

CPU tests cover exact logical/native geometry, refusal of replaced or
missing slot backing, and the actual synchronous Resource reference
surviving the title's Release without reacquiring an unowned thin packet.
This is not proof of arbitrary bindless accesses, unbounded direct root
shader access extents, all command-position state/fix-up ordering, or
physical driver behavior. CBV handling retains its previous path.
All hard safety gates remain unchanged.
