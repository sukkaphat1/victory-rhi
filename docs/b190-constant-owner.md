# B190 — captured constant source ownership

For ordered descriptor tables, a constant source is now captured with
the record's words and the optional native generation. A uniquely
registered buffer Resource is retained with its exact key and checked
logical extent. This capture does not create an ordinary mirror merely
to establish ownership. Native-sensitive preparation and optional section
CBV selection use that same key. A captured unowned address must not
acquire a different Resource during command-position preparation; the
existing exact raw canonical producer proof is the only native alternative.
Native record identity is checked against its retained allocation.

Ordered constant tables are recording-local snapshots, not timeless
cache hits. The host list retains the capture across submission, reset
and detached landing through the existing descriptor-pin mechanism.
An owned root CBV similarly uses the existing exact OrderedRoot capture.
Aligned ordinary root CBVs with preceding native-title writes now enter
the same dependency check as the section-order path, rather than
silently bypassing the command-position mixed producer.
Compatibility mode and unowned CPU-only raw CBV fallback are unchanged;
the latter still requires a broader source-ownership proof. B189 tracked
ring source receipts continue to guard deferred CPU fills when selected.

Reviewed the pinned public Victory-Hydra revision
`60d36c72792e60643b6905947444af4ea98c0c58` (GPL-3.0-or-later).
Its bindless buffer pass explicitly refreshes once per frame and leaves
arbitrary heap-indexed UAV writes in the host copy; that path cannot
establish command-position ownership. We have not adopted that shortcut
as ordered proof or added a second heap/mirror. Arbitrary bindless index
access needs a separate immutable heap/index and resource-state contract.
The new ordered constant path may increase descriptor snapshot pressure;
native performance has not been measured. No hard gates changed.
