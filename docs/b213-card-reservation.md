# B213: bounded card allocation reservations

The native local card, window and write-combined mapping allocation
paths previously incremented their shared logical byte counter before
checking the cap, then refunded on refusal. Concurrent allocation and
texture-room observers could see the transient unadmitted count, causing
spurious refusals or misleading remaining-room calculations.

Reserve the actual accepted logical bytes in one checked atomic update.
The existing native allocation failure refund is unchanged. The
private-card CPU mirror failure path additionally releases its unpublished
native resource reference before refunding its local card reservation.
The backing pool remains responsible for deferred physical heap release.

This preserves the explicit CARD_ALL fallback and all existing adapter
budget thresholds. The counter is not an exact DXGI residency sample
or a general last-reader fence. No native alias reuse, GPU completion
inference or gate change is introduced.

The focused CPU fixture exercises exact cap admission, refusal without
counter publication, overflow, refund/retry and competing reservations.
Existing private mirror and window regressions remain selected.
GPL-3.0-or-later Victory-Hydra reference
`60d36c72792e60643b6905947444af4ea98c0c58`, shadow.rs, reviewed for
private allocation fallback and sparse mirror ownership. Its counter
refund pattern is adapted rather than assumed to prove physical release.
