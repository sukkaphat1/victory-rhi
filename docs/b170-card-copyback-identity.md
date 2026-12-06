# B170 synchronous shader card copyback identity

Scope: one synchronous list on the single host queue, with no picked writes,
section-backed issue or reserved mapping callbacks. The submission lock and
prior-flight settlement isolate the card fetch from subsequent submissions.
No gates change.

The actual deferred GPU-write declaration observes the mapping epoch before and
after reserving the card shadow's baseline. All card declarations in this
occurrence must observe the same completed epoch; any discrepancy permanently
rejects the receipt. Native issue and signal must also observe that same epoch.
The receipt reaches the exact synchronous card_back call after the fence, and
both serial and wide merges use it. It is never supplied by the combined late
fetch, whose bytes can include subsequent flights' writes.

Positive successful native private-free receipts intersect the actual changed
card piece. Only those retired subranges skip title-memory accesses. The
private baseline takes the fetched GPU bytes as it does for an absent page;
dirty publication retains the original ordering. Unretired subranges use the
existing merge. No new global shadow invalidation, mapping lease across GPU
wait, or blocking history acquisition is introduced.

Remaining proof: a private free occurring after classification but before the
legacy materializing read/write can still race. The legacy path may call
materialization callbacks that acquire the mapping writer, so wrapping it in
a mapping read lease is not sound. Unknown or overwritten history, contention,
changes during preparation/issue, multi-list submissions, late/relay fetches,
and CPU-backed hand_back retain baseline behavior. Full allocation-generation
ownership through all landing paths, including later-flight overlap and
non-private remaps, remains open; this is only a positive retirement dependency.
Physical GPU and title validation were not performed.
