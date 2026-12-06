# B173 scattered synchronous private card writeback

The B171 production path is reached from `Shadow::card_merge` after the
synchronous card fetch. It admits only the declaration epoch and a positively
proved committed private destination. B171 dropped that admission and invoked
legacy materializing writeback whenever either the preliminary or the final
fresh read produced more than 32 differing dword runs.

B173 preserves the 32-run bound on each mapping lease, but handles the excess
by dividing the unwritten extent at a whole dword boundary. Both children
independently reclassify the original declaration epoch, read current title
bytes, publish guard/descriptor changes outside the lease, and reclassify
before their actual kernel write. Splits strictly reduce the extent. The
historical baseline is not modified before either child lands. After one
child lands, only the other child's own extent is processed; no parent retry
can replay the first child. A newly certified retired child takes only the
card bytes into its baseline and never touches the replacement address.

The same split works if the count grows after guard publication. No mapping
lease is held while splitting, publishing or recursing. The original outer
card dirty publication still occurs after the entire changed piece is
processed. Host submission and diagnostics counters are unchanged.

This closes the run-budget-only refusal for the exact committed-private
path, not all destination ownership. A child may still lose admission to an
unknown history, a contended mapping/history lock, a non-private or
uncommitted mapping, or a failed kernel access. Those conditions retain
the existing B171 fallback/retry rules; exact/direct mode opt-outs, CPU-backed
copyback, late/relay and multiple-list epochs are unchanged. The increased
number of short kernel operations on very scattered pieces has not been
performance-tested on physical hardware.

Two CPU tests exercise real committed private pages, not a GPU or title:
one starts above the run limit and retires/recommits the unprocessed tail
after a child lands; the other grows beyond the limit during the initial
publication interval. They check actual publication ranges, exact written
byte counts, neighboring title bytes, historical baseline updates and absence
of a replay of the earlier child.
