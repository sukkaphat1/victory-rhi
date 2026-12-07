# B199: staging commitment and retirement

The existing staging pool now detaches a bounded stack batch of whole
idle, fence- and age-qualified owners under its allocator mutex, then
releases them outside it. Both allocation passes and completion/budget
sweeps use the same path. Surplus owners remain eligible for the next
sweep. No detached storage can be handed out; the commit sample is
invalidated after release, not credited with guessed OS headroom.

The actual public Hydra reference at
60d36c72792e60643b6905947444af4ea98c0c58 (GPL-3.0-or-later) uses an
extraction pattern in reclaim_evicted. This adapts the ownership idea
while retaining this renderer's existing fence/age admission.

Strict mirrorless texture freezing previously prechecked the budget
and then called an ordinary upload path with independent, potentially
unbounded native commitment. The dedicated strict source now reuses
only an already initialized upload ring, or attempts a nonpooled
BoundedRecovery native upload allocation at the real commitment
boundary. The frozen source carries the exact lease/COM owner and is
attached to the list only after detile and final source identity checks.
Failed preparation drops the unissued owner. Ordinary paths are unchanged.

CPU fixtures cover bounded idle retirement outside the mutex,
completed reuse, pending fence exclusion, and existing-only ring
reuse with alignment/nonoverlap. Native release latency, physical
commitment, device behavior and performance are not measured.
All hard admission gates remain closed.
