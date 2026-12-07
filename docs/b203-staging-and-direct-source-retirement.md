# B203: staging packing and accepted DIRECT source lifetime

The public Hydra GPL-3.0 allocator at commit
60d36c72792e60643b6905947444af4ea98c0c58
(crates/victory-gpu/src/pool.rs, Pool::cut) uses a fullest-fitting
block policy. The staging allocator now adapts that selection using
the authoritative free-range map, without copying the reference
implementation's sorting allocation or adding a held-byte ledger.
Alignment, completed returns, age, stable ties, zeroing and the
existing-only 64 MiB limit remain intact. A large required source can
reuse a range preserved by placing a small request in a fuller block.
The policy is a heuristic, not a universal fragmentation guarantee.

An accepted reserved DIRECT occurrence has one fresh prelude source.
After its existing exact ordinary queue signal and initialization
publication succeed, a bounded weak receipt retains the native
fence/device identities and accepted value. Healthy monotonic native
completion permits one-way source extraction outside the receipt lock.
Regression, device loss, sentinel completion or registry saturation
retain the original list owner. No native waits are introduced.
The COPY path and ordinary strict upload lifetimes remain unchanged.

The exact focused CPU tests exercise fitting and fragmented ranges,
unlanded returns, stable selection, and native receipt refusal/release
policy. Native memory savings, timing and graphical equivalence are
not measured. All hard gates stay closed.
