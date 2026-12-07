# B200: ordinary pool owner retirement

The B199 allocator still destroyed complete idle texture and native
buffer heaps under their pool mutex during allocation. The ordinary
budget/completion sweep also had an inline release fallback when
temporary vector reservation failed. Both now use the same bounded
stack batch as staging, with release outside the mutex. A pending
batch is revisited on later allocation, completion or budget work.

Native placed-buffer preflight and actual allocation retire and
release their own idle owners before replacement growth. If release
unlocks the allocator, the reacquired lock protects a new capacity
check and fresh-tail selection; no earlier slot, allocation decision
or range is retained. Live or unlanded ranges remain protected by
the existing fence and age conditions; a returned hole is never
reused as a fresh placed range in an existing heap. The texture path
continues to prefer ripe backing using current submission watermarks.
Failed native heap owners returned by heap creation or residency
failure are also released outside the allocator lock.

Retirement reports logical ownership, not physical memory released.
Nonlocal retirement invalidates the OS commitment sample after release;
native growth still uses the actual commitment admission boundary.
The four native buffer classes have a two-block (128 MiB) cap on their
pool-owned heaps, including detached owners until Release returns.
The allocation, budget/completion and old emergency retirement paths
charge detached owners before unlocking; failed native heap creation
or residency owners are charged before unlocking too. New growth
checks linked plus retiring owners, but an existing never-issued tail
remains available even at cap. The charge is released after native
Release and nonlocal sample invalidation without reacquiring the pool
mutex. Required OS admission deliberately has no fresh reserve check,
and local heaps bypass that admission; neither replaces the per-class
cap. Other COM references, committed fallback and driver retention may
extend physical backing lifetime beyond this pool-owner bound.

The exact CPU fixtures exercise reentrant release during preflight,
age/fence exclusion, fresh-tail protection, release before replacement
growth, ripe texture selection, a bounded sweep's continuation, and
cap preservation during release through ordinary allocation, sweep,
emergency trim and failed creation.
They do not measure actual COM release latency, physical commitment
or GPU performance. No admission gates are changed.
