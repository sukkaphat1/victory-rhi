# B196: staging growth and empty backing reuse

Reviewed Hydra's public `crates/victory-gpu/src/pool.rs` at
`60d36c72792e60643b6905947444af4ea98c0c58` (GPL-3.0-or-later),
particularly `cut`, `taken`, and `take_from_with_growth`. Hydra packs
allocations toward full blocks and performs the native allocation outside
the pool lock. Its return and budget policies differ from this branch;
retain the existing exact age and submission completion checks and the
independently published staging spare limit.

The ordinary mapped staging handout now releases the pool mutex before
creating/residenting/mapping the 64 MiB upload resource. It can collect
completed returns and publish another existing handout while the driver
call is outstanding. On reacquisition it checks completed ranges again,
including when growth was refused or failed. If an existing range suffices,
the redundant fresh resource is released outside the pool mutex. No new
commit budget or shadow accounting is introduced: the actual native
allocation still enters the existing host commitment admission boundary.
An attempted allocation failure extends the existing retry cooldown;
a policy deferral does not poison it. Concurrent required growth can still
temporarily allocate separate native buffers; no claim of bounded peak
commit or guaranteed physical memory release follows from this change.
The existing thread-local staging deferral signal is preserved on an
unsatisfied request or an earlier request's failure. If this handout is
satisfied by completed reuse after native admission was refused, only its
own deferral signal is suppressed, so consumers do not reject a valid
staging handout because an unnecessary new allocation was denied.

Both ordinary and reuse-only staging prefer an existing partially occupied
block that fits the requested range before taking a wholly free block.
This leaves whole owners eligible for existing bounded pressure retirement,
without adding an accounting mirror or allocating a sorted work list.
This is a two-pass fit policy rather than Hydra's full occupancy sort.
All reused previously issued bytes still pass the existing zero-fill
decision and no uncompleted range is returned. Placed native buffer
heaps retain their separate no-alias/fresh-range policy.

CPU regression fixtures use the actual staging handout function with
inert backing: a native-growth callback can acquire the allocator mutex,
completed returns can satisfy the handout, uncompleted returns cannot,
and an unused newly made owner is released. A second fixture verifies
packing and exact idle-block recovery. No GPU execution or performance
measurement is implied.
