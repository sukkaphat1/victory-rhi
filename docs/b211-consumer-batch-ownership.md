# B211: allocation-free batch ownership after dequeue

The checked submit consumer already retains an admitted occurrence
vector before advancing the FIFO head. Its separate batch owner vector
previously allocated room for 256 occurrences after this irreversible
dequeue. The batch now retains only bounded indices into the admitted
record alongside the native list-pointer array. No additional heap
allocation is needed to establish that batch after the FREE credit.

Each indexed identity is checked against its list and current packet
and cache-return binding before issue, and again before its exact
callback. Stamped retries still reread the stamp, and marker-only
packets and direct controls do not acquire a batch owner. The admitted
record stays alive through every flush and credit publication.

CPU coverage includes the maximum supported 255-packet wrapped range,
with and without markers and split flushes, and the existing callback
mutation/failed-Close/credit tests. This removes one post-dequeue
allocation dependency, not every possible native callback allocation,
nor the general packet-ownership or submit equivalence milestone.
All admission gates remain unchanged.
