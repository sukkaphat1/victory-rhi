# B200: revalidate the early pressure candidate at FREE admission

The B199 active-popped receipt prevents an early optional drain from
colliding with a consumer-owned range after FIFO FREE is returned.
The candidate's return keys used to be captured before FIFO try-lock;
the active receipt could withdraw before the locked collision scan.

The exclusive close writer now captures one bounded, stack-resident
ordered packet occurrence snapshot and the sorted return keys. Both
cache and allocator pressure targets derive from that same snapshot.
Under the original FIFO mutex, after active/pending disjointness and
before FREE CAS, verify the same close-ring identity, first/next,
producer serial, pending fence and empty deferred callback count.
Verify each ordered packet's kind, ordinary protection bit, list,
entry, owner, class serial, actual entry-to-list and return callback
bindings. Compare raw fields before following captured pointers.
Do not use the consumer's independently advancing serial receipt
as writer identity. The active receipt mutex is not retained across
this verification or any native callback. A changed identity refuses
before any FIFO or producer write, credit debit or READY wake.

The exact CPU fixture changes valid and invalid occurrences after
capture, including swapping packets with the same sorted keys, entry
or callback rebind, range/serial/protection changes, and live ring
identity changes. It checks refusal without modifying the current
memory, credits or queue. A stable candidate still commits once.

This is defensive revalidation, not a new ownership mechanism.
It assumes the existing exclusive close-ring writer and native
packet-credit lifetime; an ABA or illegally freed object whose
observed fields never change is not proved by these observations.
No general all-busy scheduler progress, new native ABI or admission
gate is introduced.
