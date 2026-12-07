# B199: still-owned popped submit occurrence

The FIFO collision scan cannot see an already-dequeued record: its
queue-slot FREE credit is returned before the native command execution
and cache-return callbacks. The separate packet range credit still
protects the packet bytes, but does not prove that an optional early
pressure producer has a distinct cache entry or command-list identity.

When the checked early-pressure consumer is active, publish its exact
captured record and sorted cache-return keys under the existing submit
mutex, before advancing HEAD or returning FREE. The pressure producer
checks this receipt as well as the actual pending FIFO under its existing
mutex before claiming FREE or changing the close-ring state. Compare
physical packet spans, list identity and return entry independently.
Receipt contention refuses optional admission; the receipt lock is
never held across native execution, callbacks or credit signals.

The consumer withdraws only its own receipt after every packet callback
has returned and before returning packet range credit. A contradiction
after dequeue is terminal. The default consumer does not create a
receipt when the optional early-pressure path is inactive. No extra
heap allocation or guessed serial, and no new native hook.

The CPU fixture exercises the actual receive, pressure disjointness
and consume paths across the interval where the FIFO is empty but the
record remains active. The receipt is deliberately conservative until
the whole packet range retires, even if earlier callbacks have returned.
This does not establish arbitrary producer lifetime rules, failed-Close
ABI or native queue behavior. The original seven gates stay closed.
