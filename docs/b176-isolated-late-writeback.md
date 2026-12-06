# B176 isolated non-relay late shader writeback provenance

The non-relay late path has an actual isolation boundary that the relay
does not. `send_late` and `execute_own` obtain the submission mutex in
`submit_with_landing` and retain it through the successful Sent result
and insertion of the Flight in LINE. The non-relay helper first waits
without that mutex, then reacquires it and checks the current target
before calling settle. Every other non-relay settle caller also holds
the submission mutex. Settle takes the items, waits for the current
submitted fence using the terminal-failure completion check, and
fetches/merges before dropping the submission mutex.

B176 collects a late epoch candidate only when that mode is non-relay,
there is no predecessor flight/settlement at preparation, and no
card-taken preparation work or separate queues. The existing shared
Batch observes the actual carded and CPU-backed GpuWrite declarations
separately. Only a single native group (no part cuts), no picked writes,
no reserved maps, no section access, and one stable even mapping epoch
through the native ExecuteCommandLists and successful Signal are
admitted. The two optional receipts travel with Sent into the actual
Flight, never with the reusable list.

At non-relay settle, the real Late::Run items must contain exactly one
flight. Its fence must equal the waited submission counter before any
card fetch advances that counter. Its logical submission number must
equal STARTED. The latter is important: settle can be called in the
middle of the next occurrence's preparation, and the next CPU refresh
could already have changed a shared snapshot even before it sends any
native lists. Such a case cannot spend the earlier candidate. Other
ordered line items (completion, signal, bottom-of-pipe writes) are not
GPU flights. Their ordering and handling is unchanged.

Only then are the receipts passed to card_back and hand_back, whose
B171/B173/B175 destination classification, retirement, conflict
policies, bounded raw kernel leases and legacy fallbacks remain intact.
The path adds no wait, queue send, locking order, or mode switch.
No extra admission is inferred from identical epoch numbers across
multiple flights. All combined late settlements and relay landings
retain their existing behavior; relay fetch can include later work and
would need per-range or per-output provenance tied to its actual fetch
order. A flight prepared behind another remains ineligible even if it
is the sole flight at a future settlement.

Two CPU regressions exercise the actual preparation/issue/landing
admission and selection from real Late::Run/Complete containers (with
empty GPU/list payloads). They cover different card and CPU receipts,
multiple lists in one group, multiple actual flights with identical or
unknown receipts, newer CPU preparation, mismatched fence, and rejected
preparation and issue modes. The earlier private-page regressions
exercise the landing merge itself. No native GPU or title was run.

Remaining gaps: relay and merged-flight provenance, non-private or
unknown/contended destination history, persistent kernel failures,
other existing mode exclusions, and concurrent ordinary CPU stores
after the last fresh read. Physical correctness/performance is not
claimed by this CPU-only evidence.
