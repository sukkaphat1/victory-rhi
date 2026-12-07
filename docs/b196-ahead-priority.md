# B196 ordinary ahead upload priority

The optional ordinary COPY worker previously selected its entire batch in FIFO
order, regardless of whether a job was speculative, due for descriptor
publication, or blocking an ordinary list's admission. A late consumer could
wait for unrelated predictive detiling and COPY work.

The existing exact native-serial job now carries monotonic priority. A due
descriptor lookup promotes the already registered job instead of duplicating
its source work; an ordinary admission wait promotes the same copy to the
highest priority. Registration wakes a waiter that arrived before staging and
job registration completed. Priority observations do not acquire the queue
mutex while holding the job registry mutex.

The worker selects the highest observed priority at dequeue, retains FIFO
order among equal priorities, and stops adding lower-priority jobs to a
demanded batch. The source-byte target remains 16 MiB (a single oversized
texture is admitted alone), with the existing 64-job limit and retained
storage cap. Promotions observed after a worker has already selected its
work cannot preempt that work. A higher priority arriving during selection
can be included but does not reorder previously selected owners.

Source validation, cache publication, callbacks, ordinary refusal/recovery,
fence retirement, quarantine and all admission constants are unchanged.
Pure prediction can wait under sustained ordinary demand; actual GPU queue
overlap, timing and starvation behavior require physical validation.

The public Hydra reference at
`60d36c72792e60643b6905947444af4ea98c0c58` also uses FIFO selection in
`crates/victory-gpu/src/texture/ahead.rs`. This change uses the existing
Victory job registry and independent COPY worker rather than introducing
another native path.
