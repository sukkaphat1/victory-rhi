# B190 — exact strict title-queue admission

The earlier detached path checked the held queue, issued its runnable
prefix, and registered its native landing receipt in separate operations.
An overlapping Signal/Wait/Execute could observe an empty held queue in
that interval. The asynchronous path also detached recordings before
inserting its jobs into the lane. A later caller could enqueue first.

Strict execution now uses one ordered lane whether the background
submission thread is enabled or the caller drives it synchronously.
Execute and Present first reserve an exact Arc-owned slot in that lane.
They publish the actual detached jobs and owners to that slot after
capture. Signal and Wait always enter the same lane, even when they
would have been immediate before. An unpublished reservation blocks its
own queue, not another queue. All strict runs preserve their original
positions; opportunistic joins do not prepare a following strict entry.
The reservation is counted for retirement before capture begins, then
replaced by the actual job counts without a zero-obligation interval.

Concurrent capture of the same live caller recording is rejected before
either caller can alias its mutable detached storage. The claim is
installed atomically with the reservation, removed after the capture, and
does not hold a mutex across detachment. As before, the title must own
valid list objects and obey the recording/reset lifetime contract.
An unsupported simultaneous capture fails closed; it does not invent a
replay or attempt to repair concurrent Reset/Release.

The lane keeps its running ownership across folded translation and actual
host issue but drops its mutex before invoking either. A manual consumer
uses a logical ownership flag; concurrent or reentrant wakeups request
another pass and never wait for that same consumer. Strict capture
reentrancy skips its own drain and backpressure; strict present
backpressure also stops after a pass that cannot advance.
The no-late route uses the actual fence-confirmed detached occurrence
consumer, not a separate untracked immediate queue path.

After native issue, the exact landing receipt is registered before the
consumer advances. A strict queue signal can publish immediately only
after its exact predecessor receipts have landed, or it can be admitted
to the independent relay with its actual fence-signal receipt. The
existing registry used by ring pressure recovery still exposes only
real relay-accepted signal producers, never merely reserved jobs.
Subsequent strict work checks the exact signal receipt, not a matching
numeric fence value or a newer receipt. Abandonment cannot satisfy it.
The old signal registry and landing implementation was moved coherently
to host/queue_signal.rs; its existing regression names remain intact.

This is a conservative strict-path correction, not proof of complete
original submit-consumer equivalence. Strict serialization and exact
signal dependencies may reduce batching or overlap. A callback that
requires a reentrant operation on the currently running queue to finish
before the callback itself returns is not supported; the lane admits it
but cannot legally execute it out of order. Unannounced CPU memory
changes in caller-driven mode still require a later queue progress call.
General simultaneous recording/reset, arbitrary invalid queue pointers,
external synchronous consumers racing native work, complete original
packet/fix-up parity, and physical GPU execution remain unproved.
No admission constant or compatibility configuration default is enabled.
