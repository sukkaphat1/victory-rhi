# B202: exact active-popped pool progress

Source map §12.2/12.3 and the existing submit receive transaction
establish single-consumer ownership: the READY claim and unadvanced
head protect the record, while separate packet credits retain the
range until all callbacks finish. The consumer already validates
the packets with FIFO unlocked and rechecks them on reacquisition.

During that same protected interval, with FIFO unlocked and before
any execute or return callback, optionally capture an exact linked
pool target for each supported allocator class already exhausted at
capture, avoiding a ring walk on ordinary non-pressure submissions. Only an admitted
ordinary fenced range can supply the native token. The existing
sole-closed-list epoch proof ties a unique actual list to the
current native slot, pool generation, node/backing and ledger
revision. Capture the actual submitted fence identity as well and
refuse a rebound fence table or removed-device sentinel. The allocator class is from the slot stamp, not the queue
token. Missing proof or a contended ring/ledger/epoch lock is
optional refusal, never a new dequeue failure.

Publish the captured targets in the existing ACTIVE receipt under
the FIFO mutex before HEAD/COUNT/FREE; withdraw them at its original
boundary before packet credit. A pressure reader uses the existing
checked nonblocking FIFO acquisition and initialized wake leaf,
then ACTIVE try-lock. It cannot race mandatory publication with
an outside-FIFO receipt reader. Release both before acquiring the
ring lock; capture and observation never keep a new lock across a
native callback.

Only when the prior independently landing scan finds no ticket and
no successful new drain exists may a current ACTIVE snapshot open
additional bounded observations. Revalidate the exact linked node,
token, backing/revision, live current unretired slot and host epoch.
Pending means only resnapshot, never completion; no wait for the
consumer, translator, queued work or callback. An actual independent
allocator landing receipt plus passed/admitted ordinary fence, or
ready allocator plus actual fence landing receipt, can use the
existing bounded waits. A ready observation still needs real
retirement and a published free head. No raw list address is followed
after callbacks. A local snapshot may outlive ACTIVE withdrawal only
as the exact original pool/epoch observation, not as packet ownership.

The same deadline, at most eight observations and two actual waits,
and caller readiness checks remain. Unchanged ordinary landing and
successful-drain paths retain their prior admission. No general
all-busy scheduler proof, forced closure, new grant or gate.
CPU fixtures cover the actual predequeue capture point, optional
refusal and ordinary range restriction, and the actual bounded
recovery control path with independent tickets and stale refusal.
