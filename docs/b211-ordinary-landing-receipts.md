# B211: exact ordinary detached submission receipts

The earlier exact landing receipt was limited to strict submission.
Ordinary detached submissions now retain the same accepted native
leaf. Asynchronous publication follows the successful native signal;
the existing healthy-fence prefix check binds the exact leaf and its
deferred write marker. Synchronous publication follows the successful
native wait and CPU effects. Neither completion is inferred from
queued-job count or from an unrelated later flight.

Split submissions retain both ordered receipt trees, and serialized
submissions preserve every completed leaf in a balanced tree rather
than discarding earlier leaves. Existing strict/ordinary scheduling,
split choices, and queue-wait policy are unchanged. The existing queue
receipt handoff now receives the ordinary receipt as well.

The general last-reader proof is still incomplete. Accepted call
identity must survive capture, held calls, zero-work jobs, folding and
joining, and must bind actual native leaves or exact owned present
receipts. Only then can general reclaim replace its conservative
submission watermark. No return-after rule or native alias admission
changes here.

The CPU regressions cover exact native prefix, marker identity and
ordered composition, including missing, duplicate and pending leaves.
No new formal milestone or physical performance claim follows from
this change.
