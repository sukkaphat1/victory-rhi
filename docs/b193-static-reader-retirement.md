# B193: actual sparse reader retirement

PrivateSubmissionReads already captures an exact group of descriptor
pins and mapped tile unions, an actual host DIRECT queue and its fence,
and the accepted issue/Signal occurrence. B192 hardened the private
transfer side, but the consuming reader's landing, unexpected Drop
and quarantine collector still observed the host fence independently
without verifying device health or monotonicity.

The retained native reader owner now also retains the exact checked
device and a common monotonic observation, used at issue, native
landing, unexpected Drop and subsequent quarantine polling. Unlike a
private one-shot transfer fence, the host fence can advance beyond an
accepted reader target. Such a value is useful only for the already
accepted exact occurrence, on the same retained healthy device and
fence. Device removal, sentinel values and regression permanently
invalidate this observation. An invalid or unconfirmed outstanding
reader keeps its physical exclusions and native owners; an already
landed occurrence or never-issued recording needs no further wait.

No additional texture or buffer payload is retained beyond the existing
reader ownership contract. The extra health query and mutex cost is
unmeasured. No native admission gates change. A device-loss teardown
or independently proven failed-issue drain remains outside this proof.
The complete original retirement milestone and physical GPU validation
are still open.
