# B204: exact disjoint raw-copy ordering for late texture captures

The prior strict preparation rejects any later raw copy, even when
the immutable texture source and destination occupy distinct physical
bytes of the same exact ring publication. The existing mapping
preflight still checks every recorded receipt. The reverse deferred
step walk now permits a later Copy or CommittedCopy only if its
destination and the late source have positive same-publication,
same-section receipts with exact lengths and disjoint physical and
virtual extents. The copy itself retains its independent checked
source/destination execution contract.

Metadata is bounded to 32 later raw destinations on the stack. A
missing, ordinary/non-ring, mismatched or overlapping receipt, excess
destinations, arbitrary Run, or Placed operation retains the original
conservative refusal. No private texture payload is added and no
arbitrary command-position capture is claimed.

The CPU fixture exercises the actual deferred-step admission with
synthetic physical receipt metadata, including a different virtual
alias of overlapping bytes, publication/section changes, missing
receipts, opaque work and bound exhaustion. No hard gates change.
