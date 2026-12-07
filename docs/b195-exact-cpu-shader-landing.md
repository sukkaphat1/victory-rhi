# B195 — exact synchronous shader producer retirement

## Production dependency removed

Strict synchronous shader-write lists already settled earlier flights and
waited for their actual native fence. Unlike explicit readback/store
callbacks, however, their declared shader destinations were absent from
the pending CPU landing index. A different value-wait observer could
read the old title value while the native producer was still outstanding.
The synchronous pre-issue reservation now includes the original explicit
shader ranges, known picked-write ranges, and CPU callbacks. It binds
the exact submission number and joined pending intervals and can retire
only that occurrence after all landing effects return. A stale or
foreign completion cannot clear the reservation.

For one bounded ordinary CPU-mapped Shadow producer the optional
copyback is replaced with a checked immutable occurrence result:

* One synchronous recording, one explicit declaration of at most 4096
  bytes within one existing shadow comparison piece. No direct/placed,
  carded, window, native, section, soft-view, picked, mixed callback or
  private/reserved mapping path. No shader-heap destination.
* After the actual declaration snapshot jobs have completed, freeze
  only those initialized historical bytes. Require the exact retained
  Shadow, its sole pending declaration, current preparation number
  (and exact sole flight owner when relay accounting is active), and
  stable declaration epoch. The mapping must be committed private with
  no registered physical section spans.
* At the actual single-group native issue require the original stable
  epoch. After the native fence, while the submission mutex still
  excludes every later producer, freeze the same bounded result bytes
  from the actual mapped host buffer. Revalidate baseline, source and
  mapping after guard preparation. The existing CPU-wins conflict
  policy is preserved; only changed bytes are written via checked
  kernel access. Untouched bytes and surrounding memory are preserved.
* Update the trimmed mirror, invalidate kept historical bytes, and
  release the exact shadow range only after successful publication.
  A failure after admission is terminal: no legacy retry or successful
  strict completion. An unsupported candidate takes the original
  isolated path before native issue.

No extra GPU buffer, GPU copy command, or full CPU shadow snapshot is
allocated. Additional historical/result/merge scratch is bounded by
the 4 KiB declaration. This is an exact synchronous producer path, not
general late-relay shader capture. The default compatibility mode
continues to use the original merge path.

## Validation and limits

CPU fixtures simulate the original declaration and subsequent GPU
result in an unbacked Shadow with real Windows private title memory.
They exercise conflict preservation, wrong occurrence/epoch refusal,
remap during guard preparation, and exact range retirement. The pending
range fixture uses the actual strict wait reader and reservation functions
to reject stale observations and foreign completion.

The original mapping is identified by stable private memory history,
not a new guest resource ABI or an untracked title-resource generation.
Arbitrary shared card mirrors, unknown/picked writers, mixed intra-list
dependencies, section aliases, and asynchronous shader writes still need
their own immutable source/publication contracts. The general strict
fallback continues to have its existing compatibility limitations;
the pending reservation alone is not proof that an unadmitted optional
merge landed every byte. No milestone, admission constant, or runtime
performance claim is made.
