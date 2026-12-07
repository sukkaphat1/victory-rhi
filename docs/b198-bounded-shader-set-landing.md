# B198 — exact bounded multi-range shader occurrence

## Actual source-backed admission

B195/B196 proved one explicit ordinary shadow range in a synchronous
isolated recording. Multiple original declarations of the same shadow
previously selected the legacy mutable merge, even if every declaration
had an initialized historical snapshot and a native producer.

The strict shader capture now admits one recording, one homogeneous
ordinary shadow, at most eight disjoint original declaration ranges and
at most 4096 total declared bytes. The actual pending declaration set
must equal the entire retained set; in relay mode each range must have
exactly the current occurrence's owner and there must be no extra
flight. Every range independently satisfies the existing private mapping,
single comparison piece, extent and epoch checks. Ranges are sorted
without expanding them across gaps. CPU-backed admission uses the
existing initialized historical snapshot after preparation.

Card-backed admission requires the real CardPlan to contain exactly one
non-picked entry per original declaration, of that same retained Shadow.
Coalesced, extra, missing or ambiguous entries refuse before producer
issue. The actual native CopyBufferRegion operations pack each declared
range into nonoverlapping offsets of the existing 4 KiB fetch scratch
with one list and one healthy fence for the preimage, and likewise for
the postimage. All native source and destination extents are checked
before recording; the preimage must match every historical range. A
single access pin protects the private CPU mirror while ensuring only
the pages of actual ranges, avoiding recursive read pins and avoiding
commitment of intervening gaps. No new blanket CPU or GPU mirror.

## Publication and retirement

All CPU-mapped GPU results are frozen before opening any write guards.
Carded results are frozen from the actual post-producer copy, not hash
flags. After all changed-range guards are prepared, reacquire one
mapping lease and mirror pin. Validate the complete owner, all mapping
generations, all historical/source bytes and read all changed title
intervals before the first kernel write. Apply the existing CPU-wins
or GPU-wins policy per range. Only after every checked publication
succeeds update the trimmed mirror intervals and dirty tracking,
then retire all original declarations in one copy_back_done call.
Unchanged ranges still require valid source/destination/owner proof.
If admission fails before producer issue, the existing isolated fallback
is unchanged. If admitted publication fails, the caller fails terminally;
there is no fallback replay or false group completion. A kernel write
failure during publication cannot undo earlier kernel writes, but no
mirror advancement or range retirement follows the failed attempt.

## Scope and limits

This is list-end, synchronous occurrence capture, not arbitrary
inter-dispatch snapshots or general shared asynchronous relay landing.
Mixed shadows, overlapping declarations, coalesced card plans, unknown
picked writes, section/soft/native mappings, large/cross-piece ranges,
and mixed opaque callbacks retain the original conservative path.
There are still two additional native fetch/fence boundaries for an
admitted card set, independent of the number of ranges. No performance
or native-device correctness claim; CPU fixtures exercise real private
memory publication and simulated native pre/post payloads only.
No admission flag changes, no host.rs edits, no descriptor/texture/watch
changes, no runtime or native device execution.
