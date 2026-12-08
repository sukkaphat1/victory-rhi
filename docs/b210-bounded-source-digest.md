# B210: bounded selected-source digest scratch

Selected mip source verification and eviction proof previously allocated
scratch for the largest canonical source block in a requested range.
These consumers only need the existing digest, not an upload snapshot.
New scratch requests are now bounded to 1 MiB, reused for each block.
Small blocks retain their single-read path; larger blocks preserve the
original whole-block qualification and read successive aligned chunks
under the same mapping/producer receipt. Failure of any chunk refuses
the proof. The final source-current and judgement checks are unchanged.

The digest retains its four lanes, constants, exact 64-byte step order,
original total length, and unconditional padded final step. Golden
outputs from the previous algorithm and equality/refusal tests cover
empty, partial, exact-multiple and multi-chunk data. Packed-tail and
selected-slice lineage remains unchanged. The actual upload capture
still owns all bytes it needs for detiling; no payload is removed from
an accepted transfer.

The bound reduces requested peak scratch for large selected source
verification, not the size of an already retained thread-local buffer.
Large blocks incur additional kernel reads and alias qualification.
No measured frame-time, memory-residency or GPU result is claimed.
No admission gate or milestone acceptance changes.
