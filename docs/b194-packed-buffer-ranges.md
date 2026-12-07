# B194: packed heap buffer ranges

Reviewed the public GPL-3.0-or-later Victory-Hydra source at
`60d36c72792e60643b6905947444af4ea98c0c58`,
`crates/victory-gpu/src/draw.rs` (HeapRanges, BufferSweep and
heap_buffer_pass). Adapt its packed per-round partitions and
previous-span-count allocation hint to our current renderer.
The previous dense optional range array retained space for every slot
up to the highest seen buffer view, even when most slots were empty.
The packed cache uses a four-byte slot index and an active record per
buffer range. Partition refresh clears just the selected bucket,
and active traversal does not visit empty indices. The index vector
still grows with the highest active slot and retains capacity;
this is not a claim of zero sparse metadata.

Unlike the reference, the B191 native descriptor binding map remains
authoritative. Its exact shadow/range check removes rejected packed
entries, repairs swap-removed slot indices, queues the changed slots
for retry, and releases their strong owners outside the descriptor
publication lock. A separate original ring publication recheck remains
outside that lock. Picked UAV diagnostics still compare exact slot
and shadow/range. No descriptor, texture or buffer payload is duplicated.

The CPU fixture covers far-separated slots in one bucket, replacement,
swap-removal, owner release and partition/whole-cache clearing.
The prior complete round test is included in the audited suite.
Memory use depends on active density and retained allocation capacity;
actual CPU time, RAM, VRAM and FPS have not been measured. The mutable
bindless heap, once-per-frame/first-use shortcuts and arbitrary
shader-selected writes are still unproved. No admission gate changes.
