# B178 texture readback to command-position raw section constants

The existing native texture-to-buffer path in list.rs validates the
source footprint and exact destination buffer extent, prepares the
source texture, and calls HostList::place_native_readback. This emits
either a direct CopyTextureRegion or a scratch texture copy followed
by exact CopyBufferRegion rows. The existing completion barriers and
GpuWrite declarations order the result before later commands.

An address-only CBV with no live Resource key can already use an
emitted canonical section buffer-copy producer through
raw_section_constant. Before B178, native texture readback did not
register such a producer, even though the GPU had actually written
those bytes. Consequently a later raw constant on an otherwise
admitted canonical alias could not use this command-position path.

B178 retains the exact destination Resource with the same
pin_copy_endpoint/ConstantOwner contract used by native buffer
copies, before recording either native copy route. Both routes call
finish_native_readback only after the actual commands and completion
barriers. This publishes GpuWrite declarations and, for ordered
section destinations only, the corresponding raw producer keys.
The declarations retain the exact Shadow; the Resource reference
survives through the recording's existing ownership lifetime.
No extra CPU snapshot, GPU copy, queue wait or command-list cut is
introduced for the producer. The later raw constant uses the existing
native_constant_view path, including alignment handling.

The production readback_producer_ranges iterator coalesces only
adjacent destination rows from the checked NativeReadbackRows plan.
It cannot certify untouched columns, row padding, skipped rows or
slice gaps. A dense readback may now be represented by one extent
instead of overflowing the bounded raw producer union. The existing
consumer still requires the matching physical section, canonical COM
buffer identity, emitted declaration key and full requested byte
coverage, and retains the existing submission mapping validation.
An unknown native generation, changed mapping, noncanonical alias,
partial coverage, or unsupported constant extent still cannot use
the new raw producer path.

CPU tests exercise the actual footprint planner and producer range
iterator with partial volume regions and dense/padded rows, then use
the existing emitted-key and physical union checks to verify precise
subranges, reject a different buffer, and reject coverage gaps.
No native GPU execution is performed. The initial test compilation
found private footprint fields; a test-only constructor allows the
fixture to construct real plans without changing production layout.

Remaining: arbitrary raw CPU steps dependent on same-list GPU work,
unproven shader-only producers, ordinary mirrors of canonical bytes,
and relay/multi-flight output provenance are not solved by this
command-position extension. Physical behavior/performance remain
unverified.
