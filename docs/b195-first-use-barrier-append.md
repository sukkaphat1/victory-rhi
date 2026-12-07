# B195: callback-free first-use graphics barriers

B194 resolved a supported sealed A-chain state cell in Rust but still
called the native graphics emitter before writing that state. B195
uses the existing tracker model's actual barrier-array writer in that
production path. It does not add a barrier submission API.

The new path is scoped to the same admitted B194 default graphics
context, while the independent tracker layer is off. At installation it
inherits B194's existing native-dependency checks and checks the
already documented sync, access, range, layout and barrier-append entry
bytes. Separately requested sync/access/range/buffer-append hooks or
their shadow-all observation keep the original emitter. No existing
switch defaults or hard admission gates change.

The accepted emission is an equal-state no-op (except UAV state 5),
a buffer's full selection, a single-subresource whole texture, or the
exact narrowed single-mip/slice texture range from the B194 state leaf.
For a documented dual-plane format the ordinary tracker model's
shared plane values decide whether there is one pass or two. Before
writing either pass, the replacement validates the original recording
object's group count, exact contiguous coverage of each pending
texture/buffer array, destination group and record span, and remaining
capacity for every pass. Opaque global groups, nonresident memory,
invalid resource/shape and alias exits are refused. The original
emitter is called before any replacement write on refusal.

The admitted append calls the same tracker_model::emit_texture path
as the independent tracker layer. It writes the same resource, sync,
access, layout, range, plane and flag bytes, extends the selected group
or creates a fresh one, publishes the record/group counts after each
filled record and sets the pending bit without changing unrelated
flags or padding. The existing recording-thread ownership contract
is required; no new concurrent writer or allocation is admitted.
There is no heap allocation or native callback in the successful
append. If an unexpected callback is reached, fail closed instead of
replaying after mutation.

The entire transition falls back before writing if it would require a
flush (including a split with room for only the first plane), leaving
the native scheduler/pressure path intact. B194's state write after
emission and mode-2 B publication order is unchanged.

CPU fixtures compare the full live context byte-for-byte with the
existing model, including untouched bytes, for fresh and extended
buffer/texture groups and coalesced/split planes. Boundary and refusal
fixtures verify that overflow, invalid coverage, opaque globals,
unsupported alias/shape and null resource do not mutate the context.
No native executable or GPU comparison is performed.

Remaining original acceptance dependency: overflow/lazy list
initialization and scheduler pressure/retirement remain native;
mode-2 chain B still calls the native allocator/publication entry;
alias transitions and unsupported states retain the original tracker.
Actual command-position barrier consumption, fix-up close and
descriptor/state equivalence remain unvalidated on the GPU. The
checked full-group scan adds CPU work; no measured performance gain,
coverage rate or milestone closure is claimed.
