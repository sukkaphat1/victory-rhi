# B193: graphics tracker resolver occurrence ownership

The B192 packet consumer checks the exact submitted list/owner/class/serial
occurrence. Before that boundary, the graphics close dispatcher calls the
first-use resolver (A), which can recursively close a fix-up packet, then
acquires credit, attaches retirement ownership, enqueues, and publishes
the final-state chain (B). Previously its preflight did not prove that
the A/B nodes belonged to the packet's sealed recording section.

The replacement graphics dispatcher now admits tracked roots only after
identifying the actual arena backing, root token and sealed circular
extent using the existing retirement geometry. Packet occurrences retain
their original list/cache/return owner, kind/flags, source serial, chain
heads, retirement owner/argument and next link. Each A/B node must fit
entirely in that same section using its respective packed layout and
the live texture record's exact ID, address and subresource count.
Overlapping, shared, cyclic, foreign and truncated extents are refused.
No payload is cloned, and the ring's actual assigned submission serial
and B192 consumer checks remain authoritative.

The dispatcher checks the occurrence around the original resolve,
pressure, credit, attachment and publication operations. When the Rust
A/B resolver hooks are installed, their live walks also check each node
before and after its original child, and verify the admitted end. A
thread-local scoped cursor restores the parent occurrence after a
recursive fix-up dispatch. Original next-link read ordering is retained.
The original dispatcher is available only on preflight refusal, before
dispatch mutation; independently installed A/B and publication leaves
respect that native fallback scope. A contradiction after admission is
terminal, never a replay, skipped publication or synthetic release.

This covers the replacement graphics dispatcher with tracked chains.
Roots without A/B nodes retain their existing path; alternate queue
class dispatch does not use these chains. Original resolver leaves remain
available when their own local preflight cannot replace them; native
callbacks still own their synchronization and record lifetime. Identity
checks do not create lifetime ownership against arbitrary concurrent
mutation, and native resolver internals are not instrumented if their
hooks are disabled. CPU fixtures cover direct/wrapped extents, distinct
A/B layouts, reused record IDs, packet/root rebinding, invalid topology,
nested cursor restoration and post-enqueue refusal. No GPU/title execution,
performance result, hard admission gate change or original milestone
closure is claimed.
