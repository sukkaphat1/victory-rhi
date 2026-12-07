# B196: direct ResourceHeap index confinement

The translated direct title ResourceHeap index previously used the
whole physical host heap limit. The title's static slots occupy only
the first count entries; dynamic renderer tables and their raw twins
share that heap and must not be reachable through an out-of-range
title index. In the opt-in `VICTORY_STATIC_HEAP_BOUNDS=1` translation,
scalar and per-lane descriptor-load leaves whose tracked root is
ResourceHeap now select the existing permanent null slot when their
index is outside the static count. Table and sampler leaves keep
their own namespaces. The selection occurs before descriptor joins
or raw-twin addressing, rather than clamping an already mixed index.

The additional root constant comes from the recording's retained
actual view heap wrapper and uses its fitted host static count
(not a larger title count). Guarded draws refuse missing heaps,
uninitialized null contents or incompatible primary/raw layout
before native binding. Primary and raw-twin slot writes are checked
against the actual allocatable extent, excluding the permanent
null and its twin. The translator source/environment/host-limit
fingerprint distinguishes the opt-in translation. Existing native
root-signature construction remains authoritative for root capacity.

CPU lowering fixtures exercise actual fetched and picked direct
resource leaves, compare their translated user-data and bytecode
against unchanged table/legacy paths, and invoke the installed CPU
DXIL validator when available. Geometry fixtures cover the capped
layout, overflow, padding, and primary/twin bounds.

This is a bounded namespace prerequisite, not sparse admission.
Existing null descriptors are a 2D SRV and (where available) a raw
buffer SRV; they are not type-correct universal nulls for every
shader operation. The flag remains off by default. Arbitrary typed,
CBV and UAV out-of-range behavior, mixed table offsets, mutable
static descriptors, command-position state and physical validation
remain unresolved. No admission gate is opened; there is no measured
performance claim.
