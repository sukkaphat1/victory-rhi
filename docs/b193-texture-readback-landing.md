# B193 — exact strict texture readback landing

The strict Host path already serializes recordings with CPU readbacks, but
`texback::land` silently skipped invalidated destination tickets, failed Map
or tiling, and the legacy final copy did not report whether all bytes landed.
The subsequent Host callback and logical completion could therefore succeed
without the promised texture result.

For a wanted texture in strict mode, the actual recording now retains the
explicit title Resource and native HostTexture, and captures the original
destination ticket, even mapping epoch and generation-qualified section
spans under a mapping lease. Unsupported backing or failed recording is
terminal before the consumer can submit. The actual Host submission
rechecks the recorded destination before CPU preparation. The ordinary compatibility mode
still permits its original optional readback behavior.

After the isolated occurrence's fence, the existing bounded scratch buffer
is reused to read the original allocation, tile the native readback and
publish the whole extent with a checked kernel write. The guard acquisition
can change mappings; both before and after it, validate ticket, journal,
committed backing and physical section identity. Hold the mapping and ticket
leases through read/modify/write, preserving uncovered padding. A failed
transform, incomplete write or uncertain destination returns failure to
the common Host readback callback before its strict completion publication.
No fallback to a raw address follows an exact receipt failure.

The CPU fixtures exercise the actual landing transaction using a committed
private allocation: successful partial tiling preserves padding, failed
transformation leaves the destination unchanged, and a decommit/recommit
during guard publication never receives the old payload. A real mapped
section verifies that the same accessible address with a different
registered section generation cannot authorize landing.

This supports the selected texture kinds' existing list-end readback
occurrence. It does not add arbitrary per-command shader snapshots, prove
unknown shader-selected resources, support multi-flight immutable relay
fetches, or establish command-position bytes for the compatibility route.
No gate or original milestone acceptance changes.
