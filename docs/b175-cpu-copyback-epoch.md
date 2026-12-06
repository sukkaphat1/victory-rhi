# B175 synchronous CPU-backed shader writeback ownership

The ordinary CPU-backed shadow is not the carded mirror. Its
`Shadow::writing` takes the historical snapshot of newly declared parts,
or queues those snapshots until `take_snapshots` before native issue.
`Host::hand_back` unions declarations and performs `find_all` followed
by ordered merges (or the serial comparison/merge), while the submission
mutex still covers the occurrence and after its native fence completed.
The snapshot is held through each merge and `copy_back_done` runs only
afterward. `changed` invalidates kept snapshots before the merge, unchanged.

B175 records a separate receipt for the actual non-carded, non-in-place
`GpuWrite` steps, bracketing the real `Shadow::writing` after the same
pending refresh flush. All CPU-backed declarations and the actual issue
and successful Signal must share an even mapping epoch. The same B174
single-native-group, no picked writes, reserved maps, section access or
separate queues restrictions apply. Earlier flights have settled before
synchronous preparation; snapshots are taken before issue at that same
epoch. Carded and CPU-backed receipts do not contaminate each other.
Only synchronous `hand_back` receives the CPU receipt. Combined late
settlement passes None, and relay has its own merge and is unchanged.

The CPU merge is deliberately not the card merge: if both the title and
GPU changed a historical byte, the CPU title's byte wins. A retired range
keeps the GPU copy as an absent title read did, without accessing the
reused address or changing the immutable historical snapshot. The first
and last differing byte bound the initial interval as in `back_piece`.
Each live subrange uses the same CPU merge policy, including live bytes
between GPU changes.

For a positively admitted committed-private range, the first read uses a
nonblocking mapping lease. Guard/descriptor publication happens only
after dropping it. A fresh classification, read and the exact kernel
writes then share another lease. The CPU copy takes the merged result
only after the write attempt, with failed runs retaining their original
GPU bytes for bounded fresh retries. Scattered writes split into smaller
dword-aligned children before writing, with at most 32 runs per lease.
Neither a completed child nor a successful neighboring run is replayed.
No materialization or user-mode fault callback occurs under a lease.

The existing materializing fallback is retained for unknown/contended
history, disabled exact/direct modes, non-private or uncommitted ranges
and persistent kernel failures; positive retirement is checked again
after its read, before changing the CPU copy. Its final unleased write
interval is still unresolved. This also does not exclude ordinary
concurrent title stores after the fresh read; the old dword write
granularity remains. Late/relay output may contain later-flight bytes
and cannot be assigned the earlier occurrence's receipt. No physical
performance or GPU correctness result is claimed.

The CPU tests use real private pages and exercise a decommit/recommit
between initial admission and publication, a conflicting later title
write, unchanged historical snapshot, live gap bytes, and scatter with
a later write to a previously completed child. No title or GPU runs.
