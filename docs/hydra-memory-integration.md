# Hydra memory integration

The objective is to combine the existing replacement renderer and virtual
texture residency system with compatible Hydra memory improvements, without
changing the original title files or sacrificing graphical accuracy.

Reference: [VIctory-Hydra Stage 18, commit 60d36c7](https://github.com/ToLIManl/VIctory-Hydra/tree/60d36c72792e60643b6905947444af4ea98c0c58).
Its root LICENSE is GPLv3 and its workspace declares GPL-3.0-or-later.
That is a starting point for compatibility review, not a blanket audit of
individual contributions, dependencies, or redistributed SDKs. The
implementation below is an independent adaptation, not a wholesale merge.

## Integrated experimental change

`VICTORY_HYDRA_WINDOW_RECLAIM=1` opts into earlier retirement of unused
duplicate card-buffer windows through the existing `shadow::let_go_idle`
path. The default remains off. With known DXGI budget and elevated pressure,
the candidate age is 20 seconds (and the original four-frame minimum); on
cards with a budget no larger than 12 GiB the earlier threshold is 75%
usage, and larger cards use the existing renderer room line. A stricter
ordinary RAM retention policy is never lengthened. At most 128 MiB of
additional logical window bytes are scheduled per sweep.

Only an independent duplicate loose window with no declared shader writes,
unknown-store retention, unsized use, dirty or sent ranges, readback or
pending work, and exclusive current CPU and GPU backing ownership is
eligible. Lock contention refuses the earlier path. Retirement follows the
existing lifetime mechanism rather than directly freeing a live allocation.
Original title backing remains available for reconstruction. Scheduled
retirement bytes are not proof of physically returned RAM or VRAM.

CPU tests cover the policy at 8, 12, 16 and 24 GiB budgets, unknown budgets,
ordinary retention preservation, and exclusion decisions. Physical behavior,
including older driver/device-loss risks from shorter window retention,
remains unvalidated. Do not enable by default or claim Hydra's reported
memory savings from this change.

## Other Hydra techniques: compatibility status

| Reference area | Current renderer integration decision |
| --- | --- |
| Read-only sparse CPU mirrors in `shadow.rs`, upload/send lifetime | High-priority candidate. Existing `Card::staging` is a persistently mapped D3D12 resource, not a private VirtualAlloc region. Decommit is invalid on that existing mapping. First establish explicit backing ownership, fallible recommit, source validity, and immutable fence-retained upload data for every consumer. Preserve full CPU mirrors for write/readback, unknown-store and unsupported paths. |
| Discarding title texture pages | Withheld. The current virtual texture system requires exact live source bytes for later mip restoration and ordinary fallback. No discard of authoritative source pages until a separately proven lossless recovery contract exists. |
| Mapped-view overflow and in-place buffers | Reconcile with existing native title ownership, section mapping, alias and reference rules. No default admission changes. |
| Title-only memory accounting | Verify commit coverage and alias accounting independently; preserve real DXGI and host commit budgeting, and distinguish the guest's accounting from the renderer's physical budget. |
| Remap history expansion | Hydra's sequence-based history is not the current renderer's drain-and-coalesce queue. Preserve the descriptor replacement contracts and investigate overflow correctness before adapting capacity. |
| Storage/cache/decode and optional rendering settings | Review separately after the mandatory residency lifecycle is ready. Avoid proprietary dependencies and do not use image quality changes or frame generation as substitutes for native performance. |

## Validation and integration

The main renderer milestones, virtual residency feature and memory
improvements must reconcile against the latest validated renderer branch.
Keep unsupported paths ordinary, preserve source bytes, and leave the
existing three virtual texture admission gates closed. CPU tests and
compilation are prerequisites, not substitutes for real GPU validation.
Compare identical scenes, settings and native frame rates with the
experimental policies disabled and enabled; record memory usage, upload
bandwidth, frame-time tails, visual correctness and device failures. No
physical comparison has been performed for this change.

B95 also adds a separate opt-in VICTORY_SEND_RECLAIM=1 policy to the existing immutable submission upload path. If a rounded snapshot allocation fails, release only completed pooled send snapshots outside their mutex and retry once at the exact requested size; an exhausted retry uses the existing fallback. In-flight snapshots and authoritative title source remain untouched. Logical retired bytes do not establish actual released RAM. This is not active mirror decommit; active Card staging remains a persistent D3D12 resource and is required by direct-copy, diagnostics and readback consumers. CPU-only mock allocation regression covers successful first allocation, disabled recovery, exact retry, failure and overflow. Hardware validation remains necessary before enabling the policy by default.

B97 remap history adapts the compatible design in the pinned Hydra Stage18 source (60d36c72792e60643b6905947444af4ea98c0c58, root GPLv3 license). The previous local drain-and-clear queue could lose notifications across descriptor heaps or on overflow. A separate opt-in VICTORY_HYDRA_REMAP_HISTORY=1 journal holds at most 262144 events (24-byte logical entries); each view heap independently captures and acknowledges a sequence after scheduling its own affected slots. Only a bounded eight-entry unpublished tail is coalesced, including interleaved producers. Overflow, sequence exhaustion or journal snapshot allocation refusal requests a conservative rescan of that heap's existing placed slots rather than trusting stale data. No new source discard, mapping mutation, descriptor replacement or private sparse admission. Existing tabled-view and texture queue rules stay in force; page-write and short-read queues are unchanged. Four CPU tests cover independent readers, interleaved coalescing, overflow and full placed-slot recovery. Runtime remap throughput, RAM cost, and visual correctness remain to be measured; this policy stays off by default.

B98 removes active redundant detiled upload mirrors for exact completed strict ordinary worker/recovered texture identities (opt-in VICTORY_HYDRA_STRICT_MIRRORLESS=1). Completed worker publication caches immutable geometry, serial and title/heap ownership instead of retaining its mapped upload allocation. New completed strict cache entries may likewise be geometry only, limited to 64 MiB source and native footprint; pending workers, nonstrict and mandatory sole-native ordinary recovery stay on their existing paths. Each later strict prelude validates exact current copy and source, captures the source once, compares its full digest with prior native proof, and detiles changed data directly into the existing list-owned immutable upload range. Partial source follows existing zero-fill policy and cannot prove reuse. No title bytes are decommitted; source, mapping and immutable upload lifetime proofs remain. Failed assembly refuses the submission. This does not remove active general Card CPU mirrors. Logical avoided mirror spans and prepared bytes are not physical savings or completed transfer traffic. Benchmark diagnostics now independently report OS process commit and working set with validity, DXGI local/nonlocal usage, logical staging/mirrorless spans and pool block capacity; never sum these overlapping domains. Two old indirect tests had inconsistent fixtures under default REST=0: 65535*16 groups left 2048 budget after two jobs, and three executions sharing a 2^26 cost job exceed 2^27 and charge zero. Fixtures corrected with exact portable 32768*32 groups and explicit no-charge policy. Production shader budget semantics unchanged. CPU models passed; actual WARP reruns remain unauthorized.

## B99: private CPU backing and immutable sends

Opt-in VICTORY_HYDRA_PRIVATE_CARD_CPU=1 replaces the persistent GPU-visible CPU-side buffer of qualifying independently allocated local card buffers and loose windows (at least 64 KiB, below 1 GiB, fresh OS commit headroom preserving 1 GiB). It requires immutable submission sends and excludes the GPU upload checker. Allocation refusal retains the existing mapped path; the local allocation charge is returned if private backing cannot be allocated. Placed/native buffers, BAR mappings, shared destinations and raw-address arenas retain their previous paths.

Private backing is fully committed, zero-initialized Windows memory owned by the shadow. Dirty byte runs produce immutable fence-retained uploads, with an exact copy-only fallback if normal scatter snapshot allocation fails. That fallback is capped at 32768 ranges, checks real commit headroom, and is released after completion rather than cached. If neither path prepares the required upload, refuse the submission rather than silently read stale bytes. Historical CPU baseline remains intact for GPU writeback. This is ownership separation, not general page decommit or proof of a physical RAM reduction. Selective private page release still requires lossless historical baseline preservation and access/lifetime coverage for all CPU readers and writers.

Diagnostic private_card_cpu_commit_bytes tracks page-rounded live private allocations. It overlaps process commit and must not be added to it; it is distinct from DXGI shared usage. CPU checks cover admission, private allocation/release and exact dirty range layout. Physical execution is untested.

## B100: demand-committed private baselines

The additional default-off VICTORY_HYDRA_DEMAND_CPU_COMMIT=1 policy
requires private CPU backing. It reserves the mirror's virtual address
range without initially committing every page. Refresh, snapshot sends,
declared shader writes, diagnostic reads, explicit CPU copies and GPU
writeback commit their exact covered pages before CPU access. The
allocation-relative page ledger coalesces adjacent missing pages and
records only successful Windows commitments. Concurrent callers cannot
double-charge a page; earlier committed bytes are never reset or discarded.
Fully committed mirrors bypass the ledger lock. Existing eager backing
and mapped fallback remain available. A required commitment failure is
explicitly fatal rather than publishing stale bytes; this is not a
guarantee of progress under OS commit exhaustion.

private_card_cpu_reserved_bytes measures the live reserved virtual
address span, while private_card_cpu_commit_bytes measures the page-rounded
actual commitments within that span. Reservation is not physical memory,
and neither counter is additive with process or DXGI accounting. The CPU
regression covers page-boundary and bitmap-boundary accesses, overlap,
repeated commitment, bounds, retained historical contents and release.
Previously committed pages are not reclaimed by this policy. No hardware
tests or measured memory savings have been performed.

## B101: lossless cold private-page reclamation

The separate default-off VICTORY_HYDRA_COLD_CPU_RECLAIM=1 policy requires
private CPU backing and demand commitment. It reclaims a committed page
only if every aligned 32-bit word is exactly equal, preserving the word
and a presence marker in preallocated per-page metadata. Arbitrary
nonuniform bytes stay committed. Recommit restores the entire historical
pattern before exposing any pointer, without reading or changing guest
texture data. CPU access guards cover refresh, diagnostics, dirty sends
through their joined workers, and card writeback. The reclamation sweep
uses nonblocking exclusive guards; known shader-write, pending-write and
unknown-store owners are excluded from new reclamation.

The pressure-only sweep visits at most 64 registry entries, scans at
most 32 MiB and decommits at most 16 MiB per sweep; per-owner work is
limited to 1024 scanned and 128 released pages, with rotating cursors.
A five-second CPU-access idle threshold avoids immediate cycling. The
benchmark reports live reserved and committed bytes, logical metadata
capacity, and separate cumulative successful decommit/recommit bytes.
The counters do not claim a physical working-set or DXGI reduction.
The CPU regression verifies real Windows page state via VirtualQuery,
exact nonzero and zero reconstruction, preservation of a nonuniform
page, access-pin exclusion and lifetime accounting. General nonuniform
baseline elimination and guaranteed recovery from OS commit exhaustion
remain unresolved. The experimental policy is not hardware validated.

## B103: pressure-aware completed send storage

The optional VICTORY_HYDRA_SEND_PRESSURE=1 policy reduces the completed
immutable-send cache limit using fresh OS headroom and the existing
once-per-second DXGI budget sample. The original 256 MiB GPU-upload or
768 MiB ordinary-upload limits remain upper bounds. The cap falls to at
most 64 MiB under host pressure and zero below 1.5 GiB host headroom;
known relevant adapter segment headroom also limits retention.
Only completed cached owners are trimmed; live submissions and their
immutable bytes remain retained. Resource release happens outside the
cache mutex. The required copy-only recovery attempts best-fit completed
storage before any new allocation, and under the opt-in pressure policy
can release other completed storage before a fresh exact allocation.
Failure remains explicit if required storage cannot be obtained.

Benchmark logical_send_live_bytes includes logical_send_spare_bytes;
send_spare_limit_bytes is a policy cap, not an allocation or a guarantee
of headroom. Underlying native pooled blocks and DXGI/process usage are
separate accounting domains. This change does not assert physical
memory savings or GPU throughput without matched hardware runs.

## B105: bounded lossless nonuniform page backing

The optional VICTORY_HYDRA_COLD_CPU_RUNS=1 extends cold private-page
reclamation to nonuniform pages that can be represented by at most 128
exact aligned word runs (at most 1 KiB payload per 4 KiB page).
Uniform pages keep the existing inline representation. Encoding is
fallible and completed before Windows decommit; uncompressible pages,
allocation refusal, or a failed decommit leave the original page intact.
Each encoded entry belongs to the exact allocation and page, with
bounded per-owner records (4096) and a global 32 MiB live charge for
payload capacity plus record sizes. Vector capacity is reported separately
as metadata; it is not a physical memory measurement. Restore requires
no new encoding allocation and recreates all historical words before
any CPU access. Destruction drops the exact owned backing.

After a real required commitment refusal, the CPU access path attempts
one bounded cold sweep, with nonblocking registry, pending-write and
exclusive access checks. Retry only if at least one OS page was actually
decommitted; no optimistic success or unbounded retry. The requesting
mirror remains pinned, and other owners with live access are excluded.
Failure still refuses the required access rather than losing historical
bytes. The new compressed payload capacity counter is separate from
committed private pages and metadata; all overlap process-level accounting.
This independently implements lossless history preservation rather than
Hydra's read-only whole-mirror discard, which cannot be assumed safe for
unknown-write or recoverable source consumers. Runtime savings remain
unmeasured.

B109 optional VICTORY_HYDRA_CAPTURE_TRIM=1 releases oversized idle
thread-local transient capture storage during host pressure or a bounded
required recovery sweep. A live borrowed source is never trimmed.
Retain capacity during consecutive large captures, but release a large
high-water mark after a small capture or at a pressure-idle worker
boundary. Logical capture capacity includes live retained scratch
allocations, not physical committed pages or resident working set;
it is reported independently of GPU staging and private mirror backing.
A removed scratch owner is not an OS headroom guarantee.

B115 extends the existing default-off cold run backing with exact
page-local multiword references. A fixed-size stack table selects one
candidate earlier sequence, compares every word exactly, and encodes
only within the existing 128-record/1 KiB payload cap. Hash collisions
can lose compression opportunities but cannot substitute data. Restore
validates the full record shape before writing the newly committed page,
and needs no new allocation or title source read. Uncompressible pages
remain committed. This is an independent lossless adaptation of the
memory objective, not Hydra's whole-mirror discard; retained historical
CPU bytes still support comparison and later writeback.

## B116: guest-owned memory accounting

The default-off VICTORY_HYDRA_TITLE_MEMORY_ACCOUNTING=1 policy records
the owned physical-page sections through their final Section lifetime.
Successful first page commitments are counted once even if several
views map or write the same section; eagerly committed Wine sections
are charged once at creation. Private XMem allocations are tracked by
their allocation base and extent, with bounded VirtualQuery sampling
of actual committed subregions. Repeated commit requests, protection
splits and partial decommits do not create duplicate charges. Only a
successful full release removes the tracked allocation identity.
The default XMem heap allocator's logical layout sizes are counted
separately; low-address virtual allocations and custom allocator
suballocations are not added again.

The diagnostic sample is a tracked subtotal, not a complete title
working set or a physical residency measurement. Invalid extents,
ledger capacity/refusal or unavailable samples are reported explicitly.
The guest's original XMemGetWorkingSetStatistics values remain unchanged:
untracked native heap/virtual APIs, exact bandwidth-class semantics,
and the actual title's allocation/alias coverage still require proof.
Host commit, process memory and DXGI budgets remain independent.
The pinned Hydra GPLv3 reference reports a clamped title-only subtotal;
this adaptation deliberately does not silently replace the title's
budget with an incomplete or inferred measurement.

B121 snapshots the tracked private, section and default heap ledgers
at one accounting boundary. A busy or invalid ledger makes the sample
unavailable. A commit into an existing address changes the sampled
commitment of a known private reservation but cannot add ownership of
an untracked reservation. Section totals still describe recorded
successful commitments, and process/DXGI sampling remains independent.

B124 includes private reservations made through the native VirtualAlloc
import when the guest accounting policy is explicitly enabled.
XMemVirtualAlloc also accounts for a placeholder only when Windows
successfully replaces it with private backing. Returning a full or partial
range to a placeholder removes that range's charge after the OS confirms
success and the ledger verifies the surviving allocation identities.
The wrappers preserve the native last-error result. Native
allocations outside the covered imports still require separate evidence.

B129 reports live issued 64 KiB guest physical page numbers from the
authoritative page table, separately from section backing capacity and
commitment. Freeing numbers does not imply that a section's backing
has been released: aliases or other remaining owners can retain it.
The count is not added to the tracked subtotal and does not change
guest-visible working-set statistics.

B137 batches adjacent uniform cold CPU mirror pages into contiguous
decommit ranges of up to 128 pages under the existing exclusive
access and ledger locks. Each page retains its exact distinct
historical pattern, including zero. A refused range leaves all
metadata and charges intact. Scan and release allowances, holes and
reservation boundaries remain respected; nonuniform encoded pages
retain their existing individual path. This is an independent
optimization of our source-preserving mirror design, not Hydra's
authoritative title-page discard. Actual runtime syscall and RAM
improvements still require matched validation.

B139 extends the opt-in guest accounting import path to Win32 HeapCreate,
HeapAlloc, HeapReAlloc, HeapFree and HeapDestroy (including the heap API
set). The native allocator remains authoritative. Observed block sizes
are requested logical bytes, not actual native heap commitment. The
ledger follows heap generations, removes a retiring identity before the
native operation can recycle its address, and restores failed operations.
No ledger mutex spans a native heap call. Last-error state is preserved.
Busy, contradictory, exceptional or exhausted bookkeeping refuses a
sample without changing the native operation's result.

The benchmark reports these observed bytes, blocks, created heaps and
successful operations on unknown blocks separately from the existing
guest backing subtotal. Neither the default budget report nor dynamic
pressure decisions consume this partial measurement. Direct Rtl/CRT
allocation paths, external heap mutations and native heap commitment
remain unproved. Exception-generating calls and heap lifetimes require
runtime compatibility validation. This is an independent adaptation
of the guest ownership approach, not a copy of Hydra's budget policy.

B140 adds direct native Windows RtlCreateHeap, RtlAllocateHeap,
RtlReAllocateHeap, RtlFreeHeap and RtlDestroyHeap imports to the same
Win32 heap ledger. The native Windows 8+ free result is a 32-bit LOGICAL,
and destroy returns NULL on success. The wrappers preserve the native
return and Win32 last-error value. A separate UCRT ledger covers
malloc/calloc/realloc/recalloc/expand/free and the aligned/offset
allocation, reallocation, recallocation and free family. It resolves
the actual System32 UCRT provider before advertising overrides and
preserves its errno and DOS error state. NULL frees do not count;
ordinary realloc(p,0) retires the old request. Ambiguous aligned
zero-resize or invalid parameters invalidate the sample rather than
guessing that the old allocation was freed.

The CRT may allocate within a native heap, so its observed logical
requests must not be added to native heap logical bytes or to guest
backing commitment. The parser keeps all three domains independent.
Windows-host direct Rtl and UCRT hooks remain opt-in, with Wine retaining
its original import resolution. Calls internal to an unwrapped library,
static CRTs, direct native virtual allocation and heap commitment remain
coverage gaps. Guest budget reporting and native sparse admission are
unchanged. The current Hydra source's sum of physical, virtual and
default XMem heap bytes does not establish these missing identities.

B145 adds an optional native `NtAllocateVirtualMemoryEx` provider to the
same guarded in/out-pointer transaction and private reservation ledger as
the B144 NT and Win32 virtual allocation paths. The extended parameters
are passed through untouched, with native status, thread error values and
successful kernel-rounded outputs retained. LocalAlloc/ReAlloc/Free,
GlobalAlloc/ReAlloc/Free and CoTaskMemAlloc/Realloc/Free use three separate
logical-request ledgers: movable handles remain handles, flag-only resize
preserves known size, discarded movable storage retains its handle, COM
zero-size reallocation retires the old pointer, and failed mutations
retain the old identity. These overrides remain opt-in and do not affect
Wine. Their native Windows entrypoints and contracts are verified by CPU
tests; retained textual evidence does not establish the title's actual
import or call coverage for the newly added APIs.

The benchmark now separates tracked backing commitment (the checked sum
of unique section commitment and observed private virtual commitment)
from the existing mixed logical subtotal. The new logical allocation
domains are reported independently and never added to that backing or
each other. The pinned public Hydra source at
60d36c72792e60643b6905947444af4ea98c0c58 was inspected directly from the
local Git reference, including its GPLv3 LICENSE, GPL-3.0-or-later Cargo
license and xmem.rs implementation of title_memory and
GlobalMemoryStatusEx. Its clamped physical/virtual/heap sum cannot prove
complete disjoint guest ownership or residency. This independent
implementation does not adopt that budget rewrite, a limit override,
or executable patching. DXGI and OS pressure decisions are unchanged.
Actual coverage, native heap commitment, overlapping logical domains,
bandwidth-class assignment and runtime budget behavior remain open.

The subsequent B145 pressure integration leaves the guest's 0x50-byte
`XMemGetWorkingSetStatistics` layout and current console limit/host
process commit behavior intact. `GlobalMemoryStatusEx` remains a host
pass-through, with no synthetic physical-memory totals. The renderer's
OS commit/physical headroom and DXGI local/nonlocal segment budgets remain
independent inputs; none consumes a guest logical subtotal. Explicit
Windows commitment-limit errors from XMem virtual/section allocation
and the observed native Win32/NT virtual allocation imports now extend
the existing 500 ms upload allocation-refusal cooldown. Only that exact
OS failure is evidence of a system commitment limit; address-space and
invalid-argument failures are not. This reaches existing speculative
upload, staging growth, critical-commit and staging pool reclamation
consumers without retrying guest allocation or releasing live backing.
An initial, expired or failed OS commit measurement cannot authorize
speculative growth; a concurrent refresh cannot reuse expired data, and
an explicit refusal during the sample still prevents admission.
Mandatory staging recovery continues to require its own fresh OS
measurement and post-allocation reserve. No guest budget or DXGI
admission threshold is replaced or inferred.

B148 follows the same section charge beyond the HLE section lifetime.
The native port maps the same section into a secondary view retained by
the heap's private COM owner. That view can outlive the title's pages,
views, and section handle. The HLE section, its short-lived CPU views,
the GPU section registry, and native mapping notices now share one
opaque backing charge rather than charging each alias. Retirement
retains the charge across the last COM release and failed unmaps; only
successful native unmap permits that owner to retire. The collection is
independent of the optional cache sweep. Temporary HLE views also retain
their section through unmap. No section identity is acquired from a
retired numeric handle.

Successful native virtual commit, decommit and release, first recorded
section-page commitment, section closure, and deferred native unmap
invalidate the short OS commitment admission cache. The generation
check also rejects a sample raced by a completed backing mutation.
No byte count is subtracted from OS-reported headroom, and releases do
not cancel the existing commitment-refusal cooldown. Independently
allocated native title sections now check fresh OS commit against the
existing post-allocation reserve at the actual section allocation
boundary and report explicit system commitment-limit failures.

This closes a concrete retained backing undercount; it is not a claim
of complete guest physical residency. The pinned Hydra GPL source
still does not establish complete nonoverlapping heap commitment or
bandwidth classification. The title's original budget ABI and DXGI
segment accounting remain intact. Direct library-internal heap
commit/reallocation, other unobserved mappings and actual title
coverage still require evidence.

B149 measures actual native backing of eligible standalone guest-created
heaps. The pinned Hydra revision
60d36c72792e60643b6905947444af4ea98c0c58 (GPLv3 root license,
GPL-3.0-or-later workspace) still uses procmem::heap_bytes(), the live
XMemAlloc logical allocation total, in its clamped title-memory sum.
That is not an authoritative native heap commitment measurement.

The opt-in native import ledger now takes a bounded HeapLock/HeapWalk
snapshot before publishing an eligible HeapCreate or standalone
RtlCreateHeap handle, then at most once per requested sampling epoch
on a successful observed allocator mutation. The native heap lock is
never acquired while holding the bookkeeping mutex. Ordinary region
headers and separately allocated large blocks identify distinct private
reservations; VirtualQuery walks each reservation's actual MEM_COMMIT
regions, cross-checks ordinary region bounds and commit sizes, and
rejects unknown, overlapping or incomplete walks. The snapshot counts
each allocation base once, including committed free pages and heap
metadata. It does not sum busy block requests. Re-querying the same
extents at reporting time rejects changed or missing backing.

Allocation, realloc, free, destroy, compact and heap information
mutations invalidate the previous observation; generation/active
operation checks refuse overlapping observations. Process-wide
HeapSetInformation/RtlSetHeapInformation calls invalidate all observed
heaps, including global LFH resource optimization. Known no-serialize
heaps or calls, unknown shared/process heaps, Rtl heaps with supplied
storage, custom parameters or locks, unsupported flags/classes,
incomplete walks and unknown native provider errors are not counted.
The cross-domain check rejects any overlap with the existing private
virtual reservation ledger; mapped sections cannot enter a private
heap extent. Both native Win32 and NT error state survive the walk and
the native lifecycle wrappers. Known explicit HeapCreate commitment
limit failures use the existing refusal cooldown. Native, CRT,
Local/Global/task and opt-in default XMem heap mutation attempts refresh
the OS commit admission generation; no requested byte count is
subtracted from headroom, including for failures that may have altered
allocator internals.

The separate native_heap_commitment log and benchmark summary report
observed, eligible and measured heap counts and committed bytes.
Unmeasured heaps are not assumed to use zero bytes. Busy heaps whose
last sampled epoch has since become dirty may have no valid observation.
This is not an exhaustive or simultaneous whole-title footprint:
unobserved library heap mutations, handle reuse, shared/default/CRT
heap backing, external storage, and physical residency cannot be
established from this observation boundary. The existing guest-facing
budget and DXGI/OS pressure authority remain unchanged. See Microsoft
HeapLock, HeapWalk, PROCESS_HEAP_ENTRY and HeapSetInformation API
contracts for the enumeration and serialization constraints.

B150 verifies actual import coverage instead of extrapolating from
available Windows APIs. A read-only PE32+ import-directory scan of the
local title executable (SHA256
e95020b2fa4a721db3df59fdecf75621730ac559d8835252f6c3b658d5a08993,
120181760 bytes) enumerated 68 normal descriptors and 587 entries, with
no delay-import directory. Its memory imports include XMemAlloc,
XMemAllocDefault, XMemFree, XMemFreeDefault, XMemAllocatePhysicalPages,
XMemFreePhysicalPages, XMemVirtualAlloc, native VirtualAlloc/VirtualFree,
UCRT calloc/free/malloc/realloc, LocalFree and CoTaskMemFree. The retained
Codex_Analysis/binary_dependencies.csv and cross-checked per-library
PE import evidence establish XCurl's _calloc_base/_free_base and
GetProcessHeap/HeapAlloc/HeapReAlloc/HeapFree, vccorlib140 and vcomp140's
GetProcessHeap/HeapAlloc/HeapFree, and ordinary UCRT allocation imports
across other middleware. The main executable also imports dynamic
loader functions, so these are static import observations, not proof
of executed calls or complete runtime coverage. The normal HLE
registry resolves the matching API-set imports before host fallback.
The new optional UCRT base exports resolve their actual System32
provider and use the existing normal CRT ownership ledger. No allocator
is substituted, and missing exports retain the original fallback.

The process heap is shared with the runtime, UCRT, and middleware.
GetProcessHeap and the actual UCRT _get_heap_handle establish its
identity, not guest ownership of the entire heap. On a successful
observed native or normal UCRT allocation/reallocation, the shared
ledger may prove an independently backed large allocation before the
result is published. XMemAllocDefault's existing Rust allocator is
also observed at its exact raw pointer; the returned aligned user
pointer is never substituted for a heap entry. XMemFreeDefault removes
the matching raw candidate before deallocation. The same shared
ledger handles both Win32/Rtl and CRT base/normal observations,
including release and failed reallocation; numeric-address reuse or
overlap cannot introduce a duplicate charge.

A complete bounded HeapLock/HeapWalk enumeration proves an exact busy
entry with a unique region index and no ordinary region header or
other entry in its private reservation. VirtualQuery determines the
actual committed extent, including allocator overhead. Shared ordinary
segments and ambiguous interior pointers are excluded. No Rust
allocation or ledger lock is held within the native heap lock.
Observed concurrent mutations invalidate a proof before publication.
The work bound is eight walks per reporting epoch, 1 MiB minimum
candidate request, 1024 tracked candidates, and bounded native
enumeration; these are observation bounds, not a definition of native
large blocks. An unproved candidate cannot acquire a charge later
merely because its address is reused. A vanished or changed extent
permanently loses its proof; compaction or heap-information mutations
clear existing proofs. Samples reject any overlap with standalone
heaps or the tracked private VM ledger. Native Win32/NT/CRT error
state remains preserved. OS commitment generation/refusal handling
remains the admission authority; no shared-heap subtotal is added to
guest-visible usage or used to subtract from OS headroom.

Relevant native contracts: Microsoft HeapAlloc, HeapLock, HeapWalk,
PROCESS_HEAP_ENTRY and _get_heap_handle documentation. Rechecked
pinned Hydra 60d36c72792e60643b6905947444af4ea98c0c58 (GPLv3 root,
GPL-3.0-or-later workspace); its logical XMem allocation request
counter still is not a complete physical commitment ledger.
Remaining exclusions include ordinary shared segments, aligned CRT
interior pointers, unobserved allocator internals and dynamic calls,
other shared providers, unsupported heap implementations, and
unobserved same-address/same-extent reuse. ApuCreateHeap in the main
import table is the HLE audio device-address heap initializer, not a
native allocation of its requested capacity; audio blocks allocated
separately by the APU allocator are not claimed here. The separate
shared_heap_commitment log reports candidate and measured counts,
not a complete title budget or physical residency.

### B153: shared host-commit admission at native upload allocation

Rechecked Hydra public main at 60d36c72792e60643b6905947444af4ea98c0c58,
GPLv3 root and GPL-3.0-or-later Cargo workspace. Its residency.rs counts
estimated potential pagefile growth toward available commit. We deliberately
do not adopt that estimate as allocation permission: actual OS commitment
and DXGI remain authoritative. No Hydra source copied in this change.

The host-commit cache now publishes generation, expiry and available
bytes as one coherent snapshot under a nonblocking sampler lock. Native
commit notifications do not take that lock. Actual fresh committed upload
creation and CPU-mapped native heap growth share a short-lived, aligned
in-flight allocation reservation. The reservation invalidates cached
measurements before entry and after return, including failed attempts.
Pending bytes are deducted from speculative and bounded required-recovery
admission; already allocated storage is not charged a second time in a
persistent ledger. Pool reuse does not create a new growth charge. A new
placed backing charges its actual block size, not the suballocation width.
Existing unbounded required callers retain their native allocation policy;
mandatory bounded recovery keeps its separate actual post-growth reserve
and per-occurrence budget. Native failure cooldown is preserved. The
reservation is deliberately conservative if a driver has committed bytes
before its call returns. This is not global reservation of arbitrary OS
or device-local allocations, nor a complete title physical-memory budget.
CPU tests exercise overlapping reservations, cached sample invalidation,
alignment, native refusal, and mandatory recovery under cooldown.

### B154: native private release and source-identity retirement

Reviewed pinned Hydra 60d36c72792e60643b6905947444af4ea98c0c58,
GPLv3 root / GPL-3.0-or-later workspace, specifically its watch.rs
native free, in-place retirement and GPU-readonly invalidation.
Adapted the release lifecycle to our existing address-alias, readback,
remap-journal and native section ownership. No GPU-only/raw CPU contract
or speculative source-page removal is imported from Hydra.

The title's standard VirtualFree and the opted-in current-process
VirtualFreeEx/NtFreeVirtualMemory imports hold the existing mapping write
lease across the actual native operation. For a proven private extent,
a bounded VirtualQuery walk resolves a zero-size whole release/decommit
or an exact host-page-rounded subrange, without depending on a guard
record. It invalidates overlapping readback tickets, address aliases,
write-combined claims and descriptor remap records, retires in-place
lookups through existing ownership/fence mechanisms, and opens guards
before the native mutation. Committed private replacement restored to a
placeholder is handled; reservation-only splits/coalesces are not
claimed as content release. Invalid/unproved requests retain only the
conservative guard-opening fallback rather than retiring neighboring
source identities. Native status and Win32 error outputs are preserved;
the census no longer counts a rejected VirtualFree as a release. The
NT path probes in/out pointers with the existing guarded native reads,
then retains the mapping-before-private-ledger lock order. Remote and
unknown process handles do not acquire current-process ownership.

CPU validation covers actual private reservations with gaps, partial
unaligned decommit, invalid cross-allocation decommit, whole release,
placeholder restoration, neighboring readback tickets, and native
Win32/NT results. Valid-looking frees may conservatively retire cached
identities even if the OS subsequently rejects the call. Unobserved
native providers, unusual mappings/AWE, concurrent unsynchronized raw
caller pointer mutation, and complete runtime lock/performance parity
remain unproved. No GPU tests or gate overrides.

Native contract references:
https://learn.microsoft.com/windows/win32/api/memoryapi/nf-memoryapi-virtualfree
https://learn.microsoft.com/windows/win32/api/memoryapi/nf-memoryapi-virtualfreeex
https://learn.microsoft.com/windows/win32/api/memoryapi/nf-memoryapi-virtualquery
https://learn.microsoft.com/windows-hardware/drivers/ddi/ntifs/nf-ntifs-zwfreevirtualmemory

Additional B154 native probe on the actual host: both Win32 VirtualFree
and NtFreeVirtualMemory accepted a release at allocation base + 1,
with NT returning the rounded base and full 65536-byte extent. Match
that observed kernel rounding rather than assuming the caller pointer
must equal the reservation base byte-for-byte. Whole releases resolve
the first host page, known Win32 ledger owners use the pre-call query,
NT owners use exact returned extent, and the diagnostic census uses the
resolved range only after success. No caller argument is rewritten.

### B155: preserve exact texture snapshots across unrelated private frees

Reviewed the pinned Hydra rangelock.rs and watch.rs at
60d36c72792e60643b6905947444af4ea98c0c58 (GPLv3 root, GPL-3.0-or-later
workspace). Hydra replaces the single mapping lock with a writer-range
registry and shared readers. That wholesale change is not admitted here:
our existing HLE map/unmap, section lifetime, allocator and source
consumers still rely on the global lease and odd/even sequence. Instead,
use a bounded completion history only for the exact kernel snapshot paths.

A successful by-value Win32 private release/decommit with a proven
page-rounded native extent and no logical physical views publishes its
range before the global mapping sequence becomes even. The fixed history
is checked only if a source read saw a changed sequence; each intervening
epoch must be present, complete and disjoint from the exact read span.
Unknown physical remaps, placeholder restoration, pointer-based NT frees,
failed/unproved frees, missing/overwritten history, sequence wrap and
concurrent active mapping changes preserve rejection. The history mutex
is acquired nonblocking on both sides, so it cannot add a blocking lock
edge under existing staging/owner locks. No GPU source/descriptor gate,
physical mapping serialization, or section submission epoch is relaxed.

Applied to ahead refresh, worker snapshot validation, unlocked whole
texture capture and worker publication digest reads. The partial read and
compound metadata paths retain their original conservative check. This
prevents avoidable snapshot retries from an unrelated, successfully
released private reservation; it is not evidence that ordinary writes or
unsynchronized native providers are excluded, nor measured speedup.
CPU tests exercise actual private decommit during an exact source read,
overlap, unknown mutation, in-progress mutation, journal gaps and wrap.

### B156: coordinate private CPU backing and required nonlocal native growth

Reviewed public Hydra main at 60d36c72792e60643b6905947444af4ea98c0c58,
GPLv3 / GPL-3.0-or-later, specifically shadow.rs commit_range,
pin_all_mode and decommit_all. Do not import its approximate repeated
commit accounting or unconditional whole-mirror discard: our exact
missing-page ledger, fallible recommit, immutable send and lossless
historical baseline remain authoritative. No upstream code copied.

Extend B153's in-flight OS commit admission to eager private mirrors,
page-exact required mirror recommits, new SEC_COMMIT native title
sections, committed L0 shared buffer fallback, readbacks, and compact
copy-only required send fallback. Private pages reserve their rounded
native page span; D3D buffers and committed sections reserve at 64 KiB.
Already committed mirror pages, merely reserved address space, existing
section views and pool suballocations do not acquire another charge.
Optional eager mirror/section and compact send requests retain the
existing sub-1-GiB request limit and 1-GiB post-growth reserve at the
actual native boundary, using the rounded backing size. Mandatory
recommit/readback/shared fallback keeps its native allocation policy
and participates in pending growth without a new speculative refusal.
Reservations invalidate OS snapshots before entry and after return.
Native commitment-limit/E_OUTOFMEMORY evidence informs the shared
cooldown; successful mirror decommit/release invalidates cached OS
samples, never credits guessed bytes. Existing required mirror retry and
lossless page reconstruction remain unchanged. Local GPU_UPLOAD and
DEFAULT heaps are not charged as host RAM by this change. This is not
a total physical commitment ledger; arbitrary providers/driver overhead
remain outside the accounting. CPU tests cover exact rounded private
and concurrent upload requests, existing cooldown and refusal, native
page reconstruction and native section ownership. No new safety gate.

### B157: explicit speculative growth and complete nonlocal recovery classes

The private ahead/restore workers may run without the title's PICKING TLS.
Their reuse-first upload helper now explicitly carries Speculative into
both placed native heap creation and committed fallback. The allocation
boundary checks the existing optional-recovery lane before and after
reserving actual commitment; a newly active mandatory recovery lane
rejects optional growth and drops its pending charge. Previously admitted
work may finish; already committed reuse and required upload semantics
are unchanged. This closes a policy gap, not a claim of globally atomic
OS or DXGI budget admission. The required restoration path remains
independent, bounded and does not reset speculative OOM cooldown.

The one-pass required host relief now considers a complete idle block
in each of staging, native upload, registered title L0 and window L0
pools. It uses try-lock and the existing completed-return/age proof,
retiring at most one block per class (256 MiB of logical backing total)
without touching device-local or live blocks. Native owners are dropped
outside the pool lock; removed logical ownership is not proof of freed
OS commitment. Existing recovery resamples the actual OS state. Send
spare retirement and idle backing removal invalidate the commit cache
only after the drop, without crediting presumed memory or cancelling
cooldown. The exact CPU fixtures check recovery preemption during a
commit query, required-policy independence, busy pool refusal, and
fence/age-qualified release. Reviewed Hydra pinned main
60d36c72792e60643b6905947444af4ea98c0c58 (GPL-3.0-or-later), including
its independent host spare policy and available-commit logic. Retain
our actual OS headroom rather than Hydra's speculative future pagefile
expansion; do not copy its allocation or source-data policies. No gate
change or physical performance claim.

B157 also distinguishes deliberate growth refusal from actual native
creation/residency failure at the staging and native placed pool boundary.
The deferred outcome does not poison the shared 500-ms pool retry time;
a real failure preserves that cooldown. The committed fallback reports
its exact admission refusal to its staging caller and to speculative
texture scheduling, so a temporary budget refusal is not treated as a
failed resource identity. Required bounded allocation semantics and
pool reuse rules remain unchanged. CPU fixtures exercise deferred and
failed outcomes through the same pool handout functions.

### B158: persist the independent CPU staging spare budget

Reviewed Hydra pinned main 60d36c72792e60643b6905947444af4ea98c0c58,
GPLv3/GPL-3.0-or-later, pool.rs independent staging spare publication
and host_spares. Our room() already computed an independent limit, but
ordinary Pool::rested() overwrote it from the texture/VRAM spare limit.
A busy staging allocator could also miss the pressure update. Publish the
CPU staging limit before attempting its mutex, and use that limit on
allocation and completion, even if the prior budget tick missed the pool.
Preserve the existing configurable idle cap and 0/1 pressure limits;
never trim a live or unlanded range. An ordinary staging allocation first
claims any safe existing range before trimming empty blocks, avoiding
zero-cap discard/reallocate churn. Required reuse-only paths remain
reuse-only. Texture ripening and native placed ownership are unchanged.
Normal staging idle retirement invalidates cached OS commitment samples
without crediting guessed bytes. Existing native release under the pool
lock remains; this change does not port Hydra's independent release
worker, relax fence/age requirements or claim measured performance.
CPU fixture verifies missed pressure tick, exact reuse at zero cap,
completion watermark, no-pending-return trim and policy limits.

The B158 cold-private CPU recovery sweep now snapshots up to 64 weak
registry entries into fixed stack storage. It skips dead entries and
never allocates the temporary owner vector while the system is already
under commitment pressure. The weak references do not pin the underlying
owner, the registry lock is released before page work, and the existing
per-owner try-lock, scan, age, exact lossless page proof and release
limits remain unchanged. Tested wrap, dead owners, empty registry and
non-pinning lifetime. No title source memory is decommitted by this.

### B159: coordinate capture scratch growth and reclaim historical capacity

Reviewed Hydra main at 60d36c72792e60643b6905947444af4ea98c0c58,
GPLv3/GPL-3.0-or-later, texture.rs thread-local read buffer. Keep our
fallible private capture and exact snapshot ownership instead of copying
its infallible full-buffer path. Actual scratch growth participates in
the shared host-commit reservation: charge the prospective new buffer
rather than only its size delta because realloc can keep both buffers
live temporarily. Ordinary capture preserves its existing required
policy; the ordinary ahead worker's capture and publication recheck
explicitly use speculative growth, with safe refusal before publication.
Already-owned capacity requires no new admission. Required mixed sparse
paths retain their existing allocation policy. Commit charge is a
conservative requested backing estimate, not the OS's exact heap usage.
The existing VICTORY_HYDRA_CAPTURE_TRIM experiment now drops historical
capacity after smaller captures above 4 MiB too, when pressure is active
and retained capacity exceeds four times the current request. Preserve
the original small-capture cap and avoid churn at comparable sizes.
Scratch is still exclusively borrowed throughout each callback; drop
invalidates cached commit samples and never discards authoritative title
or restoration source bytes. No new feature gate or native execution.

B159 also adapts Hydra's separation of idle pool ownership removal from
native destruction (pinned 60d36c72792e60643b6905947444af4ea98c0c58,
GPL-3.0-or-later, pool.rs reclaim_evicted and host/release.rs). Periodic
budget and fence-completion sweeps detach only wholly free blocks under
the original pool lock, preserving the age and actual submission fence
proof. Destroy the moved owners synchronously after unlocking, without
an asynchronous release backlog, guessed headroom or a new worker.
Fallible scratch allocation failure falls back to the existing inline
release rather than preventing relief. The nonlocal retirement paths
invalidate OS commit samples after destruction. Allocation-path trim
and mandatory emergency one-owner relief retain their original rules.
The CPU test uses the actual sweep and a destructor that checks the
pool lock is available; an unfinished return remains owned until its
real watermark. Driver release latency and FPS remain unmeasured.

### B162: bounded native free exclusion under mapping writer

Private-free receipt admission now uses an allocation-free physical-view
exclusion lookup instead of building a vector of intersecting runs.
Check the predecessor and the first subsequent start in the existing
nonoverlapping registered view map; refuse malformed/overflow extents.
This preserves the exact native private free and successful-call receipt
contract and does not relax the global mapping lock or certify any
physical remap. No guest source is discarded by this change. The pinned
Hydra range-specific mapping lease (60d36c72792e60643b6905947444af4ea98c0c58,
GPL-3.0-or-later) remains a reference, not a wholesale port.

B162 also removes the temporary section-write vector from the
recording-local native GPU dependency query. The view registry is
examined against retained write metadata directly; malformed nonempty
physical write extents now conservatively block an early CPU snapshot.
Existing mapping lock order, alias conflict tests and descriptor fallback
remain intact. No new CPU/GPU ordering admission. Regression fixtures
cover distinct aliases, disjoint ranges, unknown writes and zero sizes.

### B164: bounded canonical backing snapshots at recording and send

Canonical physical conflict snapshots keep the first 16 exact ranges
inline; larger sets spill with fallible reservation. The region lock
is released before taking the physical view registry, retaining the
existing lock order. All three consumers use the new snapshot, including
the send preflight's retained recording owners. Malformed metadata or
failed spill allocation refuses admission rather than silently dropping
an alias. Native direct write/endpoints with nonempty overflow ranges
also refuse an early CPU snapshot. Tests exercise inline and spill
coverage through actual alias metadata and overflow refusal. Reviewed
Hydra range-specific mapping API at 60d36c72792e60643b6905947444af4ea98c0c58
GPL-3.0-or-later; retain existing mapping serialization instead of
importing range locks before all remap footprints are proved.
This does not open the constant-position ownership gate or establish
measured frame-time or memory savings.

### B165: lossless cold mirror recovery avoids new over-budget backing

Reviewed the pinned public Hydra shadow.rs reclaim_if_idle and
decommit_all paths at 60d36c72792e60643b6905947444af4ea98c0c58,
GPL-3.0-or-later. Keep exact private page reconstruction rather than
adopting whole-mirror discard: these historical bytes may differ from
current title memory. Reserve the logical cold encoding charge before
allocating its payload; the partial owner refunds the charge on refusal,
and actual allocator capacity must fit the same cap. Release payload
storage before retiring accounting, invalidate cached OS commit samples
without granting estimated headroom. Completely uncommitted owners no
longer consume a recovery scan allowance, and bitmap holes advance in
bounded word-sized spans with the same exact logical cursor and scan
budget. Existing exclusive CPU access pin, exact page representation,
per-owner release cap and OS decommit-success checks stay in place.
CPU tests exercise exhausted encoding cap, exact byte restoration,
sparse scan wrap and zero-commit skip. No guest source reclamation or
hardware performance claim.

B165 also adapts Hydra's actual shadow.rs outside_sorted_into and
land_card batch range reuse (same pinned GPL-3.0-or-later revision).
Coalesce the existing valid dirty/newer-send snapshot in place once;
use binary search over exact disjoint protected ranges and reusable
relative-piece scratch. A fully protected piece does not access or
recommit the CPU baseline at all; preserve its existing zero-written
trace accounting. Empty skip uses a stack slice. Keep the original
per-piece algorithm for malformed skip metadata, existing merging
lock and private baseline access pin for every actual byte access.
No changed protection range, stale source allowance or new copyback
mapping-lifetime proof. CPU regression compares actual range outputs
with the former per-piece algorithm including adjacency, overlap,
clipping, full protection and scratch reuse.

### B166: share exact dirty-send range ownership

Reviewed Hydra's actual DirtyRanges, SentRuns::note_joined, card_dirty
and joined in shadow.rs at verified public main revision
60d36c72792e60643b6905947444af4ea98c0c58, GPL-3.0-or-later.
Adapt immutable shared range ownership across ordinary sends, private
mirror snapshot sends and relay history; same-number merges preserve
prior owners, recycle an exclusively held vector when possible, and
coalesce in place without a second range allocation. All send variants
consume the same sorted exact ranges, existing upload lifetime/pins and
queue order remain. No new CPU mirror or GPU source data is retained.
CPU regression proves identical allocation for joining, shared Arc
identity, independent older snapshot and exact later-send filtering.

B166 frozen send now retains a proven committed-page interval under
one continuous private mirror access pin, avoiding repeated page ledger
queries for separate dirty dwords in the same page. Only exact touched
page ranges are ensured; holes remain uncommitted. Backwards ranges
establish their own commitment proof. Required recommit failure retains
the existing bounded reclaim/retry policy; no source bytes are omitted.
CPU fixture uses actual Windows reservation, decommit and recommit to
verify historical contents, exact touched page count and gap exclusion.

### B167: exact private retirement at direct copyback retry

The pinned public Hydra land.rs piece_at and watch.rs mapping retry
contracts (60d36c72792e60643b6905947444af4ea98c0c58, GPL-3.0-or-later)
still retry direct-address writes after a mapping change. Preserve that
behavior for unknown and temporary remaps. Our native-free history now
also provides positive coverage evidence: a later successful by-value
private free must cover the entire page fragment being landed. A known
retired fragment must not be retried into a recommitted address; only
its old private baseline may take the result, under the original take
policy. Direct attempts take a nonblocking mapping read lease when
available, without waiting on a mapping writer while holding merge
locks. Unknown/overwritten/contended history does not certify retirement.
No new guarantee of submission-to-landing allocation identity: earlier
frees, unknown physical mappings, unguarded compatibility attempts,
and other copyback paths remain open. Tests exercise actual Windows
decommit/recommit and a still-live adjacent page, plus receipt coverage.

B167 also adapts the pinned public Hydra texback.rs bounded tiling
scratch idea to the existing renderer capture allocation rather than
creating a second per-thread buffer. A required readback can borrow
idle capture capacity, or use accounted local scratch for reentrant
or new large requests; new large readbacks do not leave a high-water
allocation behind. Reserve before mapping/ticket ownership locks.
Keep the original locked title read/modify/write transaction because
uncovered padding is not yet represented as exact write extents; do
not port Hydra's split-lock full-buffer publication. Readback map is
RAII-owned and every pitched subresource extent is checked against the
actual native buffer size before exposing mapped bytes. Existing
allocation and required landing policy retained. CPU tests cover idle
scratch sharing, nested isolation, large local release and exact pitched
extent arithmetic. No physical readback performance claim.

### B168 reset-owned idle texture readback reuse

Reviewed the pinned Hydra `texback.rs` RawReadBack, ReadBackPool,
ReadBack::recycle, RetiredReadBack and pool cap behavior at the same
GPL-3.0-or-later revision. Adapt the bounded reuse idea through
`VICTORY_HYDRA_READBACK_REUSE=1` (default off). Do not port persistent
mapping, power-of-two resource growth, or delayed Drop-to-pool retirement.
The actual texture readback recording first tries an exact native device
and width match, then uses the existing required committed allocation
and commit admission. Retain a strong device reference while pooled.
The sole recycling boundary is after successful native HostList reset;
do not recycle merely after landing, since a closed list can replay.
Other list destruction keeps the existing release behavior.

Idle charge is rounded to 64 KiB, capped at 32 MiB on limited-RAM systems
and 64 MiB otherwise. This is a conservative cache policy charge, not
a measured physical commitment. Pressure and required recovery detach
idle owners, release outside the pool lock and invalidate OS commitment
samples after release. A matching required buffer may be reused before
pressure trims the remaining idle entries; recovery blocks new idle
retention. Existing per-landing Map/Unmap, ticket validation, padding
preservation and source ownership are unchanged. CPU tests cover exact
device/width matching, bounded accounting, overflow and refusal.
No physical D3D12 validation or benchmark claim; general small pitched
readbacks and split-lock tile publication remain unchanged.

The presentation-window diagnostics record the reuse switch, successful
cache hits and new native allocations, logical idle charge and cumulative
trimmed idle charge. The benchmark parser differences counters only when
a preceding observation exists; it reports allocation/hit counts as
counts, not traffic bytes. A configured switch without observed hits is
not evidence that reuse occurred. Idle charge is not summed with DXGI or
process commitment.

### B170: bounded immutable readback footprint sharing

Reviewed the actual public Hydra `texback.rs` `FootprintKey`,
`Footprints`, `footprints_cache` and `footprints_of` at
`60d36c72792e60643b6905947444af4ea98c0c58` (GPL-3.0-or-later;
repository LICENSE GPLv3). Its reusable native copy metadata avoids
repeating GetCopyableFootprints and duplicate per-recording arrays.
Adapt that idea through `VICTORY_HYDRA_READBACK_FOOTPRINTS=1` (off by
default), retaining the complete native description and exact device
identity, including a strong device reference while cached. The cache
admits only single-sample 2D descriptions with explicit positive
mip/array counts and no more than 256 subresources. It retains at most
64 plans, uses bounded FIFO replacement, and releases cache owners
outside its mutex. An in-flight recording's immutable Arc keeps its
own exact plan even after eviction. Ordinary uncached descriptions
retain their owned vectors and existing subresource selection.

The actual recording path uses the plan's native offsets, pitches,
rows and checked padded allocation size; it refuses invalid sentinel
or zero-pitch results. No new GPU allocations or changes to title
texture addresses, source retention, writeback order, or existing
readback buffer recycling. Pressure and required recovery detach
cache references using the existing readback trim path, including
when buffer pooling is disabled; metadata retention is not counted
as recovered GPU bytes. Do not port Hydra's split-lock full-buffer
writeback: padding must still be preserved without a stale allocation.
CPU regression checks all descriptor fields, device separation,
bounded retention, duplicate keys, and live plan ownership across
eviction and trim. Native cache-hit frequency and measured performance
remain unverified.

Diagnostic presentation windows distinguish actual cache hits (a
native query was avoided), actual native footprint query attempts,
cached plan count and logical retained array payload capacity. Racing
duplicate queries are not hits. No counters are added to the release
build. The parser requires a preceding counter observation and reports
hits/queries as counts per second rather than byte traffic; cached
array capacity is not an independent OS commitment measurement.

### B172: complete-overwrite texture readback

Reviewed the pinned Hydra Stage 18 `texback.rs` split-lock tiling,
`with_tiled_scratch` and changed-range publication at
`60d36c72792e60643b6905947444af4ea98c0c58`, GPL-3.0-or-later.
Do not copy its split read/modify/write of title padding. Instead,
`VICTORY_HYDRA_DENSE_READBACK=1` (default off) admits only an exact
single-mip, single-sample, uncompressed 2D layout whose complete
destination is overwritten. Both padded geometry and the actual
swizzle address-bit permutation are checked, as are all array slices,
native footprint extents and ticket byte counts. No stale title
padding can enter the output. The existing accounted readback scratch
and fence-owned native buffer remain authoritative.

The dense path tiles outside title mapping and ticket locks, avoiding
the full destination-memory read. Only plain committed private
destinations in direct-write mode with no soft views are admitted.
After tiling, the exact ticket and destination are checked again
before guard publication. The existing kernel-write guard opens the
range and excludes refresh protection; its callbacks and destruction
are outside the mapping/ticket lease. The final callback-free native
write requires both locks, the same valid ticket and committed private
range. A refusal keeps the original read/modify/write fallback, which
independently checks the ticket. No partial tiling is published.
No extra persistent allocation or authoritative source discard.

CPU fixtures verify every byte of fully covered linear and thin
swizzled array layouts, reject padding, unsupported geometry and
overlapping/truncated native footprint plans, and use actual Windows
private pages to exercise decommit/recommit during guard publication.
The replacement allocation must stay untouched. Native GPU execution
and the frequency/cost of the private destination checks remain
unmeasured. This narrow path does not claim coverage of mapped or
materializable destinations, mip tails, or general CPU store races.

B173 adds diagnostic counters for successful dense native landings
and the logical destination-read bytes omitted by those landings.
Refused or failed dense attempts followed by the ordinary path do
not count as successful dense landings. The benchmark parser reports
window deltas only with a previous counter sample; counts per second
and omitted logical MiB per second are separate. Neither measures
physical RAM reclaimed, GPU traffic, or CPU time saved. Native
comparisons must observe nonzero path activity before claiming a
benefit from the switch.
