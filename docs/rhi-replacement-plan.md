# Replacing the title's renderer backend, one function at a time

The layer emulates the console's D3D12.X and memory at the lowest level, and pays for the title's unified-memory
habits there (see [rhi-map.md](rhi-map.md), section 1). This plan moves the boundary up step by step: functions of
the title's backend are replaced by ours, each one on its own, behind its own switch, checked against the
original before it is trusted. Nothing is rewritten in one go; at every step the game must run as before.

## Principles

1. **One function, one switch.** `VICTORY_HOOK_<NAME>=0|1|check`. `0` leaves the title's code alone, `1` runs ours,
   `check` runs both where that is possible and logs every difference. A hook becomes a default only after runs
   with `check` show no difference and runs with `1` show no picture or stability change.
2. **Byte-checked, build-locked.** Each hook names the bytes it expects at its site (as `render_scale.rs` does);
   another build, or bytes already changed, leaves the title alone and says so.
3. **Leaf functions first, then up.** Start where the title's function has a small, clear contract (inputs,
   outputs, no hidden state), and climb toward the callers only when the leaves below are ours.
4. **Measure every step.** The same opening benchmark (median and 10th-percentile frame, frames over 1 s, RAM,
   page faults), the captures compared by eye and by difference, and the frame replay (`docs/replay.md`) for a
   frame-exact comparison of what reaches the card with and without the hook.
5. **Notes, not guesses.** What each replaced function does is written in [rhi-map.md](rhi-map.md) before it is
   replaced, and the hook's doc comment says what was checked.

## Step 0: the hook framework

- **Where:** the crate `crates/victory-rhi/` (title-specific: RVAs, byte checks, models; depends on `victory-gpu`, never the
  reverse; see its README) for the replacements, installed by `victory_rhi::install_hooks` from
  `apps/victory/src/run.rs` after the image is mapped and before the title runs (where `visual::install` and
  `render_scale::install` run today).
- **Kinds of hooks:**
  - *Replace:* the function's first bytes become an absolute jump (`mov rax, imm64; jmp rax`, 12 bytes) to our
    `extern "win64"` function. Used where ours does all the function did.
  - *Wrap:* a small stub made at install time runs ours, then the title's displaced first instructions, then jumps
    back into the title's function. Needs the displaced instructions to be position-independent; the installer
    checks this with a table of known instruction bytes for each site (no general disassembler).
  - *Branch:* one branch inside a function goes to us (for functions where only one path matters).
- **Calling the layer's own objects from a hook:** the title's device and lists are the layer's objects, so a hook
  that needs the device calls the layer directly, not through the title's vtable.
- **Counters:** every hook counts its calls; the counts go into the existing summary lines (every ~5 s).
- **Check mode:** for functions with a result we can compute ourselves, `check` runs the title's function, runs ours
  into a scratch place, and compares.
- **Shadow mode (built):** the title's function always runs, through a trampoline (its first instructions, listed by
  hand per site and checked against a whitelist of position-independent forms, copied to an executable stub that
  jumps back into the rest). A wrapper with the function's signature calls it with a thread-local log of device calls
  open (the layer's device methods for views, samplers and descriptor copies append what they were called with, then
  work as always), runs our model on the same inputs into a second log, and compares; a mismatch is printed (first 8
  per function, `VICTORY_SHADOW_LOG=<n>`), then counted. `VICTORY_HOOK_<NAME>=check` per function,
  `VICTORY_HOOK_SHADOW_ALL=1` for the whole batch (`victory-rhi/src/batch.rs`); the summary has a `shadow, since the start:` line
  with calls, matches, mismatches and skipped cases per function. Functions that pop free lists or write shared state
  are shadowed by taking their result (the handle) as an input.
  Batch 2 (`victory-rhi/src/batch2.rs`) adds *snapshot shadowing* (`victory-rhi/src/snap.rs`): the regions a function writes are copied before
  the call and compared with what ours expects. Batch 3 (`victory-rhi/src/batch3.rs`) adds the *list-call log* (the layer's
  command-list methods note slot, list and arguments, with the contents of constants, views and barrier groups) next to the
  device log, and models that read the memory they write through the snapshot (`Mem`) so that a model can call another model
  (a dispatch wrapper flushes first). `VICTORY_HOOK_SHADOW_ALL=1` turns on all three batches; the summary has `shadow`,
  `shadow (batch 2)` and `shadow (batch 3)` lines. What cannot be shadowed (shared free lists, the ring and its reference
  counts, cross-thread handshakes) is written down for the replacement in rhi-map section 10.

## Step 1: the descriptor flush `0x4ECC830` (first replacement)

- **Contract** (rhi-map 6.1): `(pointer, type)`. Type 0 (CBV/SRV/UAV): write back the descriptor's cache lines
  (`clwb` over one increment). Otherwise: `CopyDescriptorsSimple(1, pointer + [0x75E7010], pointer, samplers)`
  through the device.
- **1a, pass-through:** our function does exactly this (type 0: nothing is needed on a PC, the write is coherent;
  other types: the layer's own CopyDescriptorsSimple), plus a counter. Proves the framework on a function called
  thousands of times a frame.
- **1b, notification:** type 0 also tells the layer's heap sync "the record at this index changed". In `check` mode
  the heap sync still scans as today and logs every changed record it finds that was **not** notified, which
  measures what the five table-copy paths (`0x4FD2B50`, `0x4FD2BF0`, `0x4FD2C60`, `0x555EB70`, `0x4E31BB0`) and any
  other writer still do behind our back.
- **1c, the table copies:** the same notification from those five paths (wrap hooks), until `check` finds nothing
  unnotified.
- **1d, the payoff:** the heap sync trusts the notifications and stops scanning heap pages (19-20 ms a frame of CPU
  in the opening, 240-300 changed pages and 300,000 slots looked at).

## Step 2: the constant ring

- **Now:** per-draw constants are suballocated from a ring the title carves out of physical pages it maps
  (`0x1E86440`), then copied in (`0x4D9F450` and callers); the GPU address is the ring's base plus the offset. The
  layer must copy the ring to the card and, because the ring lies in a 174 MB heap it treats as possibly written by
  shaders, it waits for the card before many fills: 120-170 ms a frame.
- **Change:** the ring is carved in host upload memory the card reads directly: the title's CPU pointers point into
  it, and the GPU base `[0x75DF138]` is the upload buffer's GPU address seen through the layer's address
  translation. Constant fills then need no copy and no wait.
- **Needs (from the third pass):** every place that uses the ring's base or its CPU-to-GPU delta, so all move
  together; the ring's size and how it is reset per frame.

The title's per-list fast cursor operations have an opt-in replacement in batch 2:
`VICTORY_HOOK_RING_BUMP_DOWN=1` (`0x4D9D9A0`),
`VICTORY_HOOK_RING_BUMP_DOWN16=1` (`0x4E3CC00`), and the pure offset conversion
`VICTORY_HOOK_RING_OFFSET=1` (`0x4DA8E10`). Existing `check` switches still run
the original and compare; all three replacements are off by default. Each
cursor call uses the currently published CPU base and ring extent; the title's
original outer allocator still handles block exhaustion, pressure, node
references, reset, retirement and fence completion. The cursor and room are
updated together only for supported ring-relative inputs; unrecognized inputs
use the original trampoline. This is a partial replacement of the title's
allocator, not a relocation of the underlying ring.

The existing batch-2 context setters and address conversions also accept
opt-in replacement mode: `VICTORY_HOOK_ROOT_TABLE_A=1`,
`VICTORY_HOOK_ROOT_TABLE_B=1`, `VICTORY_HOOK_ADDR_SET_DAC0=1`,
`VICTORY_HOOK_ADDR_SET_DA40=1`, `VICTORY_HOOK_GPU_TO_CPU=1`, and
`VICTORY_HOOK_GPU_TO_CPU_TWICE=1`. Each site retains its existing checked
trampoline. The two root-table setters preserve the four documented slots,
the title's heap delta and all unrelated dirty bits. The two address setters
preserve the exact context address, size, invalidation and dirty fields,
using the current published remap interval. The DA40 setter only bypasses
the original when its pending ring node at `ctx + 0x47A00` is null;
a non-null node must take the original reference-drop/retirement path
through `0x4DA9F50`, before any replacement writes. The inverse conversions
preserve the original half-open interval and the double conversion for null
objects. Unknown slots, virtual-object calls, overflowing or invalid remap
intervals and ranges crossing the remap boundary use the original before
any replacement write. These calls retain the original allocation, descriptor
ownership and context serialization contracts. No GPU address is invented,
and no descriptor table is relocated. All six remain default-off; check
mode still compares the original, with replacement counts reported separately.

The remaining relocation contracts in map §11.2 must be resolved together:

The outer graphics allocator (0x4D9F450) and compute allocator core
(0x4E32460) now have independent default-off replacements,
VICTORY_HOOK_RING_OUTER_ALLOC_G=1 and VICTORY_HOOK_RING_OUTER_ALLOC_C=1.
They preserve the original context offsets, initial bump, block hand-out,
cursor publication, retry and retirement ordering. The original slow
helpers still own pressure, credits, fences and shared node transitions;
the original bump helpers remain callable (including existing leaf hooks).
No ring base or backing changes. Unsupported arguments use the original
outer function before any mutations. The installer checks the relevant
code fingerprints before enabling either path.

The original shared node hand-out at 0x5C280 has a separate default-off
VICTORY_HOOK_RING_HANDOUT=1 replacement. It takes the existing title lock,
validates the node table/list topology before polling, and preserves the
original traversal-index reserve rule, fence-token tests, unlink, owner
and generation updates. It does not change the reference count, fence
token or old list-serial chain. The original graphics/compute callers still
wait on that chain and perform the remaining hand-out and credit transitions.
Unrecognized layouts fall back after releasing the lock, before polling or
node mutation. This does not authorize independent native backing reuse.

The graphics/compute block hand-out cores 0x4E9B480 and 0x50B8970 have
independent default-off VICTORY_HOOK_RING_BLOCK_G/C=1 replacements. They
capture the active allocator before selecting the node, wait each old
allocator/serial pair through original 0x4E9B530 before writing the new
tail record, and publish exactly the original base, chain and room.
Zero selection leaves outputs unchanged. The original wait and credit
protocols remain authoritative; this is not proof of native byte reuse.

- The mapping at `0x1E86440` and sizing at `0x5C5FF00` share one reservation
  across A, B, C and the trailing regions. The mapped allocation interface,
  resource `[0x75DF108]`, trailing regions `[0x75DF148]`/`[0x75DF150]` and
  their lifetime must remain consistent; `port.rs` documents that a view
  covering the resource is written by skinning passes. A read-only upload
  resource cannot replace that entire view.
- The CPU and GPU bases `[0x75DF140]`, `[0x75DF1B8]`, `[0x75DF138]` and
  `[0x75E73B0]` must move as one contract, including `[0x75DF0E8]`,
  `[0x75DF120]` and the copies at context offsets `0x126B8`/`0x126D0`.
  A GPU address from a PC upload resource is not proof that the title's
  low 32-bit inline root arguments remain valid.
- The outer allocator `0x4D9F450`, constant writers `0x4D9F200`/`0x4D9F510`
  and `0x4EECB40`/`0x4EECCB0`, structured-data writer `0x517A290`, and
  ring-address indirect draws `0x248D1B0`/`0x248D500`/`0x555E800`/`0x248CBE0`
  must agree with the allocation and address translation. Texture-copy
  staging `0x4F4210` also uses the ring.
  The table allocators `0x2484AA0`/`0x248CA60` and fillers
  `0x4D9EFC0`/`0x4EEC8D0` need separately addressable descriptor
  records: the current descriptor heap watches or scans the original
  contiguous ring tail, and table addresses use the shared delta.
- Map §12.4 identifies the pressure-word pointer setter `0x4E8A410`,
  scheduler phase producer `0x55ACF10`, class wake `0x19CE0`, manager
  redistribution and `0x4E88FA0` occupancy check. The original wait and
  credit redistribution remain authoritative. Reset, all owners,
  reference transitions (including the side effect of `0x2472E80`),
  command-list serial chains from `0x188430` and queue fence-token
  lifetimes need an established replacement contract before recycling or
  destroying native ring memory independently.

Until those contracts have source-backed implementations, no new mapping,
GPU base publication or fence policy is enabled by these cursor hooks.

## Step 3: buffer and texture creation

The two live format-table leaf entrypoints `0x4D9F3C0` and `0x4D9DEB0`
accept `VICTORY_HOOK_FORMAT_TABLE=1` and `VICTORY_HOOK_FORMAT_ELEM=1`.
Each uses its original live table with the documented signed-low-byte,
one-based indexing contract: positive codes 1 through 127 read the table;
all other low bytes return zero. The installer checks the table extent and
existing entry fingerprint. Both hooks remain default-off and are excluded
from descriptor comparison mode. They do not replace creation, layout,
allocation or texture lifetime management.

- **Buffers `0x6DC20`:** ours sees size and usage before the title's allocator; GPU-only buffers (no CPU writes
  after creation) are made as host resources directly, and the title gets a GPU address the layer resolves without
  a copy of title memory.
- **Textures `0x193DE10`:** the title swizzles texels on the CPU (XG, `0x16F7100`) or streams them (DirectStorage).
  First step: hook the swizzle so the layer gets linear texels and uploads them itself, skipping the copy into
  title memory; then the streamed path.
- **Release of streamed pages:** once a texture's data is on the card and the title never reads it again on the
  CPU, its title pages can be given back (`OfferVirtualMemory` / `MEM_RESET` behind a guard that reads the data
  back from the card if the title ever touches them). Up to ~1.5 GB of RAM in the opening (allocation census).

The supported HLE/device native buffer path already starts with a registered physical-page section
(`XMemAllocatePhysicalPages`), title view mapping, and device slot `0x428` address-backed resource creation.
With the existing `VICTORY_PORT_CONSTANTS=1` opt-in, a registered buffer or window can open a contiguous,
committed run of that section as native backing. Placement now requires the live allocation capacity and
matching section offset under the mapping read guard; the host buffer retains its opened heap, and the heap
owns the separate CPU view until its last native reference is released. HLE remap/section-close forget the
cached region; native registered-buffer destruction uses the existing completion-retirement path. A busy
mapping, invalid range, driver refusal, or failed owner attachment uses the copy path. The original title
address and map ABI remain unchanged. This is production HLE/device ownership, not a bypass of title
`0x2474690`, `0x6DC20` or `0x193DE10`; those allocator/init/free contracts remain separate.

Device-placed texture uploads now retain the actual heap allocation across deferred
submission even after the title releases both resource and heap wrappers. Address-backed
target alias lookup pins a live resource under the target registry lock, acquires its
native texture outside the lock (including lazy creation), and records transitions and
copies against the owned native object. Copy scratch is keyed by the native source and
destination generations. HLE mapping changes invalidate overlapping address-backed alias
targets, while failed interface queries and creation probes do not replace live entries.
This preserves the existing console-layout upload/alias-copy path and is not a claim
that arbitrary XG textures can be directly placed in a PC native heap.

## Step 4: command recording

- **Now:** the title writes command packets inline at a put pointer; the layer sets that pointer's room to zero, so
  every inline write becomes a vtable call the layer translates (RECORDING: about 200 ms of CPU a frame over all
  threads, ~13,000 list calls).
- **Change:** give the title room again and decode the packets it writes, in batches, instead of one call at a
  time. A decoder for the inline packet formats the title uses (`0x32520`, `0x32130`, the root-argument pairs of
  `0x248C2A0`) is the work.
  The offline `victory-rhi/src/inline_packets.rs` decoder covers the fixed draw, topology, stencil and buffer
  packets documented in rhi-map 8.1. It is for word ranges already known to contain only these packet kinds.
  Root arguments and raw pipeline copies need recording context; buffer lengths must also be supplied before
  binding. The explicit `inline_packets::replay::record` API preflights up to 4,096 dwords of that known subset,
  with exact fallback topology and buffer-view arguments supplied by the caller. It records through the existing
  list table (including thin recording), preserving surrounding fallback calls. Rejected batches do not record
  anything. Only the two documented nonidentity topology mappings (6 and 0x13 to 4) are accepted; draws require
  caller-certified existing state and index bounds are checked against the supplied view. This is an explicit
  recording API, not a title hook: packet provenance, exact missing arguments, input-layout/index-data validity,
  resource lifetime and the safe boundary with raw pipeline/root words still have to be established by a caller.
  The layer still gives the put pointer no room.
- The existing buffer-barrier builder and barrier flush can now run as typed, default-off replacements:
  `VICTORY_HOOK_BARRIER_ADD=1` (`0x95E0`) appends a documented 40-byte buffer record to the title's own
  bounded group/record arrays, and `VICTORY_HOOK_BARRIER_FLUSH=1` (`0x320E0`) sends the original group
  pointer/count through the list's `0x490` method before clearing its 24 counter bytes. Full arrays, missing
  list/method, and unsupported append layouts go to the original before any write. The existing compute
  flush uses the same checked send/reset operation. The normal and thin list paths keep their existing
  conservative ordering barrier; ring allocation, tracker resolution, close, submission and resource
  lifetime remain under their existing owners. This does not enable the unknown mixed inline packet stream.
- Further up: the draw wrappers (`0x248CA90`, `0x248CE00`, `0x248CD20`) and the state flush (`0x248C2A0`,
  `0x248C6B0`) replaced by ours, recording host D3D12 directly with what the title meant.

## Step 5: passes and frame

With the leaves ours, whole passes can be replaced where a PC way is better than an emulated console way (the
upscale already is: FSR 4 → a stretch, or DLSS). Candidates come from the third pass's map of the frame.

## Order and what decides it

| Step | Gain | Risk | First |
|---|---|---|---|
| 0 framework + 1a pass-through | none by itself; proves the method | low | yes |
| 1b-1d descriptor notifications | ~20 ms CPU a frame, less heap watching | medium (a missed writer = stale descriptor; `check` finds them) | next |
| 2 constant ring | the 120-170 ms per-frame wait | medium-high (every user of the base must move) | after the third pass |
| 3 creation and page release | RAM (~1.5 GB) and copies | medium | in parallel with 2 |
| 4 inline packets | CPU recording time | high (packet formats) | later |

## Layer 1: descriptors

First whole-layer replacement (rhi-map 6.1, 8, 10, 11.1, 12.1). Switch `VICTORY_LAYER_DESCRIPTORS=0|1|check`
(default 0: nothing changes). Code: `victory-rhi/src/layer_descriptors.rs` (sites, free lists, writers),
`descriptor/notify.rs` (notification maps, check), `descriptor.rs` `sync_heaps` (the consumer).

### What the layer does today, and what changes

Today the heap sync (`descriptor::sync_heaps`) learns that the title changed descriptor records by write-watching
the placed shader-visible heaps (the main CBV/SRV/UAV heap, which spans A, B and the constant ring, and the visible
samplers): `Heap::written` is a `watch::Tracked`; a round takes the changed pages, reads each page's records
(in place or through the kernel), compares each 32-byte record with the one last seen (`host::Copied`), and for
the changed ones sorts them (a draw's own table: left to the draw; buffer views and placed textures: wait a few
frames; no view in a slot that shows none: nothing) and mirrors the rest (`HostHeap::mirror`). Writes through the
layer's own device methods are mirrored at once (`descriptor::mirror`) and are also seen again by the watch. RTV and
DSV heaps are not shader-visible, are not watched, and only ever change through device calls.

With the layer on, **the writers say what they wrote**: every function of the title that writes a record calls
`notify::written(addr, len)` after the write. It sets one bit per record in the map of the heap the address lies in
(one summary bit per 64 records, set after the data bit; lock-free, any thread). The sync takes the map (summary
words, then the data words they name) instead of the watch's pages, merges the records by 4 KiB page into byte
ranges, and everything after that is unchanged (read, compare with last seen, sort, mirror). The compare keeps the
sync correct for a record notified twice or for a bit set for an unchanged record. With `1` the heap is not
write-watched at all (`written` is `None`): no page protection, no faults, no page scan.

### Sites

Installed together, from `hooks::install_hooks` before the title runs. Every site's bytes are checked and every
wrapped site is planned (stub, island) first; if anything fails, nothing is patched and one line says why; if
patching fails midway the patched sites are put back.

Replaced whole (the title's code does not run), same encoding as the title: free lists, main pop `0x55AC240`
(stub `0x6DE60` jumps to it), push `0x4FB0580` (thunks `0x4FB0570`, `0x108670`); RTV `0x2474350` / `0x47C960`; DSV
`0x24743C0` / `0x56C2F20`. Head = index | tag << 32, a free slot's first dword is the next index, `0xFFFFFFFF` ends,
a pop keeps the tag (compare and swap), a push writes the old head's index into the slot and advances the tag, an
empty pop stores 0; any thread. The main push notifies the slot's first dword (the sync makes a freed slot's host
view null, as it did when the watch saw the page). Also replaced: the flush `0x4ECC830` (the earlier replacement
plus the notification), and the four creation wrappers that are one device call and a flush (`0x164EE0` slot
`0x90`, `0x4ECC800` slot `0x230`, `0x16475F0` slot `0x98` with no counter, `0x12B9800` slot `0x1E8` then flush
type 1), calling the same slot of the same device object as the title.

Wrapped (the title's function runs through its trampoline, our wrapper then notifies what it wrote; each was
shadow-checked over hundreds of millions of calls, and re-modelling their bodies would only add risk): RTV and DSV
creation `0xCC2960`, `0x14A6940` (they pop through the replaced free lists), the placed buffer SRVs `0x4D9DCE0`,
`0x4E32500` (handle `[L + idx*32 + 0x1FA20 + 0x18]`), the CBV records `0x4DA8E70`, `0x4E6D0A0` (handle `[rec +
0x38]`), the scratch SRV copy `0x4E31BB0` (destination in the owner's table), the table copies `0x4FD2B50`,
`0x4FD2BF0`, `0x4FD2C60`, `0x555EB70` (destination `table + index * increment`), and the ring-table fills
`0x4D9EFC0`, `0x4EEC8D0` (their only callers are the two flushes; the description's three counts of packed dwords
name the records, `((packed >> 16) & 0x3FF) * 32` into the ring block; they copy with ymm and call no device).

An optional replacement of the raw table copy's out-of-line branch is available with
`VICTORY_LAYER_DESCRIPTORS=1` and `VICTORY_LAYER_RAW_COPY=1` (default off). It follows the batch2 shadow model:
one device copy of kind 0, using the packed slot and either the view's handle or the null raw descriptor.
The installed wrapper keeps the original trampoline for check mode, inline copies, unexpected increments and
missing device or handles. Notification remains after either path. The original caller's live-pointer contract
still applies. The diagnostic summary counts successful bypasses separately as `raw_copy_replaced`; the site
still counts as a wrapped site because it can fall back.

With `VICTORY_LAYER_DESCRIPTORS=1` and `VICTORY_LAYER_INLINE_COPY=1`
(default off), the same four table/null copy writers can also bypass their
documented flag-clear branch (batch2 and rhi-map §12.1). They copy exactly
32 bytes from the original source record to the original destination;
the null-texture branch still performs its type-zero flush before the
wrapper's notification. This is independent of the three out-of-line
copy switches. It never changes the device flag (the layer's normal
device keeps that flag nonzero). The raw-copy path is restricted to two
whole, suitably aligned records in the same currently registered placed
view heap, within its notification prefix and committed read-write
memory. Heap, remapping and notification-handoff guards must be acquired
without waiting; missing, ambiguous, ring, cross-heap and contended cases
keep the original. The original caller's descriptor-access contract
still applies. `inline_copy_replaced` counts these bypasses separately.
Scratch first-use initialization and its raw copy, and the ring-table
fill writers, retain their existing paths.

The SRV and UAV table-copy writers can independently opt into the same bounded out-of-line replacement with
`VICTORY_LAYER_DESCRIPTORS=1` and `VICTORY_LAYER_VIEW_COPY=1` (default off). They use the context table at
`+0x10`, the packed index and view handle at `+0x18` or the respective null table indexed by the existing
batch2 dimension decoder. Only the supported 32-byte device-copy branch is replaced. Disabled/check/inline or
unexpected device, increment or missing handle cases keep the original trampoline. Notifications follow either
path; `srv_copy_replaced` and `uav_copy_replaced` count successful bypasses separately. This switch does not
enable the raw table-copy replacement or the texture-view chooser.

With `VICTORY_LAYER_DESCRIPTORS=1` and `VICTORY_LAYER_NULL_COPY=1` (default off), the null texture branch
of the existing null-descriptor wrapper can bypass the original. Only the documented zero chooser field,
five initialized null SRV dimensions and 32-byte out-of-line device copy are accepted. The existing layer
flush runs after the copy with type 0, followed by the wrapper notification. The texture chooser, check
mode, inline copies and unsupported dimensions/device/handles retain the original trampoline. The diagnostic
`null_copy_replaced` count is separate from original calls. Scratch SRV creation remains unchanged: its
thread initialization, scratch selection and placed-view creation require a separate lifetime contract.

With `VICTORY_LAYER_DESCRIPTORS=1` and `VICTORY_LAYER_CBV_RECORD=1` (default off), both graphics and compute
raw CBV record writers can bypass their original out-of-line branch. They share batch3's documented record,
dirty-mask and pointer-table offsets. The record fields are written first, the device creates the CBV with
the address and size rounded to 16 bytes, then the dirty bit and pointer table are updated, followed by the
existing notification. This does not relocate or allocate constant-ring storage. Check mode, inline copies,
unsupported device/handle and overflowing arithmetic retain the original trampoline before any replacement
write. The original caller must still provide a live context and initialized slot; arbitrary slot bounds
and mappings are not inferred. The summary counts `cbv_g_replaced` and `cbv_c_replaced` separately.

With `VICTORY_LAYER_DESCRIPTORS=1` and `VICTORY_LAYER_PLACED_BUF=1` (default off), both placed-buffer SRV
writers can bypass their originals for representable nonempty buffer views. They use batch3's two distinct
format tables, resource/view descriptions and CPU-to-GPU range remap; the pointer table is updated before
the device's existing placed-SRV method, and the dirty mask and notification follow it. The replacement
uses stack descriptions of the same ABI size and does not dereference the source buffer address.
Check mode, disabled or unsupported device/handle/increment, negative format codes, unrepresentable
stride/count, zero/sub-byte unstrided element sizes and remap crossings/overflow keep the original before
any replacement writes. The original live context and initialized record-slot contract remains; actual
backing mappings and slot bounds are not inferred. Counts `placed_g_replaced` and `placed_c_replaced` are separate.

With `VICTORY_LAYER_DESCRIPTORS=1` and `VICTORY_LAYER_TARGET_VIEW=1` (default off), the RTV and DSV creation
wrappers can bypass their originals for the documented texture dimensions and nonzero formats. They use the
already-replaced RTV/DSV free-list pop (the same helper reached by the original one-instruction thunks), store
the allocated handle at `view + 0x20`, then call device slot `0xA0` / `0xA8` with the existing six-dword
descriptor model. The normal 128-byte heap notification follows the device call; there is no descriptor flush.
Disabled/check mode, null or already-populated object fields, missing resource/device method, unsupported
dimension/format, or an empty free list keep the original wrapper. All validation precedes the pop; an empty
pop has no list mutation. The existing RTV/DSV push wrappers return handles during object teardown, so the
replacement uses the same recyclable free-list lifetime as the original. Tests return and reuse one handle
from each list. RTV and DSV bypass counts are separate.

With `VICTORY_LAYER_DESCRIPTORS=1` and `VICTORY_LAYER_SCRATCH_COPY=1` (default off), the scratch SRV
wrapper can bypass `0x4E31BB0` only for the established device-backed branch. Before making either device
call it snapshots the current thread's static TLS block, selector plus carry, one of the seven initialized
scratch handles, the owner's 32-byte destination, the CPU-to-GPU remap, format pair and both device methods.
It then calls `CreatePlacedSRV` (device slot `0x230`) and `CopyDescriptorsSimple` (slot `0xC0`), notifying
both the scratch source slot and final table slot. The loader now preserves the OS-assigned static TLS index
and template extent from the PE TLS directory before clearing `_tls_index`, and passes that metadata to RHI;
the replacement accepts only `AddressOfIndex` RVA `0x6E08B2C` and a block extending through `0x12DC`.
Missing/mismatched TLS metadata, first-use initialization, an invalid selector/handle/destination, a non-32-byte
descriptor stride, a remap crossing, missing device methods, or an unsupported format pair retain the original
trampoline before any replacement write. The original raw 32-byte copy path remains original as well. The
replacement is therefore an opt-in device-backed scratch-copy slice, not a replacement of the title's TLS
allocator, scratch-slot allocator, ring, or the descriptor layer as a whole.

With the scratch-copy switch also on, `VICTORY_LAYER_SCRATCH_TRANSACTION=1`
selects the synthetic-device transaction for the same supported entry
0x4E31BB0. It admits two whole writable records in the same live placed,
notification-covered view heap, pins the mapping and heap and takes the
existing handoff lock before writing. It produces the exact three-word
placed SRV and copies the complete resulting 32-byte scratch record, including
its unchanged tail. Both records are notified; immediate host mirroring
uses the captured record words after dropping the mapping guard. It does
not call reentrant device methods under the transaction locks. A foreign
device, ambiguous heap, remapping, contention, ring slot, first use or
unsupported input retains the original before either record is changed.
The switch is default-off, and comparison mode still retains the original.
This does not prove ownership for other scratch writers, original TLS
initialization, native address generations or physical GPU execution.

Not replaced in this step: ring allocation (`0x2484AA0`, `0x4D9F3E0` and the rest of rhi-map 11.2), the init and
shutdown blocks (`0x2478440`, `0x248B570`), heap object creation. Writers outside the list are not notified:
`0x4D9F200`, `0x4D9F510`, `0x4EECB40`, `0x4EECCB0` (ring copy plus a view, which go through device methods and are
mirrored by them), `0x2490080`, `0x2481CA0`, `0x2478440`. With `1` those records are still mirrored by the device
call; `check` counts them as "device-only".

The descriptor bytes stay in title memory as they are, `[device + 0x18]` stays non-zero, and a handle is still a
CPU pointer.

### Check mode

`check` installs the same hooks, keeps the write watch and the old sync, and takes the notification maps too. The
mirroring is the old path's alone. Each round the records the watch's compare finds changed are held for one
round, then judged against the notifications of that round and the one before (a write can be seen by the watch
before its notification arrives): notified; or written by one of the layer's own device methods (marked in a
second map by `descriptor::mirror`), which the layer mirrors itself; or neither, an escaped writer. The first 24
escaped records are printed (address, heap, offset, record index), all are counted.

### Counters (frame line, `layer 1, descriptors ...`)

Notifications per frame (and those outside the watched heaps: RTV/DSV, sampler staging), records synced from
notifications, heap pages no longer write-watched (gauge), and in check mode per frame the changes notified,
device-only and unnotified, plus totals since the start. The `hooks` summary adds pops, empty pops, pushes and
calls of wrapped writers.

### Run

`VICTORY_LAYER_DESCRIPTORS=1` (replace, no watching), `VICTORY_LAYER_DESCRIPTORS=check` (measure what escapes).
Leave `VICTORY_HOOK_DESCRIPTOR_FLUSH` and the shadow switches off with it (their sites are taken). Unchanged knobs
still apply (`VICTORY_HEAP_SYNC*`, `VICTORY_SYNC_IN_PLACE`). The step is done when `check` shows no unnotified
changes over the opening and a world run; then `1` is compared with `0` on the benchmark and the frame replay.

### First check run (opening) and what it led to

The first `check` run: 58,751 notifications a frame, 13,738 unnotified changes a frame (5.8 million since the start),
all printed samples at the lowest records because the list was sorted. Reading: the free-list build `0x555E340` and
the init `0x2478440` write thousands of records once (327,000 in the first rounds) with no hooked writer, and
something writes 5 records a frame from the start. Added: `0x2478440` is wrapped, and when it returns regions A and B
of the main heap are told written once; check samples are now spread over each round's escaped records with their 32
bytes, the frame line has the escaped records by first dword (layer view, zero, small number, other) and by 4096-record
bucket, the notifications outside the watched heaps by writer, and the first outside addresses are printed once per MiB.

## Layer 2: texture state tracker

Second whole-layer replacement (rhi-map 8.3, 11.4, 12.3). Switch `VICTORY_LAYER_TRACKER=0|1|check` (default 0: nothing
changes). Code: `victory-rhi/src/tracker_model.rs` (the model: ports of the title's functions over a `Host` trait),
`tracker_tests.rs` (its tests and the offline vector check), `layer_tracker.rs` (the live host, the replacements, the
check mode, the installer).

### What the layer does today, and what changes

Every recorder tells the tracker what a texture is about to be used for (`0x4DBCE00`, 640 callers; `0x4DBD6C0` and
`0x4DBD700` have 18 more callers that skip the front end, among them the render-target block of `0x32520` and the
resolver `0x4E3B090`). The tracker keeps, in the texture's record `[0xA943AC0][id - 1]`, a column per context of
`{state, epoch}` per subresource; a column entry is valid when its epoch is the context's. A valid entry that differs
from the wanted usage gets a barrier (`0x4DBE690` decides, `0x4DBF3C0` emits); an entry the context has not seen in this
list gets its first use recorded (chain A, a node from the context's pool) and its state set, without a barrier: the
title's resolver at list close places it from chain A. Nothing of this reaches the device until the list's barrier
groups are flushed before a draw, dispatch or render-target bind, as D3D12 enhanced barriers.

With the layer on, the same functions run as Rust over the same bytes. Nothing about the data changes: records, columns,
epochs, pending-node slots, nodes, pool, chain tails and heads, barrier groups and barriers, and the context flag
`ctx + 0x24 |= 2` are as the title writes them, so the title's resolver (`0x2A42D0` -> `0x2474F80`, `0x4E3B090`,
`0x4DA9930`, `0x57300` -> `0x1533190`) is not replaced and works on our data. The step replaces the whole per-call path;
it is not yet a PC-style tracker (that comes when the resolver and the record lifetime are ours too).

The existing byte-checked batch 2 allocator header entrypoints
`0x308F00`, `0x4684B0`, and `0x4F9DD0` support explicit
`VICTORY_HOOK_ALLOC_FLAG_TEST=1`, `VICTORY_HOOK_ALLOC_FLAG_BITS=1`,
and `VICTORY_HOOK_ALLOC_BLOCK_INFO=1`. They use the current title remap
interval and the original header offsets and flag widths. The info
entrypoint returns the incoming address plus the header offset (not the
translated CPU address), with the documented size rounding and unchanged
output for null/bit-19 cases. Overflow, unsupported remap extents, and
ambiguous output aliasing call the original before any write. These are
allocation queries only, not replacement of the original allocator,
release, residency, or ring ownership. All remain off by default.

The batch 1 texture-view family also supports individually selected
`VICTORY_HOOK_SRV_DESC_COPY=1` (0x4ECC890),
`VICTORY_HOOK_VIEW_GPU_ADDRESS=1` (0x4ECC8F0), and
`VICTORY_HOOK_TEXTURE_SRV=1` (0x4ECC510). The description copy preserves
all uninitialized padding and the dimension-specific union range.
Distinct overlapping ranges retain the original. The address lookup
uses the original half-open remap only when the resource pointer is
null; virtual-object and invalid remap cases retain the original. The
texture chooser uses the established resource SRV field construction,
not an inferred XG layout. It requires the installed descriptor layer
in on mode, a live resource and descriptor handle, a documented native
shape/mip/id, and a usable 32-byte device SRV path. It performs the
same creation followed by the layer's flush/notification. Placed/XG
paths and unsupported inputs retain the original trampoline before
any device write. No new heap allocation in the replacement copy or
chooser. Descriptor comparison mode suppresses the three switches;
all three are off by default. Counts are separate from shadow checks.
These entrypoints do not create or retire the underlying texture.

`VICTORY_TRACKER_BARRIER_GROUPS=1` (off by default) makes the host list's
existing slot 0x490 consume the documented texture and buffer groups, rather
than dropping their contents in the thin recording path. The recorder copies
the records and retains their referenced resources through submission. The
host keeps conservative UAV ordering; only exact whole-resource color
transitions on already-created, full, host-owned, non-tiled textures are
lowered via the existing list state tracker. Unknown group types, malformed
arrays, depth, partial ranges, discard/split, CPU-filled textures, and
unsupported layouts retain the conservative path. This is host command
recording/lifetime work, not a replacement of the title's resolver or new
title hook. Physical execution validation remains required.

### Sites

Installed together (all or nothing; every site's bytes are checked first, and a failure while patching puts the patched
sites back): `0x4DBCE00` front end; `0x4DBD6C0` and `0x4DBDA30` the tracker (the same function, two entries);
`0x4DBD700` first use (chain A node, with `0x4DBD870`/`0x4DBD920`/`0x4DBD9E0` inline); `0x4DBE2F0` and `0x4DBE4B0`
chain B (`0x4DBE340`, `0x4DBE440`, `0x4DBE5F0` inline); `0x4DBE2C0` and `0x4DBF3C0` the emit on the graphics list;
`0x4DC0070` the emit on the compute list; `0x4DBFFB0` layout; `0x4DC0050` and `0x99F0` the texture barrier append.
`0x4DBE1A0` (usage normalise) and `0x4DBE5E0` (chain B node init) are inlined as Rust and not patched (their only callers
are replaced functions); the range helpers (`0x4DBE170`, `0x4DBE190`, `0x4DBE210`) and the sync/access tables
(`0x4E3A780`, `0x4E3A820`) use the batch 2 models. Their other callers can opt into
the existing byte-checked batch 2 entrypoints with `VICTORY_HOOK_RANGE_SELECT=1`,
`VICTORY_HOOK_RANGE_DEFAULT=1`, `VICTORY_HOOK_RANGE_PACK=1`,
`VICTORY_HOOK_USAGE_SYNC=1`, `VICTORY_HOOK_USAGE_ACCESS=1`. The record size
entrypoint `0x4DBD8F0` likewise supports `VICTORY_HOOK_TRACK_RECORD_SIZE=1`
for valid record ids. All six remain off by default; the layer's check mode
suppresses replacement so it observes original behavior. The range operations
write only six bytes, respect the original explicit/whole/default branches,
and defer uncertain overlapping input/output to the original. Record size
uses the live record table and count without changing ownership. These
replacements do not modify chain layout, resolver, or retirement. The barrier
appends of the other kinds (`0x95E0` buffer, `0x97F0` whole-resource texture, and the compute twins `0x9C30`, `0x9E40`,
`0xA130`) are ported as Rust for the tracker's own use; the title's copies stay for their other callers and write the
same arrays.

What the model works out itself: the usage normalisation (ids 3, 4, 12, 13), the state words and their write flags, the
need-a-barrier rule (`0x4DBE690`, with its function-local constants), the layouts, the pool allocation of nodes (the
fast path), the bit packing of chain A (10 bits per subresource: usage and a flag) and chain B (9 bits), the group and
barrier arrays (a texture group is type 1, 64-byte barriers at `L + 0x1160 + n * 64`, count `[L + 0x1B1A8]`; a buffer
group is type 2, 40-byte barriers at `L + 0x11178 + n * 40`, count `[L + 0x1B1AC]`; at most 0x100 groups and 0x400
barriers of each kind), the dual-plane split (one barrier for both planes when their values agree, else one per
plane), the discard flag (leaving state `0x1C`), the alias group (a texture leaving `0x1C` moves its members to
`0x11C`), and the choice by the context's class (the vtable slot `+0x10`: graphics thunk `0x5EB2130`, compute thunk
`0x5EB2170`). rhi-map 11.4 says the texture barriers start at `L + 0x11160`; the bytes say `L + 0x1160` (`lea rdx,
[rsi + r9 + 0x11a0]`, fields at `rdx - 0x40`).

### What the title keeps (and the model calls)

The flush of a full barrier array and the ring-pressure handshake that follows it (`0x4E34020` / `0x4DA61A0`, the
pressure test `0x4E88F60` / `0x4F25D00`, the wait `0x37A50`, the retire `0x56CB0` / `0x56A4940`), the node pool's slow
path (`0xA370`, a new chunk, lock-free in the title), the compute lists' alias member transition `0x5464120`, and the
virtual emit of a context class that is neither graphics nor compute. The summary line counts each.

### Check mode

`check` wraps the front end `0x4DBCE00` and the tracker entry `0x4DBD6C0` (the one `0x32520`'s render-target block and
the resolver use). The title's function runs. Before it, the call's write set is bounded from the state before it and
copied: this context's pending slot, B slot and epoch of the texture's record, its whole column, the pool struct, the
chain tails and what they point at, the nodes (the existing ones, and room for the next at the pool's cursor, clamped to
the pool's end), the context flag, and the tail of the barrier arrays of the list the context's class emits to (counts,
the last group and room for `2 * nsub + 2` more, the texture and buffer barrier slots after the current counts). After
the call, ours runs on a scratch copy of those regions (everything else is read live) and the regions are compared with
what the original left; the result (the tracker's bool) too. A call is skipped (counted) when its write set cannot be
bounded (an id outside the table, a context of another class, an array full), when ours takes a case it leaves to the
title (a full array's flush, the pool's slow path, the alias transition of compute lists, a virtual emit), or when it
writes outside the regions. The first N mismatches are printed with the call's inputs (`VICTORY_SHADOW_LOG=<n>`, default
8). The wrapped functions call each other; a thread-local flag makes the nested ones plain calls.

### Counters (summary line)

In a diagnostics build, the periodic `layer 1 descriptors coverage` and `layer 2 tracker coverage` lines give
cumulative counts since startup. Setting `VICTORY_RHI_COVERAGE=1` also reports uninstalled layers explicitly, including
the requested switch; it does not enable either layer. Both layer switches remain off by default.

Layer 1: both `1` and `check` install 11 replacements and 14 wrappers. The counters name main/RTV/DSV pop and push,
empty pops (a subset), flush invocations (including those from our creation wrappers), and each of the four
replacement creation routines. Wrapped original calls are separate, with counts by used wrapper site. In `check`,
the write watch also stays enabled for comparison; it is not a shadow execution of the replaced functions.

Layer 2: `1` installs 12 replacements; calls sharing the same replacement implementation are grouped (track/core,
emit/thunk, barrier/thunk). The report also includes chain B, layout and calls back into the original full-array
flush, pool slow path, virtual emit and compute alias transition. `check` installs two wrappers and zero full
replacements; it counts top-level and nested original calls separately from scratch match, mismatch and skip counts.
The resolver at list close remains original and uninstrumented. These are entry/callback counts, not exclusive
operation counts, elapsed time or a fraction of all renderer work. Uninstrumented original calls are unknown,
not zero, including when both layers are disabled.

### Offline check

`VICTORY_L2_VECTORS=<file> cargo test -p victory-rhi tracker_model::tests::vectors -- --exact --ignored --nocapture` runs every case of a
vector file made by an interpreter running the title's own instructions (`front`, `track`, `first_use`, the two emits,
chain B, `need_barrier`, layout, normalise, the barrier description entry): the memory the function read, the bytes it
wrote, its result. The model must leave the same bytes and return the same. The vector files and the interpreter stay
outside the repository (derived from the title). The test fails if the file is not set, has no complete cases, or
ends inside a case; a vector for a function with a return value must supply the expected result.

### Run

`VICTORY_LAYER_TRACKER=check` first (the opening and a world run: the step is done when `check` shows no mismatch and a
small skipped share), then `VICTORY_LAYER_TRACKER=1`, compared with `0` on the benchmark and the frame replay. It can run
together with `VICTORY_LAYER_DESCRIPTORS` (no site is shared). Leave the shadow batches off for the functions the
tracker calls (`0x4E3A780`, `0x4E3A820`, `0x4DBE210`, `0x4DBE170`, `0x4DBD8F0`, `0x95E0`): they work, but their logs then
see fewer calls.

### Layer 2 status (2026-11-29): checked, not ready to be on

- `check` with layer 1 on, the opening: TRACKER_FRONT 2,879,476 calls, 0 mismatches; TRACKER_TRACK 4,207,810 calls,
  0 mismatches. Skipped: another call on the same context (17,000; the check serialises calls per context), the
  pool's slow path (about 220; the title's code by design), and **16,134 calls where our model wrote outside the
  planned regions** (0.4 % of TRACKER_TRACK): those are not compared.
- Fixed on the way: the pool head at `ctx + 0x121B0 + 0x20` is a chunk-list head other threads change (masked);
  contexts without a list slot (slot `0xFFFFFFFF`) are judged; alias members' records are read from before the
  call (they were read after the original had moved them: a check artefact); alias groups up to 1,024 members.
- **Layer 2 on (`=1`) with layer 1 on:** at the bright prison-yard cut (frame ~13,400) the picture stays white for
  about 430 frames before it recovers. With layer 2 off, the same cut is white for one capture only. The title's
  own flash is real; with our tracker its recovery is starved, most likely by a missing or wrong transition in the
  calls the check could not judge. Next: make the plan cover those calls (print where ours wrote outside the
  bound), or log every barrier ours emits for the exposure/luminance textures around that cut.

### Guarded graphics recording entrypoints

The six retail graphics wrappers share the dirty-lane preparation, root/graphics
flush selection, root re-dirty, barrier helper and final pipeline gate. Each
entry has an independent, default-off `VICTORY_HOOK_GRAPHICS_*` switch:

| RVA | Switch suffix | Final operation |
|---|---|---|
| 0x248CE00 | DRAW_INDEXED | indexed draw, first instance 0 |
| 0x248D000 | DRAW_INDIRECT | draw from one object argument |
| 0x248D1B0 | DRAW_INDIRECT_RING | draw from one ring argument |
| 0x248D350 | INDEXED_INDIRECT | indexed draw from one object argument |
| 0x248D500 | INDEXED_INDIRECT_RING | indexed draw from one ring argument |
| 0x555E800 | MESH_INDIRECT_RING | standard mesh (kind 10) from one ring argument |

The original code remains for foreign/older or census-instrumented list
tables, inline packet room, and unsupported indirect records. Lazy lists
and callbacks remain original unless the separate continuation switch below
is enabled. Indirect preflight checks live resource/signature objects,
one exact argument and stride, aligned bounds and the original ring base
identity. No GPU bytes are read to make the admission decision. A successful
call consumes the graphics (first) lane, retains the second lane and the
original re-dirty mask, calls the original root/graphics and barrier helpers
in order, then reads final arguments at the original draw position. Typed
list methods still own command recording and resource retention. There is no
fallback after committing dirty context state. The packet fast paths,
original state-flush bodies, lazy initialization body and native ring
relocation are not replaced by these hooks. CPU fixtures establish supported control
flow and admission; actual title execution and physical GPU validation are
still required. This does not close the recording milestone.

`VICTORY_GRAPHICS_CONTINUATION=1` additionally enables the checked
original lazy initializer call before dirty-lane sampling, and the
six wrappers' callback continuation. The original lazy body must match
its fingerprint. The initializer is invoked once; later admission
failure delegates only with its list already published, never repeating
initialization. A missing list after the helper is terminal, not a
fake successful draw. For a callback, the initial first lane and
shared word address are captured, the original wrapping 0x4000000
credit is added, the original callback receives its context, mask and
argument, and the same shared word is debited afterwards. The flush
selection uses the reloaded first lane and newly published pending
bits; re-dirty uses the initial first lane, and the final call uses
the captured list with arguments read after the helpers. If the
callback clears the lane, pending bits are left untouched. This
preserves the original recording-thread lifetime and synchronization
contract; it does not replace the lazy allocator or callback bodies.
The separate switch and all six wrapper switches remain disabled by
default until runtime comparison.

### Guarded compute recording continuation

`VICTORY_COMPUTE_CONTINUATION=1` extends the five existing typed
compute wrapper replacements (main and compute-list direct dispatch,
object and ring indirect dispatch, compute-list Xbox mesh indirect).
It requires the complete original wrapper, lazy-helper, compute-flush
and dirty-mask fingerprints before installing the continuation. The
individual existing wrapper switches remain required. The supported
newer list layouts have no inline packet room; main lists must be
direct, separate compute lists may be direct or compute. Unsupported
list kinds and arguments retain the original.

The main path merges both dirty lanes, clears pending, calls the
callback for the second lane with the same captured shared-word
credit protocol as graphics, reloads that lane, calls the existing
compute flush at its original position, and re-dirties the first lane
based on the initial second lane. The separate compute list uses its
pending word directly, never merges the graphics lanes, and reloads
pending after the callback. Both capture their list before callbacks
and flushes. Indirect arguments and the final vtable entry are read
after the helper calls, with the original wrapping offset arithmetic.
Missing lists invoke the checked original lazy helper once; after
publication an unsupported preflight may return to the original
without duplicating creation. Failure to publish a list is terminal.
This does not replace the original allocator, callback, or every
compute flush body. The Xbox mesh gate remains independently required.
Keep continuation disabled pending runtime comparison.

### Observed queue waits and deferred fence ownership

`VICTORY_STRICT_WAIT_EVIDENCE=1` enables a separate experimental
ordering policy. Require the existing per-wait list cuts and their
shared recording owners, even when legacy wait/force settings would
disable them. Do not pass a memory comparison on a null, misaligned,
overflowing, unreadable or unknown address/comparison. Preserve the
known explicit never/always comparisons and exact 32/64-bit widths.
An overlapping declared shader/texture write or explicit pipe write
in an admitted or landing host flight prevents an observed wait from
passing on stale CPU memory. Inspect the line without waiting for
the GPU; unrelated ranges do not block this check. Do not predict
future pipe writes or join across wait and signal boundaries, and
never force held work at a present. A failed list cut is terminal
instead of moving a wait before its preceding work.

Fence waits and deferred signals in both queue schedulers and the
host landing line now retain actual fence references, independent
of the policy switch. The synchronous held-queue registry pins live
queue objects under its lock and removes final membership before
storage is reclaimed. These ownership fixes do not establish the
original allocator serial, asynchronous queue-address generation,
native wait-memory pinning or ring pressure wake contract. No
runtime validation is implied; the stricter scheduling policy
remains disabled by default.

The queue's asynchronous jobs and asks retain a live queue reference
and use a monotonic queue identity for scheduling and planner state
instead of a reusable address. Each successful late host send in
strict mode publishes an exact landing receipt in the existing
ordered flight line, after that flight's deferred writes and
readbacks. Completion of a different flight or mere destruction of
a receipt does not satisfy it. Waits and asynchronous presents
check their own queue's most recent receipt before passing; an older
concurrent caller cannot overwrite a newer receipt. Split sends
return the last actual flight's receipt, after all earlier flights
in that send. No extra GPU wait or global queue drain is introduced
by the receipt check. The original native-memory wait address
ownership and original allocator-pressure lifecycle still require
completion and runtime comparison.

### Guarded close-thread tracker operations

Four independent default-off switches add the original packet and chain
epoch invalidation paths and the final-state node and range publication
paths:

| RVA | Switch suffix | Supported operation |
|---|---|---|
| 0x1533190 | TRACK_CLOSE_PACKETS | walk close packets in order |
| 0x15331D0 | TRACK_CLOSE_CHAINS | invalidate the context epoch in A then B |
| 0x4DA9960 | TRACK_CLOSE_PUBLISH_NODE | decode packed 9-bit final usages |
| 0x4DA9C70 | TRACK_CLOSE_PUBLISH_RANGE | write state and epoch to a column |

`VICTORY_HOOK_<suffix>=1` executes the supported replacement; `check`
executes the original and compares the selected cells (publication compares
the entire selected column, including untouched cells). Full-span and
dependent helper fingerprints are required. A bounded preflight refuses
unknown records, malformed chains, unsupported ranges and invalid memory
before any mutation. Node publication admits only exactly represented
single-subresource or ordinary mip/slice columns; unsupported inverse
range layouts retain the original. The state word uses the existing tracker
model and live usage table. Invalidation preserves duplicate visits and
the original packet/chain order.

These leaves keep the existing close-thread caller's ownership and
serialization contract; memory probes do not establish record lifetime.

B141 adds two independently guarded traversal replacements:
`VICTORY_HOOK_TRACK_RESOLVE_A=1` (0x2474F80) and
`VICTORY_HOOK_TRACK_RESOLVE_B=1` (0x4DA9930). A selects the actual
per-thread default context, resolves each barrier node, invokes the
original fix-up close once (including the pending-only empty-chain case),
and restores the prior context. B publishes each final-state node in
chain order and composes with TRACK_CLOSE_PUBLISH_NODE. Both read the
next link after the node callback, as the original does. A validates the
complete function fingerprint including the loader's two relocated TLS
loads and their exact OS-indexed thunks. B validates its full span.
Unsupported preflight retains the original; there is no fallback after
entering the fix-up close. These switches are off by default; check mode
does not double-execute side effects.

B143 adds `VICTORY_HOOK_TRACK_DISPATCH=1` for the enclosing packet
dispatcher (0x2A42D0). It preserves the original recursion guard, index
chain, transition flushes, fix-up-before-dependent ordering, signed
credit acquisition, slot copy/stamp, wrap, final-state publication,
deferred callback arrays and root release. The original queue flush,
slow semaphore acquisition, owner stamp, retirement attachment and
pool release helpers are called with their original contracts. There
is no synthetic credit, retirement or completion. Full dispatcher
and helper fingerprints are checked, including the actual TLS redirect
in the slow wait helper. Read-only preflight checks packet and index
chains before any mutation; rejected input retains the original.
After the first mutation the dispatcher never retries the original.
This replacement and the chain replacements remain default-off pending
native validation. They rely on the original caller's serialization
and object lifetimes; the node resolver, fix-up close, pool allocator,
and final native submission remain original helpers. CPU tests do not
establish title equivalence or a white-flash fix, and the complete
tracker/allocator milestones remain unfinished.

### Wait-cut recording ownership

`VICTORY_CUT_RECORDING_OWNERS=1` retains the complete set of host lists
and their title uploads and dynamic descriptor state across wait-cut
queue entries. Earlier completed pieces cannot recycle host scratch
or release the shared table ownership while a later piece is held.
If a piece is dropped unrun, its siblings still retain the group.
The existing completed-flight recycler pools the group only after
its last reference is released and every indexed piece is confirmed
run. It does not submit work, wait on a queue, or invent completion.
The uncut path and switch-off path preserve their original ownership
and recycling policy. This is a host correctness dependency, not an
additional original renderer entrypoint replacement or a native ring
relocation. Keep the switch off pending runtime verification.

### B138: original allocator epoch and ring-pool integration

The original allocator/ring candidate at 9934e24 is reconciled with the
B137 texture and memory branch, including exact allocator epochs through
recording, reset, queue transfer, cut pieces, thin translation and actual
completion. Allocator tickets retain the original owner; a dropped or
unproved submission does not manufacture a completion. Synchronous and
detached submission paths retain the existing sparse-recording and
texture-source ownership and distinguish a confirmed synchronous return
from a sent flight. Replay rejects private texture state and one-shot
callbacks rather than losing their ownership.

The ring-pool candidate includes tagged allocation slots, per-class
ownership, node provenance and exact deferred-signal observation. Its
strict pressure admission remains hard-disabled: empty-pool progress
and original backing relocation are not established. The original
allocator/ring fallback remains in place. The opt-in allocator
completion path requires strict wait evidence and refuses unsupported
recording replay. The merged implementation passes the selected CPU
suite; title equivalence and GPU execution remain unverified.

### B144 candidate: original allocator-pool pressure assistance

The existing opt-in `VICTORY_RING_POOL_PROGRESS=1` can now be admitted
independently of strict ring ownership. It requires allocator epoch
tracking, both checked lazy publishers, ring/pool initialization and
teardown, both block publishers, the checked hand-out selector and
the existing serial and unlock fingerprints. Without these dependencies
the original behavior is retained.

Before a new graphics or compute lazy record enters the original
publisher, the matching empty pool may receive an exact retired slot
from a validated, completed, still-linked free node. No slot is
reserved by this assist; the original publisher still performs its
pop and is called exactly once. The original serial wait checks the
signed difference against the slot's completed serial before Reset,
so the already published retirement is not repeated. The hand-out
path can also replenish either empty class without modifying the
node selection policy. The assist does not wait on host landing or
inspect the deferred fence table: the original caller's outer lock
ownership is not established.

This addresses the reachable completed slot
recovery case; it does not establish a continuation for an empty pool
whose owners are all open, held, unsubmitted or otherwise unproved,
nor native writable backing relocation. Strict ownership admission
remains hard-disabled. The original pressure/credit protocol and
fallback remain authoritative.

### B145 candidate: bounded independently landing pool recovery

The checked original lazy entries consume the tagged allocator head
after writing a ring chain record; neither original pop checks the
one-past-end sentinel. The original close dispatcher attaches retired
nodes through 0x24749D0 under the ring lock, publishing the node token
at +0x18. The actual submit consumer 0x2481E90 executes the closed
lists, invokes their cache-return callbacks, and returns credits.
Those credits alone do not establish allocator completion.

With the additional default-off `VICTORY_RING_POOL_LANDING_PROGRESS=1`
switch and all B144 dependencies, the original lazy publisher now
attempts bounded recovery before allocating its chain record. It first
scans for ready slots, then snapshots only the exact independently
landing allocator epoch or an exact pending deferred fence signal
for a complete, still-linked chain. A recursive ring lock entry
refuses the wait. The ring, ledger and pool guards are released before
waiting; the two possible receipt waits share a 2 ms deadline. The
original ring-lock acquisition itself retains its original semantics.
Timeout, new held work, lost receipts and unknown owners are refusal,
and a final scan still requires the original fence predicate and
exact epoch reset before a real slot is returned. Fence receipt lookup
is restricted to the public map's ordinary queues 0..4, uses checked
memory reads, and pins the actual deferred signal rather than a raw
fence pointer. The original publisher still owns the eventual pop.

The original lock's full body fingerprint is now checked against the
loader's actual RAX static-TLS relocation, including the thunk and
slot displacement. The earlier raw prefix fingerprint rejected the
valid relocated lock. The original fence polling helper is checked
through its GetCompletedValue call as well.

This is recovery for already-admitted independent landings, not a
general solution for all-open, held or unsubmitted allocator owners.
The deadline cannot force another title thread to close a recording.
The original unchecked pop can still encounter exhaustion when a
slot cannot be proved or another publisher wins it. No title credit,
pressure handshake or native backing relocation is replaced. Strict
ring ownership admission remains hard-disabled pending the missing
contracts and runtime validation.

### B146 candidate: shared writable section ordering

The original initializer (0x1E86440, called by 0x5C5FF00) reserves
five consecutive low guest address ranges and maps consecutive offsets
of one physical allocation. The published CPU and GPU bases, descriptor
records, embedded low-32-bit address uses and copied context fields are
not independently relocatable. In particular, C is not a read-only
constant buffer: the buffer resource also covers writable shader data.
The existing renderer port opens a secondary view of these same physical
pages, places a UAV-capable buffer, and retains the native heap and view
through the resource's private-data owner. This avoids a second physical
buffer copy without changing the original addresses or descriptor delta.

The additional default-off `VICTORY_PORT_SECTION_ORDER=1` switch (with
`VICTORY_PORT_CONSTANTS=1`) records exact section/offset ranges at
placement. Recorded refreshes and GPU writes retain the same Shadow;
section GPU writes now declare their ranges without allocating a mirror
or scheduling copy-back. Same-list deferred CPU readers/writers must not
conflict with preceding GPU writes/reads, including registered physical
aliases at other virtual addresses. The existing submission preflight
refuses unsupported order rather than preparing stale bytes. Recordings
with section access use the existing synchronous per-occurrence fence and
landing path (including present-owned lists), rather than batching CPU
preparation ahead of earlier section accesses. A changed title mapping
epoch during preparation causes terminal refusal before main list issue;
no mapping guard is held while waiting for completion.

The same original resource's exact already-placed buffer can now perform
a bounded self-copy at its command position through a retained GPU
temporary. Root CBVs may consume the exact aligned GPU address, or a
private GPU copy of precisely the requested bytes with a zeroed rounded
tail. The new copy cases require enhanced barriers and a command-list-7
interface; unsupported CPU/GPU dependencies are not silently treated as
ordinary CPU copies. The guest mapping, descriptor records, native heap
owner and low-address delta remain unchanged.

This is an ordering dependency for the existing in-place route, not
proof of original five-region relocation or universal native admission.
Unintercepted title CPU accesses, unregistered aliases, descriptor
consumers not represented in the deferred access list, arbitrary mixed
resource copies, and complete device-side barrier/cache behavior remain
unverified. Mapping-epoch refusal is not a rollback of CPU preparation.
Do not enable either port switch for normal use until physical runtime
validation establishes the remaining contracts. Strict ring ownership
admission remains closed.

### B148 candidate: original pressure phase, class wake and bounded landing

Map §12.4 now traces the scheduler's actual bit-25 producer and both
original class wake paths. This is a scheduler phase, not a request to
invent more allocators. The default-off `VICTORY_HOOK_RING_PRESSURE_WAKE=1`
candidate checks the complete producer/wake leaves, original release
forwarders, scheduler phase call and redistribution helper before
installing. The phase producer keeps the original atomic addition; a
valid single parked-class nibble is claimed by CAS, preserving concurrent
A/B/C updates, and the original semaphore release wrapper receives that
exact class handle and count one. A second waker observing no parked
class does not release again; unsupported codes/handles go to the
original wake before mutation. This does not replace waiter registration
or manager redistribution. In particular, the original OR encoding does
not establish how multiple simultaneous waiters sharing X are serialized.
No producer is called speculatively and no class semaphore is used to
authorize an allocator pop. Keep the candidate off pending physical proof.

The B147 synchronous detached submission path now exposes its exact
allocator occurrence as bounded progress only after the final successful
queue signal and submission callbacks. Its executing count stays nonzero
until the actual fence and CPU landing complete: ordinary Reset and the
strict unbounded landing path still refuse it. The existing optional
two-millisecond pool assist can observe such an occurrence, but refuses
held/unclaimed/translating/unknown work and rechecks the original node
fence, generation, serial and exact epoch before returning any slot.
Timed allocator observation now uses try-lock polling rather than a
Condvar that can block indefinitely reacquiring the mutex. This does not
bound the original title ring lock acquisition itself.

No section-backed serialization was removed: unknown raw CPU or
descriptor consumers still prevent a safe batching contract. The original
five-region allocation remains intact, and all-busy cases with open or
held recordings, full waiter/outer-lock ownership, original unchecked
pop races and physical GPU validation remain blockers. The strict pool
gate remains hard-disabled.

### Compute producer and class-selected dispatch integration

The existing TRACK_DISPATCH switch also installs the fingerprinted compute packet body and alternate class dispatcher when their complete checked prerequisites match. TRACK_DRAIN, TRACK_SUBMIT_ENQUEUE and TRACK_SUBMIT_CONSUMER recognize the five initialized close-ring identities, requiring the exact class, queue, packet extent, credit cell, fence and receipt. A mismatch transfers to the original before dequeue; no pending record is replayed. This covers a previously missing production route, not an admission proof for untraced classes, failed Close callback retry semantics, arbitrary cross-thread writers or the complete tracker milestone. Native validation is still required.
### B149: nonblocking original ring-lock acquisition for pressure assistance

The optional pool replenishment and landing-discovery scans now use the
original lock's exact uncontended acquisition protocol instead of its
blocking acquisition routine. The checked loader TLS index identifies the
initialized owner, a single CAS claims the exact idle word, and the original
unlock releases that ownership. Contention, recursion and an unknown or
uninitialized owner refuse the scan before changing lock state. The normal
original hand-out retains its existing locking behavior. This removes an
unbounded lock-acquisition dependency from the optional pressure path; it
does not establish a hard wall-clock bound on fence polling, the scan or
original release when another waiter arrives.

The original allocator pool count equals the ring node count. A lazy
publisher can allocate its record in an existing block and then encounter
an exhausted allocator pool without running node retirement. The scheduler's
node credit drain and wait predicates do not reserve an allocator slot.
Forcing a close inside a lazy publisher also risks requiring that same lazy
publisher recursively. The observed worker releases its scheduler queue
lock before the job body, but arbitrary callers' outer locks and shared
default-X waiter exclusivity remain unproved. No speculative close, drain,
synthetic credit, allocator pop or new switch is added. Strict admission
remains closed for all-busy open/held work and unchecked original pop races.
The five-region writable backing and section-backed serialization remain
unchanged pending complete consumer and physical GPU validation.

### B150 candidate: canonical writable section and explicit command copies

The ordered port now admits one native buffer for the complete registered
physical section, rather than one overlapping placed buffer per logical
guest resource. Initial admission requires the complete contiguous low
guest mapping, exact registered section capacity, a committed secondary
view, and successful owned heap and buffer creation. Later low virtual
aliases resolve by physical section offset. The native buffer retains the
heap and section commitment, and the cached backing survives virtual
remaps until the actual section is closed. Existing logical resource
extents still bound descriptor views. No independent exact-byte descriptor
mirror is made for an ordered section.

Explicit section buffer copies resolve both live resource identities.
Identical physical ranges in the same native buffer need no copy. Other
ranges in that buffer use a bounded temporary and direction-sensitive
chunks to preserve overlapping source bytes; distinct sections copy
directly. Both paths retain the exact owners and require enhanced
barriers. Texture transfers use the existing checked plane/row footprint
path, with section bytes read or written at the command position rather
than through a CPU staging or landing copy. Table CBVs now take the
recording-local native descriptor route when a unique section owner is
established, including bounded GPU copies for unaligned constants.
An independently mirrored buffer touching canonical section bytes is
refused at submission; unknown or unsupported explicit shared transfers
cannot silently take the old CPU copy route.

These paths remain under the existing default-off ordered port. The
original five guest mappings and address arithmetic are retained.
Unaligned raw/structured descriptor consumers that cannot name the
canonical resource, mixed ordinary/section buffer transfers, unregistered
or high-address aliases, unobserved bindless and raw CPU consumers, and
mapping changes during CPU preparation remain unresolved. The cache holds
the full section until section closure, so native pinning can outlive a
particular virtual view. Device-side barrier behavior and physical
execution remain unverified. Section-backed submission serialization
and strict ring admission remain unchanged.

The all-busy allocator case cannot be completed by resizing the original
fixed slot array or borrowing node credits: published chain records
contain actual slot pointers, retirement derives the index from the
original pool base, and the lazy publisher can reuse its current ring
block. Resetting a quiescent host epoch alone cannot prove that an active
title context has relinquished its slot. Forcing the close path can
recursively invoke the same lazy entry. No speculative continuation or
new allocator credit is introduced.

### B150 candidate: first-use state resolution and fix-up finish

The existing TRACK_RESOLVE_A hook now resolves supported chain A nodes
directly instead of delegating every node to the original child. It
checks the texture record identity and bounded packed payload, reads
the ten-bit usage/flag fields in original live traversal order, and
uses the full-range shape with an independently implemented concrete
index inverse. That inverse preserves the original array/level fields
and one-plane selection, including formats whose full-range flag is
different. Single-subresource nodes use the all-ones range and retain
usage zero; the rectangular multi-subresource walk skips zero usages.
The tracker probes only while no fix-up is pending. A true probe starts
the original required context initialization/recording helper before
the recording call. Each subsequent transition re-reads pending.

The fix-up finish clears the exact pending byte before calling the
checked close/dispatch helper, without overwriting a new pending state
created by recursive dispatch. Caller TLS restoration and after-child
next-link traversal are unchanged. All compatible entry/dependency
fingerprints are checked at installation; the tracker entry may be the
known successfully installed layer rather than original bytes. Each
unsupported node is refused before its first mutation and uses the
original child, never replays the whole chain. Node replacement and
fallback counts are separate from successful outer-chain traversal.

The original begin/close lifecycle helpers and caller serialization
remain necessary. Memory readability checks do not prove new ownership:
the node and texture layout must remain caller-owned across recursive
callbacks, just as in the original traversal. Aliasing and barrier
overflow, original all-busy progress, full callback equivalence and
runtime state/white-flash comparisons are not closed by this candidate.
The existing default-off switch and strict admission gates are retained.
### B151 submit consumer: direct producer identity and callback retry

The audited direct enqueue callers are present, frame-control, shutdown,
and the two branches of the close-ring drain. The drain publishes only
nonempty modulo-256 occupancy. Direct producers are separately fingerprinted;
present and frame control use the actual frame queue, and present also uses
the primary close-ring fence and a 56-bit serial. Unknown records retain the
original consumer at the unpopped record boundary. Stamped list retries now
flush and revisit the same packet after retirement callbacks, rereading its
stamp rather than retaining the pre-callback value. The ambiguous non-null
failed-Close retry still refuses admission; contradictory post-pop ownership
is terminal rather than replayed. This is a bounded checked replacement,
not proof of every concurrent writer or physical runtime behavior.
### B151: mixed backing transfers and owner-locked slot retirement

The explicit buffer-copy path now resolves both live Resource identities
and handles section/ordinary, section/direct-native, direct-native/ordinary
and same-backing transfers through one command-position implementation.
It checks logical and physical extents, section offsets, direct allocation
generation and host resource identity; inconsistent aliases refuse before
recording. An ordinary endpoint must own its guest allocation and both
exact guest Resource references survive through recording retirement.
Ordinary destinations must have an actual GPU writeback contract: no
write-combined no-copyback destination, speculative CPU Copy, or Placed
CPU publication is substituted. Overlapping copies of one native buffer
use bounded direction-sensitive staging; distinct backings copy directly.
The same exact ordinary destination can supply later command-position
constant views, including partial views after intervening GPU commands.
The small private producer ticket remains available for the existing
direct-native constant path.

Mixed endpoint ranges participate in the CPU-preparation conflict pass.
Partial overlaps of the same Shadow are tracked; a different Shadow
claiming overlapping guest bytes refuses, as does an ordinary mirror
over registered canonical section bytes. Explicit SRV/UAV construction
and preparation in ordered modes resolve the registered Resource rather
than guessing by address, with checked logical view extents. Canonical
COM pointer equality alone cannot validate a cached descriptor after a
remap; those cache hits refuse. Shared raw twins require exact alignment
and whole dwords, never a wider view of neighboring guest bytes.

Actual synthetic allocator retirement now holds the exact registered
allocator epoch mutex from the quiescent check and epoch increment
through the original slot serial/head publication. A new recording
cannot interleave between reset and publication; failed publication
poisons the allocator and quarantines the original pool. No publication
callback runs for open, unclaimed, held, translating or still-landing
epochs. The checked slot lock and real tagged pool-head transfer remain
unchanged. This closes a reset/publication race, not the full all-busy
continuation. The strict free-head consumer's idle observation versus CAS,
outer scheduler lock ownership, and open/held producer completion
protocol remain unresolved.

Existing gates remain closed/default-off. Unsupported non-owning ordinary
endpoints, unaligned raw views, address-only/static/bindless descriptor
remap lifetimes, unknown raw CPU consumers, and physical GPU/barrier
behavior remain blockers. The exact-resource descriptor lookup currently
uses the existing registry and scans for the Resource identity; a dedicated
reverse index is a future performance improvement. The five original
guest mappings and synchronous section execution remain unchanged.

### B152: compute alias members use existing recording epochs only

The compute member wrapper is different from the graphics front end.
It never creates a first-use node for an unknown member. For a single
subresource it tracks only the matching epoch; for a multi-subresource
range it classifies the packed rectangle and either tracks the full
range, skips it, or revisits only matching entries in original order.
The mixed case uses the original plane-zero selection and retains only
the packed level nibble in w2, rereading the epoch at each transition.
The existing live layer invokes this replacement only for its known
alias-member call (flag zero, full sentinel, usage 0x11c), after wrapper,
adapter and normalizer fingerprints plus bounded column preflight. Other
cases retain the original child. Alias member transitions still finish
before the root barrier append/flush. Scratch comparison and unknown
context methods remain conservative; original barrier pressure and
native runtime validation remain open. No new gate was enabled.

### B153: atomic free-head admission and actual ResetX producer ownership

The checked lazy graphics/compute publishers now perform the actual
tagged free-head CAS under the live synthetic allocator's registration
and owner locks. The callback revalidates the slot class, COM identity,
current/completed serial and next index against the sampled tagged head.
Contention retries the original head; unchanged-head identity corruption
refuses. No successful CAS can be repeated or treated as ordinary
contention. A one-use producer obligation is created only after the real
CAS, and remains live after the mutexes are released.

Both checked cache paths (0x2474BE0 and 0x2474C50) invoke 0x2474CC0,
which synchronously calls the newer list ResetX slot at +0x458 with the
actual allocator from the original slot. The reservation may be consumed
only by ResetX on its originating thread, once; ordinary Reset/list
creation, competing producers, allocator Reset, and submission cannot
inherit or bypass it. The thin and direct list implementations share
this contract. The producer verifies that the actual returned list owns
the reserved recording, then holds the obligation until the exact chain
stamp is captured and published. Losing that obligation poisons the
allocator without rollback of the real head or fabricated free credit.
B151's owner-locked retirement/publication remains in effect.

The original close path 0x57300 clears L+8 only when the last list's
node is not the current bump node (or the list was absent); the same-node
case retains the slot for a later recording. Host quiescence therefore
does not establish that the context released its allocator. The embedded
cache credit helper 0x2474CA0 dispatches to 0x2474CF0/0x2474E20; its
pressure path can reach the original close/scheduler machinery before
ResetX. There is no new forced-close or credit-wake implementation.
All-busy continuation for retained/open contexts and the full
outer-lock/wait ownership contract remain unproved; the strict pressure
gate stays closed. Independent linked-node landing remains the existing
checked progress path. No writable-section paths were changed in B153.

### B154: bounded raw section constant producer/consumer

An explicit buffer copy into an ordered shared section records its
producer identity only after the real GPU copy and completion barrier
are emitted. A sized address-only table CBV without a unique live
Resource key may consume that producer when the existing canonical
section and exact physical byte range are established, one preceding
copy covers the entire range, and the backing COM identity matches.
A captured direct-native generation, prospective shader-only write,
partial coverage, missing canonical backing or stale mapping refuses.

The consumer holds an exact recording-local Shadow (no address cache
entry or new heap). It uses the existing command-position constant
route: an aligned GPU address or a private padded GPU copy, with the
existing barriers. The producer's guest owners and both physical
backings remain retained by the recording until fence-confirmed
retirement. Current physical mappings and canonical resource identities
are checked before and after CPU preparation; existing section
serialization and CPU/GPU hazard checks remain in force.

Unknown raw root or bindless accesses, CPU writers without a proved
ordering contract, and mapping changes after the final preflight are
not established by this subset. Native execution remains unvalidated.
No strict allocator pressure gate or writable-section gate was changed.

### B155: exact section identity held through native queue issue

The ordinary synchronous section-backed occurrence now takes a
nonblocking mapping read lease at its actual queue-send boundary, after
CPU preparation and diagnostics. It requires the same completed global
epoch and exact canonical backing for every recorded section range.
With no reserved mapping callbacks, it retains the lease across the
native ExecuteCommandLists and corresponding queue Signal, dropping it
before after-submit callbacks and the GPU completion wait. This closes
the preflight-to-issue mapping race without adding a blocking acquisition
under the host submission lock. The separate reserved-mapping callback
combination retains its previous preflight; no claim is made that an
arbitrary remap after issue or a raw title CPU write is excluded. The
existing synchronous landing contract and all hard gates are unchanged.

### B155: compute overflow existing-list barrier flush

The compute tracker overflow path now handles a checked existing-list
flush directly. Both the original nonempty wrapper and the existing-list
leaf must match the observed function fingerprints. The candidate admits
only complete, contiguous texture/buffer group coverage of the fixed
arrays, validates counts, pointers, memory extents and the live list
method, then sends the original group pointer and count exactly once.
It clears the 24 counter bytes only after the virtual call returns.
Missing lists, global groups and other unproved layouts use the original
flush before any mutation. Graphics overflow continues to use its
existing path.

The original pressure helper still decides whether retirement is needed.
The original wait helper supplies scheduler progress; retirement occurs
only after the actual phase word reports the expected phase. No slot,
credit or phase is synthesized. If a directly flushed list unexpectedly
has pending groups after that handshake, the continuation fails closed
rather than overwriting those groups or replaying the emitted flush.
The strict all-busy retained allocator gate remains closed: host
quiescence does not establish release of the context's retained slot.
Physical execution and the remaining lazy/pressure branches are not
established by the CPU fixture.

### B156: graphics and lazy barrier overflow continuation

The checked overflow flush now serves both graphics and compute lists.
The graphics wrapper/leaf and compute wrapper/leaf are fingerprinted
separately before subsequent hooks are installed. The original class
specific initializer and lazy branch must also match before a missing
list can enter the new continuation. Initialization is called once
through the original entry, preserving any subsequently installed ring
hooks and the original scheduler's allocation ownership. The list and
group counts are read again after initialization, including a zero
group count, before the original list ABI call and counter clear.
If the published list is live but the new array shape is not admitted,
only the original existing-list leaf continues; initialization is not
replayed. Missing publication or an invalid continuation fails closed.

Global group headers are accepted only with a bounded matching
published count and nonnull readable payload identity. They are
forwarded unchanged, in order, alongside the exact fixed texture and
buffer arrays. This does not establish the global producer's payload
layout or new GPU-side global barrier lowering; the existing list
method retains its original conservative behavior. Unsupported layouts
remain original. The scheduler pressure test, phase wait and retirement
continue unchanged; no allocator credit, force close or strict-gate
change is introduced. CPU fixtures cover both list offsets, mixed
global headers, post-init count reload and no replay on refusal.

### B157: genuine context-owned ring reference release

The scheduler's ordinary close still conditionally retains the list's
allocator when the last-list node equals its current bump node. A job
finish or a completed host fence alone does not prove that allocator
slot can be returned. The original ring reference decrement is a
separate required production dependency: a nonfinal release only
decrements the node reference; the final one clears the owner and
appends the node to the context's pending retirement chain.

The independent default-off `VICTORY_HOOK_RING_OWNER_RELEASE=1` replaces
that original leaf at existing caller positions. It fingerprints the
leaf, pointer adapter and both packet-builder tail initializations.
It requires the live ring table, matching block identity, an unlinked
in-use node with the exact owning context and positive references.
Final release additionally validates the actual bounded pending chain
from one of the original embedded list head fields to the exact
context tail and count. It writes only the original reference, owner,
tail link, tail pointer and count in the original order. Refusal calls
the original exactly once before any writes. Install occurs after
other ring hooks have checked the unpatched leaf.

No extra release call is introduced, no allocator chain or fence token
is changed, no node is published on the global free list, and no
pressure credit is fabricated. The normal scheduler submission and
retirement still own the subsequent transfer. This is not proof of
all-busy retained-slot recovery; the strict gate stays closed.

### B158: original pending-retirement packet consumer and selected serial wait

The original packet attachment helper is the consumer of the
context's pending retirement chain. The dispatcher invokes it at the
existing packet publication position with the real class and fence
serial. It acquires the original shared ring lock, updates the
class/frame stamp, marks the allocation chain, and appends the
retirement chain to the shared ring with its exact packet token.

The independent default-off `VICTORY_HOOK_RING_RETIRE_PACKET=1`
implements that complete supported helper. It checks the original
attachment/stamp/lock fingerprints (including the actual static TLS
lock relocation), then validates both bounded chains under the
original lock. Allocation uses fallible scratch reservation before
mutation. A live allocation-chain node must retain its exact owner
and positive references; a zero-owner overlap must be in the same
packet's final-reference chain. Retire nodes must be unlinked,
owner-free, zero-reference, in-use nodes of the live ring table. The
original frame, class stamp, flag and token writes occur in their
original order, preserving the allocator serial chain and pending
links. Unsupported packet state unlocks and calls the original once
before writes. No scheduler credit, fence completion or allocator
return is inferred from attachment.

The independent default-off `VICTORY_RING_SELECTED_RETIRE=1`
also uses the existing checked provenance/host allocator dependencies
at the actual selected-node serial-wait position in both block
consumers. The original selector has already unlinked the node and
assigned its next generation and current context. Require that exact
handoff, a real ordinary queue record/fence and cached completed
token, the complete prior generation's unchanged chain, and the
specific record/slot/serial/epoch. A successful owner-locked host
Reset publishes the genuine tagged pool slot using the existing
transaction; an already retired exact epoch is also accepted. A
pre-mutation refusal retains the original serial wait, including all
unsupported queue classes. A failed publication after actual epoch
advance poisons the epoch and cannot replay Reset. This does not
replace original blocking waits or prove the all-busy retained
context continuation, and does not open the strict admission gate.

### B159: original job-end retained context relinquishment

The scheduler's job-end graphics and compute helpers are different
from a pressure-triggered close. At the real job-end entry they close
the list, clear its current bump node/cursor/room, release that node
through the original context-owned reference decrement, detach the
retained allocator and last-list node, finalize the pending sideband,
and clear the two packet tails. The graphics flag-true path can retain
the allocator and is not the same contract.

Default-off RING_CONTEXT_RELEASE_G/C hooks (VICTORY_HOOK_ prefix)
implement this sequence when the context is active, the retained list
is already closed, and it has no pending barrier groups or separate
list reference. The live current bump node and allocator record must
have matching class, owner, serial and current pool identity, with
the final node reference and its class-specific pending chain
validated. The original close is then a verified empty operation.
The unpublished packet chain, arena bounds, writable packet fields
and a fast sideband reservation are checked before any mutation.
The original producer remains authoritative for concurrent arena
reclamation. Both the reference release and packet sideband
finalizer are invoked once at their original positions.
The return pointer is reloaded after finalization. The nonblocking
pool lifetime lease is dropped before all original callbacks; no
additional wait, slot return, force-close or scheduler credit is
introduced. Unknown state, including open lists and graphics
retention, retains the original before mutations. The hooks require
the existing serial provenance instrumentation.

This establishes a supported genuine retained-context release at
the existing scheduler boundary; packet attachment and the actual
fence/serial completion still own subsequent allocator retirement.
Other contexts may be open or held behind an outer scheduler lock,
and progress for an arbitrary all-busy pool remains unproved.
The strict admission gate remains closed.

### B160: original job-end open recording relinquishment

The same genuine final graphics/compute entries now admit a live
open recording when deferred barrier groups and the deferred packet
chain are empty. The original Close uses the last packet (tail minus
0x70); its type, COM list, cache entry and cache owner must match
the current list. The recorded allocator epoch must match the
actual chain head, current serial, pool generation and registered
list association. Observation locks are nonblocking and dropped
before invoking the original Close.

The separate list reference, when present, is a pointer into ring
backing, not a node descriptor. It must resolve to the current bump
node with exactly two references; both the first decrement during
Close and the final decrement into the class-specific pending
retirement chain are validated beforehand. The no-separate-reference
case requires exactly one reference. The original Close retains its
error marking and close semantics. Final release and the original
sideband reservation/finalization then occur in their original order,
without replaying the outer original after mutation.

Unknown packet/cache identity, epoch, deferred barrier/packet state,
foreign node references or slow sideband reservation use the
original before mutation. This extends actual supported job-final
ownership release but does not establish arbitrary all-busy scheduler
progress, cross-context forced closure or the outer-lock wait contract.
The strict admission gate remains closed.

### B161: composed raw constant producers in canonical section memory

The existing recording-local raw table CBV path required one emitted
CopyBufferRegion producer to cover its entire physical range. Accept
complete coverage from up to 32 overlapping/adjacent qualified copies
in the same canonical buffer, including distinct guest aliases. Each
producer still requires its exact emitted-copy ledger key, retained COM
identity and fresh canonical mapping match under the mapping read lease.
Unwritten bytes, mismatched sections, stale identities and oversized
multi-copy proof sets refuse; the original single-cover fast path stays.
The bounded stack proof is order-independent and does not allocate a
RAM mirror or new physical backing. Existing direct/aligned and padded
GPU-copy paths, submission mapping validation and fallback remain
unchanged. Tests exercise adjacency, overlap, reversed order, gaps,
foreign section, overflow of the proof bound, irrelevant spans and
single-cover fallback. Reviewed Hydra pinned main
60d36c72792e60643b6905947444af4ea98c0c58, GPL-3.0-or-later, watch.rs
range-specific mapping lease API. Do not import its range lock before
all remap footprints are established; retain our global checked lease.
This is not proof of arbitrary CPU writes, raw bindless descriptors,
post-issue remapping or the full constant-ring relocation contract.
### B161: nonempty job-final barriers and deferred packet continuation

The existing genuine graphics/compute final-release entries now accept
an already open recording with nonempty texture/buffer barrier groups.
The exact fixed-array group coverage, counts, live list and barrier
method must pass the existing tracker preflight. Global groups remain
opaque and are excluded from this path. The original Close first flushes
the groups through the existing list (no lazy initialization), then
closes the current packet and retains its error semantics.

The original list initializer sets the separate deferred head and tail.
When nonempty, the original Close appends each deferred packet to the
main chain before the separate list reference decrement. Admission
requires both complete chains in the same nonwrapping occupied arena
interval after the root and before the current cursor, exact null tails,
writable complete packet extents, and no duplicate/overlapping records.
Fallible bounded scratch is used only in the nonempty case. Packet
payload interpretation remains with the original Close/dispatcher;
the final retirement sideband follows the post-splice tail.

Closed lists with nonempty groups, unknown group/storage identity,
invalid or wrapped deferred chains, foreign node references and slow
arena reservations still fall back before mutation. Arbitrary all-busy
scheduler progress and outer-lock-safe waiting are not established.
Strict pressure admission remains disabled.

### B163: active circular section and native immediate wrap

The genuine graphics/compute job-final release preflight now uses the
actual recording arena's section start (+0xc), cursor (+0x10), writer
sequence (+0x14) and atomic tagged reclaim frontier (+0x20). The
unpublished section header and root retirement token must still be zero.
The root and both packet chains must belong to that same circular
occupied interval, follow the root in section order, fit physically
without straddling the backing end, and have disjoint writable extents
and exact null tails. Small jobs use inline scratch; larger chains
reserve bounded scratch fallibly before the first callback.

The final sideband reservation admits ordinary fast space and the
immediate wrap branch of the original slow allocator (0xa370), only
when its full 0x7c reservation has strict room before the oldest
outstanding section header. Older releases can advance only to the
current zero header; they cannot reclaim the unsealed recording. The
four-byte reservation suffix remains available for the caller's
original 0x55ac2f0 seal, which computes the circular span, increments
the writer sequence and returns the exact offset/sequence token.
The original caller stores that token in the root; the dispatcher
still uses 0x55ac400 to retire it and advance the reclaim frontier
using the native tagged CAS and wake protocol.

Unknown section identity, sealed/duplicate tokens, physical aliasing,
insufficient wrap space and native park/reset branches fall back
before mutation. No extra close, wait, token, slot or credit is
created. This is not proof of arbitrary all-busy scheduler progress
or outer-lock-safe blocking reservations. Strict pressure admission
remains disabled.

### B164: recording-owned root allocation and actual section seal

Independent default-off `RING_ARENA_ROOT_G`, `RING_ARENA_ROOT_C`
and `RING_ARENA_SEAL` hooks (the existing `VICTORY_HOOK_` prefix)
replace the actual graphics/compute root constructors and the shared
section seal reached at both job final and pressure close. Installation
checks the four sealing callers, both root paths, and the original
slow reservation and retirement helpers, after other dependent
fingerprint checks.

The new root path requires an active recording context and an empty,
unsealed writer section: the cursor is exactly four bytes after its
zero header. The actual tagged reclaim frontier must have a coherent
sequence and be outside the active header. Direct reservations are
constructed without calling the native slow allocator. The immediate
wrap and idle reset cases retain the native slow helper. Reset is
admitted only when the frontier and writer sequence/offset match,
no parked bit is registered, and the new root and reservation suffix
fit after the native reset. The old root field remains caller-owned;
the replacement initializes the exact new root and pending chain
tails, consuming 0x70 of the 0x74 reserved bytes. Once the native
slow reservation has executed, there is no original constructor replay.

The seal checks the exact first root of the occupied circular section,
its arena identity and zero unpublished token, aligned header extents,
and coherent frontier. It writes the original circular length, clears
the next header and advances the writer start/cursor/sequence in the
native order, returning the exact original offset/sequence token.
The original caller still stores that token before dispatch; native
retirement continues to own all frontier CAS updates and wakes,
including a real parked waiter. The seal does not manufacture a wake
or touch the tagged frontier.

The idle reset regression uses a small synthetic arena to exercise
the exact native branch; it does not establish how often real title
arenas take that branch. No reset is permitted for a live populated
recording. Unknown, occupied or parked reservations retain the original
before mutation. Arbitrary parked wait progress and scheduler outer
lock ownership remain unproved; strict admission remains disabled.

### B165: exact dispatcher-owned head retirement and native wake

With the existing checked `TRACK_DISPATCH` replacement and the
independent default-off `RING_ARENA_RETIRE` switch, the graphics and
selected-class dispatcher release boundary now passes its exact consumed
root into a checked section-retirement path. The original shared
release leaf remains untouched; out-of-order roots and the alternate
native submission caller continue to use it.

The replacement admits only the actual tagged head (exact token
generation and offset), verifies the root's first-reservation address
and arena/token identity, the aligned mapped backing and sealed section
span, and validates the marked successor chain before marking.
The existing dispatcher ownership supplies the unique right to release
this root. A different native nonhead release can increment the tag,
but its generation comparison prevents it from advancing this head;
the native idle reset also cannot run while the sealed head is present.

The consumed section is marked once. Each attempt scans marked
successors in circular order with the total span bounded by arena
capacity, stops at the first unmarked header, and publishes offset,
generation, incremented completion tag and consumed parked bit in
one aligned 128-bit CAS. A failed CAS reloads and rescans, including
newly marked successors or a racing native park registration. The
successful CAS alone authorizes one call through the original
semaphore-release wrapper if its prior state contained the waiter bit.
Other tag flags remain unchanged. This preserves the native
park-before-wait notification without inferring GPU or scheduler
credits. No original replay is permitted after marking.

The installation checks the three original release callers, the native
release and slow allocator, and both original semaphore wait/release
wrapper chains before dispatcher patching. CPU regressions exercise
real aligned CAS operations, wrapped successors, sequence/count
wraparound, a deterministic competing nonhead mark and park CAS,
single wake ordering, and refusal before mutation. The wake callback
is checked in CPU tests rather than executing title code. This does
not prove arbitrary nonhead ownership, slow parked scheduler progress,
or outer-lock-safe all-busy recovery. Strict pressure admission stays
disabled.

### B166: dispatcher-owned nonhead retirement and retry promotion

The checked dispatcher release now admits a consumed nonhead root
under the existing default-off `RING_ARENA_RETIRE` switch. The native
release leaf and the alternate native submission caller remain intact.
Before marking, the exact root, arena, token, sealed span and bounded
successor checks still apply. The initial tagged snapshot additionally
requires a nonnegative wrapping generation distance, matching offset
for the current generation, and enough circular space for the earlier
sections' headers. Unknown, stale or inconsistent roots fall back
before mutation.

Static inspection of the already fingerprinted release leaf confirms
three outcomes after marking: a token ahead of the frontier increments
only the tag's low dword, preserving its head and all high flags; an
exact head advances through marked successors and consumes the native
parked bit; a token already passed returns with neither additional tag
publication nor wake. Each failed CAS uses its coherent observed
state to classify the token again. A nonhead can thus become the
head on a retry when a preceding release stopped at its section, or
be swept completely by a preceding head. Once passed, the replacement
does not inspect the section or successor storage, which may be reused.
Only successful head advancement can call the original wake wrapper.

CPU regressions exercise nonhead tag and sequence wrap, preservation
of parked flags across competing park publication, deterministic
promotion to the head, and retirement by a competing earlier owner
with immediate reuse of the released storage. No synthetic scheduler
credit, forced close, or native replay after marking is introduced.
This is the native signed sequence protocol within the existing
dispatcher ownership boundary; it does not add an independent reset
epoch or prove arbitrary idle-reset/reuse races, all-busy scheduler
progress, or outer-lock-safe parking. Strict pressure admission remains
disabled; title and hardware parity remain untested.

### B167: exact empty-root parked writer progress

The original graphics and compute root constructors both request
0x74 bytes through the native slow allocator when the aligned
reservation has insufficient room. Static inspection confirms that
both native blocked branches register the waiter by an aligned
128-bit CAS preserving the entire head and tag except bit 32, then
call the original semaphore wait wrapper with the arena handle and
count one. The wrapper waits indefinitely once and ignores its result;
the allocator subsequently reloads the frontier and checks room again.

The independent default-off `RING_ARENA_PARK` switch extends the
checked `RING_ARENA_ROOT_G` and `RING_ARENA_ROOT_C` hooks at those
same original writer-owned entry points. Installation requires the
existing root, seal and allocator fingerprints plus the original
wait and release wrapper chains. Unsupported root ownership, backing,
reservation geometry, semaphore or tagged state retains the original
constructor before waiter registration. No other slow allocator
callers are intercepted.

The writer and dispatcher retirement now share the native aligned
tagged-cell operations. A failed park CAS reloads the complete
observed state and checks strict room before attempting another
registration. Only a successful registration invokes the original
wait wrapper, exactly once per success; an early native wake is
retained in that semaphore. On a return without room the writer
retries the original park protocol, including preserving a still-set
waiter bit. Every return verifies the same backing, empty active
header, writer fields and handle before inspecting the new frontier.
No replacement lock, synthetic wake or credit, additional close,
or original constructor replay after registration is introduced.

Once the actual frontier admits a reservation, the existing checked
root construction completes it. Native immediate wrap and idle reset
retain the original allocator, with the same post-reservation checks
as B164. The new path neither invents space from a wake nor changes
the native reset epoch. Exact CPU regressions couple the real
dispatcher retirement implementation to the parked writer for strict
direct-room equality, a lost CAS with no wait, a nonhead tag change
followed by a no-progress return and wrapped reservation, and an actual
head wake followed by the original idle reset callback. Unknown
ownership and malformed input are refused before mutation.

This closes the parked registration/wake/reservation loop for the
admitted empty-root constructor path. It does not establish progress
for arbitrary populated sections or all-busy scheduling, prove that
outer locks never block the native consumer, or resolve a delayed
nonhead release across the original idle reset/reuse epoch. Strict
pressure admission stays disabled; native title and hardware parity
remain untested.

### B168: checked packet producer immediate-wrap dependency

The native graphics and compute packet producers consume 0x78 bytes
from an aligned 0x7c reservation and append to the current root's
packet chain before transferring their four or two pending lists.
The original slow allocator has a nonblocking immediate-wrap branch
when the entire prefix reservation ends strictly before the oldest
section header. Its blocking and idle reset branches remain native.

The existing default-off packet producer hooks now reuse the checked
circular section geometry from the job-final path. Before any mutation
the producer requires an active recording context, the exact first
unsealed root and a coherent reclaim frontier outside the occupied
span. The null append tail must be the root's own first link or the
last packet's link in that same occupied section. Direct reservations
validate the root, first packet and adjacent tail/predecessor fields
in constant space, relying on the original recording owner's chain
ownership. Immediate wrap additionally validates the complete existing
main chain with the bounded pre-close extent audit. This avoids scanning
the entire chain on every ordinary packet append.

The replacement consumes exactly the proven direct or wrapped 0x78
extent, leaving the four-byte seal suffix untouched, then transfers the
native chain fields in their original order. The writer owns the zero
header throughout; concurrent retirement may advance toward it but
cannot invalidate the proven free interval. Unknown or blocked
reservations fall back to the original constructor before touching
the cursor or links, so the original slow allocator, semaphore wait
and reset paths retain their semantics. No credit or wake is manufactured.
The existing producer installation additionally fingerprints its root
constructor, seal and retirement leaf before patching.

CPU regressions exercise actual mapped host backing and both recording
layouts, direct and wrapped packet chains, exact prefix equality,
suffix preservation, foreign or disconnected tails and stale section
refusal, and the actual B166 dispatcher retirement opening a previously
blocked reservation with its real waiter bit consumed exactly once.
No idle-reset epoch is introduced: native resets and the alternate
native release caller remain outside this replacement. Arbitrary
all-busy outer-lock progress and physical parity remain unproved;
strict pressure admission stays disabled.

### B170: populated-section parked packet producer

The native graphics and compute packet constructors request 0x7c
through the same slow allocator as the root constructors, then
consume 0x78 and append the packet and pending chains. The native
blocked direct and blocked wrap branches register the original
waiter bit with a 128-bit CAS and call the original semaphore wait
wrapper with the arena handle and count one. Their wait return
does not itself establish that there is space.

The existing checked graphics and compute packet producers can
optionally replace this blocking reservation under the independent
default-off `RING_ARENA_PACKET_PARK` switch. The switch requires
an installed producer and the original producer, root, seal,
retirement, slow allocator and wait/release-wrapper fingerprints.
The existing B168 direct and immediate-wrap path is unchanged.
Before attempting to park, the replacement requires the exact
recording context and unsealed root, mapped circular backing,
valid native semaphore, and bounded connected/disjoint main and
deferred packet chains. The prospective reservation must fit at
the current zero header's frontier after all older sections retire.
This excludes cases where the populated section itself has
exhausted its arena or would require an idle reset.

The replacement registers only the existing waiter bit while
preserving the head, count and all other tag bits. A failed CAS
reloads the observed frontier and rechecks strict reservation room
without waiting. Each successful registration invokes the native
wait wrapper once. On every return it verifies the same owner,
arena and writer fields, unpublished root, append and deferred
chain fields, and pending heads before rechecking the coherent
tagged frontier. A no-progress return can register the still-set
waiter again, as in the original allocator. Only real head
retirement can consume that bit and wake the writer. No extra
lock, forced close, synthetic wake, scheduler credit or original
constructor replay after registration is introduced.

When the frontier admits the reservation, the existing packet
construction consumes exactly 0x78 and leaves the four-byte
seal suffix intact. Native blocking/reset fallback is retained
before registration for unsupported inputs or sections that
cannot fit the reservation without reset. Exact CPU regressions
exercise both recording layouts, two real head wakes with strict
direct-room equality after the first, a nonhead tag race and
no-progress return followed by a wrapped append preserving both
chains, and a failed park CAS overtaken by actual retirement.
Invalid owner, existing waiter, overlapping or malformed chains,
and self-exhausted sections are refused before mutation.

This extends the real producer/consumer reservation dependency
to admitted populated sections, without changing the original
idle-reset/reuse epoch. It does not prove progress for arbitrary
outer-lock or all-busy scheduling, nor solve the delayed nonhead
release race across native reset. Strict pressure admission and
hardware validation remain unchanged.

### B171: shared native release entry and reset/reuse exclusion

Static inspection of the original release leaf and its three
callers establishes a shared consumer boundary. All three load
the arena and sealed token from the consumed root immediately
before their final call or tail jump to the same leaf. The
previously native-only alternate submission caller has already
completed its packet traversal and optional callback at that
boundary. An executable-section direct relative call/jump scan
and function-boundary disassembly confirm the three entry
references; the apparent interior reference is an instruction
operand byte, not a branch. The leaf itself acquires no outer
lock, invokes no caller callback, and only tail-calls the native
nonblocking semaphore release after a head CAS consumes a waiter.

The independent default-off `RING_ARENA_RETIRE_SERIAL` switch
requires the existing checked dispatcher retirement contract and
successful dispatcher installation. The shared leaf is installed
last, after the original leaf fingerprint consumers, and the
remaining native caller, leaf and release wrappers are checked
again before patching. Both replaced dispatchers then enter that
same leaf rather than bypass it with their former direct release
path. The original leaf trampoline remains available.

The leaf derives the consumed root address from the arena/token
using the original first-reservation geometry and checks its
identity with the existing exact section-retirement proof. A
fixed 64-stripe arena-address mutex table covers the complete
release operation, including unsupported native trampoline
fallback with its unchanged argument pair. This is consumer-only
serialization: the recording writer, original slow allocator,
parking and reset do not take a stripe. The guard is not held
across packet callbacks, submission, or an arena semaphore wait.
No new owner/arena registry, allocation, scheduler credit, wake,
forced close, or speculative reset is introduced. Stripe
collisions may serialize unrelated releases.

Under the covered leaf contract, a delayed nonhead release
cannot be swept by another consumer before it finishes its
mark/tag publication. A subsequent head can consume that mark
only after the nonhead leaves the stripe. A writer cannot reach
the idle zero header while the earlier frontier is blocked by
that outstanding section. After a successful head CAS, the
release no longer inspects arena headers or updates the tagged
cell; it may only signal the original captured semaphore. The
writer may then reset/reuse the backing without an outstanding
consumer CAS from the previous epoch. Writer registration races
still use the native CAS retry protocol. The original idle-reset
stores are unchanged.

Exact CPU regressions exercise two actual release threads on the
same arena, a delayed nonhead mark preventing a preceding head
from sweeping it, actual head reclamation and original reset
geometry/store fixture after the final release, wrapped root
rederivation with a racing native waiter registration, and
unsupported fallback under the same stripe. The reset is a CPU
fixture rather than native title execution. This excludes the
delayed release/reset race for the covered shared entry only;
unverified interior/alternate entry paths, arena destruction
lifetime, arbitrary outer-lock/all-busy scheduler progress and
hardware parity are not established. No strict gate is enabled.

### B173: checked generic arena idle-reset reservation

The original generic slow arena allocator has two blocked branches.
The tail-exhausted branch first checks whether an immediate prefix
reservation ends strictly before the oldest header. If not, it can
reset the arena when that header is the recording-side start and is
zero. The native reset separately clears both tagged frontier words,
sets the writer start/cursor to zero/four, clears the initial header,
sets the sequence to zero, and restarts the aligned reservation.

The independent default-off `RING_ARENA_IDLE_RESET` switch installs a
guarded replacement at that actual generic slow entry, after all
fingerprint consumers and only if the B171 shared consumer release
leaf was successfully installed. The complete original allocator
fingerprint and movable entry are checked. This is not a new root-only
allocator: existing native callers and checked root constructors
invoke the same generic ABI.

Before mutation it proves the native idle-reset branch, requiring
the writer's exact empty section (cursor equals start plus four),
zero active header, coherent exact frontier/sequence, no registered
waiter, valid semaphore, aligned bounded arena and fresh reservation.
The original tail and prefix cases take precedence, including strict
prefix equality, and absolute base alignment is preserved. It
atomically clears both tagged words with the shared native 128-bit
CAS, then publishes the original reset metadata and consumes exactly
the requested reservation. A failed CAS or unsupported entry calls
the original trampoline once with unchanged arguments and no partial
reset. No packet payload, extra suffix, root field, semaphore, or
credit is changed by the generic reservation.

Under the B171 shared release contract, the last head publication
excludes delayed previous-epoch mark/CAS operations. The recording
writer neither acquires a consumer stripe nor waits for it: a final
retirement can still be completing its original semaphore signal.
The original slow trampoline retains all direct, wrap, blocking,
and unadmitted cases, including a reset reached internally after an
original wait. No speculative close, added scheduler wait or
allocator credit is used.

CPU regressions exercise actual B167 parked-root registration and
B171 serialized retirement reaching this reset implementation, then
constructing, sealing, and retiring a reused root in the new epoch;
a generic large reservation while final release still holds its
consumer stripe; strict prefix equality and absolute alignment; and
byte-preserving fallback including a lost tagged CAS. Native title
execution, arena destruction lifetime, arbitrary caller outer locks
and all-busy scheduling remain unproved. Strict pressure admission
and all other hard gates remain disabled.

### B174: generic slow reservation and waiter continuation

Read-only static inspection confirms seven direct call sites of
the generic slow allocator, including the two variable-size
texture record builders and the small linked-record builder
that were not covered by the root/packet constructor candidates.
Those callers consume the reservation's four-byte suffix after
the call. The generic entry must reserve the full requested size,
not construct a root or modify a caller's packet links.

The independent default-off `RING_ARENA_SLOW_WAIT` option extends
the B173 slow-entry replacement, requiring the B173 hook and its
B171 shared release prerequisite. Before any optional producer
patch, check all seven caller bodies, the original slow body,
and the four native wait/release wrapper fingerprints. Unsupported
fingerprints leave the B173-only path available. The native
fallback retains the entire original 64-bit size argument, and
the checked root caller explicitly zero-extends its request.

The generic writer proof validates the aligned live backing,
zero active header, circular occupied extent, sequence ordering,
frontier outside the occupied extent and valid native handle.
Before registering, prove that the reservation will fit when the
frontier reaches the current unsealed header. This is a capacity
proof only, not a credit grant or a claim that older work will
necessarily complete. Populated sections that would require
discarding their own bytes and other unsupported cases go to the
original before changing anything.

The replacement uses coherent tagged snapshots to implement both
original blocked branches, direct and prefix placement, and the
exact idle reset from B173. Direct capacity equality is permitted,
but room before an outstanding header is strict. A successful
park CAS preserves all other bits and invokes the original wait
wrapper once. A lost CAS reclassifies the observed frontier
without waiting; a no-progress return retains the original
same-bit registration semantics. After waking, recheck the
writer backing, start, cursor, sequence, active header and
semaphore. An admitted reservation consumes exactly the original
requested extent, leaving initialization to its caller. Once a
park registration succeeds, no original allocator replay is
permitted. Reset can now be reached inside this replacement's
wait loop, rather than leaving that transition exclusively to
the original slow trampoline.

CPU tests exercise the actual B171 serialized release implementation
against the same backing and tagged cell: two head wakes before
strict direct room, a competing nonhead CAS and a no-progress
wait before wrapping, generic wait through actual reset and new
root seal/retirement, and a lost park CAS that needs no wait.
Unadmitted geometry, waiter/sequence/header/handle state and full
argument-width fallback are checked without mutation.

No consumer stripe, writer lock or outer scheduler lock is taken
by this replacement, and no forced close or extra wake is issued.
Original native waiting can still hold caller-owned locks; this
does not establish arbitrary all-busy progress or outer-lock
ownership, independent arena destruction lifetime, or physical
runtime parity. All strict hard gates remain unchanged.

### B175: synchronize the actual idle arena destructor

The original context destructor at 0x2475140 runs its context
cleanup, returns the context index (0x24751c0 writes the inactive
identity marker), and calls the embedded arena destructor at
0x24751f0. The arena leaf frees the backing only if its ownership
byte is one and the base is nonzero, then closes the original
semaphore through the verified CloseHandle import. The original
constructor and backing initializer establish those same fields.
Read-only static call/branch inspection found one direct caller of
the destructor leaf and no absolute relocation reference to its
body. This is not a proof of every possible indirect caller.

B171's serialized release can publish the final head advance before
the semaphore wake has returned. The writer may observe idle and
enter destruction during that tail. The independent default-off
`RING_ARENA_DESTROY_SERIAL` option hooks the actual destructor
entry only after B171's shared leaf successfully installs and seven
original caller/initializer/free/close fingerprints match.

Admission requires the actual inactive context marker, aligned
arena/backing, exact empty writer section, zero active header,
coherent frontier offset and generation equal to that section,
clear waiter bit, valid handle and known ownership byte. Only then
does teardown join the same consumer stripe, synchronizing with
the tail of the release leaf, including its native fallback. The
complete identity is rechecked under the stripe. The stripe is
released BEFORE the original destructor runs: native free and
CloseHandle are not invoked under a replacement lock, and their
ordering and return value remain original. The wrapper never
changes backing ownership, frees a second time, drains work,
waits for a registered writer or creates a completion/credit.

This is an idle teardown completion barrier, not a full arena
lifetime registry. Non-idle, unbacked or unknown destruction
uses the original path without joining the stripe. A changed
identity at recheck is not claimed as synchronized. The proof
inherits native context destruction ownership and the known
shared release entries; arbitrary concurrent destruction or new
producer activity on the same context is not admitted. Stripe
collisions may delay teardown briefly, and physical execution
and outer-lock/all-busy progress remain unproved.

Four CPU regressions exercise a threaded actual B171 final release
paused inside the wake callback, a native release fallback fixture
holding the same stripe, refusal of non-idle/invalid destruction
while the stripe is occupied, and changed-identity recheck.
The native destructor callback fixtures verify exact arguments,
return value, one invocation, and no held stripe at free/close.
No actual title handle or backing was destroyed by these tests.
No strict hard gate was changed.

### B176: independent serial recovery from incompletely observed chains

Read-only inspection of both original lazy publishers confirms the
same unchecked count-sentinel pop after the new record is linked.
The original selected graphics/compute block consumers instead
visit each old chain record and call 0x4e9b530 separately with its
allocator and wanted serial. That native routine checks the signed
completed-serial difference before and after its own slot lock; only
an actual reset advances the serial and publishes the slot. The
selector, both block consumers, both lazy bodies, serial wait and
unlock fingerprints still match. A direct-call scan found 50 distinct
function bodies calling the lazy entries, none directly acquiring
the shared ring lock. This does not establish the transitive caller
lock set or exclude indirect callers.

The existing B144/B145 pressure assist and B158 selected retirement
previously required complete captured provenance for every chain
record, even when an unrelated record had no observed host epoch.
B176 separates independent slot return from whole-node recycling.
Under the already validated original ring lock and the existing
nonblocking pool/ledger guards, a linked owner-free zero-reference
node may admit a uniquely captured record from an incomplete chain.
The actual chain is walked to its end with a 4096-record and physical
extent bound, using fallible scratch allocation. All captured records
must appear in exact publication order with identical link bytes,
the node generation must match, and overlapping, repeated, malformed,
missing or changed records refuse the audit. Even unknown siblings
must name real live pool slots and non-future serials. A candidate
allocator is excluded if *any* unknown record aliases its slot;
conflicting captured host identities for the same allocator/serial
also refuse. The audit never marks the incomplete chain complete.

The same proven subset supplies existing bounded landing receipts,
ready-slot retirement after the original node-fence predicate, and
the existing selected-node per-record retirement at the genuine
post-selection serial-wait boundary. The latter still requires the
actual generation increment, ownership transfer, unlinked node and
completed cached fence. Unknown records continue through their own
original waits. No new hook or flag is introduced. The original slot
transaction additionally requires the exact current serial to equal
completed plus one (including wraparound) before resetting, rather
than merely observing a positive signed difference. Host epoch
ownership, COM identity, actual pool generation, slot lock, and
tagged free-head publication remain mandatory. No node bytes, ring
links, scheduler credits or native close operations are changed.

The strict whole-node selection/reuse path still requires a complete
chain and every exact retirement; the strict all-busy gate remains
closed. Three CPU regressions exercise the shared structural audit
and real serial/free-head transaction for both classes: missing
unrelated provenance with a different busy known slot, alias and
malformed-chain refusal, and skipped-serial refusal with wraparound.
They use synthetic host-reset callbacks, not a title/GPU execution.
The unresolved dependency is a legal continuation when the last
slots remain genuinely open, retained, held or unsubmitted, or
when another publisher wins the original unchecked pop. Such work
can require the current caller's unknown outer scheduler/default
context locks and a recursive lazy allocation during closure.
Neither an independent landing receipt nor the original node
reserve or phase credits proves that this work can be closed or
that an allocator is available. No forced close, unbounded added
wait, or strict admission change is justified by this batch.

### B178: bounded recursive graphics submission pressure

The checked graphics dispatcher resolves the next packet before acquiring
its packet credit. A recursive fixup can therefore request an allocator
while an older, already-published close-ring range still awaits submission.
B178 adds an optional early handoff at that exact outer resolver boundary
when both existing pool-progress switches are active and the graphics pool
is known empty. It requires the checked drain, enqueue and consumer hooks,
the single submit-thread startup and complete submit-mutex slow acquisition
fingerprints, and the exact live primary close ring. It does not call the
original blocking drain or recursively close a list.

Only an unflagged ordinary command-list range with a pending fence, exact
current serials and no deferred producer callbacks is admitted. The next
packet must be an unflagged ordinary packet with a real resolver head.
The native submit mutex is acquired by a single zero-to-one CAS of its
actual counter; contention refuses without joining the wait queue. Under
that mutex an existing positive ready credit guarantees the single
consumer cannot make the ready semaphore negative before needing the
same mutex. Another producer can still race the observed free credit:
only an actual CAS debit admits the new record. The transaction writes
one native submission record, advances the original close-ring serial
and submitted index, signals one actual ready credit and uses the checked
native unlock to service any arriving mutex waiter. No packet-range
credit, allocator, GPU receipt, or completion is fabricated.

Only during the successfully admitted resolver call may the original
graphics lazy recovery resnapshot a not-yet-landing queued range: at
most eight scans and two exact receipt waits within the existing
two-millisecond waiting budget. Every return still requires the existing
host epoch, pool generation, original fence and real free-head
transaction; the original lazy publisher still owns its pop. No wait
for a queue slot or mutex is added. An unavailable ready credit, held
mutex, full queue, foreign or special packet, callback, or lost CAS
preserves the original path. The scope is thread-local and restored
after resolution, and compute and nested dispatcher paths do not gain
another early handoff.

CPU fixtures cover wraparound, exact record/serial publication, one
concurrent ready debit, refusal before mutation, and dispatch/scope
ordering. Actual title/GPU execution remains untested. This is a
restricted continuation for already-published graphics work, not a
proof that genuinely open/held/foreign lists can be closed under an
unknown outer lock set, or that a drained range owns the exact needed
allocator. A sleeping submit thread with no ready credit and a
competing unchecked original pop still lack a proved continuation.
Strict all-busy admission remains disabled.

### B179: live submit consumer and native idle wake admission

B178's positive-READY requirement excluded an otherwise empty FIFO and
its signal ran before mutex release, unlike the original enqueue. B179
requires an actual live checked submit-loop owner, checks the native
head/tail/count geometry (including the initial all-ones index), and
audits the queued records under the original mutex to refuse any
termination record ahead of the new range. The consumer withdraws
optional admission under that same mutex before consuming termination
or handing an unsupported record back to the original loop. A second
replacement consumer owner permanently disables the optional path.

The pressure transaction accepts zero READY or one actual parked
consumer deficit as well as positive credits. It claims the real
FREE credit with one CAS, writes the exact FIFO record and original
close-ring serial/index transition, unlocks with the original helper,
then signals exactly one native READY credit. This uses the ordinary
signal implementation: a nonnegative word is incremented atomically,
and a negative word invokes the original checked native slow signal.
A competing wake or transition into sleep is handled by that protocol,
not by a synthetic ready count, packet credit or completion. There is
no added native wait for a queue slot or mutex acquisition.

The checked native slow signal has a static initialization branch.
Before acquiring the submit mutex, the optional path decodes the
initialization epoch operand from its complete checked fingerprint
and requires the actual calling thread's static TLS epoch to cover
an initialized guard. Cold or unknown TLS state refuses before any
mutation, including on the previously admitted positive-READY path.
The remaining native wake/release helper's complete transitive lock
relationship to unknown outer graphics locks is not proved. The
revised early handoff therefore additionally requires the separate
default-off experimental flag VICTORY_RING_POOL_NATIVE_WAKE_PROGRESS=1
along with both existing pool-progress opt-ins and checked hooks;
when absent it retains the original dispatcher drain boundaries.

The CPU fixtures exercise exact credit and serial transfer at an
empty FIFO, a parked consumer, a consumer parking after unlock, a
competing wake, malformed queue geometry, termination ahead, inactive
consumer, and initialization preflight. Native semaphore wake,
physical GPU execution and arbitrary transitive outer locks remain
unvalidated. No guarantee is made that the early range owns the
desired allocator. Genuinely open, held, unsubmitted or foreign
recordings still cannot be force-closed; the original unchecked pop
race is unresolved. The existing bounded receipt scans and strict
all-busy gate are unchanged.

### B180: checked native wake leaf and mutex release graph

The remaining B179 wake question is resolved for the initialized
native semaphore protocol. A read-only local static audit (no title
execution) found that the initialized slow READY signal uses a
compare/exchange on the existing credit word, selects the existing
pooled semaphore handle, and tail-transfers through two leaf thunks
to the host ReleaseSemaphore import. There is no title scheduler
mutex acquisition, callback, or wait on the awoken thread along this
branch. The native submit mutex's contended unlock performs its
credit CAS or enters that same slow signal, and likewise does not
wait for the next mutex owner. The cold static-initialization branch
is still excluded by the actual calling thread's initialized epoch.
The pooled waiter allocation, reference, native wait, and reference
release leaves and the pool initializer are also fingerprinted;
the waiter alone may block in the host WaitForSingleObject.

The optional continuation verifies the exact full wake/lock leaf
fingerprints, both relocated semaphore helper fingerprints, and the
mapped release/wait imports against the actual host exports resolved
at installation. Both imports are checked again before admission;
diagnostic timeline wrappers, null/rebound imports and unknown
targets refuse before any queue mutation. The initialized static
pool pointer must identify the exact native table and its 127
handles must be non-null, non-invalid values. A negative READY
credit with the unassigned slot sentinel is not a valid parked
claim. The native helper remains responsible for the actual
CAS, slot-index reset on the last wake, and one real semaphore
release; no independent wake or completion is fabricated.

The extra B179 VICTORY_RING_POOL_NATIVE_WAKE_PROGRESS flag is
removed. Admission remains under the two existing pool-progress
opt-ins, exact producer/consumer hooks, live single consumer, and
runtime wake preflight. The consumer does not enter this optional
lifecycle when the existing opt-ins or producer hooks are absent.
Strict all-busy admission remains disabled. Native semaphore pool
exhaustion/corruption, platform API failure or third-party changes
to the host exports are outside the checked native contract.

The CPU fixtures now check the actual low-bit slot-sentinel reset
and competing wake, reject rebound imports, invalid table identity,
invalid handles and the invalid parked sentinel, and use a separate
host-owned Windows semaphore to verify real release-before-wait
and waking without waiting on an independent outer lock owner.
No title semaphore or GPU is executed by these tests. This closes
the initialized native release-side lock dependency, not the
remaining arbitrary open/held/foreign recording closure, exact
allocator ownership of the drained range, or original unchecked
pool-pop race.

### B181: targeted graphics allocator retirement directly into a new recording

The original close-ring writer attaches released nodes to the pending
queue serial before publishing its ordinary closed-list packets. The
outer resolver may need a new graphics allocator before the next
packet can be dispatched. Before the checked early drain, snapshot a
candidate from the actual packet list identities: a linked owner-free
node with the exact pending graphics serial, its live pool generation
and native slot serial, and a registered host epoch whose only
outstanding recording is a single closed, unclaimed list occurring
exactly once in this range. No inferred completion from a credit or
unrelated fence. Carry the candidate only into that resolver scope if
the actual enqueue committed.

The native retained graphics close can detach the previous allocator
while retaining a different current bump block. The direct path is
restricted to the original default resolver context, an empty list,
an exclusively owned current bump block with sufficient exact
downward-bump room, a complete destination record chain and an
independently admissible sideband packet reservation. The native
allocator-reset path is synthetic: its successful operation advances
the host epoch; it does not reset a physical host command allocator.
The combined owner transaction requires actual quiescence and the
native node fence to pass before committing. Under the original shared
ring lock, revalidate the released source, generation, token, chain,
slot serial and COM identity; acquire the original slot lock without
waiting; then acquire the host registry and owner locks by try-lock.
The callback only performs the native empty tagged-head CAS and
serial/link stores. A competing publication invalidates the CAS before
any serial mutation.

The native push preserves the high tag and links the retired slot to
the old head; the subsequent native pop advances the tag and restores
that old index. Fuse the pair while the original head is the exact
count sentinel: CAS the sentinel to itself with the next tag, store
the sentinel as the retired slot's link, pass only the old serial and
advance the current serial once. The selected slot never becomes
visible to another pop. Advance the host epoch and establish one
same-thread producer in the same owner transaction. Old chain records
are left intact; a later original wait sees its old serial passed,
and the host epoch proof rejects retiring the newer recording using
that old stamp.

Drop the ring, slot, registry, owner and ledger locks before calling
the original lazy tail; retain only the existing pool lifetime read
lease. Commit the already-proved native bump, owner tag and new chain
record; set the list allocator so the original nonzero-allocator
continuation executes its usual cache ResetX, sideband and finish
without a second unchecked pop. The ResetX receipt is published only
after actual successful reset, binds the single producer to the
returned list address, and is rechecked with the new epoch and the
actual destination chain. Publish the new provenance, never replay
after the transfer. A lost post-transfer identity is terminal rather
than a second acquisition. Contended provenance publication leaves
the actual native chain intact and prevents claiming the missing stamp.

Existing two pool-progress opt-ins apply; the strict all-busy gate is
unchanged. This addresses the selected allocator's competing-pop
window, not the general native sentinel read by another unchecked
caller. Bounded recovery still falls back before ownership mutation
if a real completion does not arrive, if a different slot becomes
available, if a source node is recycled, or if the exact destination
does not have room. Open/held/foreign recordings, outstanding
translation obligations, block rotation and arbitrary compute pressure
remain outside this path. No title execution or GPU validation was
performed. The CPU fixtures test exact closed-epoch completion and
one-use ResetX receipt, refusal of wrong/unbound list identity, native
tag and serial wrap without intermediate free publication, and exact
current-block bump geometry. They do not prove live scheduler
reachability or complete all-busy progress.

### B183: checked ordinary graphics and compute free-head acquisition

The B181 direct resolver retirement handles one particular released
allocator epoch. Ordinary lazy allocation is a different dependency:
the old assistance scan only observed available space, then entered
the native unchecked tagged pop. If another publisher claimed the
last slot in between, the native loop could read the count sentinel
as a real array index. Both checked graphics and compute lazy entries
now have a separate ordinary free-slot continuation. It does not
require a drained graphics range or advance an allocator epoch again.

Before ownership mutation, prove the actual context-owned current
bump block, complete destination chain, exact relative downward
allocation and independently admissible sideband reservation.
Audit the native cache fallback as well: the global cache's pop
checks its count, but a miss enters the per-context circular cache,
whose credit acquire can otherwise invoke scheduler work or park.
The two original acquire branches are fingerprinted. Require the
embedded cache's actual signed positive credit, valid count/index
and non-null next entry. The native context's sole recording owner
is the credit consumer; asynchronous retirement can add credit.
This excludes the fallback's scheduler-wait branch for the admitted
call even if a competing publisher wins the global cache's last entry.

Take the actual tagged free-head CAS under the registered synthetic
allocator's owner-admission lock and exact live pool generation
lease. Validate the index before reading a slot, revalidate serial,
COM and next link immediately before the CAS, and advance only the
native high tag. A free slot has already undergone allocator Reset;
retain its current serial and host epoch, do not retire it again.
If the CAS loses to a last-slot competitor, the checked retry sees
the count sentinel without reading it. Drop all probe-owned locks,
perform at most one existing bounded actual retirement/landing
assistance pass for the same class, and attempt the real CAS again.
No assistance result is interpreted as ownership. Ordinary contention
has a bounded retry count. Contradictory results after a committed
CAS are terminal, never a refusal that replays the original pop.

After a real reservation, use the existing native nonzero-allocator
continuation to perform cache ResetX, sideband and finish exactly
once, sharing the B181 post-claim tail and actual ResetX receipt
without repeating its direct retirement transaction. Publish the
current serial in the exact new node-chain record. Both existing
pool-progress opt-ins are required; there is no new user-facing
switch, and the strict all-busy gate remains false. If no slot can
be reserved or the preflight cannot prove the current block/cache
state, preserve the original before any context or slot ownership
transfer. Do not repeat the assistance pass on that fallback.

The CPU tests exercise a competing last-slot pop and actual retry
after a publication, empty and contradictory post-CAS results,
signed embedded-cache credit and actual entry selection, distinct
graphics/compute head transitions with unchanged native serials,
and the real synthetic owner producer/ResetX receipt preserving
the already-reset epoch. These establish the admitted checked path,
not every original callsite's sentinel safety. Unsupported fallback
still uses the original unchecked loop; arbitrary open/held/foreign
work, block rotation, an exhausted embedded cache and unproved
current-block geometry remain outside the path. No title/GPU runtime
or backing relocation has been validated.

### B184: checked immediate new-block rotation with allocator ownership

B183 requires sufficient room in an existing context-owned block.
The native graphics and compute outer allocator slow helpers first
test the already reserved pressure credits (A > B), otherwise enter
global credit acquisition or scheduler wait. Their successful
immediate route selects a block with the original ring lock, waits
its previous serial chain, charges B by 0x100, sets the in-use token
and one initial reference, and appends it to the current packet's
owner-mark chain. The outer publisher replaces the bump block, retries
the allocation and drops exactly one old bump reference. Only then
does the original lazy allocator enter the unchecked pool pop.

The new rotation continuation addresses this exact immediate route
for both graphics and compute. Prove a genuinely exhausted current
block (24-byte, align-8 relative bump debit exceeds remaining room)
or an initialized empty bump; independently check packet room, empty
list state, actual embedded-cache credit and the owner-mark tail.
Validate the old reference release including the exact class's
pending-retirement tail for a final reference. Refuse an owner-free
mark chain rather than guessing its relationship to prior pending
nodes. The relevant native slow, release and packet initialization
bodies must match their checked fingerprints.

Under the original uncontended shared ring lock, retain the original
first eligible block and traversal-index reserve rule. Do not skip
an inconvenient first node. Its original fence must pass (or be
fresh), with ordinary cached fence identity checked for used nodes.
Retire every exact old allocator chain entry through the actual
registered epoch and serial publication; if any operation refuses,
leave the node linked. A failed publication after a real epoch
advance is terminal, not an original Reset replay. Independently
successful old-slot retirements are not rolled back.

Before the new native free-head CAS, revalidate the complete retired
chain against both live pool generations under a retained lifetime
lease, prepare the new block's exact first record geometry and
allocate its new ledger capacity. Recheck existing pressure credit
at selection. Only an actual checked allocator CAS permits unlink
and generation advancement, using the original node ownership and
link operations. A competing last-slot publisher or unknown slot
leaves the candidate linked. No invented allocator or node credit.

Release the ring and ledger locks, retaining only the existing
pool lifetime lease. Empty the old retired chain, charge B using
the original atomic add, publish the in-use token/reference and
append the new mark; publish the rotated bump and perform the
actual old-reference release once. The shared checked lazy tail
then adds its new serial record and enters the original successful
ResetX/sideband/finish continuation with no second pool pop.
No global credit acquisition, scheduler flush, or waiting for an
unretired chain occurs on this path. The original shared pressure
word's check/add protocol is preserved; this is not a new universal
atomic credit reservation across other native publishers.

Four CPU fixtures check first eligible selection and refusal before
unlink, original traversal reserve, exact failed-bump/credit
predicates, and real ordered rotation publication and final/nonfinal
old-reference release on both class layouts. They do not establish
live scheduler reachability or physical backing reuse. The existing
two pool-progress opt-ins are required, and the strict all-busy
gate remains false. Unavailable existing credit, unproved or busy
node chains, exhausted embedded caches, owner-free marks and
arbitrary unsupported original fallback are unresolved. The
five-region constant-ring backing itself remains unchanged.

### B185: exact embedded-cache return before a graphics fix-up

The prior checked close-writer handoff was attempted only when the
graphics allocator free-head was empty. An allocator can be available
while the default graphics context's embedded list cache has no credit.
Entering the lazy nonzero-allocator continuation in that state can
invoke the original scheduler/close slow path before ResetX.

The eligible outer, unflagged graphics resolver now checks that context's
actual empty lazy list and embedded cache identity (entry array, count,
read index, signed zero credit and unassigned semaphore slot).
For cache-only pressure, an earlier ordinary packet in the same
still-owned close range must name that exact embedded owner and a cache
entry naming the packet's actual list. The existing complete range,
FIFO, native wake and live consumer checks still apply. This transfers
the same previously published range in order; it does not close a
context, invoke a callback early or grant a cache credit.

Only a successful handoff creates a scoped one-use cache target. At the
actual matching graphics lazy entry, before any checked ring or pool
claim, observe the existing cache for at most 128 yields or two
milliseconds. The original submit consumer alone returns the entry and
credit through its existing callback. Recheck the default context and
the same entry array, count and read index; positive signed credit is useful only with a real
next entry. A changed identity, deficit, missing entry or timeout does
not authorize acquisition. The checked current-block/rotation paths
still perform their own complete preflight. The direct retired-slot
path now also requires the checked positive cache predicate before
committing its slot, so its native tail cannot enter a known exhausted
embedded cache under a retained producer.

This is a bounded continuation for a specific already-published
graphics cache owner, under the existing pool-progress opt-ins. No
credit is synthesized, no GPU completion is inferred from a cache
return, and no original slow wait is replaced generally. Independent
CPU fixtures cover the actual credit observation and refusal, the
wrapped packet's exact owner/entry admission, and the one-shot scoped
target. Global spare-credit
acquisition, arbitrary cache deficits and compute scheduler waits,
unproved outer locks, and five-region ring relocation remain open.
The strict all-busy gate remains false.

### B186: actual scheduler deficit before checked rotation

The immediate rotation preflight previously refused A <= B even when
the current job's scheduler independently returned node credit shortly
after the exhausted bump. This is separate from the embedded list-cache
semaphore: a real cache entry or allocator slot is not node credit.

For graphics and compute lazy entries, prove the complete existing
rotation geometry, positive embedded-cache credit, packet reservation,
and old-reference/mark ownership before considering a deficit. Using
the checked ring lock's loader TLS slot, require the actual current
recording context, initialized lock-owner identity, and a valid worker
class. The context must be nondefault and still name the same aligned
pressure word, distinct from the default X. The upper byte must describe
the already-published scheduler phase with no parked class or other
pressure flags. This is a narrow current-context binding check, not a
complete scheduler-job registry or proof of arbitrary outer locks.

Observe at most 128 yields or two milliseconds without retaining a
pool lifetime lease, ring lock, ledger lock or allocator reservation.
Only the same live word with a genuine A > B permits the existing
rotation selection. Native redistribution/global-grant publication is
authoritative; the observer never changes A, B, C, spare count, phase,
or a class semaphore. Lost identity, invalid phase, timeout, or an
unavailable slot refuses the optional path. The complete rotation
preflight is repeated after observing credit. Recheck the same binding
and ready credit at selection, before reserving a slot, and inside the
actual host-owner callback immediately before the tagged-head CAS.
After success the existing original-order B charge, mark and old
reference release/ResetX continuation remains unchanged.

If the real checked slot CAS path instead observes the pool's count
sentinel, release the entire rotation transaction. Use the existing
bounded exact pool-retirement/landing assistance at most once, sharing
the current-bump and original-fallback assist budget. Retry the actual
first-eligible selection only after an available head is observed;
revalidate the same rotation plan and scheduler binding before any
slot ownership transfer. The head observation alone is not a claim.
Unknown topology, busy/unproved selected chain, lost credit, or another
producer winning the slot still refuses. This also covers the compute
class's independent landing path; no additional native wait is created.
The scheduler observation and existing landing assist each have their
own two-millisecond polling budget.

CPU fixtures cover both class layouts, an independent real-word grant,
default/foreign context, phase/parked rejection, timeout and withdrawal
before the actual slot CAS, and the one-shot empty-pool retry. The checked source map describes a global
spare debit and A/C increment but not the precise flush/grant order,
manager synchronization, or recovery after partially committed
two-word publication. No speculative spare debit or native scheduler
wait registration is added. Native redistribution may not progress
while an unknown outer lock is held; the optional observation does not
guarantee progress and the original fallback retains its behavior.
The original check/add protocol is not a universal atomic reservation
against all native publishers. Full global-grant, parked-deficit,
all-busy and five-region backing relocation contracts remain open.
The strict pressure gate remains false.

### B187: exact five-region shared backing lifecycle

The existing writable whole-section port can preserve the original A/B
descriptor regions and C/D/E resource layout without rewriting guest
pointers, low-32-bit descriptor handles, or the context's copied
resource/GPU fields. Relocating just C is not safe: the original resource
spans C/D/E, and the main descriptor heap spans A/B/C.

The default-off `VICTORY_RING_SHARED_BACKING=1` candidate requires the
existing layer-descriptor init wrapper, installed ring provenance init
and shutdown hooks, and ordered section port (`VICTORY_PORT_CONSTANTS`
and `VICTORY_PORT_SECTION_ORDER`). After successful original renderer
initialization, capture the actual global geometry, block count and
size, copied GPU base, descriptor delta, resource and object identity.
Require exact A/B/C descriptor heap extent, the original address-backed
C/D/E buffer, and the layer's same-address guest CPU/GPU representation.
The physical receipt requires five adjacent registered section views,
exact physical offsets and section capacity, allocation generation,
64 KiB alignment, low address extent, and actual committed mapped pages.
The canonical host GPU VA remains private to the existing port.

Retire the registration before original initialization, ring-node
initialization and shutdown. The ordered port checks live generation and
extent on new canonical import or existing canonical lookup; retired or
changed primary views cannot qualify, including aliases of the retired
physical section. This does not destroy retained native owners. Checked
lazy ring allocation and graphics/compute indirect preflight require
the current published backing receipt when this candidate is requested;
otherwise use the original operation. The legacy descriptor split and
original initialization result are preserved on refusal.

The receipt is an admission check, not a new lifetime pin across all
native calls. The existing canonical resource retains its secondary
section view. Startup before publication remains on the baseline path;
already retained shadows are not retroactively replaced. The original
standalone reset, arbitrary CPU writes, descriptor/bindless consumers,
untracked mapping changes and all original caller lifetimes remain
outside this proof. No original backing is moved, and no arbitrary
guest delta is synthesized. This is a same-physical-backing dependency,
not completion of relocation or all-busy pressure. Strict gates remain
unchanged. CPU fixtures cover real five-view Win32 mapping/retirement,
resource extent and stale generation rejection, exact descriptor split,
low-address geometry and indirect record extent. No GPU execution or
performance claim is made.

### B188: retain the exact original ring publication through native issue

Physical allocation generation is not a renderer reset generation. A
retained recording can name the same canonical COM buffer and exact
physical bytes after the original renderer republishes an identical
five-view layout. B187's physical comparison alone would admit it.

Under the existing default-off shared-backing mode, the port now assigns
a non-wrapping publication serial to each successful registration after
retirement. The actual canonical placement and its immutable Shadow
carry that serial; it is separate from SectionBytes and does not change
physical alias/conflict comparisons. Live idempotent registration keeps
the same serial. An old or untagged pre-publication Shadow cannot be
restamped to match a newer registered ring. Fresh registration removes
old placed address-cache entries (including same-section aliases) via
the established retirement path; retained list/descriptor owners are
not modified or destroyed. New cached lookups check the serial.

The existing Deferred section checks at CPU preparation and native
issue compare physical bytes, exact canonical COM identity and the
recorded publication serial. Raw canonical producer/consumer pairing
requires the same serial. For the normal synchronous section issue
path, after its mapping lease is acquired, a short nonblocking ring
issue reader excludes publication/retirement until ExecuteCommandLists
and its Signal return. The final check is repeated under that reader.
Original init/shutdown retirement and actual primary mapping removal
or section closure retire the serial before a new publication can
qualify. RHI's current receipt also requires the live port registration.
The retirement writer is not held across shadow-cache invalidation,
original code, callbacks or a GPU fence wait. The new stamped ring
route refuses the combined reserved-map callback case rather than
assuming its issue ordering; other section routes retain the baseline
behavior.

CPU-only evidence exercises an actual low-address five-view section and
secondary mapping owner notice. It checks same-physical same-owner reset,
nonwrapping serials, stale and untagged recording rejection, exact
alias admission, a concurrent retirement writer excluded by the issue
reader, actual remap retirement and surviving retained owner. The COM
identity comparator is exercised with the CPU owner notice's identity,
not a fabricated D3D12 resource or GPU queue.

This is an exact recorded section dependency, not universal relocation:
only consumers with the existing retained section Refresh/GpuWrite
steps participate in the submission proof. Standalone original reset
ABI, arbitrary raw writes and untracked consumers, the startup path
before the first publication, and mutation after native issue but before
GPU landing still depend on the original lifecycle. A refused retained
section recording is terminal at the existing submission boundary; no
speculative replay or rebinding is introduced. No title address is moved
and all hard admission gates remain unchanged.

### B189: recorded raw ring upload sources

The existing Deferred Fill steps retain an upload destination and a
title source address, but no Shadow. A raw constant table, scratch fill
or CPU-built argument upload could therefore outlive the original ring
publication and read newer bytes at the same address, including through
a separate physical alias.

With the existing shared ring candidate requested, every nonempty raw
Fill recording now retains the source's exact publication receipt (or
its observed absence). Live ring reads require one complete physical
run from the registered section, its exact allocation generation and
offset, the publication serial, and actual committed mapped source
pages. Partial and unknown mapped aliases refuse. Multiple adjacent
views of the same contiguous physical run are supported; a later
renderer reset never restamps a retained source. Recording reuse holds
the same receipt until reset, including the cached scratch fill route.

These recordings use the existing isolated synchronous section issue
route, even for an ordinary source in this opt-in mode. This is a
conservative cost of excluding an untagged startup fill from late/card
promotion before the first ring publication. CPU preparation rechecks
the receipt and executes exact ring fills directly with the mapping
lease and publication reader across a complete kernel read. It cannot
silently zero an inaccessible source, use soft-view callbacks, or
queue a raw-pointer wide fill. Ordinary fills retain their legacy copy
but must observe the same mapping epoch and publication stamp across
that unlocked operation. The preflight and final native issue checks
also validate the immutable receipts. The issue reader is still not
held across GPU waits or arbitrary reserved-map callbacks.

The CPU fixture maps a real five-view section and an actual independent
same-section alias. It reads the physical bytes through that alias,
refuses a startup receipt after publication, detects retirement and
same-physical republication, checks a transient republish during an
ordinary fill, and rejects an unmapped alias even with stale registry
metadata. No GPU or title executes. Raw CPU copy destinations, opaque
callbacks, direct guest CPU writes, and post-issue original ring
mutation are outside this proof. This is a narrower recording lifetime
fix, not completion of original ring relocation or strict pressure.

### B190: recorded raw ring Copy endpoints

The deferred title-to-title Copy fallback has two raw addresses. Checking
only the source, or checking after the legacy write, cannot protect a
newly published destination from a retained old command. Under the
existing shared ring candidate, record both endpoint receipts together
under the mapping lease and ring reader. The same immutable Deferred
range table covers subsequent Fill and Copy uses; a tracked Copy is not
joined to its neighbor because that would change its recorded extent.
These recordings select the existing isolated synchronous section route
and do not promote raw Copy operations to late/card steps. Existing
CPU/GPU command-position conflict checks still apply.
They additionally compare the retained raw ring range against earlier GPU
section reads/writes; a transiently absent virtual alias cannot erase the
recorded physical dependency during preflight.

Before an actual CPU Copy, verify both recorded endpoints and capture the
current mapping epoch and publication stamp. Prepare the existing kernel
writer (physical producer notice, alias/dirty tracking, guarded destination)
outside either leaf. Reacquire the same mapping epoch and the publication
reader, compare the stamp and both receipts again, then perform a complete
kernel read into private scratch followed by the kernel write while both
leases remain held. The scratch preserves the original source even for
physically overlapping aliases at different virtual addresses. This
candidate bounds each snapshot at 16 MiB; larger copies, inaccessible
sources, or uncertain destinations refuse rather than guess an ABI or
silently use sparse zero filling. No materialization, arbitrary callback,
or retry takes place in the locked byte-transfer interval. A failed
kernel destination write remains terminal (the kernel may have copied a
prefix); a failed source read cannot change title bytes. The normal
post-copy journal notifications and the final native issue receipt checks
remain in place. Default-off operation retains its existing copy and
joining behavior.

CPU fixtures exercise a real five-view section and independent overlapping
alias, both directions between ring and ordinary memory, a prepublication
recording, same-physical republication of either endpoint, a reset during
writer preparation, unreadable source and unmapped destination alias.
The Deferred fixture also exercises actual checked CPU copy ordering,
receipt retention/reset and the default-disabled route. No GPU/title work
is executed. The ordinary endpoint receipt proves exclusion from the ring,
not a general allocation generation for all private title memory. This
does not resolve opaque CPU callbacks, arbitrary guest writes, unsupported
intra-list GPU-to-CPU dependencies, post-issue ring mutation or original
backing relocation/strict pressure. No admission gate is opened.

### B191: deferred rectangle CPU source ownership

The CPU rectangle fallback was not a Fill or Copy: `draw::rectangles`
recorded `Step::Host` with its vertex range and an opaque closure. It
retained the native allocation but could read a newer original ring
publication at submission (including through an independent alias),
then expand those vertices into the list's upload allocation. A failed
kernel read could even fall back to dereferencing the title VA.

The actual `defer_host_read` recording now captures the same immutable
ring range receipt as Fill/Copy and retains it until recording reset.
The rectangle transformation receives the bytes from the recorded
source as a slice rather than performing its own raw title read. With
the existing candidate requested, one private snapshot is read in full
under the mapping lease and publication reader, with the exact receipt
revalidated before the read. A failed kernel read never reaches the
transform. The pure host transform runs after releasing both leaves;
reacquire the same mapping epoch and publication stamp and revalidate
the receipt before returning, refusing a transient republish before
native issue. The existing synchronous section admission, final issue
checks and retained physical CPU/GPU conflict scan now cover this Host
step too. No extra per-vertex payload allocation is introduced: the
legacy rectangle code already used one full private read buffer. Default
operation retains its prior kernel read and pinned raw fallback.

Two exact CPU fixtures exercise the actual Deferred Host recording and
primitive expansion in both modes, submission-time rather than record-
time bytes, reset ownership, a real five-view section and independent
alias, startup/stale publication refusal, unreadable and unmapped source
refusal, and a republish during the unlocked host transform. The ordinary
tracked path deliberately requires a complete existing kernel-readable
source; it does not materialize a soft view or retry an uncertain range.
This does not cover `Step::Placed`, movie planes, general texture staging,
arbitrary `Step::Run` or the original post-issue ring mutation/relocation
contract. All admission gates remain closed as before.

### B192: placed CPU mirror and movie-plane ring endpoints

The ordinary placed buffer-copy path retained its GPU shadow but the
submission-time CPU mirror still read and wrote raw title addresses. The
actual `place_copy` recording now captures both exact endpoint receipts
before emitting copy commands, retaining them in the Deferred table and
in the placed step, along with any native title allocation owners. Its
existing synchronous section admission, earlier physical GPU conflict
scan and final issue validation therefore cover both endpoints. The
tracked mirror refuses an unsettled predecessor rather than silently
skipping the CPU mirror. The B190 guarded copy implementation is shared:
verify source/destination, prepare the writer outside the mapping and
publication leaves, reacquire the same epoch and stamp, then read the
complete source before writing the destination. The returned snapshot is
also the list's upload source (when required) and the shadow reference;
the destination readback comparison uses a fixed 4 KiB scratch rather
than a second payload allocation. A failed or partial kernel operation
is terminal on this candidate path; it does not retry against a newer
mapping. The 16 MiB snapshot cap remains, including for placed mirrors.

Both movie-plane upload allocation branches now record a common Plane
step with the exact full source receipt. A linear plane reads only its
needed prefix directly into the existing exclusive upload, revalidating
the full recorded extent before the kernel read and after the operation.
The detile branch uses the existing per-thread texture capture scratch,
performs the detile after releasing the mapping/publication leaves and
revalidates the original epoch/stamp/receipt before issuing. Unreadable
sources or failed detiles refuse instead of zero-filling a changed ring
source. Default-off placed and plane paths retain the prior behavior.

The exact CPU fixtures use real five-view backing and a physical alias,
exercise a multi-page overlapping placed mirror and its verified bytes,
the actual linear and detile plane preparation paths, stale publication
and unmapped alias refusal. A Deferred fixture checks both default-off
and tracked recording, execution of its actual Plane callback and
receipt retention/reset. No GPU or title is executed. General texture
staging/prelude refreshes, opaque Run callbacks, unsupported intra-list
GPU-to-CPU dependencies, arbitrary guest writes and post-issue ring
mutation remain outside this proof. Original backing relocation and
strict pressure admission remain incomplete; no gate is opened.

### B193: general texture staging and committed prelude ring sources

Both ordinary texture refresh recording paths (`defer_texture` and
`defer_prelude_upload`) now retain the exact source range receipt and
the existing staging/native owners in the recording. The existing
section admission, retained physical conflict checks and final issue
lease apply to the actual `Step::Texture`, not just to movie planes.
The tracked general staging path cannot enter the speculative front
or wide texture refresh queues. Instead it reads the complete recorded
range at its step through the kernel into the existing per-thread
capture scratch, detiles into the existing staging allocation, and
rechecks the mapping epoch, ring publication and source receipt before
accepting the snapshot hash. There is no sparse-zero/raw-pointer
fallback or hash/watch-based skip for this experimental route. The
direct-list upload is recorded even when the legacy cache was clean;
otherwise the newly checked content could arrive a list late. Multiple
recordings of the same native texture in one list refuse in this mode,
because one mutable staging allocation cannot preserve two different
command-position snapshots. No duplicate staging payload is allocated.

Strict committed prelude preparation likewise uses the retained receipt
for its full capture, including the mirrorless direct detile path.
It retains the pre-existing strict upload ownership and digest reuse
contract. Since those captures run after the CPU steps, a later deferred
Copy, Placed or opaque Run after a tracked late-capture texture refuses
at section preflight rather than silently reordering that read. The
ordinary prelude uses the staging content captured at the actual step.
Reserved mapping callbacks cannot yet share the original ring issue
lease: a tracked reserved prelude refuses before freezing its mapping.
The sparse-to-ordinary required fallback is also refused under ring
tracking because it appends a new recording intent after admission;
capturing a fresh receipt there would not prove the old sparse consumer.
These are explicit limitations, not new admission gates. Default-off
texture refresh, sparse fallback and partial-read behavior are retained.

CPU fixtures cover the actual Deferred Texture recording, staging
retention/reset and late-source ordering refusal in both modes, plus
real five-view backing and alias capture through the general texture
scratch/footprint detiler, changed bytes, stale publication, inaccessible
and unmapped sources. No native GPU texture is created in these fixtures.
Ordinary tracked sources must be completely kernel readable; repeated
mutable texture occurrences, reserved mappings, sparse recovery, worker
capture, arbitrary title writes and post-issue ring mutation remain
outside the demonstrated contract. Original backing relocation and
strict ring pressure remain incomplete.

### B194: bounded original node-exhaustion rotation recovery

The B186 checked rotation could recover a class allocator count
sentinel after selecting a native ring node, but a genuinely exhausted
native selector itself returned the same `None` as a failed ownership
proof. Therefore it could never retry when all linked blocks were still
waiting for their packet fences. `try_rotation` now reports distinct
native selection exhaustion, refusal, and committed rotation outcomes.
The checked graphics and compute lazy slow path uses its existing
single assist budget for either a real allocator sentinel or a real
node shortage, never for a generic refused transaction.

On node shortage, preserve the original traversal-index reserve: the
first two linked nodes alone cannot supply a selection. Only an actual
third-or-later ordinary-token node may supply a completion obligation.
Use the validated original linked-list lock, exact complete serial
chain, original node generation/reference/owner checks, and live
graphics/compute pool identities. Every allocator in the chain must be
already retireable or have an exact independently admitted bounded
landing receipt; an unknown/held sibling refuses even if another
allocator could land. If the requested pool is also empty, require a
still-current unretired serial from that exact class. After allocator
landing, the existing ordinary fence-table path can capture the actual
relay-admitted fence producer. Neither a packet number nor a successful
wait grants node or slot ownership. The shared ordinary fence capture
also excludes the removed-device sentinel.

Only the exact nondefault TLS recording context and its independently
published ready scheduler credit can enter this assist. Snapshot both
pool generations and the current rotation plan, including the old
node's generation and bump cursor/room. Drop all ring, pool, ledger
and slot locks before waiting, use at most two receipt waits in one
two-millisecond budget, and recheck the same worker/context, phase,
grant, pool identities and plan before each wait/rescan and retry.
Retry the real original first-eligible selector under its lock, not the
node whose fence happened to land. All existing chain retirement,
native slot CAS and credit revalidation rules still apply; a replaced
pool, invalidated grant, malformed or incomplete chain, failed CAS or
timeout does not claim any node or fabricate a completion. After a
precommit refusal the existing original lazy fallback remains available.

CPU fixtures exercise the actual selector and traversal reserve with
busy linked nodes, ordinary/exceptional tokens, a changed first
eligible node and refused ownership claim without mutation; the
complete-chain landing decision refuses missing mixed-class siblings,
and the one-shot retry shares the pool assist budget. This is bounded
progress on a proven independently landing case, not a general
replacement for original scheduler waits. Unlinked/in-use blocks,
held/unsubmitted work, default-context resolver pressure, unsupported
fence queues, arbitrary outer-lock dependencies, scheduler parked
deficit/global grant and backing relocation remain incomplete. No
pressure admission gate is opened.

### B195: qualified original context cursor and relocation consumers

Map sections 6.5 and 11.2 identify two independent address formulas:
GPU base plus CPU offset from the ring block base, and CPU pointer plus
the descriptor heap delta. The original context initializer also copies
the resource and GPU base into context offsets 0x126B8 and 0x126D0.
B187's physical backing receipt did not include the original node table
pointer, these context copies or a recording's actual bump cursor.
The published geometry now includes the node table as well as its count,
stride and block extent; a changed table or stale context copy refuses
the qualified path rather than translating with a mixture of bases.

The opt-in shared-backing graphics and compute outer allocation paths
now perform the actual checked fast bump directly. Capture the context's
current node, generation, cursor and room; require the original in-use
token, unlinked node, matching recording owner and positive reference
count, exact table-index block address, and cursor equal to block start
plus room. Align downward relative to the recorded ring base, debit the
actual alignment padding, and require the complete returned extent to
have consistent GPU-base/offset and descriptor-delta translation within
the inline 32-bit range. Recheck the publication, physical registration,
context copies and cursor occurrence before writing only cursor and room.
On refusal or exhaustion, call the original outer allocator exactly
once before any replacement mutation. Its native slow path, hand-out,
pressure and reference transitions remain authoritative.

The same context/backing receipt supplies the base and record extent to
the existing checked current-bump, direct pressure and rotation lazy
paths. Retain it in the prepared bump/rotation and recheck its occurrence
at the actual native slot ownership CAS, including the direct retired-slot
transfer. The backing lifecycle uses a shared CPU read leaf during the
short cursor/slot commits, excluding the already-installed original
initializer and shutdown retirement without serializing independent
readers or holding the leaf across native callbacks or fence waits.
An observed change after irreversible allocator ownership is terminal,
not permission to replay the original allocator. The disabled route
continues using its original base reads and existing outer replacement.

The CPU fixture uses both original embedded list offsets and real
context/node memory to execute the production cursor mutation. It checks
relative alignment, padding debit, the preserved adjacent dword and node
ownership, consistent translated addresses under a modeled base change,
and no mutation on exhaustion, stale resource/GPU copies, changed node
generation, wrong table or delta. This is a relocation prerequisite,
not a relocated allocation: the current physical port still requires
the original same-address guest CPU/GPU resource representation.

The original standalone reset 0x2473090, context initializer 0x1B4D9F0
and allocation/mapping 0x1E86440/0x5C5FF00 lack a complete replacement
publication contract in the available source. In particular, a reset
which reuses the same addresses and bypasses the installed lifecycle
hooks is not proved by a current-value check. All old copied context
values, block/serial chains, descriptor and inline root consumers,
writable C/D/E mappings, outstanding queue/CPU references and teardown
must agree before any address rewrite. The original recording-thread
lifetime remains required; the CPU leaf is not a general mapping or GPU
pin. No reset ABI, new guest delta, backing move, scheduler credit or
admission gate is introduced. Full relocation and strict all-busy
pressure acceptance remain incomplete.

### B196: bind shared backing publication to the original initializer occurrence

The existing checked wrappers for renderer initialization (0x2478440),
node initialization (0x247AC20) and renderer shutdown (0x248B570)
now bracket their actual native calls. Previously the publication epoch
was sampled only after the renderer call returned. An overlapping
initializer or shutdown could therefore make the first call publish
against the second call's epoch, even if all the addresses were equal.

The renderer takes an entry token; a single node initializer nested on
the same thread can contribute a receipt only after its original call
returns. The receipt reads the contiguous original block base, table,
count, size and total byte fields and requires the CPU base, count and
size passed to the original initializer, an aligned nonnull table and
the exact checked byte extent. The final renderer publication requires
that same receipt, matching final geometry, the unchanged five-view
physical section, writable C/D/E resource and A/B/C descriptor split.
Failure, overlap, foreign-thread node initialization, duplicate node
initialization or standalone node initialization leaves the candidate
unpublished; the original calls and ordinary descriptor split remain
authoritative. A subsequent clean initialization can publish even when
it reuses the same virtual addresses.

An active initialization refuses the qualified graphics and compute
outer cursor and lazy allocation paths. The lazy entry now checks the
actual embedded context's copied resource/GPU base before any checked
cache or allocator recovery, rather than only checking global backing
geometry. The existing per-commit checks still govern actual cursor and
slot mutations. Local layer resource field reads exclude hooked teardown;
the lifecycle leaf is released before native initializer/shutdown calls
and before the GPU-side registration retirement waits for its CPU issue
interval. No new resource allocation, pointer rewrite, mapping, or
GPU fence wait is introduced.

The standalone reset (0x2473090) and copied-context initializer
(0x1B4D9F0) still have no source-backed checked replacement ABI or
complete caller/lifetime contract. The available documentation names the
functions and copied fields but does not establish a reset entry/exit
hook, all live context generations, or the ordering of outstanding
writable C/D/E aliases. The same-thread nested receipt is deliberately
required; if the actual original initialization does not follow this
sequence, the candidate refuses and the original path remains in use.
This is a checked publication prerequisite, not proof of physical
relocation, arbitrary standalone reset, or GPU parity.

### B197: exact original handout and recorded node retirement lifetime

The checked graphics and compute block consumers now bracket their
actual call to the original selector (0x5C280) with a thread-local
receipt scope. The checked selector supplies the selected node's
previous/current generation, original fence token, unchanged old serial
chain head, exact ledger publication revision and both native pool
generations while still owning the original ring lock, after the actual
unlink. A missing, duplicate, foreign or mismatched receipt cannot
authorize replacement of the later original serial wait. Nested
selection scopes restore their caller's state. No receipt is exported
from a fallback selector or retained across a later selection.

Each recorded chain now has a unique, nonwrapping publication revision.
In shared-backing mode it also retains the actual B196 backing epoch at
record publication. A new chain, even at the same address and wrapping
node generation, cannot inherit old selected-node or queued pressure
proof. Unknown backing never becomes a complete chain by observation.
The checked handout declines the replacement before native selection
if its context backing is unavailable. Linked-node pressure, direct
slot transfer, rotation and both selected serial consumers revalidate
the exact recorded backing, node and allocator lifetimes. Actual
ordinary fence completion remains required before a recorded slot can
be retired; exceptional token classes retain the original path.

The synthetic allocator epoch advance and native serial/free-head
publication run under a finite shared backing read leaf, with the
original slot lock already held. This excludes the installed
initializer/shutdown retirement during that commit. The leaf is dropped
before the original unlock callback; no native call or fence wait is
performed inside it. Failed pre-commit proof returns to the original
serial wait or allocator path. A failed native publication after actual
epoch advance is terminal in all pressure retirement paths, as it
already was in selected retirement and rotation; it must not become an
ordinary refusal followed by an original reset of the advanced owner.

This retains the original selection reserve, serial chain, and genuine
credit/reference transitions. It does not establish the ABI or
ownership boundary of the standalone reset (0x2473090), guarantee
quiescence for untracked native writers or raw aliases, replace arbitrary
all-busy waits, or prove a physical backing relocation. No gate opens.

### B198: bounded retirement of the actual fence-eligible rotation chain

The B194 node-shortage recovery previously treated an already eligible
node fence as sufficient progress. At the actual graphics and compute
rotation claim, an independently landing allocator in that node's old
serial chain instead caused a generic refusal, even with a supported
completion obligation and a ready scheduler grant. This prevented
recovery when node-fence completion and host allocator retirement
landed at different times.

The claim now distinguishes this serial-chain shortage from arbitrary
refusal. Under the original shared ring lock, a second read-only probe
requires the exact B197 node/chain/backing publication, ordinary passed
node fence, and the independently admitted allocator epoch of every
unretired sibling. An unknown, held or untracked sibling refuses the
chain. The probe receipt conveys no ownership, and is discarded before
entering the bounded assist. Partial independently successful prior
slot retirements remain actual native pool returns.

Each assist observation re-runs the native first-eligible selector and
its traversal-index reserve. It checks the actual selected chain, not
the third-or-later node which makes selection possible. If a fence
becomes eligible during the reserve scan, the first eligible node is
selected again before checking its serial chain. Once that chain is
retireable, the same assist can independently replenish the exhausted
class pool from another exact linked node without unlinking it. If an
actual slot is still landing, only the existing exact class allocator
or ordinary fence receipt can supply a further wait.

Node-fence, selected-chain and class-slot waits share the existing
single assist, two-wait/two-millisecond budget. The original ring and
pool/ledger/slot guards are dropped before waiting; no additional
lock spans a native continuation. The nondefault worker context,
original scheduler grant, both pool generations and exact rotation
plan are checked before observations, before waiting, and before the
subsequent real selection/retirement/slot CAS. Neither the wait nor
observed availability transfers ownership or invents a credit. If
selection changes, only the newly selected node can be admitted.
Generic refusal and unsupported states retain the original fallback.

CPU fixtures cover the original first-node/reserve distinction,
serial then independent class-slot landing under one budget, unknown
chain refusal, withdrawn grant, third-wait refusal, and the single
actual selection retry. The still-unproved boundary is arbitrary
all-busy progress when no independent completion is admitted,
including in-use/unsubmitted work, unknown outer-lock dependencies,
default-context/scheduler parking, exceptional fence queues, and
standalone reset/init lifetime. The true no-node scan also retains
B194's conservative class-slot proof requirement when the pool is
empty. Hardware execution and physical relocation remain unproved.
The strict pressure gate remains false.

### B199: distinguish a reserve-only fence from the selected block's retirement

Source map §11.2 records the original selector's first eligible node
and traversal reserve. B194/B198 required a complete retireable
serial chain and, when the requested pool was empty, a still-current
allocator of that class on a later ordinary-token node. That is
necessary when this node may itself be the selected block, but
unnecessarily couples unrelated lifetimes when an earlier node already
passes the fence predicate and only a later reserve witness is missing.

The actual no-node assist now identifies an earlier fence-eligible
candidate, revalidates its full B197/B198 chain readiness or independent
landing proof, and obtains only the later node's exact ordinary pending
fence receipt. The later node must be in the validated original linked
list, owner-free and zero-reference, with the current backing and
pool lifetime, matching token and independently admitted fence
producer. Its serial chain is not reset, reused or treated as complete.
If no earlier candidate exists, the existing complete later-candidate
proof remains necessary. Unknown first-selected ownership or absent
reserve-fence evidence does not skip the first candidate or manufacture
a completion. A new actual selection is required after the wait; the
reserve node stays linked unless it really becomes the first eligible
node and independently satisfies the full selection contract.

The reserve fence, actual selected serial chain and separate class
slot retirement still share B198's two-wait/two-millisecond budget.
There is no added native scheduler call or wait with the original
ring, pool, ledger or slot guards retained. The independent class
pool may return a slot from a different linked node. Neither that
observation nor a reserve fence grants a node or an allocator.

The genuine empty-pool rotation retry now also uses the existing
nondefault TLS worker/job-credit binding when that source-backed
contract is available. Both pool generations are sampled before
the initial selection and must match through the recovery, retry
and actual slot claim. The complete rotation plan and valid
published scheduler grant are checked before observation/wait and
retry. Default or otherwise unbound contexts receive no new
node/serial recovery; the pre-existing pool-only assist additionally
checks the same rotation plan and pool identities before scans,
waits and retry. No new outer-lock ownership is inferred.

Concrete missing proof: §12.4 establishes the original worker
queue unlock before job context binding, but not the full manager
lock ordering at every lazy caller, global-spare debit/A-C grant
publication order, simultaneous parked-waiter representation,
or an acyclic close/submit dependency when a context close itself
requires a lazy allocation. Without these, forced closure of held
or unsubmitted lists, unbounded parking, default-context node
recovery and arbitrary all-busy progress remain unsupported.
Exceptional fence queues, standalone reset/init ABI and physical
relocation remain unproved. This batch changes no admission gate.
