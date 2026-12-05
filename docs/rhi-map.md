# The title's renderer backend (RHI): a map

Static analysis of the Xbox Series retail build `game_scarlett_master.exe` (build hash `b99f876b…`), made to
find engine functions where a hook of the layer could replace a unified-memory (UMA) habit with what a PC backend
does. All addresses are RVAs (relative to the preferred base `0x140000000`). This file holds addresses and
descriptions only, no code or data of the title.

Status: four passes (2026-11-28). Sections 6, 7 and 8 hold the second, third and fourth, and correct earlier ones where they differ.

## 1. Why: the layer's costs come from UMA habits

| UMA habit of the title | What the layer pays for it today |
|---|---|
| Persistent CPU pointers into GPU memory | windows / copies of title memory, write watching, refreshes before each submission (1.6-1.9 GB of RAM, CPU per frame) |
| Descriptors written by the CPU straight into heap memory | descriptor-heap sync: watching and diffing heap pages (tens of ms a frame) |
| The CPU reading what the GPU wrote | settles: waits for the card and copies back |
| Textures laid out by the engine itself (XG) | detiling into host textures, host copies |
| A fixed memory with no budgets | budgets invented by the layer |

## 2. Imports and the device

- Every import is reached through a table of `jmp [rip]` thunks at `0x5F3FCC0`–`0x5F3FFC0` (70 thunks); no direct
  `call [IAT]` sites.
- Graphics: `D3D12XboxCreateDevice` `0x5F3FD80`, `D3D12ConfigureVirtualMemoryX` `0x5F3FD60`,
  `SerializeVersionedRootSignature` `0x5F3FDB0`, `XGCreateTextureComputer` `0x5F3FF40`, `XGSuggestSwizzleMode`
  `0x5F3FF50`.
- Memory: `XMemVirtualAlloc` `0x5F3FCC0`, `XMemAllocatePhysicalPages` `0x5F3FCD0`, `XMemMapPhysicalPages`
  `0x5F3FCE0`, `XMemMapPhysicalPagesScatter` `0x5F3FD20`, `XMemTransferMemory` `0x5F3FD70`,
  `XMemGetWorkingSetStatistics` `0x5F3FCF0`, `XMemAlloc` / `XMemFree` `0x5F3FD90` / `0x5F3FDA0`.
- BVH builder (ray tracing): constructed in `0x2478440`; other calls from `0x2490110`, `0xFE4E50`, `0x56AC100`.
- **The device** is created once, in the renderer's init `0x2478440` (a very large function): the call at
  `0x24785B7` writes `ppDevice` to the global `0x75DF048`, which is copied to ten adjacent globals
  `0x75DEFF8`–`0x75DF040` and to `0x8759D00`. `0x8759D00` has 86 references in 48 functions; `0x75DF048` about
  10, and only those use the Xbox-only device slots.
- Device vtable slots seen (byte offsets): `0x40` CreateCommandQueue, `0x48` CreateCommandAllocator, `0x70`
  CreateDescriptorHeap, `0x78` GetDescriptorHandleIncrementSize, `0x88`–`0xA8` Create CBV / SRV / UAV / RTV / DSV,
  `0xC0` CopyDescriptorsSimple, `0xD8` CreateCommittedResource, `0x120` CreateFence, `0x138` CreateQueryHeap;
  Xbox-only: `0x248` a command list, `0x250` a heap from an address, `0x230` a texture SRV, `0x428` a resource at a
  given GPU virtual address (call at `0x6DD85`).
- At init: 5 command lists at `0x75E7300[0..4]` (11 was a loop bound; see section 6), allocators at `0x75E72A0[]`;
  the submit wrapper `0x2482660` calls the queue's slot `0x118`.
- No engine wrapper classes with vtables were found for the device or lists: the engine calls the D3D12.X
  vtables directly.

## 3. Subsystems

### Descriptors

- **Slot allocator:** `0x6DE60` (a stub jumping to `0x55AC240`): a lock-free pop from a free list at
  `0x75E74E0`–`0x75E74F0`; 28 call sites in 12 functions.
- **Creation wrappers**, each followed by a flush: SRV `0x164EE0` (8 callers, 12 sites), texture SRV `0x4ECC800`
  (device slot `0x230`; 6 callers), UAV `0x16475F0` (5), RTV `0xCC2960` (3), DSV `0x14A6940` (3); samplers through
  CopyDescriptorsSimple inside `0x4ECC830`.
- **The choke point `0x4ECC830`** `(descriptor pointer, type)`: for CBV/SRV/UAV it only writes the descriptor's
  cache line back (`clwb`); 6 call sites. A descriptor handle is a CPU pointer into heap memory.
- **Raw CBVs:** the buffer creation `0x6DC20` writes a 16-byte CBV descriptor itself from the GPU address and
  size when the byte `[device + 0x18]` is 0, and calls device slot `0x88` otherwise. That byte belongs to the
  runtime's device object, and the layer already sets it: the title takes the slot paths (section 6).
- Many callers build the view description on the stack (format constant `0x1688`): `0x15E6C70`, `0x4EC5A70`,
  `0x4EC5BB0`, `0x501F530`, `0x5BDB950`.

### GPU memory and resources

- **GPU memory allocator** `0x2474690` `(flags, kind, size, alignment)`, 3 call sites; forwards to `0x221AD20` or
  `0x4FAC3C0`.
- **Buffers:** `0x6DC20` (one caller, `0x4EC54F0`).
- **Textures:** `0x193DE10` (callers `0x131A270`, `0x325090`, `0x34BEB0`): `XGSuggestSwizzleMode` (through
  `0x4ECC940`, `0xC4B030`), `XGCreateTextureComputer` (through `0x16F7100`), the allocator `0x2474690`, then device
  slot `0x428` on `0x75DF048` (a resource at that GPU address). Other XG sites: `XGCreateTextureComputer` at
  `0x3441F0`, `0x979C40`, `0x16F7100`, `0x5121980`; `XGSuggestSwizzleMode` at `0xC4B030`, `0x4ECC940`.
- **CPU address to GPU address:** a range remap on the globals `0x9E1DAC0` (CPU base), `0x9E1DAC8` (size),
  `0x9E1DAD0` (GPU base); seen at `0x6DD27`, `0x6DD9C`.
- **Pools:** `0x1E6C110` (from `0x5C4CEB0` ← `0x19F4DF0`): `XMemVirtualAlloc`, `XMemAllocatePhysicalPages`,
  `XMemMapPhysicalPages`, then device slot `0x250` (a heap over that memory). A second pool `0x1E86440` (from
  `0x5C5FF00` ← `0x2478440`). `0x1E1CF60` sets up the budgeted pools (table `0x6186250`, see plan 2) and calls
  `D3D12ConfigureVirtualMemoryX`. `XMemVirtualAlloc`: 23 sites in 9 functions. Other memory users: `0x2473090`,
  `0x2474660` (map physical pages), `0x2215FD0` (working set, transfer), `0x2474500` (`XMemAlloc`, from
  `0x4E9B660`), `0xB18DC0`, `0xF2C470` (scatter maps).

### Not found in the first pass

- No central draw or dispatch wrapper: recording looks inline, with hundreds of vtable call sites.
- No upload/constant ring and no fence-wait readback function. Fence creation `0x1D0B2B0` (from `0x5A86180`, init);
  query heap `0x2481AA0` (one caller, `0x19F48E0`). ("BatchReadback" in `0x4F43AA0` is a render-batch name lookup,
  not a GPU readback: section 6.)

## 4. Hook candidates (first pass)

| # | Where | What the layer would gain | Effort |
|---|---|---|---|
| 1 | Descriptor choke point `0x4ECC830` (6 callers) and the creation wrappers | knows exactly which 32-byte descriptor was written: syncs one record instead of re-reading heap pages; making `[device + 0x18]` non-zero routes CBVs through device slot `0x88` too | low: a small function, clean signature; the `clwb` becomes a notification |
| 2 | GPU allocation `0x2474690`, buffers `0x6DC20`, textures `0x193DE10` | GPU-only buffers and textures placed in host GPU memory (no RAM copy), the CPU→GPU remap a table lookup | medium: XG layouts in `0x193DE10` must be honoured or the texture upload replaced |
| 3 | Pool setup `0x1E6C110`, `0x1E86440`, `0x5C4CEB0` | the title's pools host-backed, no persistent CPU pointers | few entry points, but the pools have no slack (plan 2) |

A constant/upload-ring hook is not possible at a few entry points: the code is spread through the recording.

## 5. Method

Python with `pefile` and `capstone` over the mapped image: the import thunk table, raw `E8`/`E9` call scans for
direct calls (calls through vtables and `jmp` stubs are not in the call graph), cross-references of RIP-relative
addresses, and vtable slot offsets on calls through the device globals. Scripts stay outside the repository.

## 6. Second pass

### Corrections to the first pass

- **Inline command lists.** The title uses the D3D12.X inline fast path: it writes command packets itself at a
  put pointer in the list object (`+0x18` put, `+0x20`..`+0x38` limits) and calls the vtable only when there is
  no room. The layer's `list.rs` zeroes the put and limits, so every inline write falls back to a vtable call the
  layer translates.
- **`[device + 0x18]`** is a flag of the runtime's device object; the title never writes it. The layer sets it,
  so the raw-descriptor stores below are not taken: descriptors go through device slots `0x88` / `0xC0`.
- **"BatchReadback"** (`0x4F43AA0`, calling `0x4FC21D0` then `0x4F28CD0`) looks up a render batch by name hash;
  not a GPU readback.
- **5 command lists**, indices 0-4, made in `0x2478440`.

### 6.1 Descriptors

- **Heap object**, made by `0x1CF3280` `(obj, type, memory or 0, count, flags)` over device slot `0x70`:
  `+0x18` the heap, `+0x20` CPU start, `+0x28` end, `+0x30` stride, `+0x38` GPU minus CPU address (or
  `0xBADADD0000000000` when not shader-visible). The CBV/SRV/UAV heap object is `0x75E7378`, built in `0x2478440`
  through `0x5CABB00` over memory the title reserved itself (`[0x75DF188]`, size `[0x75DF190]` + `[0x75DF168]`):
  descriptors live in title-owned memory.
- **Handles** are CPU pointers into the heap; shader index = (pointer - `[0x75E7398]`) / `[0x75E73A8]`. Other heap
  objects: samplers `0x75E73C0` (visible) and `0x75E7408` (staging), RTV `0x75E7450` (4,096 entries), DSV
  `0x75E7498` (2,048). `[0x75E7000]` is the CBV/SRV/UAV increment (the layer answers 32), `[0x75E7010]` the
  distance from staging to visible samplers.
- **Free list** `0x6DE60` -> `0x55AC240` `(void** out)`, a lock-free pop: `0x75E74E0` heap object, `0x75E74E8` base,
  `0x75E74F0` head (low dword the index, high dword a tag that is not advanced); a free slot's first dword holds the
  next index; built by `0x555E340` (indices 1..N); 0 means empty. RTV slots `0x2474350` (globals `0x75E7510`..`20`),
  DSV slots `0x24743C0` (`0x75E7528`..`38`). The give-back (push) path was not found.
- **Creation wrappers:** SRV `0x164EE0` `(resource, SRV desc, handle)` -> device `0x90`, then `0x4ECC830` type 0;
  texture SRV `0x4ECC800` `(resource desc, SRV desc, handle)` -> device `0x230`, then the flush; UAV `0x16475F0`
  `(resource, UAV desc, handle)` -> device `0x98` (no counter), then the flush; RTV `0xCC2960` (device `0xA0`) and
  DSV `0x14A6940` (device `0xA8`) are methods of a texture-view object (`+8` texture, `+0x20` handle from `0xCC2A60` /
  `0x14A6A30`), no flush. RTV desc `{format, dimension 4/5/6/8, mip}`; DSV desc `{format, dimension 3/4/5, flags =
  [+0x10] + 2 x read-only stencil}`. Samplers `0x12B9800` `(desc, pointer)` -> device `0x1E8`, then the flush type 1.
  The SRV desc built on the stack has the component mapping `0x1688` at `+8`. Null SRVs are made at init in
  `0x2478440` (format `0x2A`, dimensions 2/4/9/8/1) and kept at `0x75E7540`..`60`, null UAVs at `0x75E7570`..`90`.
- **`0x4ECC830` `(pointer, type)`:** type 0 writes back the descriptor's bytes (`clwb` over `[pointer, pointer +
  [0x75E7000])`); other types call CopyDescriptorsSimple (device `0xC0`): one descriptor from `pointer` to
  `pointer + [0x75E7010]`, type 1 (samplers).
- **Writers that bypass the wrappers:**
  - Raw 16-byte CBVs (`qword0 = address + (1 << 52)`, `qword1 = 0x2403C00000000 | (size + 15) >> 4`), only when
    `[device + 0x18]` is 0 (not with this layer): `0x6DC20`, `0x4D9F510`, `0x4DA8E70`, `0x4E6D0A0`, `0x4EECCB0`
    (these four also suballocate the constant ring), `0xFA09F0`, and in `0x2478440`.
  - 32-byte copies into per-context descriptor tables (`[ctx + 0x10]` + index x `[0x75E7000]`): `0x4FD2B50`,
    `0x4FD2BF0`, `0x4FD2C60` (from a view object's `+0x18`), `0x555EB70` (null descriptors from `0x75E7540[dim]`),
    `0x4E31BB0` (a temporary SRV through device `0x230` into scratch slots `0x75E75A0[]`, then copied). These are
    plain memory copies the layer only sees by watching the heap.
- Texture SRVs come from `0x4ECC510` `(texture, mip, mode)`, which picks `0x164EE0` or `0x4ECC800` by
  `word[tex + 0x12] - 1 < [0xA943AB8]`.

### 6.2 GPU memory, buffers and textures

- **`0x2474690` `(a = (flags >> 3) & 3, b = flags & 3, size, alignment)`** (callers `0x6DC20`, `0x193DE10` x2): bit
  0 of `a` rounds size and alignment up to 128; `b <= 1` goes to `0x221AD20` -> `0x4FAC3C0(heap 0x4FC99C0(0, 2), size,
  alignment)`, otherwise to `0x24746D0` -> the same allocator with heap `0x4FC99C0(0, 0)`. `0x4FAC3C0` is the title's
  general allocator (hundreds of callers).
- **CPU to GPU address:** `0x9E1DAC0` CPU base, `0x9E1DAC8` size, `0x9E1DAD0` GPU base, written once in `0x1E6C110`
  (two `XMemVirtualAlloc`, or the preset `0x71BF970`/`978`); `gpu = cpu - base + gpu base` inside the range, the same
  address outside; applied before device slot `0x428` (`0x6DD27`, `0x193E27F`).
- **Buffers, `0x6DC20` `(buffer, init)`:** the buffer holds the size (`+8`, word `+0xC` & `0xFFF`), allocation bits
  (byte `+0x10`), usage (word `+0xE`: bit 2 a CBV, bits 0-1 round up to 16), CPU address `+0x18`, the resource
  `+0x20`, the GPU address or CBV handle `+0x38`. It allocates through `0x2474690` unless `init + 0x10` gives memory,
  copies the initial data, and calls device `0x428` `(GPU address, desc, layout 0xFFFFFFFF, no clear value,
  interface 0x63FA690, out = buffer + 0x20)` with a buffer description (dimension 1, width = size, flags
  `(f << 13 | f >> 5) & 0x20004`). A CBV gets a slot from `0x6DE60` and device `0x88`.
- **Textures, `0x193DE10` `(texture, init)`:** `0x4ECC940` picks the XG layout (`XGSuggestSwizzleMode`),
  `0x51FBDD0` gives size and alignment, `0x2474690` the memory; `0x16F7100` `(memory, source, desc, layout)` calls
  `XGCreateTextureComputer` and **swizzles the texels on the CPU**, mip by mip and slice by slice; a second path at
  `0x193E1B4` uses device `0x3F8` (committed) or `XMemVirtualAlloc`; then device `0x428`. `[tex + 0x44] & 0x10` takes
  a pre-tiled path (`0xC4B010` / `0xC4B030`).
- **Texel data** comes from the CPU swizzle above (and the XG sites `0x3441F0`, `0x979C40`, `0x5121980`) and from
  DirectStorage (`DStorageGetFactory` in `0x1D8E4D0`, factory at `[0x78F5E78]`, users `0x28C8BE0`, `0x28C9460`,
  `0x28C9CD0`, `0x28CB1E0`): streamed texels never pass through a D3D call.

### 6.3 Command recording and submission

- **Per-context object** (the wrappers' first argument): `+0x10` draw state, `+0x20` dirty bits, `+0x127C8` the
  command list (through `0x188430` on `ctx + 0x12780`), `+0x12520`/`28` dirty masks, `+0x122C0`/`C8` a pre-draw
  callback and its argument, `+0x32148`/`50` the pipeline and root signature last set.
- **State flush** `0x248C2A0` (graphics) and `0x248C6B0` (compute): copy the pipeline's 32 bytes to `list +
  0x544`..`0x564`, call list slot `0xC8` (set pipeline) and `0x108` when it changed, and write root arguments
  inline as (index, 32-bit address) pairs at the put pointer; the root CBV address is `ring CPU address +
  [0x75E73B0]`.
- **Draws and dispatches:** `0x248CA90` (111 callers) and `0x248CBE0` (4): ExecuteIndirect (list slot `0x1E8`)
  with the signature `[0x75E75F0]`; `0x248CD20` with `[0x75E75E8]` (dispatch flush); `0x248D000`/`0x248D1B0` with
  `[0x75E75D8]`, `0x248D350`/`0x248D500` with `[0x75E75E0]` (roles not checked); `0x248CE00` (17 callers) direct draws
  through the inline packet writers `0x32520` / `0x32130`, list slot `0x68` as the fallback. Other inline sites:
  `0xBFA70`, `0x274750`, `0x4E33E10`, `0x555E640`, `0x555E800`.
- **Submission:** `0x2482660` `(queue, list index)` calls queue `0x118` with `(1, &0x75E7300[i], token
  [0x75E0E88], 0)`, from the submit thread `0x2481E90`, which also uses device `0x280` (frame wait), `0x100`, `0x80`,
  and `0x24826A0` (a 4-deep ring at `0x75DF270`, device `0x288`, frame statistics). Frame begin and end not isolated.

### 6.4 Readback

- `0x2481AA0` makes a query heap (device `0x138`) and a committed resource (device `0xD8`, likely read-back), called
  8 times from `0x19F48E0` in `0x247AF60`: GPU timestamps.
- Fences: `0x1D0B2B0` (device `0x120`), wrapped by `0x5A86180`, made 5 times in `0x2478440`. The wait-and-read path
  was not traced.

### 6.5 Constants

- Per-draw constants are suballocated from a per-context ring by `0x4D9F3E0` / `0x4E32420` -> `0x4D9F450` and copied
  in (`0x5F40560`); in `0x4D9F510` the GPU address is `[0x75DF138] + (CPU address - [0x75DF1B8])` (`0x75DF1B8` set
  by `0x247AC20`).
- The ring is carved in `0x1E86440` (from `0x5C5FF00`) as consecutive `XMemMapPhysicalPages` regions:
  `0x75DF188` descriptor memory, `0x75DF138`/`140` the constant ring (frames x 0x40000 by default, up to 0x20), then
  `0x75DF148` and `0x75DF150`.
- The root CBV reaches the list through the inline pair write in `0x248C2A0`, or list slot `0x150` on fallback.
  This is the ring behind the layer's per-frame wait ("a fill of upload memory" in the title's 174 MB heap).

### 6.6 Threads

- Threads are made through `0x1AD0EF0` (22 sites); entry points include the submit thread (`0x5CABA60` ->
  `0x2481E90`, handle at `0x75DF298`), job workers (`0x577F500`) and `0x28C6F40` (near DirectStorage). Which threads
  record was not determined; the descriptor writers use the thread's TLS slot (`gs:[0x58]`, index `[0x6E08B2C]`).

### 6.7 Hook designs, refined

| # | Hook | What our replacement receives and does | Risk |
|---|---|---|---|
| 1 | `0x4ECC830` and the table copies (`0x4FD2B50`, `0x4FD2BF0`, `0x4FD2C60`, `0x555EB70`, `0x4E31BB0`) | `(pointer, type)`: index from the heap object; the layer marks that one record changed instead of watching and diffing heap pages | the table copies are separate code paths; missing one leaves a stale descriptor |
| 2 | Buffer and texture creation `0x6DC20`, `0x193DE10` | sees size, usage and flags before `0x2474690`: GPU-only data placed in host memory, no title-memory copy | the CPU swizzle (`0x16F7100`) and DirectStorage still write texels into title memory |
| 3 | The constant ring (`0x1E86440`, `0x4D9F450`) | carve the ring in host upload memory the card reads directly, so constant fills need no copy and no wait | the title computes GPU addresses from the ring's base (`[0x75DF138]`); both must move together |
| 4 | Draw wrappers `0x248CA90`, `0x248CE00`, state flush `0x248C2A0`, `0x248C6B0` | per-draw state and addresses at the source | inline code paths; layouts fragile |

### 6.8 Left open

The free (push) path of the descriptor free list; the fence wait-and-read path; which threads record; the roles of
the ExecuteIndirect signatures `0x75E75D8` / `0x75E75E0`; frame begin and end.

## 7. Third pass: one layer up, and the open items

### Corrections to the second pass

- **ExecuteIndirect signatures** (made on the stack in `0x2478440`, `0x24794A4`..`0x2479616`): `0x75E75D8` DRAW (stride
  16), `0x75E75E0` DRAW_INDEXED (stride 20), `0x75E75E8` the Xbox mesh dispatch (argument type `0x69`, stride 12;
  the layer's `indirect.rs` treats kinds above 2 as mesh), `0x75E75F0` DISPATCH (stride 12).
- So `0x248CA90` (111 callers) and `0x248CBE0` (4) are **indirect compute dispatches**, not draws, and their flush
  `0x248C2A0` is the compute-state flush. Draws: `0x248D000`/`0x248D1B0`, indexed draws `0x248D350`/`0x248D500`
  (through the inline writers `0x32520`/`0x32130`); mesh dispatch `0x248CD20` (one caller, `0x3904A0`; flush
  `0x248C6B0`). The variants `0x248D1B0`/`0x248D500`/`0x248CBE0`/`0x248CD20` take ring addresses: argument offset =
  pointer - `[0x75DF140]`, resource `[0x75DF108]`.
- `[0x75E73B0]` is the CBV/SRV/UAV heap object's `+0x38`, its GPU-minus-CPU field.

### 7.1 Frame structure

- Pass names do not survive in the retail binary; techniques and shaders are registered in the renderer's init
  `0xCBA630` (about 35 registrations). A pass is a numeric phase: `0x369A50(ctx, id)` sets it in `ctx + 8`
  (60 sites). Phases in order (ownership partly a guess):

  | Phases | Recorder | What (strings, guesses) |
  |---|---|---|
  | 1-61 | `0x15298E0` (1, 2), `0xD3AC70` (21-31), `0x107CBC0` (37), `0xE12EF0` (50-52) | setup, shadows, culling; `0x107CBC0` has "reflectiongbuffer" |
  | 62-80 | `0x15B4AB0` | the main scene: about 170 pass calls, half of all draw/dispatch wrapper callers |
  | 88-111 | `0x1258AE0`, `0x2622EB0` under it | "Stochastic Reflections Upscale" |
  | 112-128 | `0x1304DE0`, `0x25D21F0` | "PlClthAccs" |
  | 135-178 | `0x4ADB70`, `0x17BD7F0` (20 phases), `0xFDAAE0` | UI / HUD layers (guess: "sc/msg", "COLOR_RED") |
  | 184-192 | `0x118CB0`, `0x8E8EC0`, `0x11FD60` | post and present tail (guess); `ffxDispatch` not placed yet |

- `0x4DBCE00` (640 callers): begin a render pass / set targets (guess), with pass tables at `[0xA943AC0]`.
- **Recording threads:** five "Subrender:NN" workers (made by `0x43C38A0`, entry `0x43C4140`, loop `0x43C4370`) pull
  jobs `{function +8, argument +0x10, value +0x18}` from a 128-entry queue and run each with their own render
  context (0x47AC0 bytes, made by `0x5861B40`) bound in TLS `+0x12A8` (a second in `+0x1108`); after a job the list is
  closed through `0x4DA9E70`. The render main thread binds its context at `0x247B296` (in `0x247AF60`). The submit
  thread only submits.
- **Frame rotation** `0x2483F40` (through vtable `0xCE0360`, and `0x23CEFE0`): a 4-deep index `[0xA943A0C]` over two
  context arrays at `[0xA9437A8 + 0x270 / + 0x290]`.
- **Submit thread** `0x2481E90` (a 96-entry packet queue): ExecuteCommandLists is queue slot `0x118`; device slot
  `0x280` with an infinite timeout and type 2 is probably the frame-event wait and gives the token `[0x75E0E88]`;
  queue slot `0x100` with an array of planes is probably the present; afterwards `0x24826A0` (a 4-deep ring at
  `0x75DF270` / `0x68919E0`, statistics through device `0x288`) and `0xA1C290` (a 16-slot timeline at `0x75DE4B0`).

### 7.2 GPU-driven culling

- The culling programs run as indirect or direct dispatches through `0x248CA90`/`0x248CBE0`/`0x248CE00` and write the
  arguments the DRAW / DRAW_INDEXED / mesh signatures read. Named pieces: "InstanceCulling" `0x5700770` (from
  `0x56FDCF0`), "meshlet_culling" `0x5B03CB0`, buffers "Entity batch culled meshlets" / "Entity batch meshlet
  alloced" in `0x5C3BF70` (structured buffers made by `0x6EBAA0`).
- **No CPU read of culling results was found** (no Map, no readback). The one D3D readback is the timestamp query
  heap (`0x2481AA0`).
- Open: `COcclusion` (`0x5B1B510`) keeps a CPU-side occlusion buffer, and the layer names a compute program
  "depth_pyramid_cpu_occlusion": a read of the GPU depth pyramid by the CPU is likely; its reader is not traced.

### 7.3 Streaming into textures

- DirectStorage is a file device ("fiDeviceDirectStorage" `0x28C9460`; reads `0x28C8BE0`, `0x28C9CD0`): plain file
  I/O into title memory.
- **A streamed texture is placed where it was loaded:** its constructor `0x325090` (derived `0x325060`, caller
  `0x51E4180`) calls `0x193DE10` with the loaded pages as its memory, and the pre-tiled flag (`[tex + 0x44] & 0x10`)
  takes `0x193DF59`, which only computes the layout and makes the resource over that memory (device `0x428`): no CPU
  swizzle, no copy.
- The CPU swizzle (`0x16F7100`) is only for textures with a linear source: procedural or dynamic ones (`0x979C40`:
  water, river reflections, "DownloadedTexture"; `0x3441F0` through `0x51FB680`); staging copies `0x4F4210`,
  `0x5121690`/`0x5121980` go through the ring.
- **No CPU read of placed texels after creation was found** (mip updates not checked).
- **Freeing:** texture destructors `0x4FB0460`, `0x34BEB0`. Bit 4 of `[tex + 0x10]` = the texture owns its memory. A
  placed texture only releases its resource and SRV slot (`0x4FB0580`); its pages belong to the streaming pool,
  which reuses them. Owned memory goes through `0x1086B0` (nothing if it is in the ring), then `0x2472EF0` /
  `0xBFAE70`.

### 7.4 The ring

- **Shape:** 32 blocks of 256 KiB = 8 MiB (defaults `[0xA943914]` x `[0xA943910]`), carved in `0x1E86440` (from
  `0x5C5FF00`) from one `XMemVirtualAlloc` that holds, in order: descriptor memory, a second descriptor area, the
  ring, `[0x75DF148]`, `[0x75DF150]`.
- **Globals:** `[0x75DF140]` ring CPU base; `[0x75DF138]` ring GPU base (equal at first); `[0x75DF1B8]` set from
  `[0x75DF140]` by `0x247AC20` (block count `[0x75DF1C8]`, block size `[0x75DF1CC]`, total `[0x75DF1D0]`, a node table
  `[0x75DF1C0]` of 0x58-byte nodes); `[0x75DF108]` a buffer resource over the ring and the two regions after it
  (device `0x428` at `0x1E868AD`); `[0x75DF0E8]` a buffer object (`0x320090`, flags `0x19F`); `[0x75DF120]` a copy of the
  GPU base. Context init `0x1B4D9F0` copies `[0x75DF108]` and `[0x75DF138]` into `ctx + 0x126B8` / `+ 0x126D0`.
- **Blocks:** contexts take whole blocks (`0x4E9B480`/`0x5C280` hand them out) and bump-allocate in them
  (`0x4D9F450`); a block comes back when its fence token has passed (`0x4DAD000` -> `0x4DAD090`, a non-blocking
  GetCompletedValue, fence slot `0x40`); the blocking wait is probably `0x4FB0AD0`. Fence tokens: top byte the queue,
  low 56 bits a counter (table at `0x68929D0`). Pointer-in-ring test `0x2472E80`.
- **What lives in it:**
  - constants: graphics `0x378C0` (through the thunk `0x4E3D460`, 271 sites) and compute `0x4C100` (6 sites), copied
    with `0x5F40560`, their CBVs written by `0x4DA8E70`/`0x4E6D0A0`; mostly 16-256 bytes (five sites 2,704 bytes,
    three about 4 KiB); `0x4D9F510`, `0x4EECCB0` allocate there too;
  - **per-draw descriptor tables:** the flushes `0x248C2A0`/`0x248C6B0` take count x 32 bytes (`0x2484AA0`) and copy
    the descriptors there; the root argument is that pointer + `[0x75E73B0]` (only its low 32 bits in the inline
    pair);
  - structured / instance data for root SRVs: `0x517A290` (81 callers), address `[0x75DF138] + (CPU - [0x75DF1B8])`,
    kept in `ctx + 0x126D0`;
  - indirect argument records (the ring-address draw variants) and texture-copy staging (`0x4F4210`).
- **Everything that depends on the ring's base or delta:** `0x378C0`, `0x4C100`, `0x4D9F510`, `0x4EECCB0`,
  `0x4DA8E40`, `0x4E6CDF0`, `0x517A290`, `0x555E570`, `0x555E800`, `0x4F4210`, `0x188430`, `0x2472E80`, `0x2474A90`,
  `0x248C2A0`, `0x248C6B0`, `0x248CBE0`, `0x248CD20`, `0x248D1B0`, `0x248D500`, `0x248D6D0`, `0x248D780`, `0x32130`,
  `0x1B4D9F0`, `0x247AC20`, `0x1E86440`, `0x2473090` (reset).

### 7.5 Open items closed

- **Descriptor give-back:** `0x4FB0580` (thunks `0x4FB0570`, `0x108670`): index = (pointer - `[0x75E74E8]`) / stride;
  the old head's index goes into the slot, and the push advances the tag (+1 << 32). Callers: the buffer destructor
  `0x4FAFE10` (through `0x4FAFEF0`), `0x4FAFEF0`, `0x1B788D0`.
- **Fences:** made five times in `0x2478440` (wrapper `0x5A86180`); the ring's blocks are their main users (7.4).
- **Readback:** only the timestamps (`0x2481AA0`); other CPU reads of GPU data are plain loads, not found yet.
- **Pre-draw callback** `ctx + 0x122C0`/`C8`: set only by `0x55C11D0` (graphics, `0x4E30830`) and `0x55C11F0` (compute,
  `0x4FB9B00`) when `[0x9C3B788]`/`[0x9C3B790]` are set, so empty in normal runs; it runs when the dirty bits
  `0x30000000000` are set. A free per-draw injection point.

### 7.6 Hook ranking after the third pass

| # | Hook | Design | What blocks or confirms it |
|---|---|---|---|
| 1 | Descriptor notifications | `0x4ECC830` + the table copies + the ring-resident table copy in the flushes (`0x2484AA0`, callers `0x248C2A0`, `0x32130`); free path `0x4FB0580` | low-medium; reliable |
| 2 | Ring relocation | replace the ring's mapping in `0x1E86440`; set `[0x75DF140]` to our upload memory's CPU pointer (then `0x247AC20` sets `[0x75DF1B8]`), `[0x75DF138]` to its GPU address, `[0x75DF108]` to its resource, keep `[0x75E73B0]` = `[0x75DF138]` - `[0x75DF1B8]`, and patch `[0x75DF0E8]`, `[0x75DF120]`, `ctx + 0x126B8`/`0x126D0` | confirmed: the title uses CPU pointers and one delta. Blockers: descriptor tables live in the ring (the layer must still see them); the 32-bit inline root arguments (the vtable path stays); the ring's resource also spans `[0x75DF148]`/`[0x75DF150]`, and an upload buffer cannot be a UAV, so the ring must never be written by shaders (flags `0x19F` unchecked) |
| 3 | Release of streamed pages | after `0x193DE10`'s in-place branch: pointer `[tex + 0x18]`, size from `0xABFAD0` / the init size | confirmed: placed textures have no copy and no CPU re-read was found. Blocker: the streaming pool reuses pages at once, so pages must be committed again on the pool's free / reuse, not at the texture's destructor; mip upgrades unchecked |
| 4 | Per-pass control | the phase setter `0x369A50` or the pre-draw callback | cheap; for measuring or skipping passes |

## 8. Fourth pass: the open items

### Corrections to the earlier passes

- `0x4DBCE00` (640 callers) is not a render-pass setup: it is the per-texture subresource state tracker (8.3).
- The inline (index, 32-bit address) pairs are **descriptor-table** pointers; their fallback is list slot `0x118`
  (compute) / `0x120` (graphics), not `0x150`.
- `0x75E75F8` is a fifth ExecuteIndirect signature: the standard DISPATCH_MESH (argument type `0xA`, stride 12).
  `0x75E75E8` stays the Xbox mesh signature (type `0x69`).
- The host indirect path uses kind `10` for mesh pipelines. Normalize the Xbox `0x69` signature to that host mesh
  kind; do not route it as compute kind `2`, which fails the host pipeline-kind check. Keep the Xbox mesh replacement
  behind `VICTORY_XBOX_MESH_INDIRECT=1` until its full hardware draw and visual path is validated; unset, Batch 3 keeps
  the original title `INDIRECT_MESH` function.
- `0x555E640` is a direct DispatchMesh (list slot `0x408`), not an inline packet.
- `0x5B1B510` is a sky and ocean init stage ("Rhythm", "sky_system"), not the CPU occlusion buffer.

### 8.1 Inline command packets

- **Layout:** the put pointer is `[list + 0x18]`; state packets check room against `[list + 0x30]`, draws against
  `[list + 0x28]`. Each packet is PM4-style: a header dword (bits 16-29 the payload's dword count minus 1, bits 8-15
  an opcode in the Xbox-private range, top byte `0x40` or `0xC0`), then the payload. State flag bytes: `list +
  0x140` (a state packet since the last draw), `+ 0x141`, `+ 0x142` (a draw was issued), `+ 0x143`. A draw takes the
  "light" header when `[0x140] | [0x143]` is 0 and `[0x142]` is set, the "full" header otherwise; writing a draw
  clears `0x140` and sets `0x142`.

| Packet | Header | Payload | Writer | Fallback slot |
|---|---|---|---|---|
| DrawInstanced (20 B) | `0x4003C300` full / `0x4003E600` light | instances, vertices, first vertex, 0 | `0xBFA70` (2 callers) | `0x60` |
| DrawIndexedInstanced (24 B) | `0x4004C200` full / `0x4004E700` light | instances, first index, indices, base vertex, 0 | `0x248CE00` (17 callers), `0x274750` (18, one instance), `0xBFA70` | `0x68` |
| Topology (8 B) | `0xC000B600` | one byte from a table by topology (types 6 and 0x13 give 4) | `0x32520` | `0xA0` |
| Stencil reference (8 B) | `0xC000B800` | the value | `0x32520` | `0xC0` |
| Index buffer (12 B) | `0x4001B700` \| DXGI format (`0x2A` or `0x39`) | 64-bit GPU address (the size is not sent) | `0x32520` | `0x178` |
| Vertex buffers | `0x3FFFC600 + (n << 17)` (opcode `0xC6`, count 2n-1) | per slot a qword: address + offset \| stride << 48 (low 16 bits); always from slot 0 | `0x32520` | `0x180` |
| Pipeline (28 B) | none: a raw copy of the pipeline object's bytes `+0x10`..`+0x2B` | already a packet, built by the runtime inside the pipeline object | `0x32520`, `0x248C2A0`, `0x248C6B0` | `0xC8` |

- The pipeline copy also sets `[0x140] = 1` and `[0x141] = (PSO + 0x20) >> 20 & 1`; `[ctx + 0x32148]` is the pipeline
  object (`[wrapper + 0x38]`). **The title reads the runtime's pipeline object at `+0x10`..`+0x30` and copies it to
  `list + 0x544`: the layer's pipeline objects must hold valid bytes there.**
- `0x32520` inlines only these five kinds. It never inlines viewports, scissors, blend factor, render targets, depth
  bounds or shading rate, and always sets the root signature (`0x110`) through the vtable; its draw-state flush also
  calls `0xA8`, `0xB0`, `0xB8`, `0x190`, `0x230`, `0x258`, `0x3F0`, `0x470` directly.
- **Root arguments** (`0x32130` graphics, `0x248C2A0`/`0x248C6B0` compute): the header comes from a table in the list
  object, graphics at `list + 0x144 + 4 x index`, compute at `list + 0x344 + 4 x index` (filled by the runtime on
  SetRootSignature `0x108`/`0x110`, guess); a header below `0x40000000` sets `[0x140]` and is written as it is.

| Root argument | Packet | Fallback |
|---|---|---|
| Descriptor table (4 slots) | header, 32-bit address (ring pointer + `[0x75E73B0]`), 8 B | `0x118` compute / `0x120` graphics |
| Root SRV (64-bit address) | graphics: header + `0x100`, or + `0x500` when the opcode would be below `0xE1` and `[list + 0x548] & 3`; compute: the header; 12 B | `0x158` / `0x160` |
| Root UAV | as SRV | `0x168` / `0x170` |
| 32-bit constants | header + (n-1) << 16 (graphics adds `0x100`/`0x200`/`0x300` for n = 2 / 4 / other), then n dwords | `0x138` / `0x140` |

- Indirect draws and dispatches (`0x248D000`, `0x248D350`, `0x248CA90`, `0x248CBE0`, `0x4E33E10`, `0x555E800`,
  `0x248D1B0`, `0x248D500`) are never inline: ExecuteIndirect (`0x1E8`) with `(signature, 1, [argument + 0x20],
  offset)`.
- `list.rs` reserves the four flag bytes at `0x140`..`0x143`, then the root header tables at `0x144`/`0x344` and
  the pipeline shadow at `0x544`..`0x563`, with compile-time offset checks. These fields remain unused by the layer;
  the put pointer still has no room until the packet path is ready.

### 8.2 Command-list slots the title calls

Through `ctx + 0x12780` (the list at `obj + 0x48`, `[ctx + 0x127C8]`): 73 functions. Names follow the layer's newer
layout (slots from `0x1D8` on are `+0x10` against `list.rs`'s older offsets).

| Slot | What | Sites |
|---|---|---|
| `0x60`, `0x68` | Draw, DrawIndexed | inline fallbacks only (`0xBFA70`, `0x274750`, `0x248CE00`) |
| `0x78` | CopyBufferRegion | `0x4F4210` (3), `0x2490110` |
| `0xA0`..`0xC8` | topology, viewport, scissor, blend, stencil, SetPipeline | `0x32520` (`0xC8` also `0x248C2A0`); `0xA0`, `0xC0`, `0xC8` as fallbacks |
| `0xD0` | ResourceBarrier (legacy) | `0x2490110` (5), `0x24908F0`, `0x2490A20` |
| `0xE8`, `0xF0` | EndQuery, ResolveQueryData | `0x2482AE0`, `0x2484330` (2) |
| `0x108`, `0x110` | root signature (compute, graphics) | `0x248C2A0`, `0x32520` |
| `0x118`..`0x170` | tables, constants, root SRV/UAV | fallbacks only |
| `0x178`, `0x180`, `0x190` | index and vertex buffers, OMSetRenderTargets | `0x32520`; `0x190` is the only render-target site, never inline |
| `0x198`, `0x1A0` | clear depth, clear target | `0x50A5EB0` |
| `0x1E8` | ExecuteIndirect | 8 sites |
| `0x1F0` | CopyMemory | `0x979650` |
| `0x230` | depth bounds | `0x32520` |
| `0x238`, `0x240`, `0x250` | write 32-bit, write 64-bit, wait 64-bit | `0x4ED4670`; `0x2482AE0`, `0x6C6630`; `0x2484AD0` |
| `0x258` | pixel-shader depth order | `0x32520` |
| `0x2A8`, `0x2B0` | CopyTextureRegionX, CopyResourceX | `0x4F4210` |
| `0x328` | driver hint | `0x50A5EB0` |
| `0x3F0` | shading rate | `0x32520` |
| `0x3F8`, `0x400` | unknown | `0x575F0`, `0x248C1B0` |
| `0x408` | DispatchMesh | `0x555E640` |
| `0x418` | a sync | `0x1560960` |
| `0x470` | returns a value, unused | `0x32520` |
| `0x490` | enhanced barriers | `0x320E0` |

No site was found for direct Dispatch (`0x70`), CopyTextureRegion (`0x80`), CopyResource (`0x88`) or Resolve (`0x98`):
either unused or reached through another path (runtime census). Every dispatch is an indirect DISPATCH (`0x75E75F0`).

### 8.3 Resource states and barriers

- **`0x4DBCE00` is the texture state tracker:** `(ctx, flag byte, texture, range {packed mip/slice, count}, usage id
  & 0x3F | flags)`. The texture's `word[+0x12]` indexes the table `[0xA943AC0]` of per-texture records: `+0x50 + ctx
  index x 4` an epoch, `word[+0x80]` the subresource count, `+0x84 + (ctx index x count + subresource) x 8` (state,
  epoch). `[ctx + 0x12190]` is the context's index, `[ctx + 0x12194]` its epoch. A change goes `0x4DBD6C0` ->
  `0x4DBDA30` -> `0x4DBE2C0` -> `0x4DBF3C0`.
- States are tracked per subresource and per context; the title does not place barriers by hand. Usage ids 1..33
  map through `0x4E3A780` (sync) and `0x4E3A820` (access) to D3D12 enhanced-barrier bits.
- Buffer barriers are built by `0x95E0` (40 B each at `obj + 0x111A0`), in groups of 16 B at `obj + 0xA0` (`{type 2,
  count, pointer}`; count at `+0x1B1A0`; at most 0x100 groups and 0x400 buffer barriers) and flushed by `0x320E0`
  (slot `0x490`). Legacy barriers only in `0x2490110`, `0x24908F0`, `0x2490A20`.

### 8.4 Pipelines and root signatures

- **Graphics:** `0xB5A5D0` looks the pipeline up (key hashed with CityHash64 into a map at `0x75D5B20`; callers
  include `0x32520`); a miss makes a wrapper (`0x1F76ED0`) and compiles it on a job (vtable `0x2479F10`) or inline in
  `0x2479760`, which first tries a pipeline cache (`[0x75DDB90]`, `0x2479F40`, ".d3d12PipelineCache"), else fills a
  0x2B0-byte stream and calls device `0x2B0` on `0x75DF000` (CreatePipelineState from a stream; the result at
  `wrapper + 0x38`).
- **Compute:** `0xF9F650`, `0x247FD30`: first `0x2480050` (device `0x218`, from a library), else device `0x1F0` with
  `[wrapper + 0x118]`; the pipeline at `wrapper + 0x120`.
- **Root signatures:** the object `0x32520` passes to slot `0x110` is `[wrapper + 8] + 0x80`, made by `0xFA09F0`
  (device `0x80`) from either `0x55AC630` (a compact per-shader layout expanded to a version 2 description and
  serialized through `0x5F3FDB0`) or `0x247FC40` (an empty layout, flags `0x80`). The number of layouts is data-driven.
  Command signatures (device `0x148`): 5, all in `0x2478440`.

### 8.5 CPU reads of GPU data

- Triple-buffered "CpuReadBackShaderResourceBuffer" rings, made by `0x1ADC2C0` through the factory `0x1D40F90` (22
  callers): cascade-shadow classification (`0x5A8C1F0`), puddle detection (`0x57010F0`), the terrain virtual texture
  (`0x32860D0`), the visibility buffer (`0x1DFEBA0`), entity coarse voxelization (`0xCBD670`), deferred lighting,
  imposters, weather particles, lightning strikes and others. The CPU reads each about three frames after the GPU
  wrote it (guess). **These are the title's GPU-to-CPU reads**: where and when they are read is not traced yet, and
  they are what the layer must copy back.

### 8.6 Queues

- One queue: a single DIRECT queue (`0x247878A`, at `0x8759FF8`). The five lists made in `0x2478440` (`[0]` direct,
  `[1..4]` compute-type) all go to it (`0x118` in `0x2481E90` and `0x2482660`). No async compute, no copy queue, no
  waits between queues. Other queue slots seen: `0x100`, `0x118`, `0xB8`/`0xC0`, `0x278` (`0x2490080`).
- The per-context lists come from a pool at `[0x75E7360]` (512 entries, `0x2474BE0`/`0x2474C50`) whose origin is not
  resolved.

### 8.7 Streaming pool

- The streamed texture's constructor `0x325090` (callers `0x51E4180`, `0x325060`) may lower the mip count
  (`[tex + 0x42]--`) until a size fits, then makes the texture over the loaded pages (`0x193DE10`).
- No in-place mip rewrite was found: a higher mip is probably a new texture over new pages (guess). The pool's own
  allocation and release functions were not found.

### 8.8 What only a runtime census can tell

The contents of the root header tables; the meaning of the top byte `0x40` / `0xC0`; real call counts of slots `0x70`,
`0x80`, `0x88`, `0x98`; the source of the per-context list pool; slots `0x3F8` and `0x400`; when the read-back rings
are read; how many root-signature layouts exist; when the streaming pool frees and reuses pages.

## 9. Runtime call census (opening, GTX 970, 2026-11-28)

`VICTORY_CALL_CENSUS=1` (diagnostics) puts a stub in front of every device and list slot the layer implements and
counts calls by slot and by the title function that called (its return address). One run of the opening, in the
world, per frame:

| Call | Per frame | Main callers (per frame) |
|---|---|---|
| device `0x230` CreatePlacedShaderResourceView | 4,275 | `0x4D9DE06` (2,495), `0x4D9F369` (1,566), `0x4E32624` (94), `0x4ECC821` (75) |
| device `0xC0` CopyDescriptorsSimple | 3,718 | `0x4FD2BDD` (3,413), `0x4FD2C5C` (170) |
| list `0x120` SetGraphicsRootDescriptorTable | 3,591 | |
| list `0x118` SetComputeRootDescriptorTable | 2,133 | |
| list `0x1E8` ExecuteIndirect | 2,124 | `0x555E97C` (696), `0x248D690` (56) |
| device `0x88` CreateConstantBufferView | 2,070 | `0x4D9F627` (58) |
| list `0xC8` SetPipelineState | 2,005 | `0x248C734` (85) |
| list `0x140` SetGraphicsRoot32BitConstants | 1,614 | |
| list `0x70` **Dispatch** | 1,396 | `0x2951BA` (337), `0x4E80443` (112), `0x4E806AC` (112), `0x4E3D1AF` (109) |
| list `0x160` SetGraphicsRootSRV | 1,387 | `0x32327` |
| list `0x138` SetComputeRoot32BitConstants | 1,019 | `0x248C606` (603) |
| list `0x110` SetGraphicsRootSignature | 928 | all from `0x327CB` |
| list `0x490` barrier groups | 638 | |
| list `0x108` SetComputeRootSignature | 396 | mostly `0x248C379` |
| list `0x168` SetComputeRootUAV | 342 | the layer itself (mesh emulation) |
| list `0x100` SetDescriptorHeaps, `0x458` ResetX, `0x48` Close | 193-195 | |

- **Corrections:** direct `Dispatch` (`0x70`) is used heavily (1.6 million calls in the run); section 8.2 found no
  site. `CopyTextureRegion` (`0x80`), `CopyResource` (`0x88`), `ResolveSubresource` (`0x98`), `0x3F8` and `0x400`: no
  calls at all.
- **Descriptors are made again every frame:** about 4,300 SRVs and 2,100 CBVs created and 3,700 descriptors copied
  per frame, from a handful of call sites. That churn is a large share of the layer's CPU work and the strongest
  hook target after the descriptor flush.
- **Root signatures:** 106 made; 36 distinct ones set on compute, 23 on graphics (all graphics ones set from
  `0x327CB`). The layer keeps nothing in the title-visible header tables (`list + 0x144`/`0x344`), so their real
  values can only come from a console runtime's behaviour, not from this layer.
- **Command lists:** 620 of 625 come from `CreateCommandListX` called at `0x17F6D3B`; the pool at `[0x75E7360]` does
  not hold the layer's list objects directly (its layout is still open).
- Still open: when the read-back rings are read, the inline headers' top byte, the streaming pool's reuse timing.

## 10. Batch 3: the descriptor subsystem as a replacement has to reproduce it

Written from the disassembly while adding shadow batch 3 (`victory-rhi/src/batch3.rs`); the models were checked against the
title's own instructions run in an interpreter (760 random cases, 0 differences; vector files stay outside the repository).

### 10.1 Corrections to sections 6, 8 and 9

- `0x4DA8E70` and `0x4E6D0A0` are **not** ring bumpers: they only record a raw CBV in the context (per-context writes,
  shadowed). The ring is bumped by `0x4D9F200`, `0x4D9F510` (graphics list object `L = ctx + 0x12780`) and `0x4EECCB0`
  (the compute list object `ctx + 0x12300`), through `0x4D9F3E0` / `0x4E32420`.
- The hot census callers sit in: `0x4D9DE06` in `0x4D9DCE0` (placed buffer SRV, 2,495 a frame), `0x4D9F369` in `0x4D9F200`
  (copy into the ring, then the same placed SRV, 1,566), `0x4D9F627` in `0x4D9F510` (CBV, 58), `0x4E32624` in `0x4E32500`
  (compute twin of `0x4D9DCE0`, 94), and `0x4E31BB0` (scratch SRV through device `0x230` and its copy through `0xC0`).
- Direct `Dispatch` (list slot `0x70`) is reached by **tail jumps**: the census return addresses `0x4E80443`, `0x4E806AC`,
  `0x4E3D1AF` are the instructions after `call 0x56A20` (the dispatch wrapper of the main list, flushes with `0x248C2A0`)
  and `0x2951BA` after `call 0x13E340` (the wrapper of the compute list at `[ctx + 0x12348]`, flushes with `0x248C6B0`).
  Both wrappers end in `jmp [list vtable + 0x70]`.
- A context has **two** command-list pointers: the main list `[ctx + 0x127C8]` (made lazily by `0x188430`, list object
  `ctx + 0x12780`) and a compute list `[ctx + 0x12348]` (made by `0x2474A90`, list object `ctx + 0x12300`). The compute
  flushes `0x248C2A0` (main) and `0x248C6B0` (compute list) are twins with different context offsets (see `Flavor`).
- `0x4D9F3C0` (element size in bits, table `0x61ED5B8`) and `0x4D9DEB0` (table `0x61EDB9C`) are different tables; the placed
  buffer view uses the first for its element count and the second for the dword at `+0x30` of its description.

### 10.2 Shadowed (batch 3: `VICTORY_HOOK_<NAME>=check`, all with `VICTORY_HOOK_SHADOW_ALL=1`)

| Switch | RVA | Contract (what the replacement must reproduce) |
|---|---|---|
| `PLACED_BUF_SRV` | `0x4D9DCE0` | `(L, slot, cpu address, size, stride, format)`: `rec = L + (slot >> 2) * 32 + 0x1FA20`, `[L + idx*8 - 0x12740] = rec`, device `0x230` with a buffer description (width = size, 1x1x1, format pair `[0x615C080]` twice) and view `{format, buffer, 0x1688, first 0, size / element, stride, raw flag (stride 0 and format 0x27), remapped address, +0x30 = table `0x61EDB9C`}` at handle `[rec + 0x18]`; dirty bit `slot & 3` in `[L - 0x12760]` |
| `PLACED_BUF_SRV_C` | `0x4E32500` | the same on the compute list object: `[L - 0x122C0]`, `[L - 0x122E0]` |
| `SCRATCH_SRV_COPY` | `0x4E31BB0` | one-element placed SRV (width/stride `0x7FC`) on the thread's scratch slot (`[0x75E75A0 + (byte [tls0+0x1294] + bit 2 of [tls0+0x12D8]) * 8]`), then `CopyDescriptorsSimple(1, [owner + 0x10] + index * [0x75E7000], scratch, 0)`; first use of a thread (`byte [[tls + [0x6E08B2C]*8] + 8] == 0`) initialises it first (skipped) |
| `CBV_RECORD` | `0x4DA8E70` | `(L, slot, base, offset, size)`: record `L + idx * 64 - 0xB340` (`+8` size >> 4, `+0xC` word `(old & 0xF000) \| 0x10`, `+0x14` offset, `+0x20` 0), CBV `{base + offset, (size + 15) & ~15}` at `[rec + 0x38]` (device `0x88`), dirty bit `0x1000 << (slot & 3)`, `[L + idx*8 - 0xD240] = rec` |
| `CBV_RECORD_C` | `0x4E6D0A0` | the same with `-0xAEC0` / `-0x122E0` / `-0xCDC0` |
| `FORMAT_ELEM` | `0x4D9DEB0` | table `0x61EDB9C` by format code, 0 for codes <= 0 (signed byte) |
| `BARRIER_ADD` | `0x95E0` | `(L, **desc)`: group/barrier arrays of 8.3 (`L + 0x1B1A0` groups, `+0x1B1AC` barriers, groups at `+0xA0`, 40-byte barriers at `+0x11178 + n*40`), `ctx + 0x24 \|= 2`; a full array flushes first |
| `BARRIER_FLUSH` | `0x320E0` | `list->0x490(count, L + 0xA0)` then clear `[L + 0x1B1A0]` (16 bytes) and `[L + 0x1B1B0]` |
| `COMPUTE_FLUSH` / `COMPUTE_FLUSH_L` | `0x248C2A0` / `0x248C6B0` | pipeline (0xC8, copy of 32 bytes to `list + 0x544`; main flush also `[ctx+0x123B0] = 0`, lane0 `= 0x3FFFFFDFFFF`, and keeps a pipeline whose `[state+0x50] >> 56 & 3 == 2`), root signature (0x108, sets mask bits 36-38), barrier groups, the four tables (0x118 `(param, address)`; dirty bits `0x1011 << i`, bit 17 resends), root SRVs/UAVs (0x158/0x168 from `ctx + 0xDAC0/0xDB00`), constants (0x138), mask cleared |
| `DISPATCH_G` / `DISPATCH_C` | `0x56A20` / `0x13E340` | `(ctx, x, y, z)`: merge dirty bits (`DISPATCH_G`: `(ctx[0x20] & [0x615C3A0 lanes]) \| [ctx+0x12520/28]`), flush, `Dispatch(list, x, y, z)` |
| `INDIRECT_G` / `INDIRECT_G_RING` / `INDIRECT_MESH` | `0x248CA90` / `0x248CBE0` / `0x248CD20` | the same prologue, then `ExecuteIndirect(list, sig, 1, resource, offset, 0, 0)` with `[0x75E75F0]` or `[0x75E75E8]` |

Skipped inside these models (counted as `skipped`): a table with no pending address (the flush builds a ring-resident copy of the
descriptors through `0x2484AA0` / `0x248CA60` and `0x4D9EFC0` / `0x4EEC8D0`), the pre-draw callback `[ctx + 0x122C0]`, lazy list creation,
full barrier arrays, a thread's first scratch use, and lists with room for inline packets.

### 10.3 What cannot be shadowed, and what the replacement has to reproduce

- **Main free list** (pop `0x55AC240 (void** out)`, reached through the stub `0x6DE60`; 28 call sites in 12 functions: `0x6DC20`,
  `0x6EB900`, `0x15E6C70`, `0x1647460`, `0x2478440` (17), `0x4EC5A70`, `0x4EC5BB0`, `0x501F530`, `0x56AC000`, `0x5B54C30`, `0x5BDB950`,
  `0x5C4D730`). Globals: `[0x75E74E0]` the heap object `0x75E7378` (stride at `+0x30`), `[0x75E74E8]` the base pointer of the
  descriptor memory, `[0x75E74F0]` the head qword: low dword the index of the first free slot (`0xFFFFFFFF` = empty), high dword a tag.
  Built by `0x555E340 (count)`: slot `k` holds the dword `k + 1`, the last one `0xFFFFFFFF`, head `0`, tag `0`; index 0 is a real
  slot (handle = base). **Pop:** read head, `next = dword at base + index * stride`, `lock cmpxchg` the head to `(tag, next)` (the tag
  is *kept*), retry on failure; `*out = base + index * stride`, or `0` when empty. **Push `0x4FB0580 (pointer)`** (thunks `0x4FB0570`
  from the buffer destructor `0x4FAFE10`, `0x108670` from `0x4FAFEF0` and `0x1B788D0`): `index = (pointer - base) / stride`, write the
  old head's low dword into the slot's first dword, `lock cmpxchg` the head to `(tag + 1, index)`: **only push advances the tag**
  (`+ (1 << 32)`, wrapping in 32 bits), which is what protects the pop's stale `next`. Lock-free, no lock anywhere; callable from any
  thread (job workers). Not shadow-safe: it changes shared state and its result depends on every other thread's pushes and pops.
  A replacement must keep the head word and the slot layout (the title writes the next-index into a freed slot itself) or take over
  all 28 pop sites and the push thunks at once.
- **RTV and DSV slots** `0x2474350` / `0x24743C0` `(void** out)`: the same code over `[0x75E7510] / [0x75E7518] / [0x75E7520]` (heap object `0x75E7450`,
  4,096 entries) and `[0x75E7528] / [0x75E7530] / [0x75E7538]` (heap object `0x75E7498`, 2,048). Reached through the one-instruction thunks
  `0xCC2A60` (from the RTV creation `0xCC2960`) and `0x14A6A30` (from the DSV creation `0x14A6940`). No push was found for either (they are
  never given back).
- **Ring allocation** `0x4D9F3E0 (ctx, size, alignment)` -> `0x4D9F450 (L, size, align)`: first `0x4D9D990` (the per-context down-bump of
  batch 2: cursor `[L + 0x90]`, room `[L + 0x98]`); when it has no room, the slow path takes a new ring block (`0x49B0`, shared ring
  state), sets `[L + 0x88]` (node), cursor and room, retries, and drops the old node's reference (`0x4DA9F80`: `dec [node + 0x20]`, at zero
  the node goes on the context's list `[ctx + 0x12200]`, count `[ctx + 0x12208]`); then `0x4D9F420` adds one to the block's counter
  `[0x75DF1C0] + ((ptr - [0x75DF1B8]) / [0x75DF1CC]) * 0x58 + 0x20` (plain `inc`). The fast path is per-context; the slow path and the
  node drops are shared. `0x4E32420` / `0x4E32440` are the compute-list twins.
- **`0x4D9F200 (L, slot, data, size)`**: ring block of `size` bytes (16-aligned), copy of the data (four 32-byte moves for `0x80`, `0x5F40560`
  otherwise), node record `0x4430 (ctx, slot, ptr, 0)`, then the `PLACED_BUF_SRV` body for a raw buffer view (format `0x27`) at the ring
  address; returns the slot record. **`0x4D9F510 (L, slot, data, size)`**: ring block, copy, node record `0x6B10`, then the `CBV_RECORD` fields
  with the GPU address `[0x75DF138] + (ptr - [0x75DF1B8])` and `+0x14` = that offset, CBV through device `0x88` (no dirty bit, no table
  pointer: the caller sets them). **`0x4EECCB0`** is its compute twin. Not shadowed: the ring allocation above plus `0x4430` / `0x6B10 (L, slot,
  node, flag)`, which replace `[L + slot*8 + 0xE800]` (the previous node's reference is dropped with `0x4DA9F50`) and, with the flag set and
  `[ctx + 0x12198]` clear of `0xC000000`, test ring pressure (`0x4E88F60`) and may **spin** on `[ctx + 0x12198]` until another thread moved
  it to `0x2000000` (`0x37A50`, a `lock cmpxchg` loop) before retiring (`0x56CB0`). Cross-thread by design. A replacement keeps the node
  reference counts and that handshake, or replaces the ring (rhi-map 7.6, hook 2) and all three writers together.
- **Ring-resident table copies** `0x2484AA0 (L, out, count)` / `0x248CA60` and the fillers `0x4D9EFC0` / `0x4EEC8D0`: reached from the flushes
  when a table has no pending address; one ring block of `count * [0x75E7000]` bytes, descriptors copied from the table object (`+0x18...`,
  dimension and slot packed in dwords, null descriptors from `0x75E7540[dim]`), the address `+ [0x75E73B0]` is the table. Ring allocation, so
  not shadowed; the flush models skip such tables.
- **Thread state**: `0x4E31BB0` and the flush-side scratch use the thread's TLS (`gs:[0x58]`, slot index `[0x6E08B2C]`): per-thread record with
  an initialised flag at `+8`, scratch slot selector at `+0x1294` (and bit 2 of `+0x12D8`); handles `[0x75E75A0 + n * 8]` (allocated at init, probably by the pops in `0x2478440`).
- **Init and heap objects** (not shadowable: they allocate): `0x2478440` (17 pops for the null/scratch descriptors), heap objects made by
  `0x1CF3280`, the descriptor memory `0x5CABB00`, the buffer creation `0x6DC20` (pop and device `0x88` for CBVs) and the destructor path
  `0x4FAFE10` / `0x4FAFEF0` (push).
- **Not modelled for size**: `0x32520` (6 KB: pipeline lookup `0xB5A5D0` with its map and compile path, the state tracker `0x4DBD6C0`, five inline
  packet kinds), the graphics root-argument flush `0x32130 (ctx, mask)` (the graphics twin of the compute flush: tables through `0x120`, SRV/UAV
  `0x160` / `0x170`, constants `0x140`, with the inline header table at `list + 0x144`; the next candidate), and everything that calls
  `0x32520`: `0x248CE00`, `0x248D000`, `0x248D1B0`, `0x248D350`, `0x248D500`, `0x555E800`. The two direct-dispatch sites inside the 36 KB function
  `0x4E80070` (and `0x4E3D1AF` in `0x4E3CDD0`) are covered through the wrapper `0x56A20` they call.

## 11. Fifth pass: the layers as wholes

What each subsystem holds, who touches it, and what a replacement of the whole subsystem must keep. "(G)" marks
guesses.

### 11.1 Descriptors

- **Heap object**, filled by `0x1CF3280(obj, type, memory or 0, count, flags)`; `0x5EB2760` then points `+0` at
  itself and copies `+0x20`/`+0x28` into `+8`/`+0x10`. Fields: `+0` self (the free-list code reads the stride as
  `[[obj] + 0x30]`), `+8`/`+0x10` a bump cursor and its end (`0x156C220(obj, &out, count, align)`, an atomic
  compare-and-swap bump), `+0x18` the ID3D12DescriptorHeap, `+0x20` CPU start, `+0x28` end, `+0x30` stride, `+0x38`
  GPU minus CPU (`0xBADADD0000000000` when not shader-visible), `+0x40` a byte "owns its memory".
- **Five heaps**, all made in `0x2478440`: the main CBV/SRV/UAV heap `0x75E7378` (through `0x5CABB00`), visible
  samplers `0x75E73C0` (0x80), staging samplers `0x75E7408` (0x80), RTV `0x75E7450` (0x1000), DSV `0x75E7498` (0x800);
  the last four through `0x5A54700(obj, type, count, flags)`.
- **The ring lies inside the main heap.** `0x5C5FF00` (from `0x2478E22`) sizes three regions: A = (`[0xA94393C]` +
  `[0xA943940]`) x increment, B = `[0xA943944]` x increment, the ring C = `[0xA943914]` blocks (0x20) x `[0xA943910]`
  bytes (0x40000); `0x1E86440` reserves once and maps, in order, A at `[0x75DF188]`, B, the ring (`[0x75DF138]` /
  `[0x75DF140]`), `[0x75DF148]`, `[0x75DF150]`; `[0x75DF190]` = A + B, `[0x75DF168]` = C. The main heap is made over
  `[0x75DF188]` with size `[0x75DF190]` + `[0x75DF168]`: it spans A, B and the ring. A ring pointer + `[0x75E73B0]` is
  therefore a shader-visible address, used for descriptor tables, root CBVs and root SRVs (and cut to 32 bits in the
  inline pairs). The ring holds descriptor tables and ordinary constants side by side: **a PC replacement must keep
  them apart**.
- **Free lists** (a pop keeps the tag, a push advances it by `1 << 32`; a free slot's first dword is the next index;
  the last holds `0xFFFFFFFF`; an empty pop returns 0):

  | Pool | Built by | Globals (object, base, head) | Pop | Push |
  |---|---|---|---|---|
  | main (CBV/SRV/UAV) | `0x555E340(count)`, over `0x156C220` on the main heap (from its start) | `0x75E74E0`, `0x75E74E8`, `0x75E74F0` | `0x55AC240` (stub `0x6DE60`), 28 sites | `0x4FB0580` (thunks `0x4FB0570`, `0x108670`) |
  | RTV | `0x1F76FB0` | `0x75E7510`, `0x75E7518`, `0x75E7520` | `0x2474350` (thunk `0xCC2A60`) | `0x47C960` (thunk `0x47C950`) |
  | DSV | `0x1F77040` | `0x75E7528`, `0x75E7530`, `0x75E7538` | `0x24743C0` (thunk `0x14A6A30`) | `0x56C2F20` (thunk `0x56C2F10`) |
  | sampler (staging heap) | `0x1F76F20` | `0x75E74F8`, `0x75E7500`, `0x75E7508` | none found (unused, G) | |

  The RTV and DSV pushes correct section 10.3 (leaf functions without unwind data, missed by earlier scans).
  Main-push callers: `0x4FAFE10` (from `0x24846D0`, `0x248B570`, `0x4FAFDB0`); `0x4FAFEF0` (from the texture
  destructor `0x34BEB0`, `0x6B9A20`, `0xF7D260`, `0xF7D4B0`, `0x15E6B40`, `0x2473330`, `0x2473690`, `0x4FAFE50`,
  `0x5454CA0`, `0x5A8C840`; it skips the push when `[[view + 8] + 0xE] & 4`); `0x1B788D0` (from `0x6EB740`, `0x6EBBF0`,
  `0x1647220`, `0x1647630`, `0x1B78860`, `0x2473240`, `0x2473690`, `0x5B54B90`, `0x5C4D6A0`). `0x2473690` looks like a
  bulk teardown (G); `0x248B570` is the device's shutdown.
- **The 28 pops** all keep the handle at `[view + 0x18]`: 17 in `0x2478440` (null SRVs and UAVs, seven scratch/CBV
  slots, filling `0x75E7540`..`0x75E7598` and `0x75E75A0`..); UAV views `0x6EB900`, `0x1647460`, `0x5B54C30`,
  `0x5C4D730`; SRV views `0x15E6C70`, `0x4EC5A70`, `0x4EC5BB0`, `0x5BDB950`, `0x501F530`, `0x56AC000`; a CBV in
  `0x6DC20`.
- **Writers by device slot:** `0x88` `0x6DC20`, `0x2478440`, `0x4D9F510`, `0x4DA8E70`, `0x4E6D0A0`, `0x4EECCB0`;
  `0x90` `0x164EE0`; `0x98` `0x16475F0`; `0xA0` `0xCC2960`; `0xA8` `0x14A6940`, `0x2481CA0` (x2); `0xC0` `0x4ECC830`,
  `0x4FD2B50`, `0x4FD2BF0`, `0x4FD2C60`, `0x555EB70`, `0x4E31BB0`, `0x2490080`; `0x230` `0x4D9DCE0`, `0x4D9F200`,
  `0x4E31BB0`, `0x4E32500`, `0x4ECC800`, `0x4EECB40`.
- **Addresses computed without the free list:** samplers (`0x12B96B0`: start + index x stride over the staging heap,
  then `0x12B9800` makes it and `0x4ECC830(ptr, 1)` copies it to the visible heap); four shader indices of null SRVs
  in `0x2478440` (stored at `0x75DE4A0`..`AC`, no reader found). The title never turns a handle into a bindless index
  at run time: everything goes through tables (ring pointer + `[0x75E73B0]`). Root-table setters `0x4FA8620`,
  `0x4FA9380` store `[0x75E73B0] + [table + 0x10]` into `ctx + i x 8 + 0x32160` (and `+ 0x31CE0`) and set the dirty
  bits `0x1011 << i` in `ctx + 0x20`.
- **Contract:** a handle is a CPU pointer = start + index x stride, the stride `[0x75E7000]` (32). Table copies move
  count x 32 bytes with plain vector loads and stores, so **the memory a handle points at must hold the descriptor
  bytes the title copies**: a replacement keeps 32-byte records there (for example {kind, resource, description}) and
  decodes them when a table is bound. `[0x75E73B0]` = ring GPU base - ring CPU base, equal to `[0x75DF138]` -
  `[0x75DF1B8]`. `[0x75E7010]` is the staging-to-visible sampler distance. Pops and pushes are lock-free (compare and
  swap) and may run on any thread.
- **Replace together:** `0x555E340`, `0x55AC240` (+ `0x6DE60`), `0x4FB0580` (+ thunks), `0x2474350`, `0x24743C0`,
  `0x47C960`, `0x56C2F20`, `0x1F76F20`, `0x1F76FB0`, `0x1F77040`, `0x1CF3280`, `0x5CABB00`, `0x156C220`, and the init
  and teardown blocks of `0x2478440` and `0x248B570`; the 28 pop sites only if the handle form changes; the writers
  and copies above if the records change form.

### 11.2 The ring

- **Shared state:** a node table `[0x75DF1C0]` of `[0x75DF1C8]` nodes of 0x58 bytes, a circular list built by
  `0x247AC20` (sentinel `0x75DF1D8`): `+0`/`+8` links, `+0x10` the block's CPU address, `+0x18` the fence token (-1
  fresh, -2 in use), `+0x20` a reference count, `+0x24` a generation, `+0x30`/`+0x38` the retire link, `+0x40` the
  owner context, `+0x48` a chain of `{next, list object, serial}` (0x18 bytes, written at the block's end). A global
  spin lock at `0x75DF198` (`0x4B40` takes it, `0x4D9DAB0` releases it).
- **Hand-out** `0x5C280(ctx)` (also from `0x50B8970`): walks from the head to the first node whose fence passed (-1,
  or `0x4DAD000(token)`: the token's top byte is the queue, read through the table `0x68929D0` or `0x2474880`), keeps
  a reserve of two (G), unlinks it, sets owner and generation. `0x4E9B480` wraps it and then waits on the old tail's
  chain (`0x4E9B530`, the previous lists' serial, G).
- **Slow path** `0x49B0(ctx, &size, &offset)` (from `0x4D9F450`, `0x517A480`): a shared word X = `[ctx + 0x12198]`
  (a pointer to a word shared between contexts): byte 0 A, byte 1 B, byte 2 C, bits `0xC000000` pressure flags, bit 25
  blocked, bits 28-31 a parked thread's class (G). A block is taken when A > B (B += 1 with `lock add 0x100`); when A <=
  B it calls `0x2474F70` (-> `0x1A85220`, a GPU wait, G) and retries; credits `[0x9C3D7EC]` are decremented by compare
  and swap (and `0x10001` added). It parks through `0x37A50` (ORs (thread class + 1) << 28 into X and waits on a
  per-class event at `0x75DEFC0`, through `0x2A1BE0`); with no node free it yields and retries (`0x92ECA0(1)`, G).
- **Pressure:** `0x4E88F60` is true when B > `[0x6CEE310]` / 2 (else `0x4E88FA0` tests modular occupancy of the
  private queue's count/read/write fields +8/+0xC/+0x10 against half capacity).
  `0x4430`/`0x6B10(ctx, slot, node, flag)` replace `[ctx + slot x 8 + 0xE800]`, drop the old node (`0x4DA9F50`), and
  under pressure spin on `0x37A50` until `X & 0xE000000 == 0x2000000` (scheduler phase, §12.4), then close the list
  (`0x56CB0` -> `0x56F60`). `0x56CB0` and `0x4E88F60` each have the same 440 recorder callers: a "close the list under
  pressure" check per pass (G). `0x56F60` drops the context's five node references (`[ctx + 0x126B0]`, `+0x47A00`..`18`)
  and calls `0x57130`, `0x57300`, `0x570C0`.
- **References:** `0x4DA9F50(ctx, pointer)` finds the pointer's node ((pointer - `[0x75DF1B8]`) / `[0x75DF1CC]`) and
  `0x4DA9F80` decrements `+0x20`; at zero the owner is cleared and the node goes on the context's retire list
  `[ctx + 0x12200]` (count `[ctx + 0x12208]`). 21 callers: `0x4430`, `0x6B10`, `0x7270`, `0x31190`, `0x4C8A0`, `0x56F60`,
  `0x10E0B0`, `0x399BE0`, `0x4F4210`, `0x2472E80`, `0x4DA9EC0`, `0x4DA9FC0`, `0x4F80240`, `0x517A220`, `0x517A290`,
  `0x5233050`, `0x555DEA0`, `0x555DF10`, `0x555E5C0`, `0x5574D60`. `0x4D9F420(pointer)` increments.
- **Per context:** the bump-down cursor `0x4D9D990`/`0x4D9D9A0` (`[L + 0x90]` cursor, `[L + 0x98]` room, `[L + 0x88]`
  node, L = ctx + 0x12780; the compute twin `0x4E32440` on ctx + 0x12300), the retire list, `[ctx + 0x12198]`.
  Allocators `0x4D9F3E0` (graphics: from `0x378C0`/`0x4E3D460`, `0x4F4210`, `0x248D6D0`, `0x4D9F200`, `0x4D9F510`,
  `0x4E51A90`, `0x555E570`) and `0x4E32420` (compute: `0x4C100`, `0x248D780`, `0x4E32330`, `0x4EECB40`, `0x4EECCB0`,
  `0x4E32440`, others); `0x517A290` has 70 callers, `0x4E3D460` (the thunk to `0x378C0`) 199.
- **Command lists:** `0x188430(L)` makes a list lazily: 0x18 bytes from the ring (`0x4D9F400`) chained on the node's
  `+0x48`, an allocator slot from the array `[0x75DF220]` (0x30-byte entries; count and head `[0x75DF228]`), a list from
  the cache `[0x75E7360]` keyed by allocator (`0x2474BE0`; `0x2474C50` makes one when empty: the census's
  CreateCommandListX); `[L + 8]` allocator, `[L + 0x10]` node, `[L + 0x48]` list, `[L + 0x50]`, the put pointer reset
  (`0x4F202C0`). **`[0x75E7360]` is a cache of list objects per command allocator.** A ring block is reused only once
  its allocator's serial has passed: that is the fence-based recycling.
- **Table copies:** `0x2484AA0(L, out, count)` takes count x `[0x75E7000]` bytes of a ring block (from `0x32130`,
  `0x248C2A0`), filled by `0x4D9EFC0` (same callers; null descriptors from `0x75E7540`/`70`/`98[dim]`); compute twins
  `0x248CA60` (from `0x248C6B0`) and `0x4EEC8D0`. Ring-address indirect draws (`0x248D1B0`, `0x248D500`, `0x555E800`,
  `0x248CBE0`) use offset = pointer - `[0x75DF140]` in `[0x75DF108]`.
- **Contract:** blocks of `[0x75DF1CC]` bytes from `[0x75DF1B8]`, bump-down per context; node references and
  generations; a retire list per context; the pressure handshake (or a replacement of it whole, `[ctx + 0x12198]`
  included); GPU address = `[0x75DF138]` + (pointer - `[0x75DF1B8]`); tables = ring pointer + `[0x75E73B0]`; the ring's
  resource also spans `[0x75DF148]`/`[0x75DF150]`.
- **Replace together:** `0x1E86440`, `0x5C5FF00`, `0x247AC20`, `0x2473090`, `0x2481C30`, `0x5C280`, `0x4E9B480` /
  `0x4E9B470`, `0x49B0` / `0x49A0`, `0x4D9D990`, `0x4E32440`, `0x4D9F450`, `0x4D9F3E0`, `0x4E32420`, `0x4D9F420`,
  `0x4DA9F50` / `0x4DA9F80`, `0x4430`, `0x6B10`, `0x37A50`, `0x56CB0`, `0x56F60`, `0x4E88F60`, `0x4DAD000`, `0x188430`,
  `0x4D9F200`, `0x4D9F510`, `0x4EECCB0`, `0x4EECB40`, `0x2484AA0`, `0x248CA60`, `0x4D9EFC0`, `0x4EEC8D0`, `0x517A290`,
  `0x378C0`, `0x4C100`, `0x4F4210`, `0x555E570`, `0x555E800`, `0x2472E80`, `0x2474A90`.

### 11.3 The graphics state path

- **Draw wrappers** (`0x248CE00`, 17 callers; `0x248D000`, `0x248D1B0`, `0x248D350`, `0x248D500`, `0x555E800` share
  its start): (1) the list `[ctx + 0x127C8]` (made lazily by `0x188430`); (2) m = (`[ctx + 0x20]` & the lane table
  `0x615C3A0`) | `[ctx + 0x12520]`, kept in `+0x12520`, `+0x20` cleared; (3) when m & `0x30000000000` and the pre-draw
  callback `[ctx + 0x122C0]` is set, call it (X += `0x4000000` around it); (4) when m & `0xFFFFFF8FFFFF0F00`:
  `[ctx + 0x12528] |= [ctx + 0x20]`, `[ctx + 0x12520] = 0`, call `0x32520(ctx, m | ...)`; else when m != 0 only
  `0x32130`; (5) when m & `0x700000F0FF`, `[ctx + 0x12528] |= 0x700000F0FF` (so compute resends its roots, G); (6)
  `[ctx + 0x121A4] = 1`, `0x4E34010(L)` (flushes barrier groups when `[L + 0x1B1A0]` != 0, `0x320E0`); (7) when
  `[ctx + 0x32148]` is set, the draw (inline `0x4004C200`/`0x4004E700`, or slot `0x68`). Indirect variants end in
  ExecuteIndirect (`0x1E8`) with `[0x75E75D8]`, `[0x75E75E0]`, `[0x75E75F8]` (`0x555E800`).
- **`0x32520(ctx, mask)`, block by block** (on L = `[ctx + 0x127C8]`; offsets are context fields):

  | # | Block | Reads (cache, dirty bit) | List call |
  |---|---|---|---|
  | A | topology | `+0x1237D` against the cache `+0x123FD`, every time; table `0x61ECF30` (types 6 and 0x13 give 4) | inline `0xC000B600` or `0xA0` |
  | B | shading rate | `+0x12380` against `+0x12400` | `0x3F0` |
  | C | pipeline | `[+0x12330]` if already resolved; else on mask & `0x80FD0000` a key from `+0x12320` (16 B), `+0x12378`, `+0x1236E`, `+0x1236C`, `+0x1237A & 0x7F`, `+0x1237D` mapped, `+0x12410` (9 B), `[+0x126E2]` -> `0xB5A5D0` (wrapper cached in `+0x123B0`); waits while compiling (`[+0x126E2] == 1`, `[wrapper + 0x1D]`); `[ctx + 0x32148] = [wrapper + 0x38]`, root signature `[[wrapper + 8] + 0x80]`; the pipeline's bytes `+0x10`..`0x30` to `L + 0x544` | `0xC8` (inline copy) and `0x110` |
  | C2 | pixel-shader depth order | `[[wrapper ...] + 0x55] & 0x40` against `[+0x47A88]` | `0x258` |
  | D | index buffer (bit `0x18`) | `[+0x12638]` (view: `+0x38` address, word `+0xC` format) | inline `0x4001B700` or `0x178` |
  | E | vertex buffers (bit `0x1D`) | `+0x12530`.. | inline `0xC6` or `0x180` |
  | F | stencil reference (bit `0x19`) | `+0x12368` -> `+0x123E8` | inline `0xC000B800` or `0xC0` |
  | G | a value (bit `0x15`) | `+0x12360` against `+0x123E0` | `0x470` (sample mask, G) |
  | H | blend factor (bit `0x1A`) | `+0x12310` -> `+0x12390` | `0xB8` |
  | I | render targets (mask & `0x500000`) | count `[+0x1268C]`, views `[+0x12640 + 8i]` (`+8` texture, `+0x18`/`+0x1C` range, `+0x20` RTV handle), the DSV alike; each through the tracker `0x4DBD6C0` (usage `0x10E` target, `0x100 + n` depth) when `[ctx + 0x1220C] == 1`; `[+0x121A4] = 1`, then `0x4E34010` | `0x190` (bit `0x16`; `+0x1236E` cached in `+0x123EE`) |
  | J | depth bounds (mask & `0x40500000`) | `+0x12370` (two floats) or the default `0x6159BC0` when the depth format's table entry (`0x75A58C0[+0x1236E] + 0x44`) is 0; cache `+0x123F0`/`F4` | `0x230` |
  | K | scissor (mask & `0x18000000`) | `+0x12338`/`+0x12340` (float), `+0x12350`/`+0x12358` (integer), clamped; cache `+0x123D0` | `0xB0` |
  | L | viewport (bit `0x1B`) | `+0x12338` (24 B), `+0x12348`; caches `+0x123B8`, `+0x123C8` | `0xA8` |
  | M | tail | `0x4E34010`; when mask & `0x700000F0FF`, `0x32130` | |

- **`0x32130(ctx, mask)`**, with the shader layout `[ctx + 0x12328]` and the header table `L + 0x144 + 4i`: tables i =
  0..3 (root index `[layout + 0x50 + i]`, 0xFF unused; table object `[layout + 0x30 + 8i]`, its `+8` word the count;
  pending `[ctx + 0x32160 + 8i]`, last sent `[ctx + 0x32180 + 8i]`); on bit `0x1011 << i` with nothing pending the table
  is built (`0x2484AA0` + `0x4D9EFC0`), `[0x75E73B0]` added, and the pair written or slot `0x120` called; bit `0x10`
  resends. Root SRVs (bit 36: count `[layout + 0x59]`, start `[layout + 0x58]`, values `[ctx + 0xDA40 + 8i]`, slot
  `0x160`), root UAVs (bit 37: `[layout + 0x5B]`, `[layout + 0x5A]`, `[ctx + 0xDA80 + 8i]`, `0x170`), constants (bit 38:
  `[layout + 0x57]` count, `[layout + 0x56]` index, values at `ctx + 0x47A48`, `0x140`).
- **Contract:** every dirty-bit position in `ctx + 0x20` and the lane table `0x615C3A0`; the last-sent caches
  (`+0x123B0`..`0x12400`, `+0x32180 + 8i`) are the only de-duplication; `[ctx + 0x32148]` gates the draw; `[ctx +
  0x121A4] = 1` after a draw means "the list has work".
- **Replace together:** `0x248CE00`, `0x248D000`, `0x248D1B0`, `0x248D350`, `0x248D500`, `0x555E800`, `0x32520`,
  `0x32130`, `0x248C2A0`, `0x248C6B0`, `0x4E34010`/`0x320E0`, `0xB5A5D0` (and its compile path), `0x188430`, and the
  setters writing `ctx + 0x12310`..`0x12410` and `ctx + 0x20`.

### 11.4 The texture state tracker

- **Ids and records:** `0x1F76810(count)` makes the table `[0xA943AC0]` (count pointers) and `[0xA943AB8]` (count), and
  a 16-bit id free list (array `[0x75D59A8]`, head `[0x75D59B0]`). A texture's id is `word[tex + 0x12]` (valid when id
  - 1 < `[0xA943AB8]`). `0x48D790` makes the record (callers include `0x325090`, `0x34BEB0`, `0x1DEFED0`, `0x4FAFE50`,
  `0x501F390`, `0x52A40A0`, `0x56F7F50`, `0x5CAB9B0`), `0x1088A0` frees it (from `0x34BEB0`, `0x1DEFED0`, `0x4FAFE50`).
  Size `0x84 + 96 x nsub` (12 contexts x 8 bytes per subresource; nsub = mips x slices; another rounded size when
  `flags & 0x60`, G).
- **Record:** `+0x00` five per-list-slot pending first-use nodes (slot `[ctx + 0x12300]`, 0..4); `+0x28` five more
  values, cleared when the epoch changes; `+0x50` twelve per-context epochs (context index `[ctx + 0x12190]`); `+0x80`
  word nsub; `+0x82` a word (G); `+0x84 + (context index x nsub + subresource) x 8` {state, epoch}. An entry is valid
  only when its epoch equals the context's `[ctx + 0x12194]`. **Each context writes only its own column, so the shared
  records need no lock.**
- **Entry points:** the tracker is on when `[ctx + 0x1220C] == 1` (a mode byte `[ctx + 0x12295]`, values 0-2, not
  traced). `0x4DBCE00(ctx, flag, texture, range, usage & 0x3F | flags)` (640 callers) -> `0x4DBD6C0` -> `0x4DBDA30`;
  `0x4DBE2C0` -> `0x4DBF3C0` emits. `0x4DBE1A0` normalises the usage (ids 0..0x20, flags `0x40`, `0x100`; the table
  `0x61E0760` gives the state; `0x10000000` for "write", G). `0x4DBD700` handles a first use in the list slot: a
  pending node from the context's pool (`[ctx + 0x121B0]`..`0x121D8`; size from `0x4DBD8F0` = 0x10 + ceil(nsub x 10 / 8);
  filled by `0x4DBD870`), chained on `[ctx + 0x12760]` (the first state each subresource needs, G); its consumer at
  list close is not found (probably in `0x57130` or `0x57300`, G).
- **Barriers:** a known state that differs from the wanted one goes to `0x4DBF3C0`: usage -> sync/access
  (`0x4E3A780`/`0x4E3A820`) and layout (`0x4DBFFB0`), emitted through `0x4DC0050` -> `0x99F0`, which appends a 64-byte
  texture barrier at `L + 0x11160 + ...` (six dwords of sync/access/layout before and after, the resource `[tex +
  0x20]`, mip and array range, plane, a flag), adds a group (16 bytes at `L + 0xA0`; counts `[L + 0x1B1A0]`, `[L +
  0x1B1A8]`) and sets `ctx + 0x24 |= 2`; at 0x100 groups or 0x400 barriers it flushes (`0x4E34020`). The flush
  (`0x4E34010` -> `0x320E0`, slot `0x490`) runs before draws, dispatches and OMSetRenderTargets. `0x4DC0070` skips
  identical before/after usages (and a `0x980` case, G).
- **Contract:** the id from `word + 0x12`, the record from `[0xA943AC0][id - 1]`, freed with the texture; the epoch
  rules above; a texture a context has not seen is "unknown", so the resolve step at submission makes the fix-up
  barriers; barriers flushed before every draw, dispatch and render-target bind.
- **Replace together:** `0x4DBCE00`, `0x4DBD6C0`, `0x4DBD700`, `0x4DBDA30`, `0x4DBE2C0`, `0x4DBF3C0`, `0x4DBE170`,
  `0x4DBE1A0`, `0x4DBE210`, `0x4DBE690`, `0x4DBE2F0`, `0x4DBE480`, `0x4DC0070`, `0x4DBFFB0`, `0x4E3A780`, `0x4E3A820`,
  `0x99F0`, `0x95E0`, `0x320E0`, `0x1F76810`, `0x2477F00`, `0x48D790`, `0x1088A0`, and the resolver at list close (not
  found).

### 11.5 Still open after the fifth pass

The resolver of first uses at list close (the consumer of `[ctx + 0x12760]`); who sets `0x2000000` in the ring's
shared word; which threads pop and push descriptors; the readers of the read-back rings (`0x1ADC2C0`); slot `0x470`;
the sampler pool; the record's alternate size; the inline header top byte (`0xC0` state packets, `0x40` draws and root
arguments; not needed while the inline path stays closed).

## 12. Sixth pass: the gaps before replacing a layer

### 12.1 CPU reads of descriptor memory

- A scan of all functions for loads through pointers derived from the descriptor bases (`[0x75E74E8]`, `[0x75DF188]`,
  the RTV/DSV/sampler bases, the null handles `0x75E7540`..) finds only three readers of descriptor memory that are not
  copies: the free lists reading a free slot's next index (`0x2474390` RTV, `0x2474400` DSV, `0x55AC280` main).
- **Every other CPU read is a 32-byte copy:** `0x4FD2B50`, `0x4FD2BF0`, `0x4FD2C60`, `0x555EB70` (from the null handles
  `[0x75E7540 + dim x 8]` or a view's handle) and `0x4E31BB0` (the scratch descriptor) test `[[0x8759D00] + 0x18]`: 0
  copies with two xmm moves, non-zero calls CopyDescriptorsSimple (device `0xC0`). The layer sets that byte, so these
  reach the layer. The ring-table fills `0x4D9EFC0` and `0x4EEC8D0` copy with ymm loads and stores, always, without the
  test.
- No comparison, hash, debug use or read-back of a resource address from a descriptor was found near the 28 pop sites.
  (A scan for loads through `[view + 0x18]` across the whole program is too noisy to be conclusive.)

### 12.2 Threads

- Pops and pushes are lock-free (compare and swap). Their call chains could not be tied to thread entries statically
  (virtual dispatch); by their callers, pops run where resources and views are made (loading, jobs, render) and pushes
  in destructors, on any thread (G).
- **Start-up thread:** `0x22406F0` -> `0x43A4900` -> `0x5804360` -> `0x19F4DF0` -> `0x2478440`: the 17 init pops, the
  heaps, `0x247AF60` / `0x5CABC40` (the five class semaphores) and `0x5CABA60` (starts the submit thread `0x2481E90`).
- **Render main thread:** entry `0x23CEFB0` -> `0x120790` -> `0xC9E330` -> `0xC9E5E0` -> `0x24846D0` (frame end); also
  `0xCE03D0` -> `0x2483F40` -> `0x2484180` (installs the thread's context). `0x247AF60` is init, not the frame.
- **Subrender workers:** `0x43C4140` -> `0x43C4370` installs the worker's graphics and compute contexts in TLS
  (`[[gs:0x58]] + 0x12A8`). Each thread owns its context; about 100 functions swap it for a while. **Table copies run on
  every recording thread at once, each on its own context.**
- Thread entries made through `0x1AD0EF0` / `0x23CEED0`: `0x442FA80`, `0x2215A60`, `0x23CEFB0`, `0x28C70A0`,
  `0x2A8B060`, `0x2A8B700`, `0x33A45C0`, `0x3DA3D60`, `0x41EA2B0`, `0x41F18B0`, `0x5B94C00`, `0x41EC190`, `0x25785C0`,
  `0x2592C40`, `0x2217090`, `0x2481E90`, `0x5B6BF10`, `0x41EB4F0`.
- **All views made again in one go:** `0x2473850` remakes every registered view (per-slot lists at `0x75EAE98`,
  `0x75EAEA0`), from `0x2473560` (vtable `0x61ECD10` slot 2) after the bulk teardown `0x2473690` when `[0x801335C]` is 1:
  a device reset or heap rebuild, not per frame (G).
- **Submission:** recording threads queue closed lists into `0x75E0E98` (256 x 0x50-byte slots) with `0x2A42D0` (from
  `0x57300`, `0x60780` (reached from `0x43C38A0`), `0x24846D0`, the Subrender job's end `0x43C4370`); `0x50BB280` drains it
  (through `0x1F6330`) into the submit thread's ring `0x75DF298` (0x60 x 0x48 bytes, mutex `0x75E0DA8`, semaphore
  `0x75E0DD0`). The submit thread does not touch descriptors.

### 12.3 The tracker's resolve at list close

- Two chains per list: **A**, the first usage each subresource needs (`0x4DBD700` / `0x4DBD870`; head `[ctx + 0x47A38]`,
  tail `[ctx + 0x12760]`; 10 bits per subresource: a 9-bit usage and a flag), and **B**, the last state each subresource
  was left in (`0x4DBE4B0` / `0x4DBE5E0`; head `[ctx + 0x47A40]`, tail `[ctx + 0x12768]`; 9 bits). Nodes `{next, texture,
  packed bits}`; tails set up by `0x4E8A480`.
- **The resolver is `0x2A42D0`**, the enqueue of a closed list, on the closing thread: (1) `0x2474F80([packet + 0x50])`
  walks chain A; for each node `0x4E3B090` unpacks the needed usages (`0x4E3B3F0`), switches TLS to the **default
  context** `0x75DEFE8` and asks the tracker (`0x4DBD6C0`) there; (2) the first needed barrier begins a fix-up list on
  that context (`0x36BC0`, `[0x75DEFF0] = 1`), through the normal `0x4DBF3C0` -> `0x99F0`; (3) `0x4E9E100` -> `0x60780`
  ends it (`0x4DA9E70` + `0x2A42D0`), so **the fix-up list is queued in front of the list it fixes**; (4) the packet is
  queued; (5) `0x4DA9930([packet + 0x58])` -> `0x4DA9960` -> `0x4DA9B00` / `0x4DA9C70` writes chain B's last states into
  the default context's column.
- **The global state is the default context's column** of the same records (`rec + 0x84 + (default index x nsub + sub)
  x 8`, default index `[0x75DEFE8 + 0x12190]`). At close `0x57300` -> `0x1533190` / `0x15331D0` sets each touched
  texture's epoch for that context (`rec + 0x50 + ctx x 4`) to `~epoch`, so the next list starts from "unknown".
- Not found: where the chain heads become the packet's `+0x50` / `+0x58`.

### 12.4 The ring's pressure word

- X (`[ctx + 0x12198]` points at it; default `0x75A4828`) is set by `0x4E8A410` (from `0x4E8A350`, callers `0x2484180`,
  `0x43C4370`). Bit 25 (`0x2000000`) is tested by `0x49B0`, `0x31B90`, `0x2474E20`, `0x37A50`, `0x9796D0`, `0x4430`,
  `0x6B10`. `0x2474E20(semaphore, ctx)` takes a credit from a 64-bit counter; when empty and bit 25 is set it closes the
  context's list (`0x56F60`) or drains the queue (`0x1A85220` -> `0x50BB280`). `0x9796D0` spins until the pattern shows
  when `[ctx + 0xC] == 1`, then closes the list; otherwise drains.
- The default X starts at `0x020000FF` (initializer `0x19F4E68`). Job X is `job+0x28`; scheduler registration
  `0x43C3C1B..6F` under manager lock `0x9C3D7B0` calls `0x55CC030`, which initializes X and assigns low-byte capacity.
  Scheduler phase `0x43C3D41..75` iterates the job table `0x9C3BE60` with stride 0x30 and calls `0x55ACF10`
  on each X before launching the jobs: atomic add of 0x02000000, then wake if the previous high nibble was nonzero.
  It is a phase publication, not a synthetic credit or allocator-slot completion.
- The worker entry `0x43C4140` publishes its class in static TLS at +0x1294. It releases the scheduler queue lock before
  invoking `0x43C4370`, which binds the graphics and optional compute contexts to the same job X. This establishes
  a single dequeued job's execution path, but not exclusive ownership of every X (particularly the default X).
- The waiter `0x37A50` has two predicates: the phase-only path returns when bit 25 is set; the credit path returns
  when B is below the value masked by the low-byte capacity and the caller's optional phase bit. Otherwise it
  registers the class in the parked nibble and waits. The original OR registration cannot represent arbitrary
  simultaneous waiters; there is no allocator-pool credit in either predicate.
- The class semaphores `0x75DEFC0`..`E0` (`CreateSemaphoreExW`, made by `0x5CABC40`, closed by `0x2483AD0`) are waited on
  in `0x37A50` -> `0x2A1BE0` -> `0x569F0`. Wake leaf `0x19CE0` clears the parked nibble, selects
  semaphore index (old nibble - 1), and tail-calls `0x4DAA220` -> `0x7330` (ReleaseSemaphore, count 1).
  `0x4DEB640` redistributes A/C and global spare credits under the manager lock, then calls this same wake leaf
  when a parked class can proceed. Callers `0x4DEB5A0` (job finish) and `0x50BB3F0` (queue drain callback through
  `0x50BB280`) take that lock; the scheduler phase call is a separate path. Multiple waiter encodings and complete
  outer-lock ownership remain unproved. Neither credit redistribution nor a class wake establishes allocator completion.
- The allocator initializer `0x161CEF0` uses the original ring count for each pool. Both lazy publishers allocate a
  ring-chain record before the unchecked tagged pool pop; allocating from the current block need not return any
  slot. The slow ring path can drain or wait for node credits, but a context close can itself require a lazy list
  (`0x56F60` -> `0x570C0` -> `0x188430`). Therefore an empty-pool hook cannot assume it may close the context.
- The ring lock's original fast path uses the initialized TLS owner at +0x1454, an idle owner/count word and a
  recursion depth at lock +0x10. A single uncontended CAS can acquire this exact lock without joining the original
  waiter queue or increasing recursion depth; the original unlock still handles any waiter arriving afterwards.
  Optional pressure probes may refuse a busy lock rather than acquiring another blocking dependency.

### 12.5 Read-back rings

- `0x1D40F90` -> `0x1ADC2C0` fills a ring: `+0`/`+8`/`+0x10` three buffers, `+0x40 + slot x 4` a stamp per slot, `+0x4C`
  the read index, `+0x50` the write word (`frame [0xA9437AC] << 4 | slot | 0x80000000`), `+0x54` count and flags (flag 8:
  one buffer, immediate; otherwise 3: `0x4F244D0`), `+0x58`/`+0x60`/`+0x68` UAV views. Slot = `0x4F244B0(count, index)`.
- **Writer** `0x53F1950(ring, ctx)` (after the dispatch): stamp[slot] = 2C + 1, C = `[0xABCE29C]` (or `*[0xABCE2A8]` when
  `[ctx + 0x12D8] & 6`); flag-8 rings close the list at once (`0x9796D0`).
- **Reader** `0x524DAB0(ring, out)` (advance `0x524DBF0`): a slot is readable once 2C - stamp + 1 >= 6, **three ticks of
  the counter after it was written** (two with the context flag), immediately for flag-8 rings; **no fence wait**. Then
  `out + 0x30` = the buffer and a tail jump to `0x5121690` (the read itself, not traced).
- Users traced: terrain virtual texture (`0x32860D0`, ring `0x87B2AF0`, recorder `0xFBF540` which also reads), puddle
  detection (`0x57010F0`, ring `0x84DB960`, recorder `0x328EF50`, dispatch 8x8x1). Visibility buffer `0x1DFEBA0` and
  cascade-shadow classification `0x5A8C1F0` (ring at `[obj + 0xB0]`): creation only.
- For the layer: these buffers are read three frames after they are written, without a fence, so their copy-back does
  not need to be immediate.

### 12.6 Still open

All-busy allocator slot continuation and concurrent waiter/outer-lock contracts; what increments `[0xABCE29C]`; how the chain heads become
the packet's `+0x50`/`+0x58`; which threads run the 28 pops and the pushes; the read in `0x5121690` and the readers of the
visibility buffer and shadow classification; readers of descriptors in functions without unwind data.

### 12.7 Class-selected close rings and compute packet ownership

The compute producer entry 0x52234f0 tail-jumps to 0x5223500. Its arena is at ctx-0x150, not the graphics ctx-0x5d0. It reserves 0x7c bytes, consumes 0x78, updates the same packet-chain tail fields and transfers only the two compute pending chains into packet+0x60/+0x68. It must not read graphics-only chains at ctx+0x352b8/+0x352c0. The original arena slow allocator remains authoritative.

The class-selected caller at 0x133150 invokes 0x5335cc0, which selects a ring from the table at 0x68929d0, calls 0x607530 and drains that same ring. Class zero is the static ring; the initializer at 0x24788e7 publishes classes one through four only after allocating and initializing each 0x6050-byte object. The original shutdown drains/waits the rings at 0x5eb2a00 before freeing dynamic owners. The selected dispatcher has no graphics depth/index/callback or A/B resolution steps: it takes the selected ring credit, stamps and attaches with the selected class, copies the packet, tags the type-zero serial with class in the high byte, stamps types zero/one, advances the selected tail and finally returns the root arena token. The existing caller retains its serialization and subsequent drain. The submission record carries the low 56-bit fence serial separately from the class. Other class identities remain unsupported, and readable addresses alone never prove ownership.
