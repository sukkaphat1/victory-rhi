//! The retail graphics draw entrypoints, keeping the title's state
//! flush, barrier and argument ownership protocols in charge. No packet
//! room is enabled. Unknown list layouts stay original; separately
//! gated continuation preserves lazy creation and callback ordering.
use super::{
    Mode, Site,
    shadow::{self, Shadow},
    tramp::{Jump, ShadowSite},
};
use std::sync::atomic::{
    AtomicBool, AtomicU32, AtomicU64, AtomicUsize,
    Ordering::{Relaxed, SeqCst},
};

const MASKS: usize = 0x615C3A0;
const FLUSH_GRAPHICS: usize = 0x32520;
const FLUSH_ROOT: usize = 0x32130;
const FLUSH_BARRIERS: usize = 0x4E34010;
const CALLBACK_BITS: u64 = 0x30000000000;
const GRAPHICS_BITS: u64 = 0xFFFFFF8FFFFF0F00;
const ROOT_REDIRTY: u64 = 0x700000F0FF;
const RING_RESOURCE: usize = 0x75DF108;
const RING_BASE: usize = 0x75DF140;
const RING_BLOCK_BASE: usize = 0x75DF1B8;
const RING_SIZE: usize = 0x75DF1D0;
const DRAW_SIGNATURE: usize = 0x75E75D8;
const INDEXED_SIGNATURE: usize = 0x75E75E0;
const MESH_SIGNATURE: usize = 0x75E75F8;
const LIST_AT: usize = 0x127C8;
const LIST_CONTEXT: usize = 0x12780;
const LAZY_LIST: usize = 0x188430;
const SHARED_WORD: usize = 0x12198;
const CALLBACK_AT: usize = 0x122C0;
const CALLBACK_ARG: usize = 0x122C8;
const CALLBACK_CREDIT: u32 = 0x4000000;
static CONTINUATION: AtomicBool = AtomicBool::new(false);

const DIRECT_ENTRY: &[u8] = &[
    0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xEC, 0x38,
];
const OBJECT_ENTRY: &[u8] = &[
    0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x53, 0x48, 0x83, 0xEC, 0x40,
];
const RING_ENTRY: &[u8] = &[
    0x41, 0x57, 0x41, 0x56, 0x41, 0x54, 0x56, 0x57, 0x53, 0x48, 0x83, 0xEC, 0x38,
];
const MOVED_OBJECT: &[&[u8]] = &[&[0x41, 0x57], &[0x41, 0x56], &[0x41, 0x55]];
const MOVED_RING: &[&[u8]] = &[&[0x41, 0x57], &[0x41, 0x56], &[0x41, 0x54]];

struct Entry {
    site: Shadow,
    length: usize,
    hash: u64,
    done: AtomicU64,
    fallback: AtomicU64,
}
impl Entry {
    const fn new(
        name: &'static str,
        rva: usize,
        expected: &'static [u8],
        insns: &'static [&'static [u8]],
        length: usize,
        hash: u64,
    ) -> Self {
        Self {
            site: Shadow::new(
                name,
                ShadowSite {
                    site: Site {
                        name,
                        rva,
                        expected,
                    },
                    insns,
                    jump: Jump::Near5,
                },
            ),
            length,
            hash,
            done: AtomicU64::new(0),
            fallback: AtomicU64::new(0),
        }
    }
}
static DIRECT: Entry = Entry::new(
    "GRAPHICS_DRAW_INDEXED",
    0x248CE00,
    DIRECT_ENTRY,
    MOVED_OBJECT,
    0x1FD,
    0x2077e82cf71973b4,
);
static DRAW: Entry = Entry::new(
    "GRAPHICS_DRAW_INDIRECT",
    0x248D000,
    OBJECT_ENTRY,
    MOVED_OBJECT,
    0x1B0,
    0x3ac5de6cdce843c4,
);
static DRAW_RING: Entry = Entry::new(
    "GRAPHICS_DRAW_INDIRECT_RING",
    0x248D1B0,
    RING_ENTRY,
    MOVED_RING,
    0x19F,
    0x476b5a82c498f106,
);
static INDEXED: Entry = Entry::new(
    "GRAPHICS_INDEXED_INDIRECT",
    0x248D350,
    OBJECT_ENTRY,
    MOVED_OBJECT,
    0x1B0,
    0xdf95589794c326d8,
);
static INDEXED_RING: Entry = Entry::new(
    "GRAPHICS_INDEXED_INDIRECT_RING",
    0x248D500,
    RING_ENTRY,
    MOVED_RING,
    0x19F,
    0x770f061d790bb995,
);
static MESH: Entry = Entry::new(
    "GRAPHICS_MESH_INDIRECT_RING",
    0x555E800,
    RING_ENTRY,
    MOVED_RING,
    0x1DB,
    0xd4c18b551c5a2253,
);
const SHARED: &[(usize, usize, u64)] = &[
    (FLUSH_GRAPHICS, 0x1795, 0x3bfdd3221977553b),
    (FLUSH_ROOT, 0x3ED, 0xa7172cbcc3af80c0),
    (FLUSH_BARRIERS, 5, 0x0a97e4ec98496a1f),
    (0x4E34020, 0xE, 0x43ad880e6727470d),
    (MASKS, 16, 0xeb6371b818805243),
];
static BASE: AtomicUsize = AtomicUsize::new(0);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Tail {
    Indexed {
        count: u32,
        instances: u32,
        first: u32,
        base: i32,
    },
    Object {
        arg: usize,
        offset: u32,
        kind: u32,
    },
    Ring {
        pointer: usize,
        kind: u32,
    },
}
impl Tail {
    fn slot(self) -> usize {
        if matches!(self, Self::Indexed { .. }) {
            0x68
        } else {
            0x1E8
        }
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Arguments {
    signature: usize,
    resource: usize,
    offset: u64,
}
fn signature_rva(kind: u32) -> Option<usize> {
    match kind {
        0 => Some(DRAW_SIGNATURE),
        1 => Some(INDEXED_SIGNATURE),
        10 => Some(MESH_SIGNATURE),
        _ => None,
    }
}
fn record_bytes(kind: u32) -> Option<usize> {
    match kind {
        0 => Some(16),
        1 => Some(20),
        10 => Some(12),
        _ => None,
    }
}

unsafe fn q(at: usize) -> usize {
    unsafe { (at as *const usize).read_unaligned() }
}
unsafe fn w(at: usize, v: usize) {
    unsafe { (at as *mut usize).write_unaligned(v) }
}
unsafe fn word(at: usize) -> u16 {
    unsafe { (at as *const u16).read_unaligned() }
}
unsafe fn dword(at: usize) -> u32 {
    unsafe { (at as *const u32).read_unaligned() }
}

/// Original object offsets wrap in a dword. Admit only the checked
/// subset; a wrapping request delegates before any dirty-state mutation.
fn object_offset(flags: u16, extra: u32, offset: u32) -> Option<u64> {
    u64::from(if flags & 0x2040 != 0 { extra } else { 0 })
        .checked_add(u64::from(offset))
        .filter(|&v| v <= u64::from(u32::MAX))
}
fn ring_offset(base: usize, block_base: usize, size: usize, ptr: usize, kind: u32) -> Option<u64> {
    if base == 0 || base != block_base || base.checked_add(size).is_none() {
        return None;
    }
    let offset = ptr.checked_sub(base)?;
    if offset.checked_add(record_bytes(kind)?)? > size || offset & 3 != 0 {
        return None;
    }
    Some(offset as u64)
}

/// This is a preflight only. The final arguments are read at the same
/// place as the original, after the state and barrier flushes.
unsafe fn arguments(image: usize, tail: Tail, checked: bool) -> Option<Arguments> {
    let (kind, resource, offset) = unsafe {
        match tail {
            Tail::Indexed { .. } => return None,
            Tail::Object { arg, offset, kind } => {
                if arg == 0 || arg.checked_add(0x28).is_none() {
                    return None;
                }
                let (flags, extra, resource) = if checked {
                    victory_gpu::list::graphics_wrapper_object(arg)?
                } else {
                    let flags = word(arg + 0x10);
                    (
                        flags,
                        if flags & 0x2040 != 0 {
                            dword(arg + 0x14)
                        } else {
                            0
                        },
                        q(arg + 0x20),
                    )
                };
                let offset = if checked {
                    object_offset(flags, extra, offset)?
                } else {
                    u64::from(extra.wrapping_add(offset))
                };
                (kind, resource, offset)
            }
            Tail::Ring { pointer, kind } => {
                let base = q(image + RING_BASE);
                let offset = if checked {
                    ring_offset(
                        base,
                        q(image + RING_BLOCK_BASE),
                        q(image + RING_SIZE),
                        pointer,
                        kind,
                    )?
                } else {
                    pointer.wrapping_sub(base) as u64
                };
                let resource=q(image + RING_RESOURCE);
                if checked && !super::ring_backing::indirect_ready(image,resource,offset,record_bytes(kind)?) {
                    return None;
                }
                (kind, resource, offset)
            }
        }
    };
    let signature = unsafe { q(image + signature_rva(kind)?) };
    Some(Arguments {
        signature,
        resource,
        offset,
    })
}

#[derive(Clone, Copy)]
struct Plan {
    ctx: usize,
    list: usize,
    first: u64,
    second: u64,
    tail: Tail,
    callback: Option<Callback>,
}

#[derive(Clone, Copy)]
pub(super) struct Callback {
    function: usize,
    shared: usize,
}

impl Callback {
    /// None outside means refuse; Some(None) means no active callback.
    pub(super) unsafe fn capture(
        ctx: usize,
        mask: u64,
        enabled: bool,
        shared_ok: impl FnOnce(usize) -> bool,
    ) -> Option<Option<Self>> {
        unsafe {
            if mask & CALLBACK_BITS == 0 || q(ctx + CALLBACK_AT) == 0 {
                return Some(None);
            }
            let shared = q(ctx + SHARED_WORD);
            if !enabled
                || shared == 0
                || shared % std::mem::align_of::<AtomicU32>() != 0
                || !shared_ok(shared)
            {
                return None;
            }
            Some(Some(Self {
                function: q(ctx + CALLBACK_AT),
                shared,
            }))
        }
    }

    pub(super) unsafe fn invoke(
        self,
        ctx: usize,
        mask: u64,
        call: impl FnOnce(usize, usize, u64, usize),
    ) {
        unsafe {
            // Match the original captured shared-word pointer, even
            // if callback execution changes the context pointer.
            let shared = &*(self.shared as *const AtomicU32);
            shared.fetch_add(CALLBACK_CREDIT, SeqCst);
            call(self.function, ctx, mask, q(ctx + CALLBACK_ARG));
            shared.fetch_sub(CALLBACK_CREDIT, SeqCst);
        }
    }
}

/// Safety: all original context fields must be live and exclusively
/// owned by the calling recording thread. Preflight may only read.
#[cfg(test)]
unsafe fn prepare(
    ctx: usize,
    tail: Tail,
    masks: [u64; 2],
    list_ok: impl FnOnce(usize) -> bool,
    args_ok: impl FnOnce(Tail) -> bool,
) -> Option<Plan> {
    unsafe { prepare_continuation(ctx, tail, masks, false, list_ok, args_ok, |_| false) }
}

/// Read-only admission. The original context's recording thread owns
/// the callback and shared-word pointer throughout this call; the
/// writable probe is not a substitute for that lifetime contract.
unsafe fn prepare_continuation(
    ctx: usize,
    tail: Tail,
    masks: [u64; 2],
    callbacks: bool,
    list_ok: impl FnOnce(usize) -> bool,
    args_ok: impl FnOnce(Tail) -> bool,
    shared_ok: impl FnOnce(usize) -> bool,
) -> Option<Plan> {
    if ctx == 0 || ctx.checked_add(0x32150).is_none() {
        return None;
    }
    unsafe {
        let list = q(ctx + LIST_AT);
        // A lazy initializer can change the list and its ownership.
        // Preserve that entire original path, rather than partially
        // initialize it and then try to replay the wrapper.
        if list == 0 || !list_ok(list) {
            return None;
        }
        let pending = q(ctx + 0x20) as u64;
        let first = q(ctx + 0x12520) as u64 | (pending & masks[0]);
        let second = q(ctx + 0x12528) as u64 | (pending & masks[1]);
        let callback = Callback::capture(ctx, first, callbacks, shared_ok)?;
        if !args_ok(tail) {
            return None;
        }
        Some(Plan {
            ctx,
            list,
            first,
            second,
            tail,
            callback,
        })
    }
}

/// The original helpers still own pipeline and root-state resolution,
/// table allocation, tracker transitions and barrier emission.
/// The shared wrapper preparation, dirty-lane consumption and draw
/// gate are implemented here, once for all six entrypoints.
#[cfg(test)]
unsafe fn execute(
    plan: Plan,
    flush: impl FnMut(bool, usize, u64),
    barrier: impl FnOnce(usize),
    finish: impl FnOnce(usize, Tail),
) {
    unsafe {
        execute_continuation(
            plan,
            |_, _, _, _| unreachable!("callback disabled"),
            flush,
            barrier,
            finish,
        )
    }
}

unsafe fn execute_continuation(
    plan: Plan,
    invoke: impl FnOnce(usize, usize, u64, usize),
    mut flush: impl FnMut(bool, usize, u64),
    barrier: impl FnOnce(usize),
    finish: impl FnOnce(usize, Tail),
) {
    let Plan {
        ctx,
        list,
        first,
        second,
        tail,
        callback,
    } = plan;
    unsafe {
        w(ctx + 0x12520, first as usize);
        w(ctx + 0x12528, second as usize);
        w(ctx + 0x20, 0);
        let current = if let Some(cb) = callback {
            // The original captures the shared pointer before the call
            // and uses that exact word on return, even if the callback
            // changes the context's pointer. No mutex is held here.
            cb.invoke(ctx, first, invoke);
            q(ctx + 0x12520) as u64
        } else {
            first
        };
        if current != 0 {
            let pending = q(ctx + 0x20) as u64;
            w(ctx + 0x20, 0);
            w(ctx + 0x12528, q(ctx + 0x12528) | (pending as usize));
            w(ctx + 0x12520, 0);
            flush(current & GRAPHICS_BITS != 0, ctx, current | pending);
        }
        if first & ROOT_REDIRTY != 0 {
            w(ctx + 0x12528, q(ctx + 0x12528) | ROOT_REDIRTY as usize);
        }
        (ctx.wrapping_add(0x121A4) as *mut u8).write(1);
        barrier(ctx + LIST_CONTEXT);
        if q(ctx + 0x32148) != 0 {
            finish(list, tail);
        }
    }
}

/// The original initializes a missing list before reading its dirty
/// lanes. Never repeat that action through a fallback. When the
/// initializer has published a list, a later original fallback sees
/// that list and continues at exactly the original post-init branch.
unsafe fn initialize_if_missing(ctx: usize, initialize: impl FnOnce(usize)) -> bool {
    unsafe { initialize_if_missing_at(ctx, LIST_AT, LIST_CONTEXT, initialize) }
}

pub(super) unsafe fn initialize_if_missing_at(
    ctx: usize,
    list_at: usize,
    obj_at: usize,
    initialize: impl FnOnce(usize),
) -> bool {
    if ctx == 0
        || ctx
            .checked_add(list_at)
            .and_then(|p| p.checked_add(8))
            .is_none()
        || ctx.checked_add(obj_at).is_none()
    {
        return false;
    }
    unsafe {
        if q(ctx + list_at) == 0 {
            initialize(ctx + obj_at);
            if q(ctx + list_at) == 0 {
                // The original caller has no recoverable null-list path.
                // Do not run its initializer a second time or fake a draw.
                return false;
            }
        }
    }
    true
}

unsafe fn run(entry: &Entry, ctx: usize, tail: Tail) -> bool {
    let image = BASE.load(Relaxed);
    if image == 0 {
        return false;
    }
    unsafe {
        let continuation = CONTINUATION.load(Relaxed);
        if continuation && ctx != 0 && ctx.checked_add(0x32150).is_some() && q(ctx + LIST_AT) == 0 {
            if !initialize_if_missing(ctx, |l| {
                let lazy: extern "win64" fn(usize) = std::mem::transmute(image + LAZY_LIST);
                lazy(l);
            }) {
                // The original lazy path already ran; a second call can
                // duplicate allocator/ring ownership. Fail terminally.
                eprintln!("VIctory: graphics lazy initializer returned without a list");
                std::process::abort();
            }
        }
        let masks = [q(image + MASKS) as u64, q(image + MASKS + 8) as u64];
        let Some(plan) = prepare_continuation(
            ctx,
            tail,
            masks,
            continuation,
            |list| victory_gpu::list::graphics_wrapper_list(list),
            |tail| match tail {
                Tail::Indexed { .. } => true,
                Tail::Object { kind, .. } | Tail::Ring { kind, .. } => arguments(image, tail, true)
                    .is_some_and(|a| {
                        victory_gpu::list::single_graphics_arguments_fit(
                            a.signature,
                            a.resource,
                            a.offset,
                            kind,
                        )
                    }),
            },
            |shared| super::tracker_close::writable(shared, 4),
        ) else {
            entry.fallback.fetch_add(1, Relaxed);
            return false;
        };
        execute_continuation(
            plan,
            |function, ctx, mask, arg| {
                let cb: extern "win64" fn(usize, u64, usize) = std::mem::transmute(function);
                cb(ctx, mask, arg);
            },
            |graphics, ctx, mask| {
                let call: extern "win64" fn(usize, u64) =
                    std::mem::transmute(image + if graphics { FLUSH_GRAPHICS } else { FLUSH_ROOT });
                call(ctx, mask);
            },
            |l| {
                let call: extern "win64" fn(usize) = std::mem::transmute(image + FLUSH_BARRIERS);
                call(l);
            },
            |l, tail| {
                // The recognized layer's list type always keeps its inline
                // limits zero. Read the method and arguments at the
                // original call position, not from a pre-flush snapshot.
                let target = q(q(l) + tail.slot());
                match tail {
                    Tail::Indexed {
                        count,
                        instances,
                        first,
                        base,
                    } => {
                        let call: extern "win64" fn(usize, u32, u32, u32, i32, u32) =
                            std::mem::transmute(target);
                        call(l, count, instances, first, base, 0);
                    }
                    _ => {
                        // No full-wrapper fallback after the dirty-state
                        // flush. Preserve the original final method call.
                        let a =
                            arguments(image, tail, false).expect("preflighted original argument");
                        let call: extern "win64" fn(usize, usize, u32, usize, u64, usize, u64) =
                            std::mem::transmute(target);
                        call(l, a.signature, 1, a.resource, a.offset, 0, 0);
                    }
                }
            },
        );
    }
    entry.done.fetch_add(1, Relaxed);
    true
}
extern "win64" fn direct(ctx: usize, count: u32, instances: u32, first: u32, base: i32) {
    if !unsafe {
        run(
            &DIRECT,
            ctx,
            Tail::Indexed {
                count,
                instances,
                first,
                base,
            },
        )
    } {
        let original: extern "win64" fn(usize, u32, u32, u32, i32) =
            unsafe { std::mem::transmute(DIRECT.site.original()) };
        original(ctx, count, instances, first, base);
    }
}
macro_rules! object_wrapper {
    ($fn:ident,$entry:ident,$kind:expr) => {
        extern "win64" fn $fn(ctx: usize, arg: usize, offset: u32) {
            if !unsafe {
                run(
                    &$entry,
                    ctx,
                    Tail::Object {
                        arg,
                        offset,
                        kind: $kind,
                    },
                )
            } {
                let original: extern "win64" fn(usize, usize, u32) =
                    unsafe { std::mem::transmute($entry.site.original()) };
                original(ctx, arg, offset);
            }
        }
    };
}
macro_rules! ring_wrapper {
    ($fn:ident,$entry:ident,$kind:expr) => {
        extern "win64" fn $fn(ctx: usize, pointer: usize) {
            if !unsafe {
                run(
                    &$entry,
                    ctx,
                    Tail::Ring {
                        pointer,
                        kind: $kind,
                    },
                )
            } {
                let original: extern "win64" fn(usize, usize) =
                    unsafe { std::mem::transmute($entry.site.original()) };
                original(ctx, pointer);
            }
        }
    };
}
object_wrapper!(draw, DRAW, 0);
ring_wrapper!(draw_ring, DRAW_RING, 0);
object_wrapper!(indexed, INDEXED, 1);
ring_wrapper!(indexed_ring, INDEXED_RING, 1);
ring_wrapper!(mesh, MESH, 10);

fn entries() -> [(&'static Entry, usize); 6] {
    [
        (&DIRECT, direct as *const () as usize),
        (&DRAW, draw as *const () as usize),
        (&DRAW_RING, draw_ring as *const () as usize),
        (&INDEXED, indexed as *const () as usize),
        (&INDEXED_RING, indexed_ring as *const () as usize),
        (&MESH, mesh as *const () as usize),
    ]
}
pub(super) fn install(base: usize, size: usize) {
    if base == 0 || base.checked_add(size).is_none() || MESH_SIGNATURE + 8 > size {
        return;
    }
    let check = |(at, n, hash): (usize, usize, u64)| {
        at.checked_add(n).is_some_and(|end| end <= size)
            && super::ring_outer::fingerprint(unsafe {
                std::slice::from_raw_parts((base + at) as *const u8, n)
            }) == hash
    };
    if !entries()
        .iter()
        .any(|(e, _)| Mode::of(e.site.name) == Mode::On)
    {
        return;
    }
    if !SHARED.iter().copied().all(check) {
        eprintln!("VIctory: graphics wrapper helper fingerprint mismatch; original retained");
        return;
    }
    BASE.store(base, Relaxed);
    let continuation = std::env::var_os("VICTORY_GRAPHICS_CONTINUATION").is_some_and(|v| v == "1");
    // This installer runs before any future provenance hook on the
    // lazy entry. The original body is checked, not a guessed helper.
    CONTINUATION.store(
        continuation && check((LAZY_LIST, 0x14d, 0x81d513ea11d61330)),
        Relaxed,
    );
    for (entry, wrapper) in entries() {
        if Mode::of(entry.site.name) != Mode::On {
            continue;
        }
        if !check((entry.site.site.site.rva, entry.length, entry.hash)) {
            eprintln!(
                "VIctory: {} fingerprint mismatch; original retained",
                entry.site.name
            );
            continue;
        }
        let _ = shadow::install_replacement(base, size, &entry.site, wrapper);
    }
}

#[cfg(feature = "diagnostics")]
pub(super) fn summary() -> Option<String> {
    let parts: Vec<_> = entries()
        .into_iter()
        .filter(|(e, _)| e.site.stats.installed.load(Relaxed))
        .map(|(e, _)| {
            format!(
                "{} replaced={} fallback={}",
                e.site.name,
                e.done.load(Relaxed),
                e.fallback.load(Relaxed)
            )
        })
        .collect();
    (!parts.is_empty()).then(|| parts.join("; "))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;
    const DIRECT_TAIL: Tail = Tail::Indexed {
        count: 17,
        instances: 2,
        first: 9,
        base: -4,
    };
    fn fixture() -> (Vec<usize>, usize) {
        let mut memory = vec![0usize; 0x32150 / 8 + 1];
        let ctx = memory.as_mut_ptr() as usize;
        unsafe {
            w(ctx + LIST_AT, 0x1234);
            w(ctx + 0x32148, 0x55);
        }
        (memory, ctx)
    }
    #[test]
    fn graphics37_first_lane_flush_and_original_helper_order() {
        for (dirty, graphics) in [(0x1000u64, false), (0x200u64, true)] {
            let (_mem, ctx) = fixture();
            let log = RefCell::new(Vec::new());
            unsafe {
                w(ctx + 0x20, dirty as usize);
                w(ctx + 0x12528, 0x4000);
                let p =
                    prepare(ctx, DIRECT_TAIL, [u64::MAX, 0], |l| l == 0x1234, |_| true).unwrap();
                assert_eq!((p.first, p.second), (dirty, 0x4000));
                execute(
                    p,
                    |g, c, mask| {
                        assert_eq!((g, c, mask), (graphics, ctx, dirty));
                        assert_eq!(q(ctx + 0x12520), 0);
                        assert_eq!(q(ctx + 0x20), 0);
                        w(ctx + 0x12528, 0x8000);
                        log.borrow_mut().push("flush");
                    },
                    |l| {
                        assert_eq!(l, ctx + LIST_CONTEXT);
                        assert_eq!((ctx.wrapping_add(0x121A4) as *const u8).read(), 1);
                        log.borrow_mut().push("barrier");
                    },
                    |l, t| {
                        assert_eq!((l, t), (0x1234, DIRECT_TAIL));
                        log.borrow_mut().push("draw");
                    },
                );
                assert_eq!(*log.borrow(), ["flush", "barrier", "draw"]);
                assert_eq!(
                    q(ctx + 0x12528),
                    if dirty & ROOT_REDIRTY != 0 {
                        0x8000 | ROOT_REDIRTY as usize
                    } else {
                        0x8000
                    }
                );
            }
        }
    }
    #[test]
    fn graphics37_second_lane_only_does_not_flush_and_pipeline_gate_is_late() {
        let (_mem, ctx) = fixture();
        let calls = RefCell::new(Vec::new());
        unsafe {
            w(ctx + 0x20, 0x400);
            let p = prepare(ctx, DIRECT_TAIL, [0, u64::MAX], |_| true, |_| true).unwrap();
            execute(
                p,
                |_, _, _| panic!("no graphics lane"),
                |_| {
                    assert_eq!(q(ctx + 0x12528), 0x400);
                    w(ctx + 0x32148, 0);
                    calls.borrow_mut().push("barrier");
                },
                |_, _| panic!("pipeline suppressed"),
            );
        }
        assert_eq!(*calls.borrow(), ["barrier"]);
    }
    #[test]
    fn graphics37_refusal_does_not_change_context() {
        let (memory, ctx) = fixture();
        unsafe {
            w(ctx + 0x20, CALLBACK_BITS as usize);
            w(ctx + 0x122C0, 1);
        }
        let before = memory.clone();
        assert!(
            unsafe {
                prepare(
                    ctx,
                    DIRECT_TAIL,
                    [u64::MAX, u64::MAX],
                    |_| true,
                    |_| panic!("callback fallback"),
                )
            }
            .is_none()
        );
        assert_eq!(memory, before);
        unsafe {
            w(ctx + 0x122C0, 0);
        }
        let before = memory.clone();
        assert!(
            unsafe {
                prepare(
                    ctx,
                    DIRECT_TAIL,
                    [u64::MAX, u64::MAX],
                    |_| false,
                    |_| panic!("foreign list"),
                )
            }
            .is_none()
        );
        assert!(
            unsafe { prepare(ctx, DIRECT_TAIL, [u64::MAX, u64::MAX], |_| true, |_| false) }
                .is_none()
        );
        assert_eq!(memory, before);
        unsafe {
            w(ctx + LIST_AT, 0);
        }
        assert!(
            unsafe {
                prepare(
                    ctx,
                    DIRECT_TAIL,
                    [0; 2],
                    |_| panic!("lazy"),
                    |_| panic!("lazy"),
                )
            }
            .is_none()
        );
    }

    #[test]
    fn graphics44_callback_reloads_lane_and_preserves_original_list_and_credit() {
        let (_memory, ctx) = fixture();
        let credit = AtomicU32::new(u32::MAX - 3);
        let other = AtomicU32::new(7);
        let shared = &credit as *const _ as usize;
        let initial = CALLBACK_BITS | ROOT_REDIRTY;
        let log = RefCell::new(Vec::new());
        unsafe {
            w(ctx + SHARED_WORD, shared);
            w(ctx + CALLBACK_AT, 0x123456);
            w(ctx + CALLBACK_ARG, 0x987);
            w(ctx + 0x20, initial as usize);
            w(ctx + 0x12528, 0x80);
            let plan = prepare_continuation(
                ctx,
                DIRECT_TAIL,
                [u64::MAX, 0],
                true,
                |l| l == 0x1234,
                |_| true,
                |p| p == shared,
            )
            .unwrap();
            execute_continuation(
                plan,
                |function, c, mask, arg| {
                    assert_eq!((function, c, mask, arg), (0x123456, ctx, initial, 0x987));
                    assert_eq!(q(ctx + 0x12520), initial as usize);
                    assert_eq!(q(ctx + 0x20), 0);
                    assert_eq!(
                        credit.load(SeqCst),
                        (u32::MAX - 3).wrapping_add(CALLBACK_CREDIT)
                    );
                    // Original callback may replace both dirty lanes,
                    // publish pending bits, and update the context pointers.
                    credit.fetch_add(9, SeqCst);
                    w(ctx + SHARED_WORD, &other as *const _ as usize);
                    w(ctx + LIST_AT, 0x4321);
                    w(ctx + 0x12520, 0x1000);
                    w(ctx + 0x12528, 0x20);
                    w(ctx + 0x20, 0x400);
                    log.borrow_mut().push("callback");
                },
                |graphics, c, mask| {
                    assert_eq!((graphics, c, mask), (false, ctx, 0x1400));
                    assert_eq!(q(ctx + 0x20), 0);
                    assert_eq!(q(ctx + 0x12520), 0);
                    assert_eq!(q(ctx + 0x12528), 0x420);
                    assert_eq!(credit.load(SeqCst), (u32::MAX - 3).wrapping_add(9));
                    assert_eq!(other.load(SeqCst), 7);
                    log.borrow_mut().push("flush");
                },
                |l| {
                    assert_eq!(l, ctx + LIST_CONTEXT);
                    assert_eq!(q(ctx + 0x12528), 0x420 | ROOT_REDIRTY as usize);
                    log.borrow_mut().push("barrier");
                },
                |l, t| {
                    assert_eq!((l, t), (0x1234, DIRECT_TAIL));
                    log.borrow_mut().push("draw");
                },
            );
        }
        assert_eq!(*log.borrow(), ["callback", "flush", "barrier", "draw"]);
    }

    #[test]
    fn graphics44_callback_can_clear_lane_without_consuming_new_pending_word() {
        let (_memory, ctx) = fixture();
        let credit = AtomicU32::new(0x10);
        let log = RefCell::new(Vec::new());
        unsafe {
            w(ctx + SHARED_WORD, &credit as *const _ as usize);
            w(ctx + CALLBACK_AT, 1);
            w(ctx + 0x20, CALLBACK_BITS as usize);
            let p = prepare_continuation(
                ctx,
                DIRECT_TAIL,
                [u64::MAX, 0],
                true,
                |_| true,
                |_| true,
                |_| true,
            )
            .unwrap();
            execute_continuation(
                p,
                |_, _, _, _| {
                    w(ctx + 0x12520, 0);
                    w(ctx + 0x20, 0x200);
                    w(ctx + 0x32148, 0);
                    log.borrow_mut().push("callback");
                },
                |_, _, _| panic!("cleared lane does not flush"),
                |_| {
                    assert_eq!(q(ctx + 0x20), 0x200);
                    assert_eq!(credit.load(SeqCst), 0x10);
                    log.borrow_mut().push("barrier");
                },
                |_, _| panic!("callback suppressed draw"),
            );
        }
        assert_eq!(*log.borrow(), ["callback", "barrier"]);
    }

    #[test]
    fn graphics44_invalid_callback_word_refuses_before_context_writes() {
        let (memory, ctx) = fixture();
        for shared in [0, 1, 0x1000] {
            unsafe {
                w(ctx + SHARED_WORD, shared);
                w(ctx + CALLBACK_AT, 1);
                w(ctx + 0x20, CALLBACK_BITS as usize);
            }
            let before = memory.clone();
            assert!(
                unsafe {
                    prepare_continuation(
                        ctx,
                        DIRECT_TAIL,
                        [u64::MAX, 0],
                        true,
                        |_| true,
                        |_| panic!("invalid callback cannot check arguments"),
                        |_| false,
                    )
                }
                .is_none()
            );
            assert_eq!(memory, before);
        }
    }

    #[test]
    fn graphics44_lazy_runs_once_before_dirty_lane_sampling() {
        let (_memory, ctx) = fixture();
        let calls = std::cell::Cell::new(0);
        unsafe {
            w(ctx + LIST_AT, 0);
            assert!(initialize_if_missing(ctx, |l| {
                assert_eq!(l, ctx + LIST_CONTEXT);
                calls.set(calls.get() + 1);
                w(ctx + LIST_AT, 0x1234);
                w(ctx + 0x20, 0x200);
            }));
            assert!(initialize_if_missing(ctx, |_| panic!(
                "must not initialize existing list"
            )));
            // A fallback after lazy success also sees the published list.
            assert!(
                prepare_continuation(
                    ctx,
                    DIRECT_TAIL,
                    [u64::MAX, 0],
                    true,
                    |_| false,
                    |_| panic!("foreign list"),
                    |_| false
                )
                .is_none()
            );
            let p = prepare_continuation(
                ctx,
                DIRECT_TAIL,
                [u64::MAX, 0],
                true,
                |l| l == 0x1234,
                |_| true,
                |_| false,
            )
            .unwrap();
            assert_eq!(p.first, 0x200);
            assert_eq!(calls.get(), 1);
            w(ctx + LIST_AT, 0);
            assert!(!initialize_if_missing(ctx, |_| calls.set(calls.get() + 1)));
            assert_eq!(calls.get(), 2);
        }
    }
    #[test]
    fn graphics37_exact_indirect_offsets_and_record_bounds() {
        assert_eq!(object_offset(0, 99, 4), Some(4));
        assert_eq!(object_offset(0x40, 16, 4), Some(20));
        assert_eq!(object_offset(0x2000, u32::MAX, 4), None);
        for (k, n) in [(0, 16), (1, 20), (10, 12)] {
            assert_eq!(
                ring_offset(0x1000, 0x1000, 64, 0x1040 - n, k),
                Some((64 - n) as u64)
            );
            assert_eq!(ring_offset(0x1000, 0x1000, 64, 0x1044 - n, k), None);
            assert_eq!(ring_offset(0x1000, 0x2000, 64, 0x1000, k), None);
            assert_eq!(ring_offset(0x1000, 0x1000, 64, 0x1001, k), None);
        }
        assert_eq!(ring_offset(0x1000, 0x1000, 64, 0x1000, 0x69), None);
    }
    #[test]
    fn graphics37_entry_trampolines_are_instruction_aligned() {
        for (e, _) in entries() {
            let s = &e.site.site;
            let plan =
                super::super::tramp::plan(s, s.site.expected, 0x10000, 0x20000, 0x21000, 0x30000)
                    .unwrap();
            assert_eq!(plan.patch.len(), 5);
            assert!(plan.stub.len() >= 20);
        }
    }
}
