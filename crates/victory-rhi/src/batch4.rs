//! Opt-in native backing for the title's default-memory buffer allocations.
//!
//! The retail allocator's `0x2474690` dispatcher sends memory classes 2/3
//! through `0x24746D0(size, alignment)`. Replacing only that branch leaves
//! upload/write-combined classes on their original allocator. The matching
//! free entry is `0x1086B0(memory_class, pointer)`: a pointer we own is
//! released from our registry; every other pointer follows the original
//! allocator's ring and heap-free logic.

use super::{
    Mode, Site, shadow,
    tramp::{Jump, ShadowSite},
};
#[cfg(test)]
use super::tramp;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::Relaxed};

const REMAP_CPU: usize = 0x9E1_DAC0;
const REMAP_SIZE: usize = 0x9E1_DAC8;
const REMAP_GPU: usize = 0x9E1_DAD0;

static IMAGE_BASE: AtomicUsize = AtomicUsize::new(0);
static INSTALLED: AtomicBool = AtomicBool::new(false);
static ALLOC_CALLS: AtomicU64 = AtomicU64::new(0);
static ALLOC_REPLACED: AtomicU64 = AtomicU64::new(0);
static ALLOC_FALLBACK: AtomicU64 = AtomicU64::new(0);
static FREE_CALLS: AtomicU64 = AtomicU64::new(0);
static FREE_HANDLED: AtomicU64 = AtomicU64::new(0);
static FREE_FALLBACK: AtomicU64 = AtomicU64::new(0);
static FREE_INVALID: AtomicU64 = AtomicU64::new(0);

// The exact original initializer returns 0/1 in EAX. Its failed device
// creation calls the original free entry for owned memory. Retain our own
// exact ticket until that return so even an incomplete failure cleanup is
// idempotent and cannot free a subsequent allocation at the same address.
static CONSTRUCTOR: shadow::Shadow = shadow::Shadow::new(
    "NATIVE_TITLE_CONSTRUCTOR",
    ShadowSite {
        site: Site {
            name: "NATIVE_TITLE_CONSTRUCTOR",
            rva: 0x6DC20,
            expected: &[0x41, 0x57, 0x41, 0x56, 0x56, 0x57, 0x55, 0x53, 0x48, 0x81, 0xEC, 0x98, 0x00, 0x00, 0x00],
        },
        insns: &[&[0x41, 0x57], &[0x41, 0x56], &[0x56]],
        jump: Jump::Near5,
    },
);

// The original release/free/descriptor-return sequence. Preserve every
// original operation, but hold its exact resource owner across Release.
static DESTRUCTOR: shadow::Shadow = shadow::Shadow::new(
    "NATIVE_TITLE_DESTRUCTOR",
    ShadowSite {
        site: Site {
            name: "NATIVE_TITLE_DESTRUCTOR",
            rva: 0x4FAFE10,
            expected: &[0x56, 0x48, 0x83, 0xEC, 0x20, 0x48, 0x89, 0xCE, 0x48, 0x8B, 0x09, 0xE8, 0x40, 0x88, 0x15, 0xFB],
        },
        insns: &[&[0x56], &[0x48, 0x83, 0xEC, 0x20]],
        jump: Jump::Near5,
    },
);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ConstructorRequest {
    raw_size: usize,
    width: u64,
    alignment_class: u32,
    memory_class: u32,
    primary_out: usize,
}

// 0x55AC2B0 returns true either for the indexed global-table branch,
// or for these flags. Restrict admission to the latter, which proves
// true independent of the mutable global-table bound. Exclude CBV
// creation (including the raw descriptor fallback) until it is proven.
fn constructor_request(stride: u32, count: u16, usage: u16, flags: u8,
    supplied: usize, initial_bytes: u64) -> Option<ConstructorRequest> {
    let alignment_class = u32::from((flags >> 3) & 3);
    let memory_class = u32::from(flags & 3);
    if supplied != 0 || usage & 4 != 0 || !matches!(memory_class, 2 | 3)
        || !matches!(alignment_class, 1 | 2)
        || !(usage == 0x100 || usage & 0x200 != 0) {
        return None;
    }
    let raw = stride.checked_mul(u32::from(count & 0xfff))?;
    if raw == 0 { return None; }
    let width = if usage & 3 != 0 { raw.checked_add(15)? & !15 } else { raw };
    let (allocation, _) = adjusted_request(alignment_class, raw as usize, 16)?;
    if width as usize > allocation || initial_bytes > allocation as u64 { return None; }
    Some(ConstructorRequest { raw_size: raw as usize, width: u64::from(width), alignment_class, memory_class, primary_out: 0 })
}

fn original_request(buffer: usize, init: usize) -> Option<ConstructorRequest> {
    if buffer == 0 { return None; }
    // SAFETY: the byte-checked original initializer reads these same
    // fields before allocating; the caller supplies the same live objects.
    unsafe {
        let stride = ((buffer + 8) as *const u32).read_unaligned();
        let count = ((buffer + 0xc) as *const u16).read_unaligned();
        let usage = ((buffer + 0xe) as *const u16).read_unaligned();
        let flags = ((buffer + 0x10) as *const u8).read();
        let (supplied, initial_bytes) = if init == 0 { (0, 0) } else {
            let supplied = ((init + 0x10) as *const usize).read_unaligned();
            let bytes = if (init as *const usize).read_unaligned() == 0 { 0 }
                else { ((init + 8) as *const u64).read_unaligned() };
            (supplied, bytes)
        };
        let mut request = constructor_request(stride, count, usage, flags, supplied, initial_bytes)?;
        request.primary_out = buffer.checked_add(0x20)?;
        Some(request)
    }
}

type Construction = victory_gpu::resource::NativeTitleConstruction;
type Destruction = victory_gpu::resource::NativeTitleDestruction;
thread_local! {
    static CONSTRUCTION: std::cell::RefCell<Option<Option<Construction>>> =
        const { std::cell::RefCell::new(None) };
    static REQUEST: std::cell::Cell<Option<ConstructorRequest>> =
        const { std::cell::Cell::new(None) };
    static DESTRUCTION: std::cell::RefCell<Option<Option<Destruction>>> =
        const { std::cell::RefCell::new(None) };
}

struct RequestScope<'a>(&'a std::cell::Cell<Option<ConstructorRequest>>, Option<ConstructorRequest>);
impl Drop for RequestScope<'_> {
    fn drop(&mut self) { self.0.set(self.1); }
}

struct ConstructorScope<'a, T> {
    slot: &'a std::cell::RefCell<Option<Option<T>>>,
    previous: Option<Option<T>>,
}

impl<'a, T> ConstructorScope<'a, T> {
    fn new(slot: &'a std::cell::RefCell<Option<Option<T>>>) -> Self {
        Self { slot, previous: slot.replace(Some(None)) }
    }

    fn complete(self, success: bool, commit: impl FnOnce(T)) {
        let pending = self.slot.borrow_mut().as_mut().and_then(Option::take);
        if let Some(ticket) = pending {
            if success { commit(ticket); } else { drop(ticket); }
        }
    }
}

impl<T> Drop for ConstructorScope<'_, T> {
    fn drop(&mut self) {
        let pending = self.slot.replace(self.previous.take());
        drop(pending);
    }
}

extern "win64" fn construct(buffer: usize, init: usize) -> u32 {
    let original: extern "win64" fn(usize, usize) -> u32 =
        unsafe { std::mem::transmute(CONSTRUCTOR.original()) };
    REQUEST.with(|request| CONSTRUCTION.with(|slot| {
        let requested = original_request(buffer, init);
        let _request = RequestScope(request, request.replace(requested));
        let scope = ConstructorScope::new(slot);
        let result = original(buffer, init);
        scope.complete(result != 0, |ticket| {
            // SAFETY: the successful original constructor wrote these
            // exact fields before returning. Only a native ticket gets here.
            let (cpu, resource) = unsafe {
                (((buffer + 0x18) as *const usize).read_unaligned(),
                 ((buffer + 0x20) as *const usize).read_unaligned())
            };
            if !ticket.commit(cpu, resource, requested.expect("native request").width) {
                // A violated original contract is not a successful native
                // construction. Do not return a stale pointer to the title.
                eprintln!("VIctory: native constructor did not publish its exact resource");
                std::process::abort();
            }
        });
        result
    }))
}

extern "win64" fn destruct(record: usize) {
    let original: extern "win64" fn(usize) =
        unsafe { std::mem::transmute(DESTRUCTOR.original()) };
    // SAFETY: the original destructor immediately reads both fields.
    let lease = if record == 0 { None } else {
        let (resource, pointer, memory_class) = unsafe {
            ((record as *const usize).read_unaligned(),
             ((record + 0x18) as *const usize).read_unaligned(),
             u32::from(((record + 0x10) as *const u8).read()))
        };
        victory_gpu::resource::native_title_destruction(resource, pointer, memory_class)
    };
    DESTRUCTION.with(|slot| {
        let scope = ConstructorScope::new(slot);
        *slot.borrow_mut() = Some(lease);
        original(record);
        drop(scope);
    });
}

static ALLOC: shadow::Shadow = shadow::Shadow::new(
    "NATIVE_TITLE_ALLOC",
    ShadowSite {
        site: Site {
            name: "NATIVE_TITLE_ALLOC",
            rva: 0x247_4690,
            expected: &[
                0x4D, 0x85, 0xC0, 0x74, 0x2D, 0xF6, 0xC1, 0x01, 0x74, 0x18, 0x49, 0x83, 0xC0, 0x7F,
                0xB8, 0x80, 0x00, 0x00, 0x00, 0x49, 0x83, 0xE0, 0x80, 0x49, 0x81, 0xF9, 0x81, 0x00,
                0x00, 0x00, 0x4C, 0x0F, 0x42, 0xC8,
            ],
        },
        // `test r8,r8; je return-null`: the short branch is relocated into
        // the trampoline. The wrapper receives the caller return address.
        insns: &[&[0x4D, 0x85, 0xC0], &[0x74, 0x2D]],
        jump: Jump::Near5,
    },
);

static FREE: shadow::Shadow = shadow::Shadow::new(
    "NATIVE_TITLE_FREE",
    ShadowSite {
        site: Site {
            name: "NATIVE_TITLE_FREE",
            rva: 0x108_6B0,
            expected: &[
                0x56, 0x53, 0x48, 0x83, 0xEC, 0x28, 0x89, 0xCB, 0x48, 0x89, 0xD1, 0x48, 0x89, 0xD6,
                0xE8, 0xBD, 0xA7, 0x36, 0x02, 0x84, 0xC0, 0x74, 0x07, 0x48, 0x83, 0xC4, 0x28, 0x5B,
                0x5E, 0xC3, 0x48, 0x89, 0xF1, 0x80, 0xFB, 0x01, 0x77, 0x0B,
            ],
        },
        insns: &[&[0x56], &[0x53], &[0x48, 0x83, 0xEC, 0x28]],
        jump: Jump::Near5,
    },
);

fn read_u64(rva: usize) -> u64 {
    let at = IMAGE_BASE.load(Relaxed).wrapping_add(rva);
    if at == rva {
        return 0;
    }
    // SAFETY: these fixed globals are inside the checked retail image. They
    // are sampled when the allocation is made, after title initialization.
    unsafe { (at as *const u64).read_unaligned() }
}

fn native_or_original(native: Option<usize>, original: impl FnOnce() -> usize) -> usize {
    native.unwrap_or_else(original)
}

fn is_buffer_allocator_call(base: usize, caller: usize) -> bool {
    base != 0 && base.checked_add(0x6DC_E7) == Some(caller)
}

fn should_native_buffer_call(base: usize, caller: usize, memory_class: u32, size: usize) -> bool {
    is_buffer_allocator_call(base, caller) && matches!(memory_class, 2 | 3) && size != 0
}

fn adjusted_request(alignment_class: u32, size: usize, alignment: usize) -> Option<(usize, usize)> {
    if alignment_class > 3 { return None; }
    if alignment_class & 1 == 0 {
        Some((size, alignment))
    } else {
        Some((size.checked_add(127)? & !127, alignment.max(128)))
    }
}

extern "win64" fn allocate_dispatch(
    alignment_class: u32,
    memory_class: u32,
    raw_size: usize,
    raw_alignment: usize,
    caller: usize,
) -> usize {
    ALLOC_CALLS.fetch_add(1, Relaxed);
    let original: extern "win64" fn(u32, u32, usize, usize) -> usize =
        unsafe { std::mem::transmute(ALLOC.original()) };
    // 0x2474690 is shared by the buffer constructor and two texture paths.
    // Only 0x6DC20's exact callsite is replaced; texture swizzle allocations
    // must keep using the title allocator even if their alignment is small.
    let base = IMAGE_BASE.load(Relaxed);
    if !should_native_buffer_call(base, caller, memory_class, raw_size)
        || !CONSTRUCTION.with(|slot| slot.borrow().as_ref().is_some_and(Option::is_none))
        || !REQUEST.with(|request| request.get().is_some_and(|r|
            r.raw_size == raw_size && r.alignment_class == alignment_class
            && r.memory_class == memory_class && raw_alignment == 16))
    {
        ALLOC_FALLBACK.fetch_add(1, Relaxed);
        return original(alignment_class, memory_class, raw_size, raw_alignment);
    }
    let Some((size, alignment)) = adjusted_request(alignment_class, raw_size, raw_alignment) else {
        ALLOC_FALLBACK.fetch_add(1, Relaxed);
        return original(alignment_class, memory_class, raw_size, raw_alignment);
    };
    let request = REQUEST.with(|request| request.get()).expect("checked constructor request");
    let native = victory_gpu::resource::allocate_native_title_buffer(
        size as u64,
        alignment as u64,
        read_u64(REMAP_CPU),
        read_u64(REMAP_SIZE),
        read_u64(REMAP_GPU),
        request.memory_class,
        request.primary_out,
        request.width,
    ).and_then(|ticket| CONSTRUCTION.with(|slot| {
        let mut slot = slot.borrow_mut();
        let pending = slot.as_mut()?;
        if pending.is_some() { return None; }
        let pointer = ticket.pointer();
        *pending = Some(ticket);
        Some(pointer)
    }));
    let pointer = native_or_original(native, || {
        original(alignment_class, memory_class, raw_size, raw_alignment)
    });
    if native.is_some() {
        ALLOC_REPLACED.fetch_add(1, Relaxed);
    } else {
        ALLOC_FALLBACK.fetch_add(1, Relaxed);
    }
    pointer
}

// The allocator is reached by a tail jump from 0x2474690. Capture the
// original callsite return address before Rust's ABI prologue, then forward
// all four original arguments plus that address to the checked helper.
#[unsafe(naked)]
unsafe extern "win64" fn allocate(
    _alignment_class: u32,
    _memory_class: u32,
    _size: usize,
    _alignment: usize,
) -> usize {
    core::arch::naked_asm!(
        "mov r10, qword ptr [rsp]",
        "sub rsp, 40",
        "mov qword ptr [rsp + 32], r10",
        "call {helper}",
        "add rsp, 40",
        "ret",
        helper = sym allocate_dispatch,
    )
}

extern "win64" fn release_dispatch(memory_class: u32, pointer: usize, caller: usize) {
    FREE_CALLS.fetch_add(1, Relaxed);
    let original: extern "win64" fn(u32, usize) = unsafe { std::mem::transmute(FREE.original()) };
    use victory_gpu::resource::NativeTitleFree;
    // The only proven native free callers are the original constructor's
    // failure branch and the original buffer retirement record. Texture
    // creation failure, texture retirement and unrelated raw callers must
    // not retire a native allocation on address equality alone.
    let lease = match free_site(IMAGE_BASE.load(Relaxed), caller) {
        FreeSite::Destructor => DESTRUCTION.with(|slot| slot.borrow().as_ref().and_then(|lease| lease.clone())),
        FreeSite::ConstructorFailure => CONSTRUCTION.with(|slot| slot.borrow().as_ref()
            .and_then(|ticket| ticket.as_ref()).and_then(Construction::failure_lease)),
        FreeSite::Other => None,
    };
    let route = match lease {
        Some(lease) => lease.release(memory_class, pointer),
        None => victory_gpu::resource::native_title_unowned_destruction(memory_class, pointer),
    };
    match native_free_or_original(
        route,
        || original(memory_class, pointer),
    ) {
        NativeTitleFree::Released => { FREE_HANDLED.fetch_add(1, Relaxed); }
        NativeTitleFree::Original => {
            FREE_FALLBACK.fetch_add(1, Relaxed);
        }
        NativeTitleFree::InvalidNative => {
            // Interior/retired native addresses cannot enter the original
            // heap free routine. Do not consume a live owner on a bad class.
            FREE_INVALID.fetch_add(1, Relaxed);
            eprintln!("VIctory: rejected invalid native title free class {memory_class}, pointer {pointer:#x}");
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FreeSite { Destructor, ConstructorFailure, Other }

fn free_site(base: usize, caller: usize) -> FreeSite {
    if base == 0 { return FreeSite::Other; }
    match caller.checked_sub(base) {
        Some(0x4FAFE40) => FreeSite::Destructor,
        Some(0x6DE1F) => FreeSite::ConstructorFailure,
        _ => FreeSite::Other,
    }
}

#[unsafe(naked)]
unsafe extern "win64" fn release(_memory_class: u32, _pointer: usize) {
    core::arch::naked_asm!(
        "mov r8, qword ptr [rsp]",
        "jmp {helper}",
        helper = sym release_dispatch,
    )
}

fn native_free_or_original(route: victory_gpu::resource::NativeTitleFree, original: impl FnOnce()) -> victory_gpu::resource::NativeTitleFree {
    if route == victory_gpu::resource::NativeTitleFree::Original {
        original();
    }
    route
}

/// Install free and constructor first so an allocation can never succeed
/// without its matching native release and failed-construction cleanup.
pub(super) fn install(base: usize, size: usize) {
    if Mode::of("NATIVE_TITLE_BUFFER") != Mode::On {
        return;
    }
    if !victory_gpu::resource::native_title_admission_ready() {
        eprintln!("VIctory: native title allocator remains disabled: consumer contract incomplete");
        return;
    }
    // The documented remap globals are read only after this image-bound
    // check. An unsupported image leaves both original entrypoints alone.
    if base == 0 || size < REMAP_GPU + size_of::<u64>() || base.checked_add(size).is_none() {
        return;
    }
    IMAGE_BASE.store(base, Relaxed);
    if let Err(error) =
        shadow::install_replacement(base, size, &FREE, release as *const () as usize)
    {
        eprintln!("VIctory: native title buffer free hook not installed: {error}");
        return;
    }
    if let Err(error) =
        shadow::install_replacement(base, size, &CONSTRUCTOR, construct as *const () as usize)
    {
        eprintln!("VIctory: native title buffer constructor not installed: {error}");
        return;
    }
    if let Err(error) =
        shadow::install_replacement(base, size, &DESTRUCTOR, destruct as *const () as usize)
    {
        eprintln!("VIctory: native title buffer destructor not installed: {error}");
        return;
    }
    if let Err(error) =
        shadow::install_replacement(base, size, &ALLOC, allocate as *const () as usize)
    {
        eprintln!("VIctory: native title buffer allocator not installed: {error}");
        return;
    }
    INSTALLED.store(true, Relaxed);
    eprintln!(
        "VIctory: VICTORY_HOOK_NATIVE_TITLE_BUFFER=1 (default-memory title buffers use native mapped backing)"
    );
}

pub(super) fn summary() -> Option<String> {
    INSTALLED.load(Relaxed).then(|| {
        format!(
            "native title buffers: {} allocations ({} native, {} original fallback), {} frees ({} native, {} original fallback, {} invalid native)",
            ALLOC_CALLS.load(Relaxed),
            ALLOC_REPLACED.load(Relaxed),
            ALLOC_FALLBACK.load(Relaxed),
            FREE_CALLS.load(Relaxed),
            FREE_HANDLED.load(Relaxed),
            FREE_FALLBACK.load(Relaxed),
            FREE_INVALID.load(Relaxed),
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn native_free_callsite_requires_exact_supported_record() {
        let base = 0x140000000;
        assert_eq!(free_site(base, base + 0x4FAFE40), FreeSite::Destructor);
        assert_eq!(free_site(base, base + 0x6DE1F), FreeSite::ConstructorFailure);
        // Texture initializer failure; tail-jump texture release helper
        // inherits its caller's return address, not the jump location.
        for other in [0x193E310, 0x4FB04C1, 0x2484916, 0x248B6D4, 0x4FAFE3F, 0x6DE20] {
            assert_eq!(free_site(base, base + other), FreeSite::Other);
        }
        assert_eq!(free_site(0, 0x6DE1F), FreeSite::Other);
    }

    #[test]
    fn constructor_admission_proves_resource_branch_and_copy_extent() {
        let request = constructor_request(17, 1, 0x201, 0x0a, 0, 128).unwrap();
        assert_eq!(request.raw_size, 17);
        assert_eq!(request.width, 32);
        assert!(constructor_request(17, 1, 0x201, 0x12, 0, 0).is_none());
        assert!(constructor_request(16, 1, 0x100, 0x12, 0, 16).is_some());
        for (usage, flags, supplied, bytes) in [
            (0x204, 0x0a, 0, 0), (0, 0x0a, 0, 0),
            (0x200, 0x02, 0, 0), (0x200, 0x09, 0, 0),
            (0x200, 0x0a, 1, 0), (0x200, 0x0a, 0, 129),
        ] {
            assert!(constructor_request(17, 1, usage, flags, supplied, bytes).is_none());
        }
        assert!(constructor_request(u32::MAX, 2, 0x200, 0x0a, 0, 0).is_none());
    }

    #[test]
    fn destructor_hook_moves_exact_prologue() {
        assert_eq!(tramp::moved_bytes(&DESTRUCTOR.site).unwrap(), [0x56, 0x48, 0x83, 0xEC, 0x20]);
        let plan = tramp::plan(&DESTRUCTOR.site, DESTRUCTOR.site.site.expected, 0x1000, 0x2000, 0x3000, 0x4000).unwrap();
        assert_eq!(plan.patch[0], 0xE9);
    }

    #[test]
    fn constructor_scope_rolls_back_only_failed_nested_generation() {
        use std::cell::{Cell, RefCell};
        struct Ticket<'a>(&'a Cell<u32>, u32);
        impl Drop for Ticket<'_> {
            fn drop(&mut self) { self.0.set(self.0.get() | self.1); }
        }
        let dropped = Cell::new(0);
        let committed = Cell::new(0);
        let slot = RefCell::new(None);
        let outer = ConstructorScope::new(&slot);
        *slot.borrow_mut() = Some(Some(Ticket(&dropped, 1)));
        {
            let inner = ConstructorScope::new(&slot);
            *slot.borrow_mut() = Some(Some(Ticket(&dropped, 2)));
            inner.complete(false, |_| panic!("failed constructor committed"));
        }
        assert_eq!(dropped.get(), 2);
        outer.complete(true, |ticket| {
            committed.set(ticket.1);
            std::mem::forget(ticket);
        });
        assert_eq!(committed.get(), 1);
        assert_eq!(dropped.get(), 2);
        assert!(slot.borrow().is_none());
    }

    #[test]
    fn constructor_hook_moves_exact_prologue() {
        assert_eq!(tramp::moved_bytes(&CONSTRUCTOR.site).unwrap(), [0x41, 0x57, 0x41, 0x56, 0x56]);
        let plan = tramp::plan(&CONSTRUCTOR.site, CONSTRUCTOR.site.site.expected, 0x1000, 0x2000, 0x3000, 0x4000).unwrap();
        assert_eq!(plan.patch[0], 0xE9);
    }

    #[test]
    fn allocator_hook_matches_the_high_memory_class_branch() {
        assert_eq!(
            tramp::moved_bytes(&ALLOC.site).unwrap(),
            [0x4D, 0x85, 0xC0, 0x74, 0x2D]
        );
        let plan = tramp::plan(
            &ALLOC.site,
            ALLOC.site.site.expected,
            0x1000,
            0x2000,
            0x3000,
            0x4000,
        )
        .unwrap();
        assert_eq!(plan.patch[0], 0xE9);
        assert!(plan.island.is_some());
        let base = 0x14000_0000;
        assert!(should_native_buffer_call(base, base + 0x6DC_E7, 2, 4096));
        assert!(should_native_buffer_call(base, base + 0x6DC_E7, 3, 4096));
        assert!(!should_native_buffer_call(base, base + 0x6DC_E7, 1, 4096));
        assert!(!should_native_buffer_call(base, base + 0x6DC_E7, 6, 4096));
        assert!(!is_buffer_allocator_call(usize::MAX, 0x6DC_E6));
        assert!(!should_native_buffer_call(base, base + 0x6DC_E7, 2, 0));
        assert!(!should_native_buffer_call(base, base + 0x193D_F3C, 2, 4096));
        assert!(!should_native_buffer_call(base, base + 0x193E_248, 2, 4096));
        assert_eq!(adjusted_request(0, 4097, 16), Some((4097, 16)));
        assert_eq!(adjusted_request(1, 4097, 16), Some((4224, 128)));
        assert_eq!(adjusted_request(1, usize::MAX, 16), None);
        assert_eq!(adjusted_request(4, 4096, 128), None);
    }

    #[test]
    fn free_hook_preserves_the_original_for_unknown_allocations() {
        assert_eq!(
            tramp::moved_bytes(&FREE.site).unwrap(),
            [0x56, 0x53, 0x48, 0x83, 0xEC, 0x28]
        );
        let plan = tramp::plan(
            &FREE.site,
            FREE.site.site.expected,
            0x5000,
            0x6000,
            0x7000,
            0x8000,
        )
        .unwrap();
        assert_eq!(plan.patch[0], 0xE9);
        assert!(plan.island.is_some());
        let mut original_calls = 0;
        use victory_gpu::resource::NativeTitleFree::*;
        assert_eq!(native_free_or_original(Released, || original_calls += 1), Released);
        assert_eq!(native_free_or_original(InvalidNative, || original_calls += 1), InvalidNative);
        assert_eq!(original_calls, 0);
        assert_eq!(native_free_or_original(Original, || original_calls += 1), Original);
        assert_eq!(original_calls, 1);
    }
}
