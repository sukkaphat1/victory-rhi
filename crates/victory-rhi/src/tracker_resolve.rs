//! The two original close-thread resolver chain traversals.
//! The enclosing packet dispatcher retains its ownership, credit protocol,
//! recursion, enqueue and resource retirement responsibilities.
use super::{
    Mode, Site, StaticTlsInfo,
    ring_outer::fingerprint,
    shadow::{self, Shadow},
    tracker_close::{read, writable},
    tramp::{Jump, ShadowSite},
};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

const A_RVA: usize = 0x2474f80;
const B_RVA: usize = 0x4da9930;
const RESOLVE_NODE: usize = 0x4e3b090;
const FINISH_FIXUP: usize = 0x4e9e100;
const PUBLISH_NODE: usize = 0x4da9960;
const DEFAULT_CONTEXT: usize = 0x75defe8;
const FIXUP_PENDING: usize = 0x75deff0;
const TLS_CONTEXT: usize = 0x12a8;
const TLS_INDEX_RVA: u32 = 0x6e08b2c;
const MAX_CHAIN: usize = 65536;
const TLS_LOAD: [u8; 9] = [0x65, 0x48, 0x8b, 0x04, 0x25, 0x58, 0, 0, 0];
static BASE: AtomicUsize = AtomicUsize::new(0);
static TLS_INDEX: AtomicUsize = AtomicUsize::new(usize::MAX);

static A: Shadow = Shadow::new("TRACK_RESOLVE_A", ShadowSite {
    site: Site {
        name: "TRACK_RESOLVE_A", rva: A_RVA,
        expected: &[0x41,0x56,0x56,0x57,0x53,0x48,0x83,0xec,0x28,0x48,0x85,0xc9],
    },
    insns: &[&[0x41,0x56], &[0x56], &[0x57], &[0x53]],
    jump: Jump::Near5,
});
static B: Shadow = Shadow::new("TRACK_RESOLVE_B", ShadowSite {
    site: Site {
        name: "TRACK_RESOLVE_B", rva: B_RVA,
        expected: &[0x56,0x48,0x83,0xec,0x20,0x48,0x85,0xc9,0x74,0x16,0x48,0x89],
    },
    insns: &[&[0x56], &[0x48,0x83,0xec,0x20]],
    jump: Jump::Near5,
});

// The loader rewrites both RAX TLS loads into calls to the per-register
// thunk. Verify the exact redirected instruction and thunk (including the
// actual OS TLS index) before restoring the original bytes for fingerprinting.
pub(super) fn normalize_load(code: &mut [u8], address: usize, index: u32,
                  probe: impl FnOnce(usize) -> Option<[u8; 17]>) -> bool {
    if index == 0 { return code == TLS_LOAD; }
    if code.len() != 9 || code[0] != 0xe8 || code[5..] != [0x0f,0x1f,0x40,0] {
        return false;
    }
    let rel = i32::from_le_bytes(code[1..5].try_into().unwrap());
    let Some(target) = address.checked_add(5).and_then(|p| p.checked_add_signed(rel as isize)) else {
        return false;
    };
    let Some(disp) = index.checked_mul(8) else { return false; };
    let mut expected = [0u8; 17];
    expected[..9].copy_from_slice(&TLS_LOAD);
    expected[9..12].copy_from_slice(&[0x48,0x8d,0x80]);
    expected[12..16].copy_from_slice(&disp.to_le_bytes());
    expected[16] = 0xc3;
    if probe(target) != Some(expected) { return false; }
    code.copy_from_slice(&TLS_LOAD);
    true
}

fn a_fingerprint(mut code: [u8; 0x81], address: usize, index: u32,
                 probe: impl Fn(usize) -> Option<[u8; 17]>) -> bool {
    for offset in [0x0e, 0x4c] {
        let Some(at) = address.checked_add(offset) else { return false; };
        if !normalize_load(&mut code[offset..offset+9], at, index, &probe) {
            return false;
        }
    }
    fingerprint(&code) == 0x3a45bad2d4ebb911
}

fn supported_chain(mut node: usize, next: impl Fn(usize) -> Option<usize>) -> bool {
    // Bounded read-only preflight. No callbacks or writes on a rejected
    // chain. In particular, cycles cannot turn preflight into an infinite loop.
    for _ in 0..MAX_CHAIN {
        if node == 0 { return true; }
        let Some(n) = next(node) else { return false; };
        node = n;
    }
    node == 0
}

fn walk(mut node: usize, mut visit: impl FnMut(usize), next: impl Fn(usize) -> usize) {
    while node != 0 {
        visit(node);
        // Original traversal reads the next link AFTER the child call.
        node = next(node);
    }
}

unsafe fn with_tls_context(slot: *mut usize, context: usize, f: impl FnOnce()) {
    // The original helpers access this same thread-local cell, so an
    // exclusive Rust reference must not remain alive across their calls.
    let old = unsafe { slot.read_unaligned() };
    unsafe { slot.write_unaligned(context) };
    f();
    unsafe { slot.write_unaligned(old) };
}

fn tls_slot() -> Option<usize> {
    let index = TLS_INDEX.load(Relaxed);
    let array: usize;
    #[cfg(target_arch = "x86_64")]
    unsafe { std::arch::asm!("mov {}, gs:[0x58]", out(reg) array, options(nostack, readonly, preserves_flags)) };
    #[cfg(not(target_arch = "x86_64"))]
    let array = 0usize;
    if array == 0 { return None; }
    let block = read::<usize>(array.checked_add(index.checked_mul(8)?)?)?;
    if block == 0 { return None; }
    let slot = block.checked_add(TLS_CONTEXT)?;
    (writable(slot, 8) && read::<usize>(slot).is_some()).then_some(slot)
}

type Child = extern "win64" fn(usize);
fn original(site: &Shadow, node: usize) {
    let f: Child = unsafe { std::mem::transmute(site.original()) };
    f(node);
}
fn child(base: usize, rva: usize) -> Child {
    unsafe { std::mem::transmute(base + rva) }
}
fn next(node: usize) -> usize {
    // Original caller owns the live chain throughout resolution. The
    // preflight is not a new lifetime guarantee and never frees a node.
    unsafe { (node as *const usize).read_unaligned() }
}

extern "win64" fn resolve_a(head: usize) {
    let base = BASE.load(Relaxed);
    let stats = &A.stats;
    stats.calls.fetch_add(1, Relaxed);
    if head == 0 {
        match read::<u8>(base + FIXUP_PENDING) {
            Some(1) => {},
            Some(_) => { stats.matches.fetch_add(1, Relaxed); return; },
            None => { stats.skip(); original(&A, head); return; },
        }
    }
    let Some(context) = read::<usize>(base + DEFAULT_CONTEXT).filter(|&x| x != 0) else {
        stats.skip(); original(&A, head); return;
    };
    let Some(slot) = tls_slot().filter(|_| supported_chain(head, read::<usize>)) else {
        stats.skip(); original(&A, head); return;
    };
    let resolve = child(base, RESOLVE_NODE);
    let finish = child(base, FINISH_FIXUP);
    // No fallback after mutation: fix-up close can recursively enqueue
    // packets. Retain its original callback and caller-owned ordering.
    unsafe {
        with_tls_context(slot as *mut usize, context, || {
            walk(head, |node| resolve(node), next);
            finish(context);
        });
    }
    stats.matches.fetch_add(1, Relaxed);
}

extern "win64" fn resolve_b(head: usize) {
    B.stats.calls.fetch_add(1, Relaxed);
    if !supported_chain(head, read::<usize>) {
        B.stats.skip(); original(&B, head); return;
    }
    let publish = child(BASE.load(Relaxed), PUBLISH_NODE);
    walk(head, |node| publish(node), next);
    B.stats.matches.fetch_add(1, Relaxed);
}

pub(super) fn install(base: usize, size: usize, tls: Option<StaticTlsInfo>) {
    if base == 0 || base.checked_add(size).is_none() || size <= FIXUP_PENDING {
        return;
    }
    BASE.store(base, Relaxed);
    if Mode::of(A.name) == Mode::On {
        if let Some(t) = tls.filter(|t| t.index_rva == TLS_INDEX_RVA && t.block_size >= TLS_CONTEXT + 8) {
            if read::<[u8; 0x81]>(base + A_RVA).is_some_and(|code|
                a_fingerprint(code, base + A_RVA, t.index, read::<[u8; 17]>)) {
                TLS_INDEX.store(t.index as usize, Relaxed);
                let _ = shadow::install_replacement(base, size, &A, resolve_a as *const () as usize);
            } else { eprintln!("VIctory: TRACK_RESOLVE_A fingerprint mismatch; original retained"); }
        } else { eprintln!("VIctory: TRACK_RESOLVE_A TLS metadata unavailable; original retained"); }
    }
    if Mode::of(B.name) == Mode::On {
        if read::<[u8; 0x26]>(base + B_RVA).is_some_and(|code| fingerprint(&code) == 0x1c1ff5ff23e45b9a) {
            let _ = shadow::install_replacement(base, size, &B, resolve_b as *const () as usize);
        } else { eprintln!("VIctory: TRACK_RESOLVE_B fingerprint mismatch; original retained"); }
    }
}

#[cfg(feature = "diagnostics")]
pub(super) fn summary() -> Option<String> {
    let lines: Vec<_> = [&A,&B].into_iter().filter(|s| s.stats.installed.load(Relaxed))
        .map(|s| format!("{} replaced={} fallback={}", s.name,
            s.stats.matches.load(Relaxed), s.stats.skipped.load(Relaxed))).collect();
    (!lines.is_empty()).then(|| lines.join("; "))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::{Cell, RefCell};

    #[test]
    fn resolver_chain_refuses_cycle_or_unreadable_link() {
        assert!(!supported_chain(1, |_| Some(1)));
        assert!(!supported_chain(1, |_| None));
        assert!(supported_chain(1, |n| Some(if n == 1 { 2 } else { 0 })));
    }
    #[test]
    fn resolver_walk_reads_next_after_callback() {
        let link = Cell::new(2);
        let seen = RefCell::new(Vec::new());
        walk(1, |n| { seen.borrow_mut().push(n); if n == 1 { link.set(3); } },
             |n| if n == 1 { link.get() } else { 0 });
        assert_eq!(*seen.borrow(), vec![1,3]);
    }
    #[test]
    fn resolver_context_restored_after_recursive_finish() {
        let slot = Cell::new(19usize);
        let p = slot.as_ptr();
        unsafe { with_tls_context(p, 42, || {
            assert_eq!(slot.get(), 42);
            with_tls_context(p, 73, || assert_eq!(slot.get(), 73));
            assert_eq!(slot.get(), 42);
        }); }
        assert_eq!(slot.get(), 19);
    }
    #[test]
    fn resolver_normalizes_only_exact_loader_thunk() {
        let mut code = [0xe8,0xfb,0,0,0,0x0f,0x1f,0x40,0];
        let mut thunk = [0u8;17];
        thunk[..9].copy_from_slice(&TLS_LOAD);
        thunk[9..12].copy_from_slice(&[0x48,0x8d,0x80]);
        thunk[12..16].copy_from_slice(&56u32.to_le_bytes());
        thunk[16] = 0xc3;
        assert!(!normalize_load(&mut code, 0x1000, 8, |_| Some(thunk)));
        assert!(normalize_load(&mut code, 0x1000, 7, |at| {
            assert_eq!(at, 0x1100); Some(thunk)
        }));
        assert_eq!(code, TLS_LOAD);
    }
}
