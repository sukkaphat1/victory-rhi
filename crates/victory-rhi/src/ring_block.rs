//! Graphics and compute ring-block hand-out after the original shared
//! selection. The original allocator-serial wait is still authoritative.
//! Neither independent GPU completion nor a new backing is implied.
use super::{
    Mode, Site,
    shadow::{self, Shadow},
    tramp::{Jump, ShadowSite},
};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};

const ENTRY: &[u8] = &[
    0x41, 0x57, 0x41, 0x56, 0x56, 0x57, 0x53, 0x48, 0x83, 0xEC, 0x20, 0x48, 0x8B, 0x59, 0x08, 0x48,
];
const MOVED: &[&[u8]] = &[&[0x41, 0x57], &[0x41, 0x56], &[0x56]];
static G: Shadow = Shadow::new(
    "RING_BLOCK_G",
    ShadowSite {
        site: Site {
            name: "RING_BLOCK_G",
            rva: 0x4E9B480,
            expected: ENTRY,
        },
        insns: MOVED,
        jump: Jump::Near5,
    },
);
static C: Shadow = Shadow::new(
    "RING_BLOCK_C",
    ShadowSite {
        site: Site {
            name: "RING_BLOCK_C",
            rva: 0x50B8970,
            expected: ENTRY,
        },
        insns: MOVED,
        jump: Jump::Near5,
    },
);
const BLOCK_SIZE: usize = 0x75DF1CC;
const SELECT: usize = 0x5C280;
const WAIT: usize = 0x4E9B530;
const SERIAL: usize = 0x4E9B520;
const RECORD_SIZE: usize = 0x18;

// FNV guards accidental image/layout mismatches. All checked spans have
// no base relocations; no new implementation of the wait is installed.
const COMMON: &[(usize, usize, u64)] = &[
    (SELECT, 0xA8, 0x49d0bc0452c8a0b0),
    (WAIT, 0xE4, 0x3bd6ef12ea571a59),
    (SERIAL, 4, 0x1d6faef6ff900168),
];
const GRAPHICS: &[(usize, usize, u64)] = &[
    (0x4E9B480, 0x95, 0x2bbdd286bab7b69e),
    (0x4E9B470, 0xC, 0x852652a8b92fa198),
];
const COMPUTE: &[(usize, usize, u64)] = &[
    (0x50B8970, 0x92, 0x2837d1bc2a1eee20),
    (0x50B8960, 0xC, 0xb4e242d8b56ca60c),
];
struct Path {
    site: &'static Shadow,
    offset: usize,
    checks: &'static [(usize, usize, u64)],
    selected: AtomicU64,
    exhausted: AtomicU64,
    fallback: AtomicU64,
}
impl Path {
    const fn new(
        site: &'static Shadow,
        offset: usize,
        checks: &'static [(usize, usize, u64)],
    ) -> Self {
        Self {
            site,
            offset,
            checks,
            selected: AtomicU64::new(0),
            exhausted: AtomicU64::new(0),
            fallback: AtomicU64::new(0),
        }
    }
}
static GP: Path = Path::new(&G, 0x12780, GRAPHICS);
static CP: Path = Path::new(&C, 0x12300, COMPUTE);
static BASE: AtomicUsize = AtomicUsize::new(0);

unsafe fn get(at: usize) -> usize {
    unsafe { (at as *const usize).read_unaligned() }
}
unsafe fn get32(at: usize) -> u32 {
    unsafe { (at as *const u32).read_unaligned() }
}
unsafe fn put(at: usize, v: usize) {
    unsafe { (at as *mut usize).write_unaligned(v) }
}
unsafe fn put32(at: usize, v: u32) {
    unsafe { (at as *mut u32).write_unaligned(v) }
}

#[derive(Debug, PartialEq, Eq)]
enum Outcome {
    Selected(usize),
    Exhausted,
    Fallback(usize),
}

/// SAFETY: the list, node, previous chain and output pointers are live
/// original objects, as required by the original entry. Selection
/// transfers exclusive ownership of the node; its prior serial chain
/// remains valid until the original wait has returned. The original
/// caller remains responsible for credit and reference transitions.
unsafe fn block(
    l: usize,
    offset: usize,
    base_out: usize,
    room_out: usize,
    select: impl FnOnce(usize) -> usize,
    mut wait: impl FnMut(usize, usize, usize, u32),
    block_size: impl FnOnce() -> u32,
    serial: impl FnOnce(usize) -> u32,
    publish: impl FnOnce(usize, usize, usize),
    original: impl FnOnce() -> usize,
) -> Outcome {
    let Some(ctx) = l.checked_sub(offset).filter(|&p| p != 0) else {
        return Outcome::Fallback(original());
    };
    if l.checked_add(16).is_none()
        || base_out == 0
        || room_out == 0
        || base_out.checked_add(8).is_none()
        || room_out.checked_add(8).is_none()
    {
        return Outcome::Fallback(original());
    }
    // The original captures the active allocator before it selects a node.
    let allocator = unsafe { get(l + 8) };
    let node = select(ctx);
    if node == 0 {
        return Outcome::Exhausted;
    }
    // The node is already unlinked. Never call the original outer entry
    // again from here; it would perform another hand-out.
    let mut link = unsafe { get(node + 0x48) };
    while link != 0 {
        let old_allocator = unsafe { get(link + 8) };
        let old_serial = unsafe { get32(link + 0x10) };
        wait(node, link, old_allocator, old_serial);
        // Read the next pointer *after* waiting, as the original does.
        link = unsafe { get(link) };
    }
    let start = unsafe { get(node + 0x10) };
    let mut room = block_size() as usize;
    unsafe {
        put(base_out, start);
    }
    let chain = if allocator == 0 {
        0
    } else {
        // The original initializer supplies a block large enough for the
        // chain. The original arithmetic is machine-width wrapping.
        room = room.wrapping_sub(RECORD_SIZE);
        let record = start.wrapping_add(room);
        unsafe {
            put(record, 0);
            put(record + 8, allocator);
            // The serial field is a dword; do not clear the padding.
            put32(record + 0x10, serial(allocator));
        }
        record
    };
    publish(node, chain, allocator);
    unsafe {
        put(node + 0x48, chain);
        put(room_out, room);
    }
    Outcome::Selected(node)
}

type Select = unsafe extern "win64" fn(usize) -> usize;
type Wait = unsafe extern "win64" fn(usize, u32);
type Serial = unsafe extern "win64" fn(usize) -> u32;
type Original = unsafe extern "win64" fn(usize, usize, usize) -> usize;

fn run(p: &Path, l: usize, base_out: usize, room_out: usize) -> usize {
    let base = BASE.load(Relaxed);
    // SAFETY: install checked these live image entries; each retains its
    // original Win64 interface, including optionally replaced SELECT.
    unsafe {
        let select: Select = std::mem::transmute(base + SELECT);
        let wait: Wait = std::mem::transmute(base + WAIT);
        let serial: Serial = std::mem::transmute(base + SERIAL);
        let orig: Original = std::mem::transmute(p.site.original());
        let before = std::cell::RefCell::new(None);
        let selected=std::cell::Cell::new(None);
        let result = block(
            l,
            p.offset,
            base_out,
            room_out,
            |ctx| {
                let (node,receipt)=super::ring_provenance::select_with_receipt(ctx,||select(ctx));
                selected.set(receipt);
                node
            },
            |node, link, a, s| {
                // With the separately gated selector, every old record
                // already retired before unlink. Do not reset it again.
                if !super::ring_provenance::active()
                    && !super::ring_provenance::retire_selected(selected.get(),l - p.offset, node, link, a, s) {
                    wait(a, s);
                }
            },
            || get32(base + BLOCK_SIZE),
            |a| {
                *before.borrow_mut() = super::ring_provenance::before_serial(l, a);
                serial(a)
            },
            |node, record, allocator| {
                if record == 0 {
                    super::ring_provenance::initial_empty(node);
                } else {
                    super::ring_provenance::initial(
                        l,
                        node,
                        record,
                        allocator,
                        get32(record + 0x10),
                        before.borrow_mut().take(),
                    );
                }
            },
            || {
                if super::ring_provenance::active() {
                    0
                } else {
                    orig(l, base_out, room_out)
                }
            },
        );
        let (value, counter) = match result {
            Outcome::Selected(n) => (n, &p.selected),
            Outcome::Exhausted => (0, &p.exhausted),
            Outcome::Fallback(v) => (v, &p.fallback),
        };
        counter.fetch_add(1, Relaxed);
        value
    }
}

pub(super) fn installed_both() -> bool {
    G.stats.installed.load(Relaxed) && C.stats.installed.load(Relaxed)
}
extern "win64" fn graphics(l: usize, b: usize, r: usize) -> usize {
    run(&GP, l, b, r)
}
extern "win64" fn compute(l: usize, b: usize, r: usize) -> usize {
    run(&CP, l, b, r)
}

pub(super) fn install(base: usize, size: usize) {
    if base == 0 || base.checked_add(size).is_none() || BLOCK_SIZE + 4 > size {
        return;
    }
    BASE.store(base, Relaxed);
    for (p, wrapper) in [
        (&GP, graphics as *const () as usize),
        (&CP, compute as *const () as usize),
    ] {
        if Mode::of(p.site.name) != Mode::On {
            continue;
        }
        let valid = COMMON.iter().chain(p.checks).all(|&(rva, len, hash)| {
            rva.checked_add(len).is_some_and(|end| end <= size)
                && super::ring_outer::fingerprint(unsafe {
                    std::slice::from_raw_parts((base + rva) as *const u8, len)
                }) == hash
        });
        if !valid {
            eprintln!(
                "VIctory: {} original retained (block/serial fingerprint mismatch)",
                p.site.name
            );
            continue;
        }
        let _ = shadow::install_replacement(base, size, p.site, wrapper);
    }
}

#[cfg(feature = "diagnostics")]
pub(super) fn summary() -> Option<String> {
    let parts: Vec<_> = [&GP, &CP]
        .into_iter()
        .filter(|p| p.site.stats.installed.load(Relaxed))
        .map(|p| {
            format!(
                "{} selected={} none={} original_fallback={}",
                p.site.name,
                p.selected.load(Relaxed),
                p.exhausted.load(Relaxed),
                p.fallback.load(Relaxed)
            )
        })
        .collect();
    (!parts.is_empty()).then(|| parts.join("; "))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;

    #[test]
    fn previous_serials_wait_before_new_chain_and_publication() {
        for p in [&GP, &CP] {
            let mut list = [0usize, 0xCCCC];
            let mut node = [0xAAusize; 11];
            let mut memory = [0xC5C5C5C5C5C5C5C5usize; 16];
            let start = memory.as_mut_ptr() as usize;
            let l = list.as_mut_ptr() as usize;
            let n = node.as_mut_ptr() as usize;
            let mut last = [0usize, 0xBBBB, 7];
            let mut first = [last.as_mut_ptr() as usize, 0xAAAA, 5];
            node[2] = start;
            node[9] = first.as_mut_ptr() as usize;
            let first_at = first.as_mut_ptr() as usize;
            let mut out_base = 0x11usize;
            let mut out_room = 0x22usize;
            let b = &mut out_base as *mut usize as usize;
            let r = &mut out_room as *mut usize as usize;
            let events = RefCell::new(Vec::new());
            let got = unsafe {
                block(
                    l,
                    p.offset,
                    b,
                    r,
                    |ctx| {
                        assert_eq!(ctx, l - p.offset);
                        events.borrow_mut().push("select");
                        // Proves the active allocator was captured before hand-out.
                        put(l + 8, 0xDDDD);
                        n
                    },
                    |selected, link, a, s| {
                        assert_eq!(selected, n);
                        assert_eq!(link, if a == 0xAAAA { first_at } else { last.as_ptr() as usize });
                        assert_eq!(get(b), 0x11);
                        assert_eq!(get(r), 0x22);
                        assert_eq!(get(n + 0x48), first_at);
                        match (a, s) {
                            (0xAAAA, 5) => events.borrow_mut().push("wait1"),
                            (0xBBBB, 7) => events.borrow_mut().push("wait2"),
                            _ => panic!("wrong serial"),
                        }
                    },
                    || {
                        events.borrow_mut().push("size");
                        128
                    },
                    |a| {
                        assert_eq!(a, 0xCCCC);
                        assert_eq!(get(b), start);
                        assert_eq!(get(r), 0x22);
                        assert_eq!(get(start + 104), 0);
                        assert_eq!(get(start + 112), a);
                        events.borrow_mut().push("serial");
                        9
                    },
                    |node, record, allocator| {
                        assert_eq!((node, record, allocator), (n, start + 104, 0xCCCC));
                        assert_eq!(get(n + 0x48), first_at);
                        events.borrow_mut().push("publish");
                    },
                    || panic!("original"),
                )
            };
            assert_eq!(got, Outcome::Selected(n));
            assert_eq!(
                *events.borrow(),
                ["select", "wait1", "wait2", "size", "serial", "publish"]
            );
            assert_eq!((out_base, out_room), (start, 104));
            assert_eq!(&memory[13..], &[0, 0xCCCC, 0xC5C5C5C5_00000009]);
            assert_eq!(node[9], start + 104);
            assert_eq!(node[4], 0xAA); // no shared refcount modification
            assert_eq!(node[10], 0xAA);
        }
    }

    #[test]
    fn waits_follow_the_post_wait_next_pointer() {
        let mut list = [0usize; 2];
        let mut node = [0usize; 11];
        let mut last = [0usize, 0xB, 2];
        let mut first = [0usize, 0xA, 1];
        node[9] = first.as_mut_ptr() as usize;
        let f = first.as_mut_ptr() as usize;
        let tail = last.as_mut_ptr() as usize;
        let mut b = 0usize;
        let mut r = 0usize;
        let mut seen = Vec::new();
        let got = unsafe {
            block(
                list.as_mut_ptr() as usize,
                GP.offset,
                &mut b as *mut usize as usize,
                &mut r as *mut usize as usize,
                |_| node.as_mut_ptr() as usize,
                |_, _, a, s| {
                    seen.push((a, s));
                    if a == 0xA {
                        put(f, tail);
                    }
                },
                || 128,
                |_| panic!("no allocator"),
                |_, _, _| {},
                || panic!("original"),
            )
        };
        assert!(matches!(got, Outcome::Selected(_)));
        assert_eq!(seen, [(0xA, 1), (0xB, 2)]);
        assert_eq!(node[9], 0);
        assert_eq!(r, 128);
    }

    #[test]
    fn null_allocator_clears_old_chain_without_reserving_tail() {
        let mut list = [0usize; 2];
        let mut node = [0usize; 11];
        let mut memory = [0xA5usize; 16];
        let mut old = [0usize, 0xAAA, 13];
        node[2] = memory.as_mut_ptr() as usize;
        node[9] = old.as_mut_ptr() as usize;
        let mut b = 0usize;
        let mut r = 0usize;
        let got = unsafe {
            block(
                list.as_mut_ptr() as usize,
                CP.offset,
                &mut b as *mut usize as usize,
                &mut r as *mut usize as usize,
                |_| node.as_mut_ptr() as usize,
                |_, _, a, s| assert_eq!((a, s), (0xAAA, 13)),
                || 128,
                |_| panic!("no allocator"),
                |_, record, allocator| assert_eq!((record, allocator), (0, 0)),
                || panic!("original"),
            )
        };
        assert!(matches!(got, Outcome::Selected(_)));
        assert_eq!((b, r), (node[2], 128));
        assert_eq!(node[9], 0);
        assert_eq!(memory, [0xA5; 16]);
    }

    #[test]
    fn no_node_leaves_outputs_and_serial_chain_untouched() {
        let mut list = [0usize, 0x1234];
        let mut b = 111usize;
        let mut r = 222usize;
        let got = unsafe {
            block(
                list.as_mut_ptr() as usize,
                GP.offset,
                &mut b as *mut usize as usize,
                &mut r as *mut usize as usize,
                |_| 0,
                |_, _, _, _| panic!("wait"),
                || panic!("size"),
                |_| panic!("serial"),
                |_, _, _| panic!("publish"),
                || panic!("original"),
            )
        };
        assert_eq!(got, Outcome::Exhausted);
        assert_eq!((b, r), (111, 222));
    }

    #[test]
    fn unsupported_arguments_fall_back_before_selection() {
        for (l, b, r) in [
            (0, 1, 1),
            (GP.offset, 1, 1),
            (usize::MAX, 1, 1),
            (0x20000, 0, 1),
            (0x20000, 1, 0),
            (0x20000, usize::MAX, 1),
        ] {
            let got = unsafe {
                block(
                    l,
                    GP.offset,
                    b,
                    r,
                    |_| panic!("select"),
                    |_, _, _, _| panic!("wait"),
                    || panic!("size"),
                    |_| panic!("serial"),
                    |_, _, _| panic!("publish"),
                    || 0x1234,
                )
            };
            assert_eq!(got, Outcome::Fallback(0x1234));
        }
    }

    #[test]
    fn both_entry_trampolines_move_whole_instructions() {
        for p in [&GP, &CP] {
            let s = &p.site.site;
            let plan =
                super::super::tramp::plan(s, s.site.expected, 0x10000, 0x20000, 0x21000, 0x30000)
                    .unwrap();
            assert_eq!(plan.patch.len(), 5);
            assert!(plan.stub.len() >= 19);
        }
    }
}
