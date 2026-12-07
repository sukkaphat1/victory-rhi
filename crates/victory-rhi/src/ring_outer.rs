//! Original outer ring allocation, with the title's block ownership and
//! fence/pressure helpers left intact. No native backing or relocation here.
use super::{
    Mode, Site,
    shadow::{self, Shadow},
    tramp::{Jump, ShadowSite},
};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};

static G: Shadow = Shadow::new(
    "RING_OUTER_ALLOC_G",
    ShadowSite {
        site: Site {
            name: "RING_OUTER_ALLOC_G",
            rva: 0x4D9F450,
            expected: &[
                0x41, 0x57, 0x41, 0x56, 0x56, 0x57, 0x53, 0x48, 0x83, 0xEC, 0x30, 0x48, 0x8D, 0xB1,
            ],
        },
        insns: &[&[0x41, 0x57], &[0x41, 0x56], &[0x56]],
        jump: Jump::Near5,
    },
);
static C: Shadow = Shadow::new(
    "RING_OUTER_ALLOC_C",
    ShadowSite {
        site: Site {
            name: "RING_OUTER_ALLOC_C",
            rva: 0x4E32460,
            expected: &[
                0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x53, 0x48, 0x83, 0xEC,
                0x30,
            ],
        },
        insns: &[&[0x41, 0x57], &[0x41, 0x56], &[0x41, 0x55]],
        jump: Jump::Near5,
    },
);

// Check the bodies whose interfaces we rely upon, not just the two entry
// prologues. These spans contain no image-base relocations. FNV-1a is an
// accidental-build mismatch guard, not a security or authenticity check.
#[derive(Clone, Copy)]
struct Fingerprint(usize, usize, u64);
const COMMON: &[Fingerprint] = &[
    Fingerprint(0x4DA9F80, 0x10, 0x2ae47e2a349d8441),
    Fingerprint(0x4D9F4F0, 5, 0x99badebf88fba97d),
    Fingerprint(0x4D9D9A0, 0x46, 0xddbe65ace8bc8a39),
];
const GRAPHICS: &[Fingerprint] = &[
    Fingerprint(0x4D9F450, 0x93, 0x54b87739033f2fd9),
    Fingerprint(0x49B0, 0x182, 0x4039285ac342454b),
    Fingerprint(0x49A0, 5, 0x02ce4ace82cea53b),
    Fingerprint(0x4D9D990, 0xC, 0x852652a8b92fa198),
];
const COMPUTE: &[Fingerprint] = &[
    Fingerprint(0x4E32460, 0x9F, 0x6855932cd8e340fd),
    Fingerprint(0x31B90, 0x192, 0x9308a069017f5731),
    Fingerprint(0x31B80, 5, 0x942e7a791a2702b7),
    Fingerprint(0x555DF00, 0xC, 0x15ad888606a7653c),
];

pub(super) fn fingerprint(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf29ce484222325, |h, &b| {
        (h ^ u64::from(b)).wrapping_mul(0x100000001b3)
    })
}
fn matches_span(
    f: Fingerprint,
    size: usize,
    read: impl FnOnce(usize, usize) -> Option<u64>,
) -> bool {
    f.0.checked_add(f.1).is_some_and(|end| end <= size) && read(f.0, f.1) == Some(f.2)
}

struct Path {
    site: &'static Shadow,
    offset: usize,
    bump: usize,
    acquire: usize,
    fingerprints: &'static [Fingerprint],
    fast: AtomicU64,
    slow: AtomicU64,
    fallback: AtomicU64,
}
impl Path {
    const fn new(
        site: &'static Shadow,
        offset: usize,
        bump: usize,
        acquire: usize,
        fingerprints: &'static [Fingerprint],
    ) -> Self {
        Self {
            site,
            offset,
            bump,
            acquire,
            fingerprints,
            fast: AtomicU64::new(0),
            slow: AtomicU64::new(0),
            fallback: AtomicU64::new(0),
        }
    }
}
static GP: Path = Path::new(&G, 0x12780, 0x49A0, 0x49B0, GRAPHICS);
static CP: Path = Path::new(&C, 0x12300, 0x31B80, 0x31B90, COMPUTE);
static BASE: AtomicUsize = AtomicUsize::new(0);

// Supported calls use an actual live list embedded in the context. The
// existing caller owns that list's mutation; the shared helpers own block
// acquisition and retirement. We never take an extra shared reference.
fn context(l: usize, offset: usize, size: u32, align: u32) -> Option<usize> {
    let ctx = l.checked_sub(offset)?;
    l.checked_add(0x9c)?;
    (ctx != 0
        && size != 0
        && size <= i32::MAX as u32
        && align.is_power_of_two()
        && align <= i32::MAX as u32)
        .then_some(ctx)
}

#[derive(Debug, PartialEq, Eq)]
enum Outcome {
    Fast(usize),
    Slow(usize),
    Fallback(usize),
}

/// SAFETY: on supported calls, l names the live list, including its fields
/// through +0x9b, and the helpers obey the original interfaces.
unsafe fn outer(
    l: usize,
    offset: usize,
    size: u32,
    align: u32,
    mut bump: impl FnMut(usize, u32, u32) -> usize,
    acquire: impl FnOnce(usize, &mut usize, &mut usize) -> usize,
    retire: impl FnOnce(usize, usize),
    original: impl FnOnce() -> usize,
) -> Outcome {
    let Some(ctx) = context(l, offset, size, align) else {
        return Outcome::Fallback(original());
    };
    let first = bump(ctx, size, align);
    if first != 0 {
        return Outcome::Fast(first);
    }
    // Capture the previous node after the failed bump, as the title does.
    let old = unsafe { ((l + 0x88) as *const usize).read_unaligned() };
    let (mut start, mut room) = (0usize, 0usize);
    // This original helper waits until a block is handed out. Once called,
    // never fall back to the outer original: that would acquire twice.
    let node = acquire(ctx, &mut start, &mut room);
    unsafe {
        ((l + 0x88) as *mut usize).write_unaligned(node);
        ((l + 0x90) as *mut usize).write_unaligned(start.wrapping_add(room));
        ((l + 0x98) as *mut u32).write_unaligned(room as u32);
    }
    let retry = bump(ctx, size, align);
    if old != 0 {
        retire(ctx, old);
    }
    Outcome::Slow(retry)
}

type Bump = unsafe extern "win64" fn(usize, u32, u32) -> usize;
type Acquire = unsafe extern "win64" fn(usize, *mut usize, *mut usize) -> usize;
type Retire = unsafe extern "win64" fn(usize, usize) -> u8;

fn run(p: &Path, l: usize, size: u32, align: u32) -> usize {
    let base = BASE.load(Relaxed);
    // SAFETY: installation checked the target entries and helper bodies;
    // all entry points have their original Win64 ABI.
    unsafe {
        let bump: Bump = std::mem::transmute(base + p.bump);
        let acquire: Acquire = std::mem::transmute(base + p.acquire);
        let retire: Retire = std::mem::transmute(base + 0x4D9F4F0);
        let original: Bump = std::mem::transmute(p.site.original());
        if super::ring_backing::requested() {
            // Do not call the raw bump or acquire helper against a
            // partially published relocation. On refusal/exhaustion,
            // the unmodified outer operation still owns the slow path.
            let result=context(l,p.offset,size,align).and_then(|ctx|
                super::ring_backing::context_bump(base,ctx,l,size,align));
            if let Some(at)=result {
                p.fast.fetch_add(1,Relaxed);
                return at;
            }
            p.fallback.fetch_add(1,Relaxed);
            return original(l,size,align);
        }
        let (value, counter) = match outer(
            l,
            p.offset,
            size,
            align,
            |ctx, n, a| bump(ctx, n, a),
            |ctx, start, room| acquire(ctx, start, room),
            |ctx, node| {
                retire(ctx, node);
            },
            || original(l, size, align),
        ) {
            Outcome::Fast(v) => (v, &p.fast),
            Outcome::Slow(v) => (v, &p.slow),
            Outcome::Fallback(v) => (v, &p.fallback),
        };
        counter.fetch_add(1, Relaxed);
        value
    }
}
extern "win64" fn graphics(l: usize, size: u32, align: u32) -> usize {
    run(&GP, l, size, align)
}
extern "win64" fn compute(l: usize, size: u32, align: u32) -> usize {
    run(&CP, l, size, align)
}

pub(super) fn install(base: usize, size: usize) {
    if base == 0 || base.checked_add(size).is_none() {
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
        let valid = COMMON.iter().chain(p.fingerprints).all(|&f| {
            matches_span(f, size, |rva, len| {
                // SAFETY: the loader mapped this image, and the individual
                // executable spans are bounded before the read.
                Some(fingerprint(unsafe {
                    std::slice::from_raw_parts((base + rva) as *const u8, len)
                }))
            })
        });
        if !valid {
            eprintln!(
                "VIctory: {} original retained (allocator/helper fingerprint mismatch)",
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
                "{} fast={} slow={} original_fallback={}",
                p.site.name,
                p.fast.load(Relaxed),
                p.slow.load(Relaxed),
                p.fallback.load(Relaxed)
            )
        })
        .collect();
    (!parts.is_empty()).then(|| parts.join("; "))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::{Cell, RefCell};

    #[test]
    fn fast_returns_without_handout_or_retirement() {
        for p in [&GP, &CP] {
            let mut list = [0xABu8; 0xA0];
            let l = list.as_mut_ptr() as usize;
            let got = unsafe {
                outer(
                    l,
                    p.offset,
                    16,
                    32,
                    |ctx, n, a| {
                        assert_eq!((ctx, n, a), (l - p.offset, 16, 32));
                        0x1234
                    },
                    |_, _, _| panic!("acquire"),
                    |_, _| panic!("retire"),
                    || panic!("original"),
                )
            };
            assert_eq!(got, Outcome::Fast(0x1234));
            assert_eq!(list, [0xAB; 0xA0]);
        }
    }

    #[test]
    fn slow_publishes_block_then_retries_then_retires() {
        for p in [&GP, &CP] {
            for old in [0usize, 0x7777] {
                for retry in [0usize, 0x9000] {
                    let mut list = [0xABu8; 0xA0];
                    let l = list.as_mut_ptr() as usize;
                    let events = RefCell::new(Vec::new());
                    let calls = Cell::new(0);
                    // A failed bump can change the node; capture it afterward.
                    let got = unsafe {
                        outer(
                            l,
                            p.offset,
                            0x100,
                            0x100,
                            |ctx, n, a| {
                                assert_eq!((ctx, n, a), (l - p.offset, 0x100, 0x100));
                                let k = calls.get();
                                calls.set(k + 1);
                                events.borrow_mut().push("bump");
                                if k == 0 {
                                    ((l + 0x88) as *mut usize).write_unaligned(old);
                                    0
                                } else {
                                    assert_eq!(
                                        ((l + 0x88) as *const usize).read_unaligned(),
                                        0x8888
                                    );
                                    assert_eq!(
                                        ((l + 0x90) as *const usize).read_unaligned(),
                                        0xA000
                                    );
                                    assert_eq!(((l + 0x98) as *const u32).read_unaligned(), 0x1000);
                                    retry
                                }
                            },
                            |ctx, start, room| {
                                assert_eq!(ctx, l - p.offset);
                                events.borrow_mut().push("acquire");
                                *start = 0x9000;
                                *room = 0x1000;
                                0x8888
                            },
                            |ctx, node| {
                                assert_eq!((ctx, node), (l - p.offset, old));
                                events.borrow_mut().push("retire");
                            },
                            || panic!("original"),
                        )
                    };
                    assert_eq!(got, Outcome::Slow(retry));
                    let mut expected = vec!["bump", "acquire", "bump"];
                    if old != 0 {
                        expected.push("retire");
                    }
                    assert_eq!(*events.borrow(), expected);
                    assert_eq!(&list[..0x88], &[0xAB; 0x88]);
                    assert_eq!(&list[0x9c..], &[0xAB; 4]);
                }
            }
        }
    }

    #[test]
    fn unsupported_calls_go_to_original_before_mutating() {
        for (l, size, align) in [
            (0, 1, 1),
            (usize::MAX, 1, 1),
            (0x12300, 1, 1),
            (0x20000, 0, 1),
            (0x20000, u32::MAX, 1),
            (0x20000, 1, 3),
            (0x20000, 1, 0x80000000),
        ] {
            let count = Cell::new(0);
            let got = unsafe {
                outer(
                    l,
                    CP.offset,
                    size,
                    align,
                    |_, _, _| panic!("bump"),
                    |_, _, _| panic!("acquire"),
                    |_, _| panic!("retire"),
                    || {
                        count.set(count.get() + 1);
                        9
                    },
                )
            };
            assert_eq!((got, count.get()), (Outcome::Fallback(9), 1));
        }
    }

    #[test]
    fn original_room_width_and_wrapping_add_are_preserved() {
        let mut list = [0u8; 0xA0];
        let l = list.as_mut_ptr() as usize;
        let got = unsafe {
            outer(
                l,
                GP.offset,
                1,
                1,
                |_, _, _| 0,
                |_, start, room| {
                    *start = usize::MAX;
                    *room = 0x1_0000_0002;
                    5
                },
                |_, _| panic!("retire"),
                || panic!("original"),
            )
        };
        assert_eq!(got, Outcome::Slow(0));
        assert_eq!(
            u64::from_le_bytes(list[0x90..0x98].try_into().unwrap()),
            0x1_0000_0001
        );
        assert_eq!(u32::from_le_bytes(list[0x98..0x9c].try_into().unwrap()), 2);
    }

    #[test]
    fn fingerprints_reject_truncation_and_changed_bytes() {
        let bytes = b"independent fixture";
        let f = Fingerprint(2, bytes.len(), fingerprint(bytes));
        assert!(matches_span(f, bytes.len() + 2, |r, n| {
            assert_eq!((r, n), (2, bytes.len()));
            Some(fingerprint(bytes))
        }));
        assert!(!matches_span(f, bytes.len() + 1, |_, _| panic!(
            "out of bounds"
        )));
        assert!(!matches_span(f, bytes.len() + 2, |_, _| Some(fingerprint(
            b"changed"
        ))));
        assert!(!matches_span(
            Fingerprint(usize::MAX, 2, 0),
            usize::MAX,
            |_, _| panic!("overflow")
        ));
    }

    #[test]
    fn entry_trampolines_move_whole_instructions() {
        for p in [&GP, &CP] {
            let site = &p.site.site;
            let plan = super::super::tramp::plan(
                site,
                site.site.expected,
                0x10000,
                0x20000,
                0x21000,
                0x30000,
            )
            .unwrap();
            assert_eq!(plan.patch.len(), 5);
            assert!(plan.stub.len() >= 19);
        }
    }
}
