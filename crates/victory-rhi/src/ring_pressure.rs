//! Checked scheduler phase publication and class semaphore handoff.
//! These are node-credit operations, never allocator-slot completion.
use super::{Mode, Site, shadow::{self, Shadow}, tramp::{Jump, ShadowSite}};
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};

const PHASE: u32 = 0x0200_0000;
const PARKED: u32 = 0xf000_0000;
const CLASSES: usize = 5;
const SEMAPHORES: usize = 0x75DEFC0;
const RELEASE: usize = 0x4DAA220;
static BASE: AtomicUsize = AtomicUsize::new(0);

static WAKE: Shadow = Shadow::new("RING_PRESSURE_WAKE", ShadowSite {
    site: Site {
        name: "RING_PRESSURE_WAKE",
        rva: 0x19CE0,
        expected: &[0x8b, 0x01, 0x81, 0x21, 0xff, 0xff, 0xff, 0x0f],
    },
    insns: &[&[0x8b, 0x01], &[0x81, 0x21, 0xff, 0xff, 0xff, 0x0f]],
    jump: Jump::Near5,
});
static PRODUCER: Shadow = Shadow::new("RING_PRESSURE_PHASE", ShadowSite {
    site: Site {
        name: "RING_PRESSURE_PHASE",
        rva: 0x55ACF10,
        expected: &[0xb8, 0, 0, 0, 2],
    },
    insns: &[&[0xb8, 0, 0, 0, 2]],
    jump: Jump::Near5,
});

// The original scheduler uses addition, not OR. Do not consume or create
// A/B/C credits and do not turn this phase into an allocator wake.
fn publish_phase(word: &AtomicU32) -> u32 {
    word.fetch_add(PHASE, Ordering::AcqRel)
}

#[derive(Debug, PartialEq, Eq)]
enum Wake<T> { None, Claimed(T), Original }

/// Claim only one valid parked class in the current word. A successful CAS
/// clears the exact nibble without overwriting concurrent credit updates.
/// A second waker that observes zero has nothing to release. An unsupported
/// code or missing handle is left unchanged for the original path.
fn claim_wake<T>(word: &AtomicU32, mut handle: impl FnMut(usize) -> Option<T>) -> Wake<T> {
    let mut old = word.load(Ordering::Acquire);
    loop {
        let code = (old >> 28) as usize;
        if code == 0 { return Wake::None; }
        if code > CLASSES { return Wake::Original; }
        let Some(h) = handle(code - 1) else { return Wake::Original; };
        match word.compare_exchange_weak(old, old & !PARKED, Ordering::AcqRel, Ordering::Acquire) {
            Ok(_) => return Wake::Claimed(h),
            Err(actual) => old = actual,
        }
    }
}

type Original = unsafe extern "win64" fn(*mut AtomicU32) -> u32;
extern "win64" fn wake(word: *mut AtomicU32) -> u32 {
    // SAFETY: original leaf caller provides a live aligned pressure word.
    // The table belongs to the original scheduler and remains live for
    // its calls, just as in the original release function.
    unsafe {
        let base = BASE.load(Ordering::Relaxed);
        match claim_wake(&*word, |class| {
            let h = ((base + SEMAPHORES + class * 8) as *const usize).read();
            (h != 0).then_some(h)
        }) {
            Wake::None => 0,
            Wake::Claimed(h) => {
                let release: unsafe extern "win64" fn(usize, i32) -> u32 =
                    std::mem::transmute(base + RELEASE);
                // Exactly one release after the successful claim. Never
                // replay original after clearing the nibble.
                release(h, 1)
            }
            Wake::Original => {
                let original: Original = std::mem::transmute(WAKE.original());
                original(word)
            }
        }
    }
}

extern "win64" fn producer(word: *mut AtomicU32) -> u32 {
    let old = unsafe { publish_phase(&*word) };
    if old & PARKED != 0 { wake(word) } else { old }
}

pub(super) fn install(base: usize, size: usize) {
    if Mode::of(WAKE.name) != Mode::On || base == 0 || base.checked_add(size).is_none()
        || SEMAPHORES + CLASSES * 8 > size
    { return; }
    // Exact complete leaf bodies, release forwarding, scheduler phase
    // caller and redistribution helper. No static TLS bytes in these spans.
    const CHECKS: &[(usize, usize, u64)] = &[
        (0x55ACF10, 0x15, 0x681559190b8218b1),
        (0x19CE0, 0x22, 0x38af2bfe8037171d),
        (0x4DAA220, 5, 0xa13d9ced7e7a8d98),
        (0x7330, 10, 0xc39c99f52998791a),
        (0x43C3D41, 0x34, 0xe2170416670a2c05),
        (0x4DEB640, 0xfd, 0x5ede772c71c136e1),
    ];
    if !CHECKS.iter().all(|&(rva, len, hash)| {
        rva.checked_add(len).is_some_and(|end| end <= size)
            && super::ring_outer::fingerprint(unsafe {
                std::slice::from_raw_parts((base + rva) as *const u8, len)
            }) == hash
    }) { return; }
    BASE.store(base, Ordering::Relaxed);
    if shadow::install_replacement(base, size, &WAKE, wake as *const () as usize).is_ok() {
        let _ = shadow::install_replacement(base, size, &PRODUCER, producer as *const () as usize);
    }
    // The strict pool admission flag is deliberately independent and
    // remains closed. No original waiter is replaced by these two leaves.
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn b148_phase_and_all_five_class_wakes_preserve_credits() {
        for code in 1..=5 {
            let word = AtomicU32::new((code << 28) | 0x0412_3456);
            assert_eq!(publish_phase(&word), (code << 28) | 0x0412_3456);
            assert_eq!(claim_wake(&word, Some), Wake::Claimed((code - 1) as usize));
            assert_eq!(word.load(Ordering::Acquire), 0x0612_3456);
            assert_eq!(claim_wake(&word, Some), Wake::None);
        }
    }

    #[test]
    fn b148_wake_retries_concurrent_credit_change_and_refuses_unknown() {
        let word = AtomicU32::new(0x3000_0001);
        let mut calls = 0;
        assert_eq!(claim_wake(&word, |class| {
            calls += 1;
            if calls == 1 { word.fetch_add(0x100, Ordering::AcqRel); }
            Some(class)
        }), Wake::Claimed(2));
        assert_eq!(word.load(Ordering::Acquire), 0x101);
        for old in [0x6000_0001, 0xf000_0001, 0x1000_0001] {
            word.store(old, Ordering::Release);
            assert_eq!(claim_wake::<usize>(&word, |_| None), Wake::Original);
            assert_eq!(word.load(Ordering::Acquire), old);
        }
    }

    #[test]
    fn b148_wake_claim_is_unique_and_trampolines_are_whole() {
        let word = AtomicU32::new(0x5000_0007);
        std::thread::scope(|s| {
            let a = s.spawn(|| claim_wake(&word, Some));
            let b = s.spawn(|| claim_wake(&word, Some));
            let (a, b) = (a.join().unwrap(), b.join().unwrap());
            assert!(matches!((a, b), (Wake::Claimed(4), Wake::None) | (Wake::None, Wake::Claimed(4))));
        });
        assert_eq!(word.load(Ordering::Acquire), 7);
        for site in [&WAKE, &PRODUCER] {
            for insn in site.site.insns { assert!(crate::tramp::parse(insn).is_ok()); }
        }
    }
}
