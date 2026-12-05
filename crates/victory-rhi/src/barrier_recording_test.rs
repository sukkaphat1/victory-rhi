//! CPU-only fixtures for the actual barrier append/flush entrypoints.
//! Expected values are authored from the public layout and usage tables;
//! they do not call the shadow model or the replacement's planning code.
use super::*;
use std::cell::RefCell;
use std::sync::Mutex;

static SERIAL: Mutex<()> = Mutex::new(());
thread_local! {
    static TRACE: RefCell<Vec<Event>> = const { RefCell::new(Vec::new()) };
}
#[derive(Debug, PartialEq, Eq)]
enum Event {
    OriginalAdd(usize, usize),
    OriginalFlush(usize),
    Send { list: usize, headers: Vec<[u64; 2]>, records: Vec<[u64; 5]>, counts: [u64; 3] },
}
extern "win64" fn original_add(obj: usize, desc: usize) {
    TRACE.with(|t| t.borrow_mut().push(Event::OriginalAdd(obj, desc)));
}
extern "win64" fn original_flush(obj: usize) {
    TRACE.with(|t| t.borrow_mut().push(Event::OriginalFlush(obj)));
}
extern "win64" fn send(list: usize, count: u32, groups: usize) {
    // The fixture only supplies valid header/record storage to this callback.
    let obj = groups - 0xA0;
    let get = |at: usize| unsafe { (at as *const u64).read_unaligned() };
    let mut headers = Vec::new();
    let mut records = Vec::new();
    for i in 0..count as usize {
        let at = groups + i * 16;
        let header = [get(at), get(at + 8)];
        headers.push(header);
        if header[0] as u32 == 2 {
            for j in 0..(header[0] >> 32) as usize {
                records.push(std::array::from_fn(|k| get(header[1] as usize + j * 40 + k * 8)));
            }
        }
    }
    let counts = std::array::from_fn(|i| get(obj + 0x1B1A0 + i * 8));
    TRACE.with(|t| t.borrow_mut().push(Event::Send { list, headers, records, counts }));
}
fn trace() -> Vec<Event> { TRACE.with(|t| std::mem::take(&mut *t.borrow_mut())) }

struct Hooks { tramp: [usize; 2], mode: [bool; 2] }
impl Hooks {
    fn new(on: bool) -> Self {
        Self {
            tramp: [BARRIER_ADD.tramp.swap(original_add as *const () as usize, Relaxed),
                BARRIER_FLUSH.tramp.swap(original_flush as *const () as usize, Relaxed)],
            mode: [REPLACE_BARRIER[0].swap(on, Relaxed), REPLACE_BARRIER[1].swap(on, Relaxed)],
        }
    }
}
impl Drop for Hooks {
    fn drop(&mut self) {
        for (i, s) in [&BARRIER_ADD, &BARRIER_FLUSH].into_iter().enumerate() {
            s.tramp.store(self.tramp[i], Relaxed);
            REPLACE_BARRIER[i].store(self.mode[i], Relaxed);
        }
        trace();
    }
}

struct Fixture {
    ctx: Vec<u64>,
    list: Vec<u64>,
    table: Vec<usize>,
    desc: Vec<u64>,
    desc_ptr: Box<usize>,
    resource: Vec<u64>,
}
impl Fixture {
    fn new() -> Self {
        let mut f = Self {
            ctx: vec![0; 0x30000 / 8],
            list: vec![0; 0x600 / 8],
            table: vec![0; 0x498 / 8],
            desc: vec![0; 4],
            desc_ptr: Box::new(0),
            resource: vec![0; 5],
        };
        f.table[0x490 / 8] = send as *const () as usize;
        f.list[0] = f.table.as_mut_ptr() as u64;
        let ctx = f.ctx.as_mut_ptr() as u64;
        f.ctx[0x127C8 / 8] = f.list.as_mut_ptr() as u64;
        f.resource[4] = 0xFEED_0000;
        f.desc[0] = 2;
        f.desc[1] = ctx;
        f.desc[2] = 3;
        f.desc[3] = f.resource.as_mut_ptr() as u64;
        *f.desc_ptr = f.desc.as_mut_ptr() as usize;
        f.ctx[0x24 / 8] = 0x0000_00A5_0000_0000;
        unsafe { ((ctx as usize + 0x12295) as *mut u8).write(1) };
        f
    }
    fn obj(&self) -> usize { self.ctx.as_ptr() as usize + 0x12780 }
    fn ptr(&self) -> usize { &*self.desc_ptr as *const usize as usize }
    fn list(&self) -> usize { self.list.as_ptr() as usize }
    fn put(&mut self, offset: usize, v: u64) { self.ctx[(0x12780 + offset) / 8] = v; }
    fn get(&self, offset: usize) -> u64 { self.ctx[(0x12780 + offset) / 8] }
    fn record(&self, n: usize) -> [u64; 5] {
        std::array::from_fn(|i| self.get(0x11178 + n * 40 + i * 8))
    }
    fn add(&mut self) {
        let obj = self.ctx.as_mut_ptr() as usize + 0x12780;
        barrier_add_w(obj, self.ptr());
    }
    fn flush(&mut self) {
        let obj = self.ctx.as_mut_ptr() as usize + 0x12780;
        barrier_flush_w(obj);
    }
}

#[test]
fn recording17_append_and_flush_actual_wrappers() {
    let _lock = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let _hooks = Hooks::new(true);
    let mut f = Fixture::new();
    let initial = f.ctx.clone();
    let first = f.obj() + 0x11178 + 40;
    f.add();
    assert!(trace().is_empty(), "supported append must bypass original");
    assert_eq!(f.get(0x1B1A0), 1);
    assert_eq!(f.get(0x1B1A8), 1u64 << 32);
    assert_eq!(f.get(0xA0), 1u64 << 32 | 2);
    assert_eq!(f.get(0xA8), first as u64);
    assert_eq!(f.record(1), [0x0000_0001_0000_0088, 0x80, 0xFEED_0000, 0, u64::MAX]);
    assert_eq!(f.ctx[0x24 / 8], initial[0x24 / 8] | (2u64 << 32));
    // A second buffer barrier appends to the same group.
    f.desc[0] = 20;
    f.desc[2] = 22;
    f.add();
    assert!(trace().is_empty());
    assert_eq!(f.get(0xA0), 2u64 << 32 | 2);
    assert_eq!(f.get(0xA8), first as u64);
    assert_eq!(f.record(2), [0x1000, 0x8000_0000_0000_00C0, 0xFEED_0000, 0, u64::MAX]);
    // Verify the complete context against independently enumerated writes.
    let mut expected = initial;
    let off = |n: usize| (0x12780 + n) / 8;
    expected[0x24 / 8] |= 2u64 << 32;
    expected[off(0xA0)] = 2u64 << 32 | 2;
    expected[off(0xA8)] = first as u64;
    expected[off(0x1B1A0)] = 1;
    expected[off(0x1B1A8)] = 2u64 << 32;
    expected[off(0x11178 + 40)..off(0x11178 + 40) + 5].copy_from_slice(&[
        0x0000_0001_0000_0088, 0x80, 0xFEED_0000, 0, u64::MAX]);
    expected[off(0x11178 + 80)..off(0x11178 + 80) + 5].copy_from_slice(&[
        0x1000, 0x8000_0000_0000_00C0, 0xFEED_0000, 0, u64::MAX]);
    assert_eq!(f.ctx, expected);
    f.put(0x1B1B0, 0xBEEF);
    f.flush();
    assert_eq!(trace(), [Event::Send {
        list: f.list(), headers: vec![[2u64 << 32 | 2, first as u64]],
        records: vec![f.record(1), f.record(2)], counts: [1, 2u64 << 32, 0xBEEF],
    }]);
    expected[off(0x1B1A0)..off(0x1B1A0) + 3].fill(0);
    assert_eq!(f.ctx, expected, "flush resets only the 24 counter bytes, after the call");
    // Reuse the same storage on the next recording.
    f.add();
    assert_eq!(f.get(0xA8), first as u64);
    assert_eq!(f.get(0xA0), 1u64 << 32 | 2);
    assert_eq!(f.record(1), f.record(2));
}

#[test]
fn recording17_mixed_groups_and_empty_flush() {
    let _lock = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let _hooks = Hooks::new(true);
    let mut f = Fixture::new();
    f.put(0xA0, 1); // Existing empty texture group; do not mutate it.
    f.put(0xA8, 0);
    f.put(0x1B1A0, 1);
    f.add();
    assert!(trace().is_empty());
    let first = f.obj() + 0x11178 + 40;
    assert_eq!(f.get(0xA0), 1);
    assert_eq!(f.get(0xB0), 1u64 << 32 | 2);
    assert_eq!(f.get(0xB8), first as u64);
    f.flush();
    assert_eq!(trace(), [Event::Send { list: f.list(), headers: vec![[1, 0], [1u64 << 32 | 2, first as u64]],
        records: vec![f.record(1)], counts: [2, 1u64 << 32, 0] }]);
    f.flush();
    assert_eq!(trace(), [Event::Send { list: f.list(), headers: vec![], records: vec![], counts: [0; 3] }]);
}

#[test]
fn recording17_rejections_are_atomic_and_call_original_once() {
    let _lock = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let _hooks = Hooks::new(true);
    // All inputs are synthetic live allocations. Rejected pointers are never dereferenced by the test original.
    for case in 0..8 {
        let mut f = Fixture::new();
        match case {
            0 => f.put(0x1B1A8, 1024u64 << 32),
            1 => { f.put(0x1B1A0, 256); f.put(0xA0 + 255 * 16, 1); },
            2 => f.put(0x1B1A0, 257),
            3 => *f.desc_ptr = 0,
            4 => f.desc[1] = 0,
            5 => f.desc[3] = 0,
            6 => f.resource[4] = 0,
            7 => { f.put(0x1B1A0, 1); f.put(0x1B1A8, 1u64 << 32);
                f.put(0xA0, 1u64 << 32 | 2); f.put(0xA8, 0); },
            _ => unreachable!(),
        }
        let before = f.ctx.clone();
        f.add();
        assert_eq!(trace(), [Event::OriginalAdd(f.obj(), f.ptr())], "append rejection {case}");
        assert_eq!(f.ctx, before, "append rejection {case} changed memory");
    }
    for case in 0..4 {
        let mut f = Fixture::new();
        match case {
            0 => f.put(0x48, 0),
            1 => f.list[0] = 0,
            2 => f.table[0x490 / 8] = 0,
            3 => f.put(0x1B1A0, 257),
            _ => unreachable!(),
        }
        let before = f.ctx.clone();
        f.flush();
        assert_eq!(trace(), [Event::OriginalFlush(f.obj())], "flush rejection {case}");
        assert_eq!(f.ctx, before, "flush rejection {case} changed memory");
    }
}

#[test]
fn recording17_exact_capacity_and_lazy_creation_boundary() {
    let _lock = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let _hooks = Hooks::new(true);
    let mut f = Fixture::new();
    // An existing last buffer group can be extended even when all 256
    // group slots are occupied. The builder does not require a live list.
    for i in 0..255 { f.put(0xA0 + i * 16, 1); }
    let last = 0xA0 + 255 * 16;
    let first = f.obj() + 0x11178 + 40;
    f.put(last, 1u64 << 32 | 2);
    f.put(last + 8, first as u64);
    f.put(0x1B1A0, 256);
    f.put(0x1B1A8, 1u64 << 32);
    f.put(0x48, 0);
    f.add();
    assert!(trace().is_empty());
    assert_eq!(f.get(last), 2u64 << 32 | 2);
    assert_eq!(f.get(0x1B1A0), 256);
    assert_eq!(f.get(0x1B1A8), 2u64 << 32);
    let before = f.ctx.clone();
    f.flush();
    assert_eq!(trace(), [Event::OriginalFlush(f.obj())]);
    assert_eq!(f.ctx, before);

    let mut f = Fixture::new();
    let first = f.obj() + 0x11178 + 40;
    f.put(0xA0, 1023u64 << 32 | 2);
    f.put(0xA8, first as u64);
    f.put(0x1B1A0, 1);
    f.put(0x1B1A8, 1023u64 << 32);
    f.put(0x1B1B0, 0xBEEF);
    f.add();
    assert!(trace().is_empty());
    assert_eq!(f.get(0xA0), 1024u64 << 32 | 2);
    assert_eq!(f.get(0x1B1A8), 1024u64 << 32);
    assert_eq!(f.record(1024), [0x0000_0001_0000_0088, 0x80, 0xFEED_0000, 0, u64::MAX]);
    assert_eq!(f.get(0x1B1B0), 0xBEEF);
    let before = f.ctx.clone();
    f.add();
    assert_eq!(trace(), [Event::OriginalAdd(f.obj(), f.ptr())]);
    assert_eq!(f.ctx, before);
}

#[test]
fn recording17_disabled_wrappers_leave_original_in_control() {
    let _lock = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let _hooks = Hooks::new(false);
    assert_eq!(crate::Mode::parse(None), crate::Mode::Off);
    assert!(!shadow::wanted_by(None, None));
    // The deliberately no-op original records entry, not real title state.
    // The check-mode comparator therefore reports expected differences.
    let mut f = Fixture::new();
    let before = f.ctx.clone();
    f.add();
    f.flush();
    assert_eq!(trace(), [Event::OriginalAdd(f.obj(), f.ptr()), Event::OriginalFlush(f.obj())]);
    assert_eq!(f.ctx, before);
}

fn compute_overflow_fixture() -> Fixture {
    // The list-object arrays and method are identical for both flavours.
    // Populate the complete fixed array with interleaved buffer and
    // texture groups, including the actual final texture slot.
    let mut f = Fixture::new();
    let t = f.obj() + 0x1160 + 64;
    let b = f.obj() + 0x11178 + 40;
    f.put(0xA0, (1023u64 << 32) | 1);
    f.put(0xA8, t as u64);
    f.put(0xB0, (2u64 << 32) | 2);
    f.put(0xB8, b as u64);
    f.put(0xC0, (1u64 << 32) | 1);
    f.put(0xC8, (t + 1023 * 64) as u64);
    f.put(0x1B1A0, 3);
    f.put(0x1B1A8, (2u64 << 32) | 1024);
    f.put(0x1B1B0, 0xBEEF);
    for i in 0..2 {
        for j in 0..5 {
            f.put(0x11178 + (i + 1) * 40 + j * 8, 0xAB00 + (i * 5 + j) as u64);
        }
    }
    f
}

#[test]
fn b155_compute_overflow_sends_exact_live_groups_and_clears_after_callback() {
    let _lock = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let mut f = compute_overflow_fixture();
    let mut expected = f.ctx.clone();
    let start = (0x12780 + 0x1B1A0) / 8;
    expected[start..start + 3].fill(0);
    let headers = (0..3).map(|i| [f.get(0xA0 + i * 16), f.get(0xA8 + i * 16)]).collect();
    let records = vec![f.record(1), f.record(2)];
    assert!(unsafe { flush_tracker_overflow(f.obj()) });
    assert_eq!(trace(), [Event::Send {
        list: f.list(), headers, records, counts: [3, (2u64 << 32) | 1024, 0xBEEF],
    }]);
    assert_eq!(f.ctx, expected);
    // Empty arrays cannot issue a second call or invent another flush.
    assert!(!unsafe { flush_tracker_overflow(f.obj()) });
    assert!(trace().is_empty());
    assert_eq!(f.ctx, expected);
    // The scheduler may reuse the old list object for a fresh group.
    f.put(0x1B1A0, 1);
    f.put(0x1B1A8, 1u64 << 32);
    f.put(0xA0, (1u64 << 32) | 2);
    f.put(0xA8, (f.obj() + 0x11178 + 40) as u64);
    assert!(unsafe { flush_tracker_overflow(f.obj()) });
    assert_eq!(trace().len(), 1);
}

#[test]
fn b155_compute_overflow_refusal_preserves_every_byte_and_calls_nothing() {
    let _lock = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    for case in 0..12 {
        let mut f = compute_overflow_fixture();
        match case {
            0 => f.put(0x48, 0), // original lazy path
            1 => f.list[0] = 0,
            2 => f.table[0x490 / 8] = 0,
            3 => f.put(0x1B1A0, 257),
            4 => f.put(0x1B1A0, (1u64 << 32) | 3),
            5 => f.put(0x1B1A8, (2u64 << 32) | 1025),
            6 => f.put(0xA0, (1023u64 << 32) | 0),
            7 => f.put(0xA0, 1), // empty group
            8 => f.put(0xB8, 0), // external/missing storage
            9 => f.put(0xC8, f.get(0xA8)), // overlaps prior group
            10 => f.put(0x1B1A8, (3u64 << 32) | 1024), // uncovered record
            11 => f.put(0xC0, (2u64 << 32) | 1), // overrun
            _ => unreachable!(),
        }
        let before = f.ctx.clone();
        assert!(!unsafe { flush_tracker_overflow(f.obj()) }, "case {case}");
        assert!(trace().is_empty(), "case {case}");
        assert_eq!(f.ctx, before, "case {case}");
    }
}
