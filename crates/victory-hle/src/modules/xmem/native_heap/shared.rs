//! A shared process heap is not a guest heap. Attribute only observed
//! live blocks proved to occupy a separate native large-block region.
//! Never charge ordinary shared heap segments, or aligned CRT pointers.
use super::*;
use std::sync::atomic::{AtomicU64, Ordering};
use windows_sys::Win32::System::Memory::GetProcessHeap;

// A work bound, not a claim about the allocator's large-block threshold.
// Requests below this size are deliberately outside this observation.
const MIN_CANDIDATE: usize = 1 << 20;
const MAX_CANDIDATES: usize = 1024;
const MAX_WALKS_PER_EPOCH: usize = 8;
static EPOCH: AtomicU64 = AtomicU64::new(1);

pub(super) fn process_heap() -> Option<usize> {
    static HEAP: OnceLock<Option<usize>> = OnceLock::new();
    let errors = commitment::Errors::capture();
    let result = *HEAP.get_or_init(|| {
        if super::super::on_wine() { return None; }
        let heap = unsafe { GetProcessHeap() } as usize;
        (heap != 0).then_some(heap)
    });
    errors.restore();
    result
}

#[derive(Clone, Copy)]
struct Candidate {
    requested: usize,
    extent: Option<commitment::Extent>,
}

#[derive(Default)]
struct Book {
    candidates: HashMap<usize, Candidate>,
    active: usize,
    sequence: u64,
    attempted_epoch: u64,
    attempts: usize,
    invalid: bool,
}

fn state() -> &'static Mutex<Book> {
    static BOOK: OnceLock<Mutex<Book>> = OnceLock::new();
    BOOK.get_or_init(|| Mutex::new(Book::default()))
}

pub(super) struct Ticket {
    op: Op,
    old: Option<Candidate>,
}

fn edit<T>(f: impl FnOnce(&mut Book) -> T) -> T {
    let errors = commitment::Errors::capture();
    let result = f(&mut state().lock().unwrap_or_else(|e| e.into_inner()));
    errors.restore();
    result
}

impl Book {
    fn change(&mut self) {
        if let Some(next) = self.sequence.checked_add(1) { self.sequence = next; }
        else { self.invalid = true; }
    }

    fn clear_extents(&mut self) {
        for c in self.candidates.values_mut() { c.extent = None; }
    }

    fn begin(&mut self, flags: u32, op: Op) -> Option<Ticket> {
        if self.invalid { return None; }
        self.change();
        // HEAP_NO_SERIALIZE on the process heap is explicitly unsupported
        // by Microsoft; exception paths may not return through the wrapper.
        if flags & (HEAP_NO_SERIALIZE | HEAP_GENERATE_EXCEPTIONS) != 0
            || matches!(op, Op::Destroy) {
            self.invalid = true;
            return None;
        }
        self.active += 1;
        let old = match op {
            Op::Free(ptr) | Op::Realloc(ptr) => self.candidates.remove(&ptr),
            Op::Compact => { self.clear_extents(); None },
            _ => None,
        };
        Some(Ticket { op, old })
    }

    fn put(&mut self, ptr: usize, candidate: Candidate) {
        if ptr == 0 || self.candidates.contains_key(&ptr)
            || self.candidates.len() >= MAX_CANDIDATES
            || self.candidates.try_reserve(1).is_err() {
            self.invalid = true;
            return;
        }
        self.candidates.insert(ptr, candidate);
    }

    fn finish(&mut self, ticket: Ticket, success: bool, ptr: usize, bytes: Option<usize>) {
        self.active -= 1;
        self.change();
        if self.invalid { return; }
        match ticket.op {
            Op::Alloc | Op::Realloc(_) if success => {
                if ptr == 0 || bytes.is_none() { self.invalid = true; return; }
                // An existing candidate at a newly returned pointer
                // indicates unobserved retirement/reuse. Refuse coverage.
                if self.candidates.contains_key(&ptr) { self.invalid = true; return; }
                if let Some(requested) = bytes.filter(|&n| n >= MIN_CANDIDATE) {
                    self.put(ptr, Candidate { requested, extent: None });
                }
            }
            Op::Free(old) | Op::Realloc(old) if !success => {
                if let Some(mut candidate) = ticket.old {
                    // The old block remains live, but its old footprint
                    // is not authority for a subsequent native change.
                    candidate.extent = None;
                    self.put(old, candidate);
                }
            }
            _ => {}
        }
    }

    fn prepare_proof(&mut self, ptr: usize) -> Option<(u64, usize)> {
        let epoch = EPOCH.load(Ordering::Relaxed);
        if self.invalid || self.active != 0 { return None; }
        let candidate = self.candidates.get(&ptr)?;
        if candidate.extent.is_some() { return None; }
        if self.attempted_epoch != epoch {
            self.attempted_epoch = epoch;
            self.attempts = 0;
        }
        if self.attempts >= MAX_WALKS_PER_EPOCH { return None; }
        self.attempts += 1;
        Some((self.sequence, candidate.requested))
    }
}

pub(super) fn begin(heap: usize, flags: u32, op: Op) -> Option<Ticket> {
    if process_heap() != Some(heap) { return None; }
    edit(|book| book.begin(flags, op))
}

pub(super) fn finish(ticket: Option<Ticket>, success: bool, ptr: usize, bytes: Option<usize>) {
    let Some(ticket) = ticket else { return; };
    let errors = commitment::Errors::capture();
    let new_owner = success && matches!(ticket.op, Op::Alloc | Op::Realloc(_));
    let proof = edit(|book| {
        book.finish(ticket, success, ptr, bytes);
        // Prove ownership while the native result is still unpublished.
        // Never claim a new shared owner from a later walk of an address
        // that might have been retired through an unobserved caller.
        if new_owner { book.prepare_proof(ptr) } else { None }
    });
    if let Some((sequence, requested)) = proof {
        let measured = process_heap().and_then(|heap| commitment::walk_shared(heap as *mut c_void, &[(ptr, requested)]));
        edit(|book| {
            if book.invalid || book.active != 0 || book.sequence != sequence { return; }
            if let Some(measured) = measured {
                if let [(measured_ptr, extent)] = measured.as_slice()
                    && *measured_ptr == ptr
                    && let Some(candidate) = book.candidates.get_mut(&ptr) {
                    candidate.extent = Some(*extent);
                }
            }
        });
    }
    errors.restore();
}

/// The real native operation completed, but a caller could not preserve
/// its complete error state for the observation. Do not keep ownership
/// assumptions from such a boundary.
pub(super) fn cancel(ticket: Option<Ticket>) {
    if ticket.is_some() {
        edit(|book| {
            book.active -= 1;
            book.change();
            book.invalid = true;
        });
    }
}

/// Global heap settings can change all native heaps. They invalidate
/// previous snapshots even if the native request fails.
pub(super) fn information_begin(heap: usize, class: i32) -> Option<Ticket> {
    let process = process_heap()?;
    if heap != 0 && heap != process { return None; }
    edit(|book| {
        if !matches!(class, 0 | 1 | 3) { book.invalid = true; }
        book.begin(0, Op::Compact)
    })
}

#[derive(Debug, PartialEq, Eq)]
pub(in super::super) struct Sample {
    pub(in super::super) candidates: usize,
    pub(in super::super) measured: usize,
    pub(in super::super) committed: usize,
}

pub(in super::super) fn sample() -> Option<Sample> {
    let errors = commitment::Errors::capture();
    let result = sample_inner();
    errors.restore();
    result
}

fn sample_inner() -> Option<Sample> {
    process_heap()?;
    EPOCH.fetch_add(1, Ordering::Relaxed);
    let mut book = state().try_lock().ok()?;
    if book.invalid || book.active != 0 { return None; }
    // Standalone heap ownership is a separate domain. The process heap
    // must never become a second standalone charge.
    let native = ledger().try_lock().ok()?;
    if native.invalid || native.inflight != 0 { return None; }
    let mut result = Sample { candidates: book.candidates.len(), measured: 0, committed: 0 };
    let mut ranges = Vec::new();
    ranges.try_reserve_exact(book.candidates.len()).ok()?;
    let mut budget = 65_536;
    let mut overlap = false;
    for candidate in book.candidates.values_mut() {
        let Some(e) = candidate.extent else { continue; };
        if super::super::title_memory::heap_private_extent(e.base, &mut budget)
            != Some((e.base, e.end, e.committed)) {
            // Once a backing identity can no longer be verified, never
            // resurrect its charge merely because that address reappears.
            candidate.extent = None;
            continue;
        }
        if native.heaps.values().filter_map(|h| h.footprint.as_ref()).any(|f|
            f.extents.iter().any(|other| e.base < other.end && other.base < e.end)) {
            overlap = true;
            break;
        }
        ranges.push((e.base, e.end));
        result.measured += 1;
        result.committed = result.committed.checked_add(e.committed)?;
    }
    ranges.sort_unstable();
    if overlap || ranges.windows(2).any(|pair| pair[0].1 > pair[1].0)
        || !super::super::title_memory::heap_ranges_disjoint(&ranges)? {
        book.clear_extents();
        return None;
    }
    Some(result)
}

#[test]
fn cpu_b150_shared_process_heap_large_block_lifecycle() {
    let before = sample().unwrap();
    let heap = process_heap().unwrap() as *mut c_void;
    let small = alloc(heap, 0, 64);
    assert!(!small.is_null());
    assert_eq!(sample().unwrap(), before);
    let large = alloc(heap, 0, 2 << 20);
    assert!(!large.is_null());
    let grown = sample().unwrap();
    assert_eq!(grown.candidates, before.candidates + 1);
    assert_eq!(grown.measured, before.measured + 1);
    assert!(grown.committed >= before.committed + (2 << 20));
    unsafe { large.cast::<u8>().write(71); }
    let large = rtl_realloc(heap, 0, large, 4 << 20);
    assert!(!large.is_null());
    assert_eq!(unsafe { large.cast::<u8>().read() }, 71);
    let resized = sample().unwrap();
    assert_eq!(resized.candidates, grown.candidates);
    assert_eq!(resized.measured, grown.measured);
    assert!(resized.committed >= before.committed + (4 << 20));
    assert_ne!(rtl_free(heap, 0, large), 0);
    assert_ne!(free(heap, 0, small), 0);
    assert_eq!(sample().unwrap(), before);
}

#[test]
fn cpu_b150_shared_candidate_failure_and_reuse_never_duplicate() {
    let mut book = Book::default();
    let t = book.begin(0, Op::Alloc).unwrap();
    book.finish(t, true, 123, Some(2 << 20));
    let t = book.begin(0, Op::Realloc(123)).unwrap();
    assert!(book.candidates.is_empty());
    book.finish(t, false, 0, Some(4 << 20));
    assert_eq!(book.candidates.len(), 1);
    assert!(book.candidates[&123].extent.is_none());
    let t = book.begin(0, Op::Free(123)).unwrap();
    let next = book.begin(0, Op::Alloc).unwrap();
    book.finish(next, true, 123, Some(4 << 20));
    book.finish(t, true, 0, None);
    assert_eq!(book.candidates.len(), 1);
    assert_eq!(book.candidates[&123].requested, 4 << 20);
    let t = book.begin(0, Op::Alloc).unwrap();
    book.finish(t, true, 123, Some(64));
    assert!(book.invalid);
    let mut book = Book::default();
    assert!(book.begin(HEAP_NO_SERIALIZE, Op::Alloc).is_none());
    assert!(book.invalid);
}

#[test]
fn cpu_b150_shared_proof_is_bounded_and_only_requested_for_new_owner() {
    let mut book = Book::default();
    for i in 1..=MAX_WALKS_PER_EPOCH + 1 {
        let t = book.begin(0, Op::Alloc).unwrap();
        book.finish(t, true, i, Some(2 << 20));
        assert_eq!(book.prepare_proof(i).is_some(), i <= MAX_WALKS_PER_EPOCH);
    }
    // Failed realloc restores only the candidate, not its previous
    // extent. No caller of finish attempts a proof on that failure.
    let t = book.begin(0, Op::Realloc(1)).unwrap();
    book.finish(t, false, 0, Some(4 << 20));
    assert!(book.candidates[&1].extent.is_none());
}

#[test]
fn cpu_b150_default_raw_allocation_commitment_and_release() {
    use std::alloc::{Layout, alloc as raw_alloc, dealloc as raw_dealloc};
    let before = sample().unwrap();
    // The XMemDefault helper does not replace the existing allocator or
    // layout. The raw, not header-adjusted, pointer is the proof target.
    let layout = Layout::from_size_align((2 << 20) + 16, 16).unwrap();
    let block = default_allocate(true, layout.size(), || unsafe { raw_alloc(layout) });
    assert!(!block.is_null());
    let allocated = sample().unwrap();
    assert_eq!(allocated.candidates, before.candidates + 1);
    assert_eq!(allocated.measured, before.measured + 1);
    assert!(allocated.committed >= before.committed + layout.size());
    unsafe { block.add(16).write(37); }
    assert_eq!(unsafe { block.add(16).read() }, 37);
    default_release(true, block, || unsafe { raw_dealloc(block, layout) });
    assert_eq!(sample().unwrap(), before);

    // An over-aligned allocation may use an interior pointer. Only
    // accept it if the same raw pointer actually names a heap entry.
    let layout = Layout::from_size_align((2 << 20) + 4096, 4096).unwrap();
    let block = default_allocate(true, layout.size(), || unsafe { raw_alloc(layout) });
    assert!(!block.is_null());
    assert_eq!(block as usize % 4096, 0);
    let aligned = sample().unwrap();
    assert_eq!(aligned.candidates, before.candidates + 1);
    let heap = process_heap().unwrap() as *mut c_void;
    let independently_proved = commitment::walk_shared(heap, &[(block as usize, layout.size())]).unwrap();
    assert_eq!(aligned.measured - before.measured, independently_proved.len());
    default_release(true, block, || unsafe { raw_dealloc(block, layout) });
    assert_eq!(sample().unwrap(), before);
}
