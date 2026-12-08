//! Host copies of title buffers (decision 0007, step 3 and "Copies of title
//! memory"). Title buffers are title memory, which the host GPU cannot
//! read, so a buffer a draw uses gets a persistent host buffer of its size
//! on first use (system memory shaders may also write), and the ranges each
//! submission reads (vertex, index and constant data, buffer views) are
//! brought up to date from title memory before it runs: the 64 KiB pages
//! the title wrote since they were last copied ([`crate::watch`]: write
//! watching, or read-only guards on physical-page views), all of it where
//! neither works. A title GPU address inside the buffer is the same offset
//! in its copy. Ranges shaders write go back to title memory after the
//! submission ([`Shadow::gpu_writes`]).
//!
//! shortcut: only the ranges draws are known to read are brought up to
//! date (vertex and index buffer views, constant buffers in tables, root
//! descriptors, buffer views in tables); buffers read through directly
//! indexed heaps keep what their first use copied.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU8, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock};

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

use crate::host::{HostList, host};
use crate::watch::PAGE;

mod exact_write;
pub(crate) use exact_write::{ConfirmedCardWrite, ExactCpuWrite};

/// A title buffer's host copy.
pub(crate) struct Shadow {
    /// Title memory's pages of 4 KiB (from the one `start` lies in on), a bit
    /// each, that what shaders wrote was put into since a refresh last looked
    /// at them ([`Shadow::take_landed`]); empty until then.
    landings: Mutex<Vec<u64>>,
    /// Whether any is.
    landing: std::sync::atomic::AtomicBool,
    /// The bytes of `buffer`, once asked.
    width: std::sync::OnceLock<u64>,
    pub(crate) buffer: ID3D12Resource,
    data: *mut u8,
    gpu: u64,
    /// Where the title buffer starts and how long it is.
    start: u64,
    len: u64,
    /// Per page of title memory from `start`'s on: the write-watch asking
    /// after which it was last copied (0: never).
    copied: Mutex<Vec<u64>>,
    /// Two ranges of title memory taken whole, the last one and the longest,
    /// and the asking after which each was ([`Shadow::copy_stale`]). A page
    /// a range holds in part cannot say so in `copied`. Locked inside
    /// `copied`'s lock.
    ranged: Mutex<[(usize, usize, u64); 2]>,
    /// Whether the memory is write-watched: unknown, yes, no.
    watched: AtomicU8,
    /// Ranges shaders of a submission not yet copied back may be writing:
    /// title memory there is older than the copy.
    pending: Mutex<Vec<(usize, usize)>>,
    /// With [`relay`]: how many submissions not yet copied back declared
    /// each range of `pending` ([`Flights`]). Locked inside `pending`'s
    /// lock.
    flights: Mutex<Flights>,
    /// The copy's bytes before the submission ran, for the ranges its
    /// shaders write (`pending`), each at its offset in the copy: what the
    /// GPU wrote differs. Room for the whole copy; only those ranges' bytes
    /// are set (and read).
    before: Mutex<Option<Vec<u8>>>,
    /// Held shared while pieces of the copy are landed (`crate::land`), each
    /// its own bytes of it on several threads, and alone while title bytes
    /// go in under shader writes ([`Shadow::merge_under_writes`]), which
    /// takes `before`'s lock too. Taken ahead of that one.
    merging: RwLock<()>,
    /// With snapshots kept ([`keeps`]): which 64 KiB pieces of the snapshot
    /// hold the copy's bytes as they are now, and whether the snapshot is
    /// counted in [`KEPT_BYTES`].
    kept: Mutex<(Vec<bool>, bool)>,
    /// When the copy was last asked for (`crate::host::moment`): a window
    /// outside buffers nothing asked for in a while, and nothing holds, is
    /// let go ([`let_go_idle`]).
    used: AtomicU64,
    /// The lowest and highest title address asked for in the copy (a
    /// window is 4 MiB whatever was asked: measured for the memory line).
    asked: [AtomicU64; 2],
    /// Asks for the copy that gave no length (root views: they read from
    /// their address to the copy's end, whatever lies there).
    unsized_asks: AtomicU64,
    /// Whether shaders were ever declared to write it.
    written: std::sync::atomic::AtomicBool,
    /// A number no other copy has had. Its address is no name for a copy:
    /// one let go and another made may share it.
    id: u64,
    /// With [`cards`], for a big title buffer: `buffer` is in the card's
    /// own memory, and this is the rest of the copy.
    card: Option<Card>,
    /// A window of title memory outside buffers, not a title buffer's copy.
    window: bool,
    /// Of a copy with two sides: only the dwords the title changed go up,
    /// as with [`send_changed`] ([`by_address`]).
    changes_only: std::sync::atomic::AtomicBool,
    /// Whether its title memory is write-combined ([`Shadow::write_combined`]):
    /// 0 not known yet, 1 no, 2 yes.
    wc: AtomicU8,
    /// A window in card memory the CPU maps ([`window_mapped_for`]).
    mapped: bool,
    /// The title's pointer is already the native host resource's mapping:
    /// no second copy, write watch, snapshot or copy-back is needed.
    direct: bool,
    /// Keeps the native resource and its mapping alive while recorded lists
    /// still hold this Shadow.
    _native_owner: Option<Arc<crate::resource::NativeTitleBuffer>>,
    /// With `crate::inplace`: not a copy at all. `buffer` is placed in a
    /// heap opened on the title memory itself, so shaders read and write
    /// the title's own bytes and nothing is copied either way. The heap,
    /// and the bytes from the buffer's first byte to `start` (the heap
    /// begins on a 64 KiB line; a title buffer need not).
    place: Option<(windows::Win32::Graphics::Direct3D12::ID3D12Heap, u64, bool)>,
    /// Exact physical extent retained by this section placement.
    section: Option<crate::inplace::SectionBytes>,
    ring_occurrence: Option<crate::port::RingOccurrence>,
    /// Retains the virtual address exclusion for raw windows and native
    /// buffer copies even after their guest wrapper leaves the registry.
    _alias_span: Option<Arc<crate::resource::alias_ownership::SpanOwner>>,
}

/// What a copy in the card's memory ([`cards`]) has beside the buffer
/// shaders see.
struct Card {
    /// The CPU's side, in the PC's memory: what `data` maps. Title memory
    /// is copied into it as into any copy, and what changed in it goes to
    /// the card's side before the next submission.
    staging: CardCpu,
    /// The card side's bytes as they were when the submission's shaders
    /// started, in the card's memory too: made when shader writes are
    /// first declared for the copy, and compared with the card's side, on
    /// the card, after each submission that declares some.
    before: Mutex<Option<ID3D12Resource>>,
    /// Offsets of the copy whose bytes changed on the CPU's side and have
    /// not gone to the card's side yet.
    dirty: Mutex<Vec<(usize, usize)>>,
    /// With [`relay`]: the offsets that went from `dirty` to the card's
    /// side, each with the number of the send that took it
    /// ([`card_dirty`]), kept until a fetch sent after it has been merged.
    /// Locked inside `dirty`'s lock.
    sent: Mutex<SentRuns>,
    /// Whether something was put into `dirty` since it was last taken.
    touched: std::sync::atomic::AtomicBool,
    /// The copy itself, set once it is in an `Arc` ([`carded`]): put on
    /// [`TOUCHED`] when `touched` is set.
    me: std::sync::OnceLock<std::sync::Weak<Shadow>>,
    /// The buffers' bytes (the title buffer's, rounded up to 64 KiB).
    size: u64,
}

/// CPU storage need not itself be GPU-visible if every send freezes its
/// bytes into a submission-owned upload. Unlike a D3D12 mapping, this
/// private allocation can eventually support selective page reclamation.
/// Keep it fully committed here: GPU writeback and unknown stores need
/// the exact prior CPU baseline, even when guest pages disappear.
enum CardCpu {
    Mapped(ID3D12Resource),
    Private(PrivateCardCpu),
}

struct PrivateCardCpu {
    address: usize,
    size: usize,
    committed: AtomicUsize,
    pages: Mutex<PrivatePages>,
    /// A CPU access pins the address range while raw pointers are in use.
    /// A pressure sweep may only try (never wait for) the exclusive pin.
    access: RwLock<()>,
    reclaimable: bool,
    compressible: bool,
    last_access: AtomicU64,
}

#[derive(Default)]
struct PrivatePages {
    /// One bit per allocation-relative OS page, only for demand backing.
    committed: Vec<u64>,
    /// Lossless representation of a decommitted page.
    /// 0 means untouched; bit 32 marks a uniform historical pattern;
    /// bit 63 marks an index into the exact encoded page table.
    patterns: Vec<u64>,
    encoded: Vec<ColdRuns>,
    cursor: usize,
}

pub(crate) struct CpuAccess<'a> {
    ptr: *mut u8,
    _pin: Option<std::sync::RwLockReadGuard<'a, ()>>,
}

impl CpuAccess<'_> {
    pub(crate) fn ptr(&self) -> *mut u8 { self.ptr }
}

static PRIVATE_CARD_CPU_BYTES: AtomicU64 = AtomicU64::new(0);
static PRIVATE_CARD_CPU_RESERVED: AtomicU64 = AtomicU64::new(0);
static PRIVATE_CARD_CPU_RECLAIMED: AtomicU64 = AtomicU64::new(0);
static PRIVATE_CARD_CPU_RESTORED: AtomicU64 = AtomicU64::new(0);
static PRIVATE_CARD_CPU_METADATA: AtomicU64 = AtomicU64::new(0);
static PRIVATE_CARD_CPU_COMPRESSED: AtomicU64 = AtomicU64::new(0);
static PRIVATE_CARD_CPU_COMPRESSED_CHARGE: AtomicU64 = AtomicU64::new(0);

const COLD_RUN_TAG: u64 = 1 << 63;
const COLD_RUN_LIMIT: usize = 128;
const COLD_RUN_CAP: u64 = 32 << 20;
// One bounded contiguous decommit of at most the existing per-owner
// release allowance. Uniform pages require no encoded heap storage.
const COLD_UNIFORM_BATCH: usize = 128;
// Record tag within the encoded payload, independent of the page tag.
// An ordinary record stores (count, word); a reference stores
// (tag | count, distance in previously decoded words).
const COLD_REFERENCE: u64 = 1 << 63;

fn cold_word_slot(words: &[u32], at: usize) -> usize {
    let a = words[at].wrapping_mul(0x9e3779b1).rotate_left(13);
    let b = words[at + 1].wrapping_mul(0x85ebca6b);
    ((a ^ b) >> 24) as usize
}

/// Encode repeated words and repeated multiword sequences with fixed
/// bounded scratch. The hash selects one candidate only; every matched
/// word is compared exactly. Collisions may reduce savings, never alter
/// data. References are local to one page, including overlapping copies.
fn cold_word_records(words: &[u32], packed: &mut [u64; COLD_RUN_LIMIT]) -> Option<usize> {
    if words.len() != KERNEL_PAGE / 4 { return None; }
    let mut recent = [u16::MAX; 256];
    let mut count = 0;
    let mut at = 0;
    while at < words.len() {
        let word = words[at];
        let mut run = 1;
        while at + run < words.len() && words[at + run] == word { run += 1; }
        let mut matched = 0;
        let mut distance = 0;
        if at + 1 < words.len() {
            let prior = usize::from(recent[cold_word_slot(words, at)]);
            if prior < at {
                while at + matched < words.len() && words[prior + matched] == words[at + matched] {
                    matched += 1;
                }
                distance = at - prior;
            }
        }
        let (len, record) = if matched >= 2 && matched > run {
            (matched, COLD_REFERENCE | ((matched as u64) << 32) | distance as u64)
        } else {
            (run, ((run as u64) << 32) | u64::from(word))
        };
        *packed.get_mut(count)? = record;
        count += 1;
        for pos in at..at + len {
            if pos + 1 < words.len() {
                recent[cold_word_slot(words, pos)] = pos as u16;
            }
        }
        at += len;
    }
    (count >= 2).then_some(count)
}

/// Decode only internally authored records. Validate the entire shape
/// before touching the output; no allocations or source-page reads are
/// needed after the OS commits a previously cold page.
fn restore_cold_words(records: &[u64], words: &mut [u32]) -> bool {
    if words.len() != KERNEL_PAGE / 4 || records.is_empty() || records.len() > COLD_RUN_LIMIT {
        return false;
    }
    let mut at = 0usize;
    for &record in records {
        let len = ((record & !COLD_REFERENCE) >> 32) as usize;
        let value = record as u32 as usize;
        if len == 0 || len > words.len() - at
            || (record & COLD_REFERENCE != 0 && (value == 0 || value > at)) {
            return false;
        }
        at += len;
    }
    if at != words.len() { return false; }
    let mut at = 0;
    for &record in records {
        let len = ((record & !COLD_REFERENCE) >> 32) as usize;
        let value = record as u32;
        if record & COLD_REFERENCE != 0 {
            let distance = value as usize;
            for _ in 0..len {
                words[at] = words[at - distance];
                at += 1;
            }
        } else {
            words[at..at + len].fill(value);
            at += len;
        }
    }
    true
}

struct ColdRuns {
    page: usize,
    runs: Vec<u64>,
    charge: u64,
}

impl ColdRuns {
    /// A bounded, exact word-run/reference representation. Never allocate a page's
    /// worth of replacement bytes just to remove its existing commitment.
    fn encode(page: usize, words: &[u32]) -> Option<Self> {
        Self::encode_with_cap(page, words, COLD_RUN_CAP)
    }

    fn encode_with_cap(page: usize, words: &[u32], cap: u64) -> Option<Self> {
        let mut packed = [0u64; COLD_RUN_LIMIT];
        let count = cold_word_records(words, &mut packed)?;
        let bytes = (count * 8) as u64;
        let charge = bytes + std::mem::size_of::<Self>() as u64;
        if bytes > 1024 || PRIVATE_CARD_CPU_COMPRESSED_CHARGE.fetch_update(
            Ordering::AcqRel, Ordering::Relaxed,
            |used| used.checked_add(charge).filter(|&next| next <= cap)
        ).is_err() { return None; }
        // Reserve the replacement's logical charge BEFORE allocating.
        // The partially constructed owner refunds it on every refusal.
        // A larger allocator-reported capacity must fit the cap too.
        let mut encoded = Self { page, runs: Vec::new(), charge };
        encoded.runs.try_reserve_exact(count).ok()?;
        let actual = (encoded.runs.capacity() * 8) as u64;
        PRIVATE_CARD_CPU_COMPRESSED.fetch_add(actual, Ordering::Relaxed);
        if actual > 1024 { return None; }
        let extra = actual.checked_sub(bytes)?;
        if extra != 0 {
            PRIVATE_CARD_CPU_COMPRESSED_CHARGE.fetch_update(
                Ordering::AcqRel, Ordering::Relaxed,
                |used| used.checked_add(extra).filter(|&next| next <= cap)
            ).ok()?;
            encoded.charge += extra;
        }
        encoded.runs.extend_from_slice(&packed[..count]);
        Some(encoded)
    }

    fn restore(&self, words: &mut [u32]) {
        assert!(restore_cold_words(&self.runs, words), "invalid internal cold mirror records");
    }
}

impl Drop for ColdRuns {
    fn drop(&mut self) {
        let bytes = (self.runs.capacity() * 8) as u64;
        self.runs = Vec::new();
        PRIVATE_CARD_CPU_COMPRESSED.fetch_sub(bytes, Ordering::Relaxed);
        PRIVATE_CARD_CPU_COMPRESSED_CHARGE.fetch_sub(self.charge, Ordering::AcqRel);
        if bytes != 0 { crate::residency::note_host_commit_changed(); }
    }
}

impl PrivatePages {
    fn metadata_bytes(&self) -> u64 {
        ((self.committed.capacity() + self.patterns.capacity()) * 8
            + self.encoded.capacity() * std::mem::size_of::<ColdRuns>()) as u64
    }

    fn prepare_encoded(&mut self, page: usize, words: &[u32]) -> Option<ColdRuns> {
        // Limit per-owner metadata and lookup work. Allocation failures
        // leave the original committed page completely untouched.
        if self.encoded.len() >= 4096 { return None; }
        let candidate = ColdRuns::encode(page, words)?;
        let before = self.metadata_bytes();
        self.encoded.try_reserve(1).ok()?;
        PRIVATE_CARD_CPU_METADATA.fetch_add(self.metadata_bytes() - before, Ordering::Relaxed);
        Some(candidate)
    }

    fn restore_encoded(&mut self, page: usize, tag: u64, words: &mut [u32]) {
        let index = (tag & !COLD_RUN_TAG) as usize;
        assert_eq!(self.encoded[index].page, page);
        let entry = self.encoded.swap_remove(index);
        if let Some(moved) = self.encoded.get(index) {
            self.patterns[moved.page] = COLD_RUN_TAG | index as u64;
        }
        entry.restore(words);
        if self.encoded.is_empty() {
            let before = self.metadata_bytes();
            self.encoded = Vec::new();
            PRIVATE_CARD_CPU_METADATA.fetch_sub(before - self.metadata_bytes(), Ordering::Relaxed);
        }
    }

    fn retire_uniform(&mut self, first: usize, patterns: &[u32],
        decommit: impl FnOnce() -> bool) -> usize {
        let Some(end) = first.checked_add(patterns.len()) else { return 0; };
        if patterns.is_empty() || end > self.patterns.len()
            || (first..end).any(|page| self.patterns[page] != 0
                || self.committed[page / 64] & (1 << (page % 64)) == 0)
            || !decommit() { return 0; }
        for (page, &pattern) in (first..end).zip(patterns) {
            self.patterns[page] = (1u64 << 32) | u64::from(pattern);
            self.committed[page / 64] &= !(1 << (page % 64));
        }
        patterns.len()
    }
}

pub(crate) fn private_card_cpu_bytes() -> u64 {
    PRIVATE_CARD_CPU_BYTES.load(Ordering::Relaxed)
}

pub(crate) fn private_card_cpu_reserved() -> u64 {
    PRIVATE_CARD_CPU_RESERVED.load(Ordering::Relaxed)
}

pub(crate) fn private_card_cpu_reclaim_stats() -> [u64; 3] {
    [PRIVATE_CARD_CPU_RECLAIMED.load(Ordering::Relaxed),
     PRIVATE_CARD_CPU_RESTORED.load(Ordering::Relaxed),
     PRIVATE_CARD_CPU_METADATA.load(Ordering::Relaxed)]
}

pub(crate) fn private_card_cpu_compressed_bytes() -> u64 {
    PRIVATE_CARD_CPU_COMPRESSED.load(Ordering::Relaxed)
}

fn repeated_page_pattern(words: &[u32]) -> Option<u32> {
    let &first = words.first()?;
    words.iter().all(|&word| word == first).then_some(first)
}

impl PrivateCardCpu {
    fn allocate(size: u64, demand: bool) -> Option<Self> {
        Self::allocate_with_reclaim(size, demand, demand && cold_card_cpu_on())
    }

    fn allocate_with_reclaim(size: u64, demand: bool, reclaimable: bool) -> Option<Self> {
        Self::allocate_with_policy(size, demand, reclaimable, reclaimable && cold_runs_on())
    }

    fn allocate_with_policy(size: u64, demand: bool, reclaimable: bool, compressible: bool) -> Option<Self> {
        use windows_sys::Win32::System::Memory::{VirtualAlloc, MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE};
        let size = usize::try_from(size).ok()?.checked_add(KERNEL_PAGE - 1)? & !(KERNEL_PAGE - 1);
        if size == 0 || size > isize::MAX as usize || reclaimable && !demand
            || compressible && !reclaimable { return None; }
        let mut pages = PrivatePages::default();
        if demand {
            let words = (size / KERNEL_PAGE).div_ceil(64);
            pages.committed.try_reserve_exact(words).ok()?;
            pages.committed.resize(words, 0);
        }
        if reclaimable {
            let n = size / KERNEL_PAGE;
            pages.patterns.try_reserve_exact(n).ok()?;
            pages.patterns.resize(n, 0);
        }
        // SAFETY: fresh private zero-initialized allocation owned by Self.
        let flags = MEM_RESERVE | if demand { 0 } else { MEM_COMMIT };
        // Demand-only reservations have no committed payload yet. Charge
        // eager mirror bytes at the actual OS allocation boundary.
        let growth = if demand { None } else {
            Some(crate::residency::begin_private_mirror_growth(size, KERNEL_PAGE, false)?)
        };
        let address = unsafe { VirtualAlloc(std::ptr::null(), size, flags, PAGE_READWRITE) } as usize;
        if address == 0 {
            if unsafe { windows_sys::Win32::Foundation::GetLastError() }
                == windows_sys::Win32::Foundation::ERROR_COMMITMENT_LIMIT {
                crate::residency::note_host_commit_limit();
            }
            return None;
        }
        drop(growth);
        let committed = if demand { 0 } else { size };
        PRIVATE_CARD_CPU_RESERVED.fetch_add(size as u64, Ordering::Relaxed);
        PRIVATE_CARD_CPU_BYTES.fetch_add(committed as u64, Ordering::Relaxed);
        PRIVATE_CARD_CPU_METADATA.fetch_add(pages.metadata_bytes(), Ordering::Relaxed);
        Some(Self { address, size, committed: AtomicUsize::new(committed), pages: Mutex::new(pages),
            access: RwLock::new(()), reclaimable, compressible, last_access: AtomicU64::new(crate::host::coarse_ms()) })
    }

    fn data(&self) -> *mut u8 { self.address as *mut u8 }

    fn pin(&self) -> Option<std::sync::RwLockReadGuard<'_, ()>> {
        self.reclaimable.then(|| {
            let pin = self.access.read().unwrap_or_else(|e| e.into_inner());
            self.last_access.store(crate::host::coarse_ms(), Ordering::Relaxed);
            pin
        })
    }

    /// Commit missing pages before any slice is formed. A preserved page
    /// is restored from its exact pattern, never from current guest bytes.
    /// Callers of reclaimable mirrors hold an access pin throughout.
    fn ensure(&self, at: usize, len: usize) -> bool {
        use windows_sys::Win32::System::Memory::{VirtualAlloc, MEM_COMMIT, PAGE_READWRITE};
        let Some(end) = at.checked_add(len).filter(|&end| end <= self.size) else { return false; };
        if len == 0 || self.committed.load(Ordering::Acquire) == self.size { return true; }
        let mut pages = self.pages.lock().unwrap_or_else(|e| e.into_inner());
        let last = end.div_ceil(KERNEL_PAGE);
        let mut page = at / KERNEL_PAGE;
        while page < last {
            if pages.committed[page / 64] & (1 << (page % 64)) != 0 {
                page += 1;
                continue;
            }
            let first = page;
            while page < last && pages.committed[page / 64] & (1 << (page % 64)) == 0 {
                page += 1;
            }
            let bytes = (page - first) * KERNEL_PAGE;
            let address = self.address + first * KERNEL_PAGE;
            // Required recommit must remain possible during speculative
            // cooldown. Account only the missing pages, never the entire
            // reserved mirror or pages already present in the OS sample.
            let Some(growth) = crate::residency::begin_private_mirror_growth(bytes, KERNEL_PAGE, true)
                else { return false; };
            // SAFETY: exact missing run within this live reservation. The
            // mutex excludes concurrent commits; earlier successful runs
            // remain valid even if a subsequent run cannot be committed.
            if unsafe { VirtualAlloc(address as *const _, bytes, MEM_COMMIT, PAGE_READWRITE) } as usize != address {
                if unsafe { windows_sys::Win32::Foundation::GetLastError() }
                    == windows_sys::Win32::Foundation::ERROR_COMMITMENT_LIMIT {
                    crate::residency::note_host_commit_limit();
                }
                return false;
            }
            drop(growth);
            for i in first..page {
                if let Some(&pattern) = pages.patterns.get(i) {
                    if pattern != 0 {
                        if pattern & COLD_RUN_TAG != 0 {
                            // SAFETY: newly committed page, ledger lock
                            // and access pin prevent premature exposure.
                            let words = unsafe { std::slice::from_raw_parts_mut((self.address + i * KERNEL_PAGE) as *mut u32, KERNEL_PAGE / 4) };
                            pages.restore_encoded(i, pattern, words);
                        } else if pattern as u32 != 0 {
                            // SAFETY: freshly committed aligned private page;
                            // no other caller can expose it until this ledger
                            // records its reconstructed contents.
                            unsafe { std::slice::from_raw_parts_mut((self.address + i * KERNEL_PAGE) as *mut u32, KERNEL_PAGE / 4) }.fill(pattern as u32);
                        }
                        pages.patterns[i] = 0;
                        PRIVATE_CARD_CPU_RESTORED.fetch_add(KERNEL_PAGE as u64, Ordering::Relaxed);
                    }
                }
                pages.committed[i / 64] |= 1 << (i % 64);
            }
            self.committed.fetch_add(bytes, Ordering::Release);
            PRIVATE_CARD_CPU_BYTES.fetch_add(bytes as u64, Ordering::Relaxed);
        }
        true
    }

    /// Release only exactly representable pages; do not hash or approximate
    /// arbitrary contents. Both scan work and successful release are capped.
    fn reclaim_uniform(&self, pages: &mut PrivatePages, first: usize, patterns: &[u32]) -> usize {
        use windows_sys::Win32::System::Memory::{VirtualFree, MEM_DECOMMIT};
        // SAFETY: one contiguous range of exactly representable, committed
        // pages within this reservation, under the exclusive access pin
        // and page-ledger lock. Publish only after the whole call succeeds.
        let released = pages.retire_uniform(first, patterns, || unsafe {
            VirtualFree((self.address + first * KERNEL_PAGE) as *mut _,
                patterns.len() * KERNEL_PAGE, MEM_DECOMMIT) != 0
        });
        let bytes = released * KERNEL_PAGE;
        if bytes != 0 {
            crate::residency::note_host_commit_changed();
            self.committed.fetch_sub(bytes, Ordering::Release);
            PRIVATE_CARD_CPU_BYTES.fetch_sub(bytes as u64, Ordering::Relaxed);
            PRIVATE_CARD_CPU_RECLAIMED.fetch_add(bytes as u64, Ordering::Relaxed);
        }
        released
    }

    fn reclaim_cold(&self, now: u64, scan: usize, release: usize) -> (usize, usize) {
        use windows_sys::Win32::System::Memory::{VirtualFree, MEM_DECOMMIT};
        if !self.reclaimable || scan == 0 || release == 0
            || self.committed.load(Ordering::Acquire) == 0
            || now.saturating_sub(self.last_access.load(Ordering::Relaxed)) < 5000 {
            return (0, 0);
        }
        let Ok(_exclusive) = self.access.try_write() else { return (0, 0); };
        if now.saturating_sub(self.last_access.load(Ordering::Relaxed)) < 5000 { return (0, 0); }
        let Ok(mut pages) = self.pages.try_lock() else { return (0, 0); };
        if self.committed.load(Ordering::Acquire) == 0 { return (0, 0); }
        let count = self.size / KERNEL_PAGE;
        let mut scanned = 0;
        let mut released = 0;
        let mut uniform = [0u32; COLD_UNIFORM_BATCH];
        let mut first = 0;
        let mut pending = 0;
        while scanned < scan.min(count) && released < release {
            let page = pages.cursor;
            // Do not cross the end of the reservation or an unexamined
            // hole, and never prepare more than the remaining allowance.
            if pending != 0 && (page != first + pending
                || pending == COLD_UNIFORM_BATCH || pending == release - released) {
                released += self.reclaim_uniform(&mut pages, first, &uniform[..pending]);
                pending = 0;
                if released == release { break; }
            }
            if pages.committed[page / 64] & (1 << (page % 64)) == 0 {
                if pending != 0 {
                    released += self.reclaim_uniform(&mut pages, first, &uniform[..pending]);
                    pending = 0;
                }
                // Advance through the known uncommitted bitmap prefix
                // without per-page work, preserving the logical scan
                // allowance and the exact next-page resume cursor.
                let holes = (pages.committed[page / 64] >> (page % 64)).trailing_zeros() as usize;
                let skip = holes.min(64 - page % 64).min(count - page)
                    .min(scan.min(count) - scanned);
                pages.cursor = (page + skip) % count;
                scanned += skip;
                continue;
            }
            pages.cursor = (page + 1) % count;
            scanned += 1;
            let address = self.address + page * KERNEL_PAGE;
            // SAFETY: committed page, exclusive access pin and ledger lock.
            let words = unsafe { std::slice::from_raw_parts(address as *const u32, KERNEL_PAGE / 4) };
            if let Some(pattern) = repeated_page_pattern(words) {
                if pending == 0 { first = page; }
                uniform[pending] = pattern;
                pending += 1;
                continue;
            }
            if pending != 0 {
                released += self.reclaim_uniform(&mut pages, first, &uniform[..pending]);
                pending = 0;
            }
            let encoded = if self.compressible {
                pages.prepare_encoded(page, words)
            } else { None };
            let Some(encoded) = encoded else { continue; };
            // SAFETY: exact private page with no outstanding CPU pointers.
            if unsafe { VirtualFree(address as *mut _, KERNEL_PAGE, MEM_DECOMMIT) } == 0 { continue; }
            crate::residency::note_host_commit_changed();
            let index = pages.encoded.len();
            pages.encoded.push(encoded);
            pages.patterns[page] = COLD_RUN_TAG | index as u64;
            pages.committed[page / 64] &= !(1 << (page % 64));
            self.committed.fetch_sub(KERNEL_PAGE, Ordering::Release);
            PRIVATE_CARD_CPU_BYTES.fetch_sub(KERNEL_PAGE as u64, Ordering::Relaxed);
            PRIVATE_CARD_CPU_RECLAIMED.fetch_add(KERNEL_PAGE as u64, Ordering::Relaxed);
            released += 1;
        }
        if pending != 0 {
            released += self.reclaim_uniform(&mut pages, first, &uniform[..pending]);
        }
        (scanned, released)
    }
}

impl Drop for PrivateCardCpu {
    fn drop(&mut self) {
        use windows_sys::Win32::System::Memory::{VirtualFree, MEM_RELEASE};
        // SAFETY: the exact owned reservation; all Arc-held readers are gone.
        if unsafe { VirtualFree(self.address as *mut _, 0, MEM_RELEASE) } != 0 {
            if *self.committed.get_mut() != 0 { crate::residency::note_host_commit_changed(); }
            PRIVATE_CARD_CPU_BYTES.fetch_sub(*self.committed.get_mut() as u64, Ordering::Relaxed);
            PRIVATE_CARD_CPU_RESERVED.fetch_sub(self.size as u64, Ordering::Relaxed);
        }
        let pages = self.pages.get_mut().unwrap_or_else(|e| e.into_inner());
        PRIVATE_CARD_CPU_METADATA.fetch_sub(pages.metadata_bytes(), Ordering::Relaxed);
    }
}

impl CardCpu {
    fn resource(&self) -> Option<&ID3D12Resource> {
        match self { Self::Mapped(resource) => Some(resource), Self::Private(_) => None }
    }
    fn exclusive(&self) -> bool {
        self.resource().is_none_or(|resource| crate::host::references(resource) == 1)
    }
}

fn private_card_cpu_enabled(requested: bool, immutable_sends: bool, checker: bool) -> bool {
    requested && immutable_sends && !checker
}

fn private_card_cpu_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| private_card_cpu_enabled(
        std::env::var_os("VICTORY_HYDRA_PRIVATE_CARD_CPU").is_some_and(|v| v == "1"),
        crate::host::immutable_card_sends(), crate::host::upcheck::on()))
}

fn demand_card_cpu_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_HYDRA_DEMAND_CPU_COMMIT").is_some_and(|v| v == "1"))
}

fn cold_card_cpu_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_HYDRA_COLD_CPU_RECLAIM").is_some_and(|v| v == "1"))
}

fn cold_runs_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_HYDRA_COLD_CPU_RUNS").is_some_and(|v| v == "1"))
}

/// Select only a real local card allocation. The shared-card fallback,
/// raw-address arenas and one-sided/placed/native copies retain their
/// original backing. If private allocation refuses, return the exact
/// local allocation charge before the caller takes its ordinary path.
fn private_card_shadow(start: u64, len: u64, size: u64, window: bool) -> Option<Arc<Shadow>> {
    let demand = demand_card_cpu_on();
    if !private_card_cpu_on() || size < 64 << 10 || size >= 1 << 30 || len == 0 || len > size
        || !crate::residency::private_mirror_room(if demand { KERNEL_PAGE as u64 } else { size }) { return None; }
    let buffer = if window { window_room_for(size)? } else { card_room_for(size)? };
    let Some(cpu) = PrivateCardCpu::allocate(size, demand) else {
        // This candidate was never published or issued. Release our
        // native owner before refunding the logical card reservation.
        // The backing pool still tracks any deferred physical release.
        drop(buffer);
        if window { WINDOW_CARD_BYTES.fetch_sub(size, Ordering::Relaxed); }
        else { CARD_BYTES[0].fetch_sub(size, Ordering::Relaxed); }
        return None;
    };
    let data = cpu.data();
    // SAFETY: live resource owned by the new shadow.
    let gpu = unsafe { buffer.GetGPUVirtualAddress() };
    crate::host::name(&buffer, || "title buffer with private CPU mirror".into());
    let mut shadow = Shadow::new(buffer, data, gpu, start, len);
    shadow.window = window;
    shadow.card = Some(Card {
        staging: CardCpu::Private(cpu), before: Mutex::default(),
        dirty: Mutex::default(), sent: Mutex::default(), touched: Default::default(),
        me: std::sync::OnceLock::new(), size,
    });
    let shadow = Arc::new(shadow);
    carded(&shadow);
    Some(shadow)
}

#[test]
fn cpu_b99_private_card_backing_requires_immutable_send_and_no_gpu_checker() {
    assert!(private_card_cpu_enabled(true, true, false));
    assert!(!private_card_cpu_enabled(false, true, false));
    assert!(!private_card_cpu_enabled(true, false, false));
    assert!(!private_card_cpu_enabled(true, true, true));
}

#[test]
fn cpu_b99_private_card_cpu_exact_commit_and_lifetime() {
    let before = private_card_cpu_bytes();
    assert!(PrivateCardCpu::allocate(0, false).is_none());
    assert!(PrivateCardCpu::allocate(u64::MAX, false).is_none());
    {
        let cpu = PrivateCardCpu::allocate(4097, false).unwrap();
        assert_eq!(cpu.size, 8192);
        assert_eq!(private_card_cpu_bytes() - before, 8192);
        // SAFETY: CPU-only test of our own exact committed allocation.
        let bytes = unsafe { std::slice::from_raw_parts_mut(cpu.data(), cpu.size) };
        assert!(bytes.iter().all(|&b| b == 0));
        bytes[4096] = 71;
        assert_eq!(bytes[4096], 71);
    }
    assert_eq!(private_card_cpu_bytes(), before);
}

#[test]
fn cpu_b100_demand_private_pages_commit_once_and_preserve_history() {
    let before = private_card_cpu_bytes();
    let reserved = private_card_cpu_reserved();
    {
        let cpu = PrivateCardCpu::allocate(70 * 4096, true).unwrap();
        assert_eq!(private_card_cpu_bytes(), before);
        assert_eq!(private_card_cpu_reserved() - reserved, 70 * 4096);
        assert!(cpu.ensure(4095, 2));
        assert_eq!(cpu.committed.load(Ordering::Acquire), 8192);
        // SAFETY: these two pages were committed above.
        unsafe {
            assert_eq!(cpu.data().add(4095).read(), 0);
            cpu.data().add(4095).write(71);
        }
        assert!(cpu.ensure(4096, 1));
        assert!(cpu.ensure(63 * 4096, 3 * 4096));
        assert_eq!(cpu.committed.load(Ordering::Acquire), 5 * 4096);
        assert!(cpu.ensure(0, 70 * 4096));
        assert_eq!(private_card_cpu_bytes() - before, 70 * 4096);
        assert!(cpu.ensure(70 * 4096, 0));
        assert!(!cpu.ensure(70 * 4096, 1));
        assert!(!cpu.ensure(usize::MAX, 2));
        // SAFETY: all pages are now committed; earlier bytes survive.
        unsafe { assert_eq!(cpu.data().add(4095).read(), 71); }
    }
    assert_eq!(private_card_cpu_bytes(), before);
    assert_eq!(private_card_cpu_reserved(), reserved);
}

#[test]
fn cpu_b101_cold_private_reclaim_restores_exact_patterns_and_excludes_access_pins() {
    use windows_sys::Win32::System::Memory::{VirtualQuery, MEMORY_BASIC_INFORMATION, MEM_COMMIT, MEM_RESERVE};
    let before = private_card_cpu_bytes();
    let reserved = private_card_cpu_reserved();
    let stats = private_card_cpu_reclaim_stats();
    {
        let cpu = PrivateCardCpu::allocate_with_policy(4 * 4096, true, true, false).unwrap();
        let pin = cpu.pin().unwrap();
        assert!(cpu.ensure(0, 3 * 4096));
        // SAFETY: all three pages were committed above, and pin excludes
        // reclamation for the entire duration of these accesses.
        unsafe {
            std::slice::from_raw_parts_mut(cpu.data().add(4096).cast::<u32>(), 1024).fill(0x12345678);
            cpu.data().add(8192 + 17).write(99);
        }
        let now = cpu.last_access.load(Ordering::Relaxed) + 6000;
        assert_eq!(cpu.reclaim_cold(now, 4, 4), (0, 0));
        drop(pin);
        assert_eq!(cpu.reclaim_cold(now - 2000, 4, 4), (0, 0));
        assert_eq!(cpu.reclaim_cold(now, 4, 4), (4, 2));
        assert_eq!(private_card_cpu_bytes() - before, 4096);
        // The zero page and repeated nonzero pattern are actually reserved,
        // not just marked reclaimed in our logical ledger.
        for (offset, state) in [(0, MEM_RESERVE), (4096, MEM_RESERVE), (8192, MEM_COMMIT), (12288, MEM_RESERVE)] {
            let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
            assert_ne!(unsafe { VirtualQuery(cpu.data().add(offset).cast(), &mut info, std::mem::size_of_val(&info)) }, 0);
            assert_eq!(info.State, state);
        }
        let pin = cpu.pin().unwrap();
        assert!(cpu.ensure(4095, 4098));
        assert_eq!(private_card_cpu_bytes() - before, 3 * 4096);
        unsafe {
            assert!(std::slice::from_raw_parts(cpu.data(), 4096).iter().all(|&b| b == 0));
            assert!(std::slice::from_raw_parts(cpu.data().add(4096).cast::<u32>(), 1024).iter().all(|&w| w == 0x12345678));
            assert_eq!(cpu.data().add(8192 + 17).read(), 99);
        }
        drop(pin);
        let current = private_card_cpu_reclaim_stats();
        assert_eq!(current[0] - stats[0], 8192);
        assert_eq!(current[1] - stats[1], 8192);
        assert!(current[2] > stats[2]);
    }
    assert_eq!(private_card_cpu_bytes(), before);
    assert_eq!(private_card_cpu_reserved(), reserved);
    assert_eq!(private_card_cpu_reclaim_stats()[2], stats[2]);
}

#[test]
fn cpu_b137_uniform_batch_preserves_failed_range_and_exact_wrapped_restore() {
    let mut pages = PrivatePages {
        committed: vec![0b1111],
        patterns: vec![0; 4],
        ..Default::default()
    };
    let calls = std::cell::Cell::new(0);
    let patterns = [0, 0x12345678, 0xffffffff];
    assert_eq!(pages.retire_uniform(1, &patterns, || {
        calls.set(calls.get() + 1);
        false
    }), 0);
    assert_eq!(pages.committed, [0b1111]);
    assert_eq!(pages.patterns, [0; 4]);
    assert_eq!(pages.retire_uniform(1, &patterns, || {
        calls.set(calls.get() + 1);
        true
    }), 3);
    assert_eq!(calls.get(), 2);
    assert_eq!(pages.committed, [1]);
    assert_eq!(pages.patterns, [0, 1 << 32, (1 << 32) | 0x12345678, (1 << 32) | 0xffffffff]);
    assert_eq!(pages.retire_uniform(0, &[1, 2], || panic!("cold range must refuse before decommit")), 0);

    let before = private_card_cpu_bytes();
    {
        let cpu = PrivateCardCpu::allocate_with_policy(6 * KERNEL_PAGE as u64, true, true, false).unwrap();
        let pin = cpu.pin().unwrap();
        for page in [0usize, 1, 4, 5] {
            assert!(cpu.ensure(page * KERNEL_PAGE, KERNEL_PAGE));
            unsafe {
                std::slice::from_raw_parts_mut(cpu.data().add(page * KERNEL_PAGE).cast::<u32>(), KERNEL_PAGE / 4)
                    .fill(0x11223344u32.wrapping_mul(page as u32 + 1));
            }
        }
        cpu.pages.lock().unwrap().cursor = 4;
        let now = cpu.last_access.load(Ordering::Relaxed) + 6000;
        drop(pin);
        assert_eq!(cpu.reclaim_cold(now, 6, 3), (3, 3));
        assert_eq!(cpu.committed.load(Ordering::Acquire), KERNEL_PAGE);
        assert_eq!(cpu.pages.lock().unwrap().cursor, 1);
        let _pin = cpu.pin().unwrap();
        for page in [5usize, 0, 4, 1] {
            assert!(cpu.ensure(page * KERNEL_PAGE, KERNEL_PAGE));
            let expected = 0x11223344u32.wrapping_mul(page as u32 + 1);
            assert!(unsafe {
                std::slice::from_raw_parts(cpu.data().add(page * KERNEL_PAGE).cast::<u32>(), KERNEL_PAGE / 4)
            }.iter().all(|&word| word == expected));
        }
        assert_eq!(cpu.committed.load(Ordering::Acquire), 4 * KERNEL_PAGE);
    }
    assert_eq!(private_card_cpu_bytes(), before);
}

#[test]
fn cpu_b105_cold_nonuniform_pages_restore_exactly_and_release_backing() {
    let before = private_card_cpu_bytes();
    let stats = private_card_cpu_reclaim_stats();
    let compressed = private_card_cpu_compressed_bytes();
    let charge = PRIVATE_CARD_CPU_COMPRESSED_CHARGE.load(Ordering::Relaxed);
    {
        let cpu = PrivateCardCpu::allocate_with_policy(4 * 4096, true, true, true).unwrap();
        let pin = cpu.pin().unwrap();
        assert!(cpu.ensure(0, 4 * 4096));
        // Each page has distinct content. The final page is intentionally
        // incompressible in our bounded format.
        let expected: Vec<u32> = (0..4096u32).map(|i| match i / 1024 {
            0 => i / 128, 1 => 0xa1234567 ^ (i / 256),
            2 => if i % 1024 < 512 { 0 } else { 0xdeadbeef },
            _ => i,
        }).collect();
        unsafe { std::slice::from_raw_parts_mut(cpu.data().cast::<u32>(), expected.len()) }
            .copy_from_slice(&expected);
        let now = cpu.last_access.load(Ordering::Relaxed) + 6000;
        assert_eq!(cpu.reclaim_cold(now, 4, 4), (0, 0));
        drop(pin);
        assert_eq!(cpu.reclaim_cold(now, 4, 4), (4, 3));
        assert_eq!(private_card_cpu_bytes() - before, 4096);
        assert!(private_card_cpu_compressed_bytes() > compressed);
        assert!(private_card_cpu_compressed_bytes() - compressed <= 3 * 1024);
        let pin = cpu.pin().unwrap();
        // Restore in an order that forces relocation of an encoded
        // entry; its original page must still resolve correctly.
        for page in [0, 2, 1] {
            assert!(cpu.ensure(page * 4096 + 7, 1));
            let actual = unsafe { std::slice::from_raw_parts(cpu.data().add(page * 4096).cast::<u32>(), 1024) };
            assert_eq!(actual, &expected[page*1024..(page+1)*1024]);
        }
        let actual = unsafe { std::slice::from_raw_parts(cpu.data().cast::<u32>(), expected.len()) };
        assert_eq!(actual, expected);
        assert_eq!(private_card_cpu_compressed_bytes(), compressed);
        drop(pin);
        // Destruction of a still-cold owner also drops its exact backing.
        let now = cpu.last_access.load(Ordering::Relaxed) + 6000;
        assert_eq!(cpu.reclaim_cold(now, 4, 1).1, 1);
        assert!(private_card_cpu_compressed_bytes() > compressed);
    }
    assert_eq!(private_card_cpu_bytes(), before);
    assert_eq!(private_card_cpu_compressed_bytes(), compressed);
    assert_eq!(PRIVATE_CARD_CPU_COMPRESSED_CHARGE.load(Ordering::Relaxed), charge);
    assert_eq!(private_card_cpu_reclaim_stats()[2], stats[2]);
}

#[test]
fn cpu_b115_cold_references_restore_nonuniform_repeated_page_without_new_backing() {
    use windows_sys::Win32::System::Memory::{VirtualQuery, MEMORY_BASIC_INFORMATION, MEM_RESERVE};
    let before = private_card_cpu_bytes();
    let compressed = private_card_cpu_compressed_bytes();
    let charge = PRIVATE_CARD_CPU_COMPRESSED_CHARGE.load(Ordering::Relaxed);
    let mut packed = [0u64; COLD_RUN_LIMIT];
    let repeated: Vec<u32> = (0..1024).map(|i| (i % 17u32).wrapping_mul(0x91234cde)).collect();
    let n = cold_word_records(&repeated, &mut packed).unwrap();
    assert!(n <= 24);
    assert!(packed[..n].iter().any(|&record| record & COLD_REFERENCE != 0));
    let mut output = [0xaabbccdd; 1024];
    assert!(restore_cold_words(&packed[..n], &mut output));
    assert_eq!(output.as_slice(), repeated.as_slice());
    // Refuse malformed references before mutating even the first word.
    output.fill(0xaabbccdd);
    assert!(!restore_cold_words(&[COLD_REFERENCE | (1024u64 << 32) | 1], &mut output));
    assert!(output.iter().all(|&word| word == 0xaabbccdd));
    assert!(!restore_cold_words(&[1u64 << 32, COLD_REFERENCE | (1023u64 << 32) | 2], &mut output));
    assert!(output.iter().all(|&word| word == 0xaabbccdd));
    let unique: Vec<u32> = (0..1024).map(|i| i ^ 0xabcdef00).collect();
    assert!(cold_word_records(&unique, &mut packed).is_none());
    {
        let cpu = PrivateCardCpu::allocate_with_policy(8192, true, true, true).unwrap();
        let pin = cpu.pin().unwrap();
        assert!(cpu.ensure(0, 8192));
        unsafe {
            std::slice::from_raw_parts_mut(cpu.data().cast::<u32>(), 1024).copy_from_slice(&repeated);
            std::slice::from_raw_parts_mut(cpu.data().add(4096).cast::<u32>(), 1024).copy_from_slice(&unique);
        }
        let now = cpu.last_access.load(Ordering::Relaxed) + 6000;
        assert_eq!(cpu.reclaim_cold(now, 2, 2), (0, 0));
        drop(pin);
        assert_eq!(cpu.reclaim_cold(now, 2, 2), (2, 1));
        assert_eq!(private_card_cpu_bytes() - before, 4096);
        assert!(private_card_cpu_compressed_bytes() - compressed <= 24 * 8);
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        assert_ne!(unsafe { VirtualQuery(cpu.data().cast(), &mut info, std::mem::size_of_val(&info)) }, 0);
        assert_eq!(info.State, MEM_RESERVE);
        let _pin = cpu.pin().unwrap();
        assert!(cpu.ensure(7, 1));
        assert_eq!(unsafe { std::slice::from_raw_parts(cpu.data().cast::<u32>(), 1024) }, repeated.as_slice());
        assert_eq!(unsafe { std::slice::from_raw_parts(cpu.data().add(4096).cast::<u32>(), 1024) }, unique.as_slice());
        assert_eq!(private_card_cpu_compressed_bytes(), compressed);
    }
    assert_eq!(private_card_cpu_bytes(), before);
    assert_eq!(PRIVATE_CARD_CPU_COMPRESSED_CHARGE.load(Ordering::Relaxed), charge);
}

#[test]
fn cpu_b165_cold_mirror_budget_and_sparse_scan_preserve_exact_contents() {
    let before = private_card_cpu_bytes();
    let charge = PRIVATE_CARD_CPU_COMPRESSED_CHARGE.load(Ordering::Relaxed);
    let compressed = private_card_cpu_compressed_bytes();
    let words = std::array::from_fn::<_, 1024, _>(|i| (i / 128) as u32);
    assert!(ColdRuns::encode_with_cap(0, &words, 0).is_none());
    assert_eq!(PRIVATE_CARD_CPU_COMPRESSED_CHARGE.load(Ordering::Relaxed), charge);
    assert_eq!(private_card_cpu_compressed_bytes(), compressed);
    let encoded = ColdRuns::encode(0, &words).unwrap();
    let mut restored = [0u32; 1024];
    encoded.restore(&mut restored);
    assert_eq!(restored, words);
    drop(encoded);
    assert_eq!(PRIVATE_CARD_CPU_COMPRESSED_CHARGE.load(Ordering::Relaxed), charge);
    assert_eq!(private_card_cpu_compressed_bytes(), compressed);
    {
        let cpu = PrivateCardCpu::allocate_with_policy(130 * KERNEL_PAGE as u64, true, true, false).unwrap();
        let pin = cpu.pin().unwrap();
        for page in [1usize, 129] {
            assert!(cpu.ensure(page * KERNEL_PAGE, KERNEL_PAGE));
            unsafe {
                std::slice::from_raw_parts_mut(cpu.data().add(page * KERNEL_PAGE).cast::<u32>(), KERNEL_PAGE / 4)
                    .fill(page as u32);
            }
        }
        cpu.pages.lock().unwrap().cursor = 64;
        let now = cpu.last_access.load(Ordering::Relaxed) + 6000;
        drop(pin);
        assert_eq!(cpu.reclaim_cold(now, 64, 2), (64, 0));
        assert_eq!(cpu.pages.lock().unwrap().cursor, 128);
        assert_eq!(cpu.reclaim_cold(now, 4, 2), (4, 2));
        assert_eq!(cpu.pages.lock().unwrap().cursor, 2);
        assert_eq!(cpu.reclaim_cold(now, 130, 2), (0, 0));
        let _pin = cpu.pin().unwrap();
        for page in [129usize, 1] {
            assert!(cpu.ensure(page * KERNEL_PAGE, KERNEL_PAGE));
            assert!(unsafe {
                std::slice::from_raw_parts(cpu.data().add(page * KERNEL_PAGE).cast::<u32>(), KERNEL_PAGE / 4)
            }.iter().all(|&word| word == page as u32));
        }
    }
    assert_eq!(private_card_cpu_bytes(), before);
}

/// Whether the host copies of big title buffers are in the card's own
/// memory (on by default since run 75 showed it holds: the BVH skinning
/// list went from 50.5 to 4.5 ms on the card; `VICTORY_CARD_BUFFERS=0`
/// keeps every copy in the PC's memory, as before. Read when a copy is
/// made, so it takes a fresh start).
///
/// Every host copy was a buffer in the PC's memory that the card reads
/// and writes over the bus, so that our code can fill it and compare it.
/// The title's shaders read almost all their buffer data from a few big
/// title buffers (in the gameplay frame of run 69, 190-330 MB of distinct
/// ranges of the 174 MB heap per list against 0-13 MB elsewhere), and a
/// skinning dispatch of ONE group of 32 threads took 1.8 ms on the card
/// (run 70): the time of some 170 loads one after the other, not of the
/// arithmetic.
///
/// With the switch, a title buffer of [`card_limits`]' size or more has two
/// sides. Shaders see `Shadow::buffer`, in the card's memory. The CPU's
/// side (`Card::staging`, what `Shadow::data` maps) takes title memory as
/// before, and the ranges that changed in it are copied to the card's side
/// before each submission (`Host::card_before`). What shaders wrote is
/// found on the card: after the submission's lists a compute pass of ours
/// compares each declared range, by 64 KiB piece, with the card side's
/// bytes from before (`Card::before`), and only the pieces that differ are
/// fetched and merged into title memory, byte by byte as
/// [`Shadow::copy_back`] does (`Host::card_back`, [`Shadow::card_merge`]).
/// No snapshot is taken and nothing is compared on the CPU for such a copy.
///
/// What it assumes is what [`keeps`] assumes: shaders write a copy only in
/// ranges declared as written. A write outside them is seen by later
/// shaders, as before, and goes back to the title the next time a declared
/// range holds its piece (before: never).
pub(crate) fn cards() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_CARD_BUFFERS").is_none_or(|v| v != "0"))
}

/// Default `(min_mb, max_mb)` for [`card_limits`] chosen from the adapter's
/// local VRAM budget (`DXGI_QUERY_VIDEO_MEMORY_INFO.Budget`), in bytes.
///
/// - Unknown (`None`, e.g. WARP): `(16, 512)` MiB.
/// - `<= 12 GiB` (8–12 GB cards, whose WDDM budget is below 12 GiB): 16 MiB,
///   and 18% of the budget between 512 and 2048 MiB. At 512 an RTX 4070
///   SUPER (budget 11,229 MB) kept 592 MB of copies on the card and 5.7 GB in
///   the PC's memory, which its shaders read over the bus: the opening
///   cutscene's six heaviest compute passes took 42, 32, 27, 22, 19 and 19 ms
///   and the card was 97% busy at 3 fps; at 2048 (1,979 MB on the card) the
///   three heaviest took 0.19, 0.25 and 0.41 ms, all of the title's commands
///   27-44 ms a frame, and the release build ran gameplay at 21-25 fps
///   (2026-11-26, logs coolfox-20261126-134258 / -140021 / -140546).
/// - `> 12 GiB` and `< 20 GiB` (16 GB cards, whose WDDM budget is typically
///   ~13.5–15.2 GiB): `(4, 2048)` MiB.
/// - `>= 20 GiB` (24–32+ GB cards): `(1, (budget_mb / 4).min(8192))` MiB,
///   capping at 25% of local budget (at most 8 GiB) so "before" twins (up to 2x)
///   still leave headroom for textures and render targets.
fn default_card_limits_mb(local_vram_budget: Option<u64>) -> (u64, u64) {
    let Some(budget_bytes) = local_vram_budget else {
        return (16, 512);
    };
    let budget_mb = budget_bytes >> 20;
    const TWELVE_GIB_MB: u64 = 12 * 1024;
    const TWENTY_GIB_MB: u64 = 20 * 1024;
    if budget_mb <= TWELVE_GIB_MB {
        (16, (budget_mb * 18 / 100).clamp(512, 2048))
    } else if budget_mb < TWENTY_GIB_MB {
        (4, 2048)
    } else {
        (1, (budget_mb / 4).min(8192))
    }
}

/// Resolve `(min_bytes, max_bytes)` from the adapter's local VRAM budget and
/// optional explicit MiB overrides from `VICTORY_CARD_BUFFERS_MIN_MB` /
/// `VICTORY_CARD_BUFFERS_MB`.
fn resolve_card_limits(
    local_vram_budget: Option<u64>,
    min_mb_override: Option<u64>,
    max_mb_override: Option<u64>,
) -> (u64, u64) {
    const MIB: u64 = 1 << 20;
    let (default_min_mb, default_max_mb) = default_card_limits_mb(local_vram_budget);
    let min_bytes = min_mb_override.unwrap_or(default_min_mb).saturating_mul(MIB).max(MIB);
    let max_bytes = max_mb_override.unwrap_or(default_max_mb).saturating_mul(MIB);
    (min_bytes, max_bytes)
}

/// The smallest title buffer whose copy goes to the card's memory, and the
/// most bytes of such copies (their "before" twins not counted: a copy
/// shaders write takes its size twice), both in bytes:
/// `VICTORY_CARD_BUFFERS_MIN_MB` and `VICTORY_CARD_BUFFERS_MB`.
/// Defaults scale with the adapter's local VRAM budget (16 MiB / 512 MiB on
/// `<= 12 GiB` budgets, 4 MiB / 2048 MiB on 16 GB cards, 1 MiB / up to 8192 MiB
/// on `>= 20 GiB` budgets), and explicit env vars always override.
fn card_limits() -> (u64, u64) {
    static LIMITS: std::sync::OnceLock<(u64, u64)> = std::sync::OnceLock::new();
    *LIMITS.get_or_init(|| {
        let env_mb = |name: &str| std::env::var(name).ok().and_then(|v| v.trim().parse::<u64>().ok());
        let vram_budget = crate::host::host().and_then(|h| h.video_memory()).map(|[budget, ..]| budget);
        let (mut min_bytes, max_bytes) = resolve_card_limits(
            vram_budget,
            env_mb("VICTORY_CARD_BUFFERS_MIN_MB"),
            env_mb("VICTORY_CARD_BUFFERS_MB"),
        );
        // `VICTORY_CARD_BUFFERS_MIN_KB` (after fxceless c36971b2) says the
        // least size in KiB, so that it can go under 1 MiB: 64 is every title
        // buffer. Copies under 1 MiB are nearly all there are and few bytes;
        // in the PC's memory every load, store and atomic a shader does on
        // them crosses the bus.
        if let Some(kib) = std::env::var("VICTORY_CARD_BUFFERS_MIN_KB").ok().and_then(|v| v.trim().parse::<u64>().ok())
            && kib > 0
        {
            min_bytes = kib << 10;
        }
        if card_all() {
            min_bytes = 0;
        }
        tracing::info!(
            vram_budget_mb = vram_budget.map(|b| b >> 20),
            card_buffers_min_kb = min_bytes >> 10,
            card_buffers_max_mb = max_bytes >> 20,
            "card buffer limits"
        );
        (min_bytes, max_bytes)
    })
}

/// Bytes alive of copies' card sides, and of their "before" twins.
static CARD_BYTES: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Reserve only an admitted logical card allocation. A refused candidate
/// must not temporarily publish bytes that another allocator or texture
/// budget query could mistake for an accepted reservation.
fn reserve_card_bytes(counter: &AtomicU64, size: u64, most: u64) -> bool {
    counter.fetch_update(Ordering::Relaxed, Ordering::Relaxed,
        |used| used.checked_add(size).filter(|&next| next <= most)).is_ok()
}

#[test]
fn cpu_b213_card_budget_refusal_does_not_publish_unadmitted_bytes() {
    let counter = AtomicU64::new(60);
    assert!(!reserve_card_bytes(&counter, 41, 100));
    assert_eq!(counter.load(Ordering::Relaxed), 60);
    assert!(reserve_card_bytes(&counter, 40, 100));
    assert!(!reserve_card_bytes(&counter, 1, 100));
    assert_eq!(counter.fetch_sub(40, Ordering::Relaxed), 100);
    assert!(reserve_card_bytes(&counter, 40, 100));
    counter.store(u64::MAX - 1, Ordering::Relaxed);
    assert!(!reserve_card_bytes(&counter, 2, u64::MAX));
    assert_eq!(counter.load(Ordering::Relaxed), u64::MAX - 1);
    let counter = AtomicU64::new(0);
    let accepted = AtomicU64::new(0);
    std::thread::scope(|scope| {
        for _ in 0..8 {
            let counter = &counter;
            let accepted = &accepted;
            scope.spawn(move || {
                for _ in 0..64 {
                    if reserve_card_bytes(counter, 3, 100) {
                        accepted.fetch_add(1, Ordering::Relaxed);
                    }
                    assert!(counter.load(Ordering::Relaxed) <= 100);
                }
            });
        }
    });
    assert_eq!(accepted.load(Ordering::Relaxed), 33);
    assert_eq!(counter.load(Ordering::Relaxed), 99);
}

/// Whether the texture queue leaves room on the card for the card copies
/// of title buffers that are not made yet
/// (`VICTORY_CARD_ROOM_FOR_BUFFERS=1`; off by default).
///
/// The copies are made in one burst when the world loads (run 189: 94 of
/// its 95 within two seconds, right before the first world frame), and
/// [`card_for`] makes one only while the card is under eight tenths of its
/// budget. That held as long as the textures picked by index filled the
/// card after the burst. Since the texture queue keeps packed neighbours
/// (52b8060) it fills the card while the world loads: 85% and more at the
/// burst in runs 190 to 192, so one copy of 95 was made, the CPU looked
/// for shader writes in 600 to 720 MB a frame where it had been 30, and
/// the frame went from about 240 to 370-470 ms.
///
/// With the switch, the texture queue's rule (`resource::room`) counts the
/// part of [`card_limits`]' second number that no copy has taken yet as
/// used, and a copy may be made up to nine tenths of the budget: the room
/// it takes was kept for it. After the burst what is kept is what the
/// burst left of the limit (87 MB of 1,024 in run 189).
///
/// On by default from the build after run 199
/// (`VICTORY_CARD_ROOM_FOR_BUFFERS=0`: off, as before). Run 193 had it on and still made 31 copies of 95: the copies
/// and the world's render targets (+1,603 MB) arrive in the same first
/// world frame and raced for the 448 MB left under the line, and a copy
/// turned down is not asked for again (`lookup` asks once), while its room
/// went on being kept (616 MB to the end of the run). So now: the texture
/// queue also keeps room for the targets (`resource::targets_room_kept`),
/// a copy is made up to 97 hundredths of the budget (its room was kept),
/// and the room of a copy turned down is given up ([`CARD_REFUSED`]).
fn card_room_kept_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_CARD_ROOM_FOR_BUFFERS").is_none_or(|v| v != "0"))
}

/// Title buffers big enough for a copy in the card's memory that were
/// turned down for want of room, since the start, and their bytes: their
/// copies stay in the PC's memory for as long as the title keeps the
/// buffers, so no room is kept for them any more.
static CARD_REFUSED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// The bytes of the card's memory the texture queue leaves free for card
/// copies of title buffers not made yet ([`card_room_kept_on`]): 0 with
/// the switch off or without card copies.
pub(crate) fn card_room_kept() -> u64 {
    if !card_room_kept_on() || !cards() {
        return 0;
    }
    // Not more than such copies came to in any session, whatever they may
    // come to: on a card of 24 GB a quarter of its budget was kept for them,
    // 5 GB that never came (941 MB in 97 copies after fifteen minutes), and
    // no texture was made any more with 5 GB of the card free (session
    // play-1125-0127: 1,453 passes refused, the ground and people black).
    const SEEN: u64 = 1 << 30;
    card_limits().1.min(SEEN).saturating_sub(CARD_BYTES[0].load(Ordering::Relaxed) + CARD_REFUSED[1].load(Ordering::Relaxed))
}

/// The copies in the card's memory.
static CARDED: Mutex<Vec<std::sync::Weak<Shadow>>> = Mutex::new(Vec::new());

/// The copies in the card's memory whose `touched` was set since
/// [`card_dirty`] last took them (a copy may be on it twice). Before, each
/// submission looked at every copy (some 3,900 in the first gameplay area,
/// about 28 submissions a frame) to find the few dozen with changes.
static TOUCHED: Mutex<Vec<std::sync::Weak<Shadow>>> = Mutex::new(Vec::new());

/// `shadow`, just made with a card side, is noted among the copies in the
/// card's memory; the copies let go are dropped from the list once it has
/// doubled since that was last done.
fn carded(shadow: &Arc<Shadow>) {
    static KEPT: AtomicUsize = AtomicUsize::new(0);
    let Some(card) = &shadow.card else {
        return;
    };
    let _ = card.me.set(Arc::downgrade(shadow));
    let mut carded = CARDED.lock().unwrap_or_else(|e| e.into_inner());
    carded.push(Arc::downgrade(shadow));
    if carded.len() >= 2 * KEPT.load(Ordering::Relaxed).max(1024) {
        carded.retain(|weak| weak.strong_count() > 0);
        KEPT.store(carded.len(), Ordering::Relaxed);
    }
}

/// Bounded pressure-only work on the existing weak registry. Never hold
/// the registry while scanning or changing OS page commitments.
pub(crate) fn reclaim_cold_private_cpu() {
    if crate::residency::pressured() { let _ = sweep_cold_private_cpu(); }
}

/// Bounded weak snapshot for a pressure sweep.
fn cold_candidates<T, const N: usize>(owners: &[std::sync::Weak<T>], first: usize)
    -> [Option<std::sync::Weak<T>>; N] {
    // Weak cloning does not allocate or keep the underlying object live.
    // Scan at most N registry entries, including dead entries, and never
    // ask the process heap for recovery scratch while commit is exhausted.
    let count = N.min(owners.len());
    let mut at = first.checked_rem(owners.len()).unwrap_or(0);
    std::array::from_fn(|i| {
        if i >= count { return None; }
        let owner = &owners[at];
        at += 1;
        if at == owners.len() { at = 0; }
        (owner.strong_count() != 0).then(|| owner.clone())
    })
}

/// Used once after a real required page commitment failure as well as
/// by the ordinary pressure tick. All cross-owner locks are try-only.
pub(crate) fn sweep_cold_private_cpu() -> usize {
    if !cold_card_cpu_on() { return 0; }
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    const CANDIDATES: usize = 64;
    const SCAN_PAGES: usize = (32 << 20) / KERNEL_PAGE;
    const RELEASE_PAGES: usize = (16 << 20) / KERNEL_PAGE;
    let owners = {
        let Ok(carded) = CARDED.try_lock() else { return 0; };
        if carded.is_empty() { return 0; }
        // Rotate even if an earlier owner consumes the entire scan budget.
        let first = NEXT.fetch_add(1, Ordering::Relaxed) % carded.len();
        cold_candidates::<_, CANDIDATES>(&carded, first)
    };
    let now = crate::host::coarse_ms();
    let mut scan = SCAN_PAGES;
    let mut release = RELEASE_PAGES;
    for weak in owners.into_iter().flatten() {
        if scan == 0 || release == 0 { break; }
        let Some(shadow) = weak.upgrade() else { continue; };
        let Some(Card { staging: CardCpu::Private(cpu), .. }) = &shadow.card else { continue; };
        // Do not create new recommit requirements on a known writeback
        // or unknown-store owner. The historical pattern is exact even
        // if a later recording changes the access contract.
        let Ok(pending) = shadow.pending.try_lock() else { continue; };
        if !pending.is_empty() || shadow.written.load(Ordering::Acquire)
            || shadow.changes_only.load(Ordering::Acquire) { continue; }
        // Bound lock hold time and OS decommit calls per owner; the
        // per-mirror cursor resumes at the next page on later sweeps.
        let (scanned, released) = cpu.reclaim_cold(now, scan.min(1024), release.min(128));
        scan -= scanned;
        release -= released;
    }
    RELEASE_PAGES - release
}

#[test]
fn cpu_b158_cold_recovery_snapshot_is_bounded_and_does_not_pin_owners() {
    let owners = [Arc::new(1u8), Arc::new(2), Arc::new(3)];
    let dead = Arc::new(4u8);
    let registry = [Arc::downgrade(&owners[0]), Arc::downgrade(&dead),
        Arc::downgrade(&owners[1]), Arc::downgrade(&owners[2])];
    drop(dead);
    let snapshot = cold_candidates::<_, 3>(&registry, 3);
    assert_eq!(snapshot[0].as_ref().unwrap().upgrade().as_deref(), Some(&3));
    assert_eq!(snapshot[1].as_ref().unwrap().upgrade().as_deref(), Some(&1));
    assert!(snapshot[2].is_none());
    assert!(owners.iter().all(|owner| Arc::strong_count(owner) == 1));
    let all = cold_candidates::<_, 8>(&registry, usize::MAX);
    assert_eq!(all.iter().flatten().count(), 3);
    drop(owners);
    assert!(all.iter().flatten().all(|owner| owner.upgrade().is_none()));
    assert!(cold_candidates::<u8, 8>(&[], 0).iter().all(Option::is_none));
}

fn required_cpu_access(mut ensure: impl FnMut() -> bool, reclaim: impl FnOnce() -> usize) -> bool {
    ensure() || (reclaim() != 0 && ensure())
}

/// A frozen send may name many separate dirty dwords in a single
/// committed page. Under one continuous access pin, the last successfully
/// ensured contiguous page range cannot disappear. Avoid repeated page
/// ledger locks for those bytes, without recommitting intervening holes.
fn ensure_send_pages(size: usize, ranges: &[(usize, usize)],
    mut ensure: impl FnMut(usize, usize) -> bool) -> bool {
    let mut known = (0, 0);
    for &(a, b) in ranges {
        if a > b || b > size { return false; }
        if a == b { continue; }
        let first = a & !(KERNEL_PAGE - 1);
        let Some(end) = b.checked_next_multiple_of(KERNEL_PAGE).filter(|&end| end <= size)
            else { return false; };
        // A gap or a backwards range establishes a new proof only after
        // its own ensure succeeds. Never infer commitment from a later
        // address alone.
        let (begin, missing) = if first >= known.0 && first < known.1 {
            (known.0, known.1)
        } else { (first, first) };
        if end <= missing { continue; }
        if !ensure(missing, end - missing) { return false; }
        known = (begin, end);
    }
    true
}

#[test]
fn cpu_b166_frozen_send_recommits_each_touched_page_once_without_holes() {
    let before = private_card_cpu_bytes();
    let page = KERNEL_PAGE;
    {
        let cpu = PrivateCardCpu::allocate_with_policy((4 * page) as u64, true, true, false).unwrap();
        let pin = cpu.pin().unwrap();
        for (i, word) in [(0, 0x13579bdf), (3, 0x2468ace0)] {
            assert!(cpu.ensure(i * page, page));
            unsafe {
                std::slice::from_raw_parts_mut(cpu.data().add(i * page).cast::<u32>(), page / 4)
                    .fill(word);
            }
        }
        drop(pin);
        let now = cpu.last_access.load(Ordering::Relaxed) + 6000;
        assert_eq!(cpu.reclaim_cold(now, 4, 4), (4, 2));
        let _pin = cpu.pin().unwrap();
        let mut calls = Vec::new();
        assert!(ensure_send_pages(4 * page,
            &[(0, 4), (32, 40), (page - 4, page + 4),
              (page + 8, page + 12), (3 * page + 12, 3 * page + 16)],
            |at, len| { calls.push((at, len)); cpu.ensure(at, len) }));
        assert_eq!(calls, [(0, page), (page, page), (3 * page, page)]);
        assert_eq!(cpu.committed.load(Ordering::Acquire), 3 * page);
        for (i, word) in [(0, 0x13579bdf), (1, 0), (3, 0x2468ace0)] {
            assert!(unsafe {
                std::slice::from_raw_parts(cpu.data().add(i * page).cast::<u32>(), page / 4)
            }.iter().all(|&actual| actual == word));
        }
        calls.clear();
        assert!(ensure_send_pages(4 * page, &[(3 * page, 3 * page + 4), (0, 4)],
            |at, len| { calls.push((at, len)); true }));
        assert_eq!(calls, [(3 * page, page), (0, page)]);
        assert!(!ensure_send_pages(4 * page, &[(0, 4), (page, page + 4)],
            |_, _| false));
        assert!(!ensure_send_pages(4 * page, &[(4 * page, 4 * page + 4)],
            |_, _| panic!("invalid range cannot commit")));
    }
    assert_eq!(private_card_cpu_bytes(), before);
}

#[test]
fn cpu_b105_required_cpu_commit_retries_only_after_real_reclamation() {
    use std::cell::Cell;
    let attempts = Cell::new(0);
    assert!(required_cpu_access(|| { attempts.set(attempts.get()+1); attempts.get() == 2 }, || 1));
    assert_eq!(attempts.get(), 2);
    attempts.set(0);
    assert!(!required_cpu_access(|| { attempts.set(attempts.get()+1); false }, || 0));
    assert_eq!(attempts.get(), 1);
    assert!(required_cpu_access(|| true, || panic!("successful commit must not sweep")));
    assert!(!required_cpu_access(|| false, || 1));
}

/// Since the last frame line: bytes copied to card sides and the ranges
/// they were; pieces compared on the card, pieces fetched and their
/// bytes; the waits for the card the fetches added and their microseconds.
pub(crate) static CARD_STATS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];

pub(crate) fn live_span_bytes() -> u64 {
    CARD_BYTES[0].load(Ordering::Relaxed)
        + WINDOW_CARD_BYTES.load(Ordering::Relaxed)
        + WINDOW_MAPPED_BYTES.load(Ordering::Relaxed)
}

/// [`CARD_STATS`], taken; then the copies in the card's memory, their
/// bytes and their "before" twins' bytes.
pub(crate) fn card_stats() -> [u64; 10] {
    let mut out = [0u64; 10];
    for (i, stat) in CARD_STATS.iter().enumerate() {
        out[i] = stat.swap(0, Ordering::Relaxed);
    }
    out[7] = CARDED.lock().unwrap_or_else(|e| e.into_inner()).iter().filter(|w| w.strong_count() > 0).count() as u64;
    out[8] = CARD_BYTES[0].load(Ordering::Relaxed)
        + WINDOW_CARD_BYTES.load(Ordering::Relaxed)
        + WINDOW_MAPPED_BYTES.load(Ordering::Relaxed);
    out[9] = CARD_BYTES[1].load(Ordering::Relaxed);
    out
}

/// The bytes of the hashes kept on the card for a copy of `size` bytes: 16
/// for each 64 KiB piece (a copy that does not start on a piece boundary
/// has one piece more).
pub(crate) fn card_hash_bytes(size: u64) -> u64 {
    (size / PIECE as u64 + 2) * 16
}

/// A buffer of `size` bytes in the card's memory for a title buffer's
/// copy, if the copy is to be there: [`cards`] is on, the size is within
/// [`card_limits`] and below 1 GiB (the compare counts in 32 bits), and the
/// host has what it takes (`Host::card_ready`).
fn card_for(size: u64) -> Option<ID3D12Resource> {
    let there = card_room_for(size);
    if there.is_some() || !card_all() || size >= 1 << 30 {
        return there;
    }
    // Two sides all the same, the card's in the PC's memory.
    let host = host()?;
    if !cards() || !host.card_ready() {
        return None;
    }
    let (buffer, _) = host.shared_buffer(size)?;
    CARD_BYTES[0].fetch_add(size, Ordering::Relaxed);
    Some(buffer)
}

/// Whether every title buffer's copy has two sides, however small
/// (`VICTORY_CARD_ALL=1`; off by default).
///
/// A copy with one side, in the PC's memory, is what the card reads while
/// our refreshes write it: a submission that is prepared changes it under
/// the ones in the air ahead of it. The title's CPU does not write what they
/// still read, but its own buffer copies are done by us at preparing
/// (`crate::host::send` has the order of those right for copies with two
/// sides), and so are the bytes put in beside shaders' writes.
fn card_all() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_CARD_ALL").is_some_and(|v| v == "1"))
}

/// [`card_for`] in the card's own memory.
fn card_room_for(size: u64) -> Option<ID3D12Resource> {
    if !cards() {
        return None;
    }
    let (least, most) = card_limits();
    if size < least || size >= 1 << 30 {
        return None;
    }
    let host = host()?;
    if !host.card_ready() {
        return None;
    }
    crate::ahead::want_card();
    // Only while the card has room: with this copy on it, a fifth of the
    // budget the system gives us must still be free. Copies are made when
    // the world loads, before the textures fill the card; the texture
    // queue's own rule (`resource::room`: nine tenths of the budget) counts
    // them, so the card's use stays where it was and the textures' share
    // shrinks by the copies' bytes, at most `card_limits`' second number.
    // (With `card_room_kept_on` the texture queue kept this copy's room
    // free, and the copy may go up to the queue's own line.)
    let hundredths = if card_room_kept_on() { 97 } else { 80 };
    if let Some([budget, used, ..]) = host.video_memory()
        && used + size > budget / 100 * hundredths
    {
        // Said, with the numbers it was decided by: run 193 made 31 copies
        // of 95 and no line named the others. The first 64, then every
        // 32nd.
        let n = CARD_REFUSED[0].fetch_add(1, Ordering::Relaxed) + 1;
        let bytes = CARD_REFUSED[1].fetch_add(size, Ordering::Relaxed) + size;
        if n <= 64 || n.is_multiple_of(32) {
            tracing::info!(
                "no card copy for a title buffer of {} KiB: the card has {} MB in use of a budget of {} MB and a copy is made up to \
                 {} MB; the copies made hold {} MB of at most {} MB; {} buffers turned down so far ({} MB), frame {}",
                size >> 10,
                used >> 20,
                budget >> 20,
                (budget / 100 * hundredths) >> 20,
                CARD_BYTES[0].load(Ordering::Relaxed) >> 20,
                most >> 20,
                n,
                bytes >> 20,
                crate::frame::current()
            );
        }
        return None;
    }
    if !reserve_card_bytes(&CARD_BYTES[0], size, most) {
        return None;
    }
    // (one made ahead, if it is of that size and one is in store: `crate::ahead`)
    let ahead = if size == crate::ahead::SIZE { crate::ahead::card() } else { None };
    let buffer = ahead.or_else(|| host.uav_buffer(size));
    if buffer.is_none() {
        CARD_BYTES[0].fetch_sub(size, Ordering::Relaxed);
    }
    buffer
}

/// The most bytes of windows outside buffers whose copies go to the card's
/// memory (`VICTORY_CARD_WINDOWS_MB`; 0, the default, none).
///
/// Windows are two thirds of the PC memory the card shares (run 104: 861
/// windows, 3,552 MB of 5,400), and every draw that takes vertices, indices
/// or constants from the title's own allocator reads them over the bus.
/// Shaders write none of them (run 91: "0.0 MB compared in 0 ranges of
/// windows"), so a window on the card needs only what a card copy has
/// already: the CPU's side takes title memory as before, and what changed
/// in it goes up before each submission. No hashes, no compare, no fetch,
/// unless a shader does declare a write to it one day.
///
/// A window goes to the card while there is room under this number and
/// while a fifth of the card's budget is free, as title buffers do
/// (`card_for`): textures keep their room, and once they have filled the
/// card later windows stay where they are. The CPU's side stays in the PC's
/// memory, so the memory shared with the card does not shrink by this
/// alone; what moves is what shaders read.
///
/// Unset, it follows the card's budget ([`default_window_card_mb`]).
fn window_card_most() -> u64 {
    static MOST: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MOST.get_or_init(|| {
        let asked = std::env::var("VICTORY_CARD_WINDOWS_MB").ok().and_then(|v| v.trim().parse::<u64>().ok());
        let budget = || crate::host::host().and_then(|h| h.video_memory()).map(|[budget, ..]| budget);
        let mb = asked.unwrap_or_else(|| default_window_card_mb(budget()));
        tracing::info!(window_card_mb = mb, asked = asked.is_some(), "card room for windows");
        mb << 20
    })
}

/// The default of [`window_card_most`], in MiB, from the card's budget in
/// bytes: none when it is not known; 9% of it, at most 1024 MiB, from 8 GiB
/// on. 1024 on an RTX 4070 SUPER (budget 11,229 MB), with the copies of title
/// buffers at 2048 ([`default_card_limits_mb`]), moved the reads of the
/// title's allocator off the bus: the release build's gameplay went from
/// 3 to 21-25 fps (2026-11-26, log coolfox-20261126-140546).
fn default_window_card_mb(local_vram_budget: Option<u64>) -> u64 {
    match local_vram_budget.map(|b| b >> 20) {
        Some(mb) if mb >= 8 * 1024 => (mb * 9 / 100).min(1024),
        _ => 0,
    }
}

/// Bytes alive of windows' card sides ([`window_card_most`]).
static WINDOW_CARD_BYTES: AtomicU64 = AtomicU64::new(0);

/// A buffer in the card's memory for a window of `size` bytes, if it is to
/// be there ([`window_card_most`]).
fn window_card_for(size: u64) -> Option<ID3D12Resource> {
    let there = window_room_for(size);
    if there.is_some() || !windows_own() || !cards() {
        return there;
    }
    // Two sides all the same, the card's in the PC's memory.
    let host = host()?;
    if !host.card_ready() {
        return None;
    }
    let (buffer, _) = host.window_shared_buffer(size)?;
    WINDOW_CARD_BYTES.fetch_add(size, Ordering::Relaxed);
    Some(buffer)
}

/// The most bytes of windows outside buffers that lie in the card's memory
/// and are filled by the CPU through the bus (`VICTORY_WINDOWS_BAR_MB`; 0, the
/// default, none): one buffer (`D3D12_HEAP_TYPE_GPU_UPLOAD`), no CPU's side, no
/// copy to send and no list of changes, unlike [`window_card_most`]. The CPU
/// only writes them, as no shader is declared to write a window; if one were,
/// its snapshot and compare would read through the bus, right but slow. In a
/// captured frame the lists take 26 ms of the card instead of 29, the frame 32
/// instead of 36; filling them costs the CPU what it did.
///
/// Windows go there while a fifth of the card's budget is free, as with
/// [`window_room_for`], which this comes before.
fn window_mapped_most() -> u64 {
    static MOST: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MOST.get_or_init(|| {
        std::env::var("VICTORY_WINDOWS_BAR_MB").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(0) << 20
    })
}

/// Bytes alive of windows in card memory the CPU maps.
static WINDOW_MAPPED_BYTES: AtomicU64 = AtomicU64::new(0);

/// A buffer for a window of `size` bytes in card memory the CPU maps, if it is
/// to be there ([`window_mapped_most`]).
fn window_mapped_for(size: u64) -> Option<(ID3D12Resource, *mut u8)> {
    let most = window_mapped_most();
    if most == 0 {
        return None;
    }
    let host = host()?;
    if let Some([budget, used, ..]) = host.video_memory()
        && used + size > budget / 10 * 8
    {
        return None;
    }
    if WINDOW_MAPPED_BYTES.fetch_add(size, Ordering::Relaxed) + size > most {
        WINDOW_MAPPED_BYTES.fetch_sub(size, Ordering::Relaxed);
        return None;
    }
    let made = host.mapped_card_buffer(size, true);
    if made.is_none() {
        WINDOW_MAPPED_BYTES.fetch_sub(size, Ordering::Relaxed);
    }
    made
}

/// Whether windows outside buffers have two sides too, so that submissions
/// in the air read the bytes they were prepared with (`VICTORY_WINDOWS_OWN=1`;
/// off by default: it takes the windows' bytes again, 3.3 GB in capture
/// replay2, and what changes in them under submissions in the air is what the
/// title's CPU writes, which it does not while they read it).
fn windows_own() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WINDOWS_OWN").is_some_and(|v| v == "1"))
}

/// [`window_card_for`] in the card's own memory.
fn window_room_for(size: u64) -> Option<ID3D12Resource> {
    let most = window_card_most();
    if most == 0 || !cards() {
        return None;
    }
    let host = host()?;
    if !host.card_ready() {
        return None;
    }
    if let Some([budget, used, ..]) = host.video_memory()
        && used + size > budget / 10 * 8
    {
        return None;
    }
    if !reserve_card_bytes(&WINDOW_CARD_BYTES, size, most) {
        return None;
    }
    let buffer = host.uav_buffer(size);
    if buffer.is_none() {
        WINDOW_CARD_BYTES.fetch_sub(size, Ordering::Relaxed);
    }
    buffer
}

/// What went up, by send: its number, and the offsets, in order and joined
/// (a refresh sends thousands of runs of a few words).
/// Immutable metadata shared by the send and its relay history. Neither
/// owner may mutate a range while the other is recording or landing.
pub(crate) type DirtyRanges = Arc<Vec<(usize, usize)>>;

#[derive(Default)]
struct SentRuns(Vec<(u64, DirtyRanges)>);

impl SentRuns {
    #[cfg(test)]
    fn note(&mut self, number: u64, ranges: Vec<(usize, usize)>) {
        self.note_joined(number, Arc::new(joined(ranges)));
    }

    /// `ranges` are in order and joined.
    fn note_joined(&mut self, number: u64, ranges: DirtyRanges) {
        if ranges.is_empty() {
            return;
        }
        match self.0.iter_mut().find(|s| s.0 == number) {
            Some((_, all)) => {
                // Build a distinct union; earlier consumers retain the
                // exact original snapshot, even for the same send.
                let old = std::mem::take(all);
                let mut merged = Arc::try_unwrap(old).unwrap_or_else(|old| (*old).clone());
                merged.extend_from_slice(&ranges);
                *all = Arc::new(joined(merged));
            }
            None => self.0.push((number, ranges)),
        }
    }

    /// Sends up to `number` are of no use any more.
    fn forget(&mut self, number: u64) {
        self.0.retain(|s| s.0 > number);
    }

    /// Adds to `out` what sends after `number` took of `[from, to)`.
    fn near(&self, number: u64, from: usize, to: usize, out: &mut Vec<(usize, usize)>) {
        for (_, ranges) in self.0.iter().filter(|s| s.0 > number) {
            let first = ranges.partition_point(|r| r.1 <= from);
            out.extend(ranges[first..].iter().take_while(|r| r.0 < to).copied());
        }
    }

    #[cfg(test)]
    fn of(all: &[(usize, usize, u64)]) -> SentRuns {
        let mut sent = SentRuns::default();
        for &(a, b, number) in all {
            sent.note(number, vec![(a, b)]);
        }
        sent
    }
}

/// The copies in the card's memory whose CPU side changed since they were
/// last asked: each with the changed offsets, in order and joined where
/// they touch. The ranges are taken: the caller copies them to the card's
/// side (`Host::card_before`).
///
/// With [`relay`], `sent_as` is the number of the send that takes them
/// (`crate::host`'s order of the queue): each range is noted with it, in
/// the same lock that took it, so that a merge of pieces fetched before
/// that send knows the card did not hold these bytes yet
/// ([`Shadow::card_merge_relay`]). Notes of sends that every fetch still to
/// be merged came after are dropped.
pub(crate) fn card_dirty(sent_as: u64) -> Vec<(Arc<Shadow>, DirtyRanges)> {
    let mut out: Vec<(Arc<Shadow>, DirtyRanges)> = Vec::new();
    let mut touched = std::mem::take(&mut *TOUCHED.lock().unwrap_or_else(|e| e.into_inner()));
    touched.sort_unstable_by_key(|weak| weak.as_ptr() as usize);
    touched.dedup_by(|a, b| a.ptr_eq(b));
    let fetched = RELAY_FETCHED.load(Ordering::Acquire);
    for weak in touched {
        let Some(shadow) = weak.upgrade() else {
            continue;
        };
        let ranges = shadow
            .card
            .as_ref()
            .filter(|c| c.touched.swap(false, Ordering::AcqRel))
            .map(|c| {
                let mut dirty = c.dirty.lock().unwrap_or_else(|e| e.into_inner());
                let ranges = Arc::new(joined(std::mem::take(&mut *dirty)));
                if relay() {
                    let mut sent = c.sent.lock().unwrap_or_else(|e| e.into_inner());
                    sent.forget(fetched);
                    sent.note_joined(sent_as, ranges.clone());
                }
                ranges
            });
        if let Some(ranges) = ranges && !ranges.is_empty() {
            out.push((shadow, ranges));
        }
    }
    out
}

/// Diagnostics (`crate::host::upcheck`, nothing in the air): copies whose
/// pages the write watch and the guards hold for unchanged since they were
/// taken, compared with title memory, `most` bytes a call in turn. `say` gets
/// the copy, the title address of a page that is not the same, the words that
/// differ and the first of them (its address, the copy's value, title
/// memory's). Returns the bytes compared.
pub(crate) fn stale_pages(most: usize, say: &mut dyn FnMut(&Shadow, usize, usize, (usize, u32, u32))) -> usize {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let mut all: Vec<Arc<Shadow>> = buffers_read().values().filter_map(|e| e.shadow.clone()).collect();
    all.extend(LOOSE.write().unwrap_or_else(|e| e.into_inner()).values().cloned());
    all.retain(|s| s.place.is_none() && s.watched.load(Ordering::Relaxed) == 1);
    all.sort_by_key(|s| s.id);
    let next = NEXT.load(Ordering::Relaxed);
    let turn = all.partition_point(|s| s.id < next);
    let mut done = 0;
    let mut title = vec![0u8; PAGE];
    for shadow in all[turn..].iter().chain(&all[..turn]) {
        if done >= most {
            NEXT.store(shadow.id, Ordering::Relaxed);
            break;
        }
        let (start, end) = (shadow.start as usize, (shadow.start + shadow.len) as usize);
        // (What it finds written stays noted for the next refresh.)
        let Some((_, written)) = crate::watch::writes(start, end, true) else {
            continue;
        };
        let written: std::collections::HashMap<usize, u64> = written.into_iter().collect();
        let copied = shadow.copied.lock().unwrap_or_else(|e| e.into_inner()).clone();
        for (i, &at) in copied.iter().enumerate() {
            let page = start / PAGE + i;
            if at == 0 || written.get(&page).is_some_and(|&w| w > at) {
                continue;
            }
            let (lo, hi) = ((page * PAGE).max(start), ((page + 1) * PAGE).min(end));
            let title = &mut title[..hi - lo];
            if !crate::host::read_into(lo as *const u8, title) {
                continue;
            }
            done += hi - lo;
            // SAFETY: inside the mapping; nothing is in the air and the
            // submission lock is held.
            let access = shadow.data_range(lo - start, hi - lo);
            let held = unsafe { std::slice::from_raw_parts(access.ptr().cast_const(), hi - lo) };
            if held == title {
                continue;
            }
            let word = |b: &[u8], k: usize| u32::from_le_bytes([b[k], b[k + 1], b[k + 2], b[k + 3]]);
            let differ: Vec<usize> = (0..(hi - lo) & !3).step_by(4).filter(|&k| word(held, k) != word(title, k)).collect();
            // Written meanwhile: not stale, and the next refresh sees it.
            let again = crate::watch::writes(lo, hi, true).is_none_or(|(_, w)| w.iter().any(|&(p, w)| p == page && w > at));
            if let Some(&k) = differ.first()
                && !again
            {
                say(shadow, lo, differ.len(), (lo + k, word(held, k), word(title, k)));
            }
        }
    }
    done
}

/// Copies of memory (from, to, bytes: apart), on several threads if they are
/// many.
pub(crate) fn copy_all(copies: Vec<(usize, usize, usize)>) {
    let bytes: usize = copies.iter().map(|c| c.2).sum();
    if bytes > 4 << 20 {
        wide(copy_jobs(copies));
        return;
    }
    for (src, dst, len) in copies {
        // SAFETY: the caller's ranges.
        unsafe { std::ptr::copy_nonoverlapping(src as *const u8, dst as *mut u8, len) };
    }
}

/// A title buffer copy was done on the CPU into `[dst, dst + len)`: all of it
/// goes up to the copies in the card's memory that hold it, whether their
/// CPU side held the same before or not. Left out is what shaders in the air
/// may be writing (such a copy waits for them, or is done on the card).
pub(crate) fn send_copied(dst: usize, len: usize) {
    for shadow in carded_copies() {
        let (start, end) = (shadow.start as usize, (shadow.start + shadow.len) as usize);
        let (from, to) = (dst.max(start), (dst + len).min(end));
        if from >= to {
            continue;
        }
        let busy: Vec<(usize, usize)> =
            shadow.pending.lock().unwrap_or_else(|e| e.into_inner()).iter().copied().filter(|&(a, b)| a < to && b > from).collect();
        for (a, b) in outside(from, to, busy) {
            shadow.copy(a, b);
        }
    }
}

/// The copies in the card's memory (diagnostics: `crate::host::upcheck`).
pub(crate) fn carded_copies() -> Vec<Arc<Shadow>> {
    CARDED.lock().unwrap_or_else(|e| e.into_inner()).iter().filter_map(std::sync::Weak::upgrade).collect()
}

/// Ranges in order, those that overlap or touch as one.
fn joined(mut ranges: Vec<(usize, usize)>) -> Vec<(usize, usize)> {
    // (The sort that finds what is in order already: they come as a few
    // stretches of tens of thousands in order, put behind one another.)
    if ranges.len() < 2 { return ranges; }
    if !ranges.is_sorted() { ranges.sort_unstable(); }
    let mut kept = 0;
    for i in 1..ranges.len() {
        let (from, to) = ranges[i];
        if from <= ranges[kept].1 {
            ranges[kept].1 = ranges[kept].1.max(to);
        } else {
            kept += 1;
            ranges[kept] = (from, to);
        }
    }
    ranges.truncate(kept + 1);
    ranges
}

#[test]
fn cpu_b166_dirty_send_shares_immutable_ranges_and_retains_exact_history() {
    let mut raw = vec![(90, 120), (4, 16), (10, 20), (20, 24), (80, 90)];
    let allocation = raw.as_ptr();
    let ranges = Arc::new(joined(std::mem::take(&mut raw)));
    assert_eq!(ranges.as_ptr(), allocation);
    assert_eq!(&**ranges, &[(4, 24), (80, 120)]);
    let mut sent = SentRuns::default();
    sent.note_joined(10, ranges.clone());
    assert!(Arc::ptr_eq(&sent.0[0].1, &ranges));
    sent.note_joined(10, Arc::new(vec![(0, 8), (40, 48), (116, 140)]));
    assert_eq!(&**ranges, &[(4, 24), (80, 120)]);
    assert_eq!(&*sent.0[0].1, &[(0, 24), (40, 48), (80, 140)]);
    let later = Arc::new(vec![(25, 30)]);
    sent.note_joined(12, later.clone());
    let mut found = Vec::new();
    sent.near(9, 20, 81, &mut found);
    assert_eq!(found, [(0, 24), (40, 48), (80, 140), (25, 30)]);
    sent.forget(10);
    assert_eq!(Arc::strong_count(&ranges), 1);
    assert!(Arc::ptr_eq(&sent.0[0].1, &later));
    found.clear();
    sent.near(10, 0, 200, &mut found);
    assert_eq!(found, [(25, 30)]);
    sent.forget(12);
    assert_eq!(Arc::strong_count(&later), 1);
}

/// Runs of pieces to hash again (`Host::card_before`), those that overlap
/// or touch as one, in order: every piece of `runs` is in the result once
/// and no other piece is. Ranges sent up lie close together (514 a frame
/// for 87 MB in run 102), and each had a pass of its own over its pieces,
/// so a piece that held several ranges was hashed once for each.
pub(crate) fn joined_piece_runs(mut runs: Vec<CardSpan>) -> Vec<CardSpan> {
    runs.sort_unstable_by_key(|r| r.first);
    let mut out: Vec<CardSpan> = Vec::new();
    for run in runs {
        match out.last_mut() {
            Some(last) if run.first <= last.first + last.pieces => {
                last.pieces = last.pieces.max(run.first + run.pieces - last.first);
                last.to = last.to.max(run.to);
            }
            _ => out.push(run),
        }
    }
    out
}

/// A declared range of a copy in the card's memory, as the compare on the
/// card takes it: its offsets in the copy, its first 64 KiB piece (pieces
/// are cut at multiples of 64 KiB of title memory; piece 0 holds offset
/// 0), how many pieces hold it, and where the copy starts in piece 0.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CardSpan {
    pub(crate) from: u32,
    pub(crate) to: u32,
    pub(crate) first: u32,
    pub(crate) pieces: u32,
    pub(crate) skew: u32,
}

/// [`CardSpan`] for offsets `[from, to)` (`from < to`) of a copy of title
/// memory from `start` on.
fn card_span_of(start: usize, from: usize, to: usize) -> CardSpan {
    let pieces = pieces_of(start, from, to);
    CardSpan {
        from: from as u32,
        to: to as u32,
        first: pieces.start as u32,
        pieces: pieces.len() as u32,
        skew: (start % PIECE) as u32,
    }
}

/// The offsets of piece `i` of `span` that lie in the span, for a copy of
/// `len` bytes of title memory from `start` on: what is fetched and merged
/// of a piece the compare found differing.
fn card_piece_of(start: usize, len: usize, span: &CardSpan, i: u32) -> (usize, usize) {
    let (lo, hi) = piece_at(start, len, (span.first + i) as usize);
    (lo.max(span.from as usize), hi.min(span.to as usize))
}

/// The offsets [`Shadow::card_hashed`] gives, for a card's buffer of `size`
/// bytes for title memory from `start` on.
fn card_hashed_of(start: usize, size: usize, piece: usize) -> (usize, usize) {
    let (lo, hi) = piece_at(start, size, piece);
    (lo & !15, hi.next_multiple_of(16))
}

#[cfg(test)]
mod card_tests {
    use super::{CardSpan, PIECE, card_hashed_of, card_piece_of, card_span_of, joined, joined_piece_runs};

    /// Joined runs hold every piece of the runs given, once, and no other.
    #[test]
    fn piece_runs_join_without_losing_or_adding_pieces() {
        let run = |first: u32, pieces: u32| CardSpan {
            from: first * 65536,
            to: (first + pieces) * 65536,
            first,
            pieces,
            skew: 7,
        };
        let runs = vec![run(40, 1), run(3, 2), run(4, 1), run(5, 3), run(40, 1), run(9, 1), run(41, 2), run(100, 1)];
        let mut wanted: Vec<u32> = runs.iter().flat_map(|r| r.first..r.first + r.pieces).collect();
        wanted.sort_unstable();
        wanted.dedup();
        let joined = joined_piece_runs(runs);
        let got: Vec<u32> = joined.iter().flat_map(|r| r.first..r.first + r.pieces).collect();
        assert_eq!(got, wanted);
        assert_eq!(joined.iter().map(|r| (r.first, r.pieces)).collect::<Vec<_>>(), [(3, 5), (9, 1), (40, 3), (100, 1)]);
        assert!(joined.iter().all(|r| r.skew == 7));
        assert!(joined_piece_runs(Vec::new()).is_empty());
    }

    /// The offsets the compare's shader takes for a piece (`CARD_COMPARE`
    /// in host.rs), before it widens them to 16 bytes.
    fn shader_piece(span: &CardSpan, i: u32) -> (u32, u32) {
        let piece = span.first + i;
        let lo = piece * 65536;
        let lo = if lo > span.skew { lo - span.skew } else { 0 };
        let hi = (piece + 1) * 65536 - span.skew;
        (lo.max(span.from), hi.min(span.to))
    }

    /// The pieces of a span cover it without gaps, and the shader's
    /// arithmetic names the same bytes as ours.
    #[test]
    fn the_shader_and_the_merge_cut_the_same_pieces() {
        for start in [0usize, 4096, PIECE - 16, PIECE, 3 * PIECE + 0x1f00, 0xd_b790_df00] {
            let len = 5 * PIECE + 4096;
            for (from, to) in [(0, len), (0, 1), (16, PIECE), (PIECE - 4, PIECE + 4), (2 * PIECE, len), (12345, 4 * PIECE + 7)] {
                let span = card_span_of(start, from, to);
                let mut at = from;
                for i in 0..span.pieces {
                    let (lo, hi) = card_piece_of(start, len, &span, i);
                    assert_eq!(lo, at, "{start:#x} {from} {to} piece {i}");
                    assert!(hi > lo && hi - lo <= PIECE);
                    assert_eq!(shader_piece(&span, i), (lo as u32, hi as u32), "{start:#x} {from} {to} piece {i}");
                    at = hi;
                }
                assert_eq!(at, to, "{start:#x} {from} {to}");
            }
        }
    }

    /// Changed ranges are joined where they overlap or touch, and only there.
    /// What is fetched of a piece to hash it is what the shader hashes.
    #[test]
    fn a_piece_is_hashed_here_as_on_the_card() {
        for start in [0usize, 0x10_0000, 0xd_5edb_c780, 0x12_3456_7008] {
            for size in [1usize << 16, 5 << 16, 0x20_0000] {
                let span = card_span_of(start, 0, size);
                for i in 0..span.pieces {
                    // As `CARD_COMPARE` has it.
                    let (piece, skew, size) = (span.first + i, span.skew, size as u32);
                    let lo = (piece * 65536).saturating_sub(skew);
                    let hi = ((piece + 1) * 65536 - skew).min(size);
                    let shader = (lo & !15, (hi + 15) & !15);
                    let here = card_hashed_of(start, size as usize, piece as usize);
                    assert_eq!((here.0 as u32, here.1 as u32), shader, "start {start:#x} size {size:#x} piece {piece}");
                }
            }
        }
    }

    #[test]
    fn ranges_join_where_they_touch() {
        assert_eq!(joined(vec![(8, 12), (0, 4), (4, 6), (10, 20), (30, 31)]), [(0, 6), (8, 20), (30, 31)]);
        assert!(joined(Vec::new()).is_empty());
    }
}

/// Whether the copy-back of what shaders wrote runs on a thread of its own,
/// beside the submitting thread and outside the submission lock
/// (`VICTORY_RELAY=1` or `2`; off by default; not with kept snapshots,
/// [`keeps`]). `crate::host::relay` says what it does; here it changes
/// what a copy keeps:
///
/// - the ranges shaders may be writing are counted per submission
///   ([`Flights`]): a range two flights declared stays closed to refreshes
///   until both have been copied back;
/// - the merge of what the card wrote never stores into memory the card
///   may be writing ([`merge_piece`]): what it learns goes into title
///   memory and into the copy's reference (the snapshot, or the CPU's side
///   of a copy in the card's memory), under that reference's lock;
/// - what goes up to a copy in the card's memory is numbered
///   ([`card_dirty`]), so that a merge can tell the title's bytes the card
///   had not received from bytes the card wrote.
pub(crate) fn relay() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    // On by default (stage 2, `crate::host::relay_exact`); `VICTORY_RELAY=0`
    // turns it off, `=1` asks for the first stage.
    // The crate's own tests run without it unless they ask: several of
    // them look at title memory right after a submission, which the
    // relay's landing thread may still be writing.
    *ON.get_or_init(|| std::env::var("VICTORY_RELAY").map_or(!cfg!(test), |v| v == "1" || v == "2") && !keeps())
}

/// The submission being prepared (its number among those started): what
/// [`Shadow::writing`] counts a declared range for ([`Flights`]).
static PREPARED: AtomicU64 = AtomicU64::new(0);

/// A submission's preparing begins (`crate::host`, under the submission
/// lock).
pub(crate) fn preparing(number: u64) {
    PREPARED.store(number, Ordering::Relaxed);
}

/// With [`relay`]: the number of the last send of changed ranges to the
/// card (`crate::host`'s order of the queue) that every fetch still to be
/// merged came after. Notes of sends up to it are of no use any more.
static RELAY_FETCHED: AtomicU64 = AtomicU64::new(0);

/// A fetch sent after send `number` is the oldest one that may still be
/// merged ([`RELAY_FETCHED`]).
pub(crate) fn relay_fetched(number: u64) {
    RELAY_FETCHED.fetch_max(number, Ordering::AcqRel);
}

/// With [`relay`]: how many submissions that are not copied back yet
/// declared each range shaders may be writing (range, count, the last
/// submission that declared it).
///
/// Without it a range declared by two flights was one entry, and the end
/// of the first flight's copy-back removed it while the second was still
/// writing: the next refresh would have put title bytes over what the
/// second flight's shaders were writing.
#[derive(Default)]
struct Flights(std::collections::HashMap<(usize, usize), Vec<u64>>);

impl Flights {
    fn owns(&self, number: u64, ranges: &[(usize, usize)]) -> bool {
        ranges.iter().all(|range| self.0.get(range).is_some_and(|owners| owners.contains(&number)))
    }

    /// Submission `number` declares `range`: counted once for it, however
    /// often it declares it.
    fn declare(&mut self, range: (usize, usize), number: u64) {
        let owners = self.0.entry(range).or_default();
        if !owners.contains(&number) { owners.push(number); }
    }

    /// One submission that declared `ranges` (each once) is copied back:
    /// the ranges no other submission still holds, in order.
    fn done(&mut self, number: u64, ranges: &[(usize, usize)]) -> Vec<(usize, usize)> {
        let mut free = Vec::new();
        for range in ranges {
            // A duplicate, stale or foreign completion cannot release a
            // different occurrence's baseline or refresh exclusion.
            let Some(owners) = self.0.get_mut(range) else { continue; };
            let Some(at) = owners.iter().position(|&owner| owner == number) else { continue; };
            owners.swap_remove(at);
            if owners.is_empty() {
                self.0.remove(range);
                free.push(*range);
            }
        }
        free.sort_unstable();
        free
    }
}

/// The relay's merge of a stretch of a copy ([`relay`]). `now` is what the
/// card's memory holds, read once; `held` is the copy's reference for the
/// stretch (its snapshot, or the CPU's side of a copy in the card's
/// memory): what the card's memory held when it was last looked at;
/// `title` is title memory as just read. Every byte the card changed
/// (`now` differs from `held`) goes into `title` and into `held`; every
/// other byte of both stays as it is, so a byte the title wrote and the
/// card did not keeps the title's value. Whether `title` changed.
///
/// Nothing is stored into `now`'s source: the card may be writing it for a
/// later flight at this moment, and a store there, even of the value just
/// read, could undo that write. (The merge of a waited-for submission
/// stores every byte of a differing stretch back into the copy.)
fn merge_piece(now: &[u8], held: &mut [u8], title: &mut [u8]) -> bool {
    let mut differs = 0u8;
    for ((n, h), t) in now.iter().zip(held.iter_mut()).zip(title.iter_mut()) {
        let wrote = if *n != *h { 0xffu8 } else { 0 };
        let merged = (*t & !wrote) | (*n & wrote);
        differs |= merged ^ *t;
        *t = merged;
        *h = (*h & !wrote) | (*n & wrote);
    }
    differs != 0
}

/// `[from, to)` without the ranges of `skip`, in order.
fn outside(from: usize, to: usize, mut skip: Vec<(usize, usize)>) -> Vec<(usize, usize)> {
    skip.sort_unstable();
    let mut out = Vec::new();
    let mut at = from;
    for (a, b) in skip {
        if b <= at {
            continue;
        }
        if a >= to {
            break;
        }
        if a > at {
            out.push((at, a));
        }
        at = at.max(b);
    }
    if at < to {
        out.push((at, to));
    }
    out
}

/// Canonicalize the exact protected byte ranges once per landing batch.
/// No gaps are joined and no second allocation is needed. An invalid
/// ledger retains the old per-piece interpretation rather than changing
/// its behavior as part of this optimization.
fn join_landing_skips(skip: &mut Vec<(usize, usize)>) -> bool {
    if skip.iter().any(|&(a, b)| a >= b) { return false; }
    skip.sort_unstable();
    let mut kept = 0;
    for i in 0..skip.len() {
        let (a, b) = skip[i];
        if kept != 0 && a <= skip[kept - 1].1 {
            skip[kept - 1].1 = skip[kept - 1].1.max(b);
        } else {
            skip[kept] = (a, b);
            kept += 1;
        }
    }
    skip.truncate(kept);
    true
}

/// Only sorted, joined ranges reach this path. Reuse one output buffer
/// across fetched pieces, keeping offsets relative to this piece.
fn landing_parts(from: usize, to: usize, skip: &[(usize, usize)], out: &mut Vec<(usize, usize)>) {
    out.clear();
    let first = skip.partition_point(|&(_, b)| b <= from);
    let mut at = from;
    for &(a, b) in &skip[first..] {
        if a >= to { break; }
        if a > at { out.push((at - from, a - from)); }
        at = at.max(b);
    }
    if at < to { out.push((at - from, to - from)); }
}

#[test]
fn cpu_b165_landing_skip_union_matches_exact_per_piece_ranges() {
    let raw = vec![(150, 200), (50, 120), (110, 140), (260, 300), (20, 40), (140, 150)];
    let mut skip = raw.clone();
    let capacity = skip.capacity();
    assert!(join_landing_skips(&mut skip));
    assert_eq!(skip, [(20, 40), (50, 200), (260, 300)]);
    assert_eq!(skip.capacity(), capacity);
    let mut out = Vec::new();
    for (lo, hi) in [(0, 320), (40, 260), (100, 210), (140, 150), (300, 400), (20, 40)] {
        landing_parts(lo, hi, &skip, &mut out);
        let expected: Vec<_> = outside(lo, hi, raw.iter().copied()
            .filter(|&(a, b)| a < hi && b > lo).collect())
            .into_iter().map(|(a, b)| (a - lo, b - lo)).collect();
        assert_eq!(out, expected);
    }
    assert!(out.is_empty());
    landing_parts(0, 320, &skip, &mut out);
    let capacity = out.capacity();
    landing_parts(32, 48, &skip, &mut out);
    assert_eq!(out, [(8, 16)]);
    assert_eq!(out.capacity(), capacity);
    let mut malformed = vec![(20, 10), (0, 8)];
    assert!(!join_landing_skips(&mut malformed));
    assert_eq!(malformed, [(20, 10), (0, 8)]);
}

#[cfg(test)]
mod relay_tests {
    use super::{Flights, changed_runs, merge_piece, outside};

    /// A range two flights declared is free only when both are done, in
    /// either order; a submission that declares it many times counts once.
    #[test]
    fn a_range_stays_closed_until_every_flight_that_declared_it_is_done() {
        let (a, b) = ((0x1000, 0x2000), (0x1800, 0x3000));
        let mut flights = Flights::default();
        for _ in 0..3 {
            flights.declare(a, 7);
        }
        flights.declare(b, 7);
        flights.declare(a, 8);
        // Flight 7 lands: `a` is still flight 8's, `b` was only flight 7's.
        assert_eq!(flights.done(7, &[a, b]), vec![b]);
        // Declared again meanwhile by a third.
        flights.declare(a, 9);
        assert_eq!(flights.done(8, &[a]), vec![]);
        assert_eq!(flights.done(9, &[a]), vec![a]);
        assert!(flights.0.is_empty());
        // The later flight first: the same.
        flights.declare(a, 1);
        flights.declare(a, 2);
        assert_eq!(flights.done(2, &[a]), vec![]);
        assert_eq!(flights.done(1, &[a]), vec![a]);
        // An unknown range is not a receipt.
        assert_eq!(flights.done(1, &[b]), vec![]);
    }

    #[test]
    fn cpu_b188_relay_range_retirement_requires_exact_occurrence() {
        let (a, b) = ((10, 20), (15, 25));
        let mut flights = Flights::default();
        flights.declare(a, 41);
        flights.declare(a, 42);
        flights.declare(a, 41); // duplicate declaration after another owner
        flights.declare(b, 42);
        assert!(flights.owns(42, &[a, b]));
        assert!(!flights.owns(41, &[a, b]));
        assert!(!flights.owns(40, &[a]));
        assert!(flights.done(40, &[a, b]).is_empty());
        assert!(flights.done(41, &[a, a, b]).is_empty());
        assert!(flights.done(41, &[a, b]).is_empty());
        assert!(!flights.owns(41, &[a]));
        assert!(flights.owns(42, &[a, b]));
        assert_eq!(flights.0[&a], vec![42]);
        assert_eq!(flights.0[&b], vec![42]);
        assert_eq!(flights.done(42, &[b, a, a]), vec![a, b]);
        flights.declare(a, 43);
        assert!(flights.done(42, &[a]).is_empty());
        assert_eq!(flights.done(43, &[a]), vec![a]);
        assert!(flights.0.is_empty());
    }

    /// The merge moves exactly the bytes the card changed, into title
    /// memory and into the reference, and stores nothing else.
    #[test]
    fn the_merge_stores_only_what_the_card_changed() {
        let held0: Vec<u8> = (0..200u32).map(|i| (i * 5 + 1) as u8).collect();
        let mut now = held0.clone();
        for at in [0usize, 3, 4, 5, 64, 199] {
            now[at] ^= 0x33;
        }
        // The title wrote other bytes meanwhile, and one the card wrote too.
        let mut title = held0.clone();
        for at in [1usize, 5, 100] {
            title[at] = 0xee;
        }
        let title0 = title.clone();
        let mut held = held0.clone();
        assert!(merge_piece(&now, &mut held, &mut title));
        for at in 0..200 {
            if now[at] != held0[at] {
                assert_eq!((title[at], held[at]), (now[at], now[at]), "the card's byte at {at}");
            } else {
                assert_eq!((title[at], held[at]), (title0[at], held0[at]), "untouched at {at}");
            }
        }
        // Again with nothing new: nothing changes and nothing is reported.
        let (title1, held1) = (title.clone(), held.clone());
        assert!(!merge_piece(&now, &mut held, &mut title));
        assert_eq!((title, held), (title1, held1));
    }

    #[test]
    fn ranges_are_cut_out() {
        assert_eq!(outside(10, 50, vec![]), vec![(10, 50)]);
        assert_eq!(outside(10, 50, vec![(0, 10), (50, 60)]), vec![(10, 50)]);
        assert_eq!(outside(10, 50, vec![(30, 35), (0, 12), (34, 40), (48, 99)]), vec![(12, 30), (40, 48)]);
        assert_eq!(outside(10, 50, vec![(0, 99)]), vec![]);
    }

    /// A model of a copy in the PC's memory under the relay: the card
    /// writes `copy` directly; `snap` is the snapshot; `title` is title
    /// memory. Flight A and flight B declare overlapping ranges and both
    /// are in the air; the title's CPU writes in between and its bytes are
    /// put in beside the flights' (`merge_under_writes`: into the copy and
    /// the snapshot); A lands while B is still writing; then B lands.
    #[test]
    fn two_flights_overlapping_ranges_and_a_cpu_write_in_between() {
        const N: usize = 64;
        let base: Vec<u8> = (0..N as u32).map(|i| i as u8).collect();
        let (mut copy, mut title) = (base.clone(), base.clone());
        // A declares [0, 40), B declares [24, 64): each byte's snapshot is
        // taken when the first range that holds it is declared.
        let (a, b) = ((0usize, 40usize), (24usize, 64usize));
        let mut snap = base.clone();
        // The card runs A: writes 4..12 and 30..34.
        for at in (4..12).chain(30..34) {
            copy[at] = 0xa0;
        }
        // The title's CPU writes 8..10 (over A's bytes), 20 and 50, after
        // A's refresh: the next submission's preparing finds them against
        // the snapshot and puts them in, into the copy and the snapshot.
        for at in [8usize, 9, 20, 50] {
            title[at] = 0x77;
        }
        for (at, n) in changed_runs(&title, &snap) {
            copy[at..at + n].copy_from_slice(&title[at..at + n]);
            snap[at..at + n].copy_from_slice(&title[at..at + n]);
        }
        // The card starts B: it has written 32..36 so far, over A's 32..34.
        for at in 32..36 {
            copy[at] = 0xb0;
        }
        // A lands (B still on the card): its range is merged. The copy is
        // read once and not written.
        let seen = copy.clone();
        {
            let mut t = title[a.0..a.1].to_vec();
            assert!(merge_piece(&seen[a.0..a.1], &mut snap[a.0..a.1], &mut t));
            title[a.0..a.1].copy_from_slice(&t);
        }
        assert_eq!(copy, seen, "the merge stores nothing into the copy");
        // A's bytes are in title memory, except where the title wrote
        // after A's shaders did (8, 9: the title's); B's first bytes came
        // along; nothing of B's range beyond A's was touched.
        for at in (4..8).chain(10..12).chain(30..32) {
            assert_eq!(title[at], 0xa0, "A's byte at {at}");
        }
        assert_eq!((title[8], title[9], title[20], title[50]), (0x77, 0x77, 0x77, 0x77));
        for at in 32..36 {
            assert_eq!(title[at], 0xb0, "B's byte so far at {at}");
        }
        // The card finishes B: 36..44.
        for at in 36..44 {
            copy[at] = 0xb1;
        }
        // The title's CPU writes 40 after B's shader did: found against
        // the snapshot at the next preparing, which is before B lands.
        title[40] = 0x55;
        for (at, n) in changed_runs(&title[b.0..b.1], &snap[b.0..b.1]) {
            let at = at + b.0;
            copy[at..at + n].copy_from_slice(&title[at..at + n]);
            snap[at..at + n].copy_from_slice(&title[at..at + n]);
        }
        // B lands.
        let seen = copy.clone();
        {
            let mut t = title[b.0..b.1].to_vec();
            assert!(merge_piece(&seen[b.0..b.1], &mut snap[b.0..b.1], &mut t));
            title[b.0..b.1].copy_from_slice(&t);
        }
        // B's results are there, never replaced by A's older ones.
        for at in 32..36 {
            assert_eq!(title[at], 0xb0);
        }
        for at in (36..40).chain(41..44) {
            assert_eq!(title[at], 0xb1, "B's byte at {at}");
        }
        assert_eq!(title[40], 0x55, "the title wrote it last");
        // In the declared ranges the copy, the snapshot and title memory
        // now agree byte for byte: nothing is left to hand back, and
        // nothing was lost.
        assert_eq!(copy[a.0..b.1], title[a.0..b.1]);
        assert_eq!(snap[a.0..b.1], title[a.0..b.1]);
        // A third merge finds nothing.
        let mut t = title.clone();
        assert!(!merge_piece(&copy, &mut snap, &mut t));
    }

    /// A model of a copy in the card's memory under the relay: `card` is
    /// the card's side, `cpu` the CPU's side, `title` title memory. The
    /// title's changed bytes go into the CPU's side at once and up to the
    /// card with a later send; pieces fetched before that send must not
    /// take the card's older bytes there for something the card wrote.
    #[test]
    fn title_bytes_not_yet_on_the_card_are_not_taken_for_shader_writes() {
        const N: usize = 48;
        let base: Vec<u8> = (0..N as u32).map(|i| (i + 100) as u8).collect();
        let (mut card, mut cpu, mut title) = (base.clone(), base.clone(), base.clone());
        // Flight A's shaders write 10..14 on the card.
        for at in 10..14 {
            card[at] = 0xa0;
        }
        // The title's CPU writes 12 (over A's) and 30; the preparing of
        // the next submission puts both into the CPU's side and notes them
        // to go up (send 5). They are not on the card yet.
        title[12] = 0x77;
        title[30] = 0x78;
        let mut noted = Vec::new();
        for (at, n) in changed_runs(&title, &cpu) {
            cpu[at..at + n].copy_from_slice(&title[at..at + n]);
            noted.push((at, at + n, 5u64));
        }
        // A's pieces are fetched after send 4, before send 5: the fetch
        // holds A's bytes and the card's old bytes at 12 and 30.
        let fetched = card.clone();
        let fetched_after = 4u64;
        // Send 5 goes up behind it.
        for &(a, b, _) in &noted {
            card[a..b].copy_from_slice(&cpu[a..b]);
        }
        // The merge leaves out what went up after the fetch.
        let skip: Vec<(usize, usize)> = noted.iter().filter(|s| s.2 > fetched_after).map(|s| (s.0, s.1)).collect();
        let mut changed = false;
        for (a, b) in outside(0, N, skip) {
            let mut t = title[a..b].to_vec();
            changed |= merge_piece(&fetched[a..b], &mut cpu[a..b], &mut t);
            title[a..b].copy_from_slice(&t);
        }
        assert!(changed);
        // A's bytes arrived; the title's two writes stand, in title memory
        // and on both sides of the copy.
        for at in [10usize, 11, 13] {
            assert_eq!((title[at], cpu[at]), (0xa0, 0xa0));
        }
        assert_eq!((title[12], cpu[12], card[12]), (0x77, 0x77, 0x77));
        assert_eq!((title[30], cpu[30], card[30]), (0x78, 0x78, 0x78));
        assert_eq!(card, cpu);
        assert_eq!(card, title);
        // Without the leaving out, the card's old byte at 30 would have
        // been taken for a shader write and put over the title's.
        let mut wrong_title = title.clone();
        let mut wrong_cpu = cpu.clone();
        merge_piece(&fetched, &mut wrong_cpu, &mut wrong_title);
        assert_eq!(wrong_title[30], base[30]);
    }
}

/// Snapshot memory kept for reuse (already touched, so no page faults).
static POOL: Mutex<Vec<Vec<u8>>> = Mutex::new(Vec::new());

/// An empty buffer with room for `n` bytes, from the pool if it has one
/// of about that size: a small copy's snapshot took the 174 MB buffer kept
/// for the big heap's, which then got another, until eight of them were
/// reserved (1.4 GB in run 24).
fn pooled(n: usize) -> Vec<u8> {
    let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
    let most = n.saturating_mul(4).max(1 << 20);
    let fit = pool
        .iter()
        .enumerate()
        .filter(|(_, v)| v.capacity() >= n && v.capacity() <= most)
        .min_by_key(|(_, v)| v.capacity())
        .map(|(i, _)| i);
    let mut v = match fit {
        Some(i) => pool.swap_remove(i),
        None => Vec::with_capacity(n),
    };
    v.clear();
    v
}

/// How many snapshot buffers are kept (`VICTORY_SNAPSHOT_POOL`; `8`: as
/// before).
///
/// A frame gives some 330 ranges of copies in the PC's memory to shaders, and
/// most are of copies of their own; with two or three frames in the air eight
/// buffers were the eight largest, and every other snapshot was memory fresh
/// from the kernel and given back to it: 11 % of the submitting thread in the
/// opening (profile cpu-1: `NtAllocateVirtualMemory` under
/// [`Shadow::writing`]), and the page faults of filling it.
fn snapshots_kept() -> usize {
    static MOST: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *MOST.get_or_init(|| std::env::var("VICTORY_SNAPSHOT_POOL").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(1024))
}

/// Returns a snapshot buffer to the pool: at most [`snapshots_kept`] kept,
/// the largest, and of those the largest one and the next ones up to `KEPT`
/// bytes in all.
fn give_back(v: Vec<u8>) {
    const KEPT: usize = 512 << 20;
    let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
    pool.push(v);
    pool.sort_by_key(|v| std::cmp::Reverse(v.capacity()));
    let (mut kept, mut total) = (0, 0usize);
    for v in pool.iter().take(snapshots_kept()) {
        total = total.saturating_add(v.capacity());
        if kept > 0 && total > KEPT {
            break;
        }
        kept += 1;
    }
    // (Given back to the kernel without the lock: milliseconds.)
    let gone = pool.split_off(kept);
    drop(pool);
    drop(gone);
}

const NOT_WATCHED: u8 = 2;
/// Watched, not by the kernel but by the guards, when last asked about.
const GUARDED: u8 = 3;

// Fixed-size equality compiles to two SIMD comparisons on Windows x64.
// Only the first or last unequal chunk needs a byte-wise search.
const DIFF_CHUNK: usize = 32;

/// Where `a` and `b` first differ within their common length.
fn first_difference(a: &[u8], b: &[u8]) -> Option<usize> {
    let len = a.len().min(b.len());
    let (a_chunks, a_tail) = a[..len].as_chunks::<DIFF_CHUNK>();
    let (b_chunks, b_tail) = b[..len].as_chunks::<DIFF_CHUNK>();
    let (offset, a, b) = match a_chunks.iter().zip(b_chunks).position(|(x, y)| x != y) {
        Some(i) => (i * DIFF_CHUNK, &a_chunks[i][..], &b_chunks[i][..]),
        None => (len - a_tail.len(), a_tail, b_tail),
    };
    a.iter().zip(b).position(|(x, y)| x != y).map(|i| offset + i)
}

/// Where `a` and `b` last differ within their common length.
fn last_difference(a: &[u8], b: &[u8]) -> Option<usize> {
    let len = a.len().min(b.len());
    let (a_chunks, a_tail) = a[..len].as_chunks::<DIFF_CHUNK>();
    let (b_chunks, b_tail) = b[..len].as_chunks::<DIFF_CHUNK>();
    if let Some(i) = a_tail.iter().zip(b_tail).rposition(|(x, y)| x != y) {
        return Some(len - a_tail.len() + i);
    }
    let chunk = a_chunks.iter().zip(b_chunks).rposition(|(x, y)| x != y)?;
    a_chunks[chunk]
        .iter()
        .zip(&b_chunks[chunk])
        .rposition(|(x, y)| x != y)
        .map(|i| chunk * DIFF_CHUNK + i)
}

#[cfg(test)]
mod difference_tests {
    use super::{first_difference, last_difference};

    /// The chunk searches agree with a byte-wise scan across chunk boundaries.
    #[test]
    fn differences_are_found_as_byte_by_byte() {
        let base: Vec<u8> = (0..98u32).map(|i| (i * 7 + 3) as u8).collect();
        for len in [0, 1, 31, 32, 33, 63, 64, 65, 97] {
            let a = &base[1..1 + len];
            let same = a.to_vec();
            assert_eq!(first_difference(&same, a), None);
            assert_eq!(last_difference(&same, a), None);
            for at in 0..len {
                for other in at..len {
                    let mut b = a.to_vec();
                    b[at] ^= 0x80;
                    b[other] ^= 0x01;
                    let first = a.iter().zip(&b).position(|(x, y)| x != y);
                    let last = a.iter().zip(&b).rposition(|(x, y)| x != y);
                    assert_eq!(first_difference(a, &b), first, "{len} {at} {other}");
                    assert_eq!(last_difference(a, &b), last, "{len} {at} {other}");
                }
            }
        }
    }

    #[test]
    fn differences_ignore_bytes_past_the_shorter_slice() {
        let a = [0; 65];
        let mut b = [0; 67];
        b[65] = 1;
        assert_eq!(first_difference(&a, &b), None);
        assert_eq!(last_difference(&b, &a), None);
        b[32] = 1;
        b[64] = 1;
        assert_eq!(first_difference(&b, &a), Some(32));
        assert_eq!(last_difference(&a, &b), Some(64));
    }
}

/// The unit shader writes are looked for and put back in.
const PIECE: usize = 64 << 10;

/// Calls `f` with `[from, to)` cut at multiples of [`PIECE`].
fn for_pieces_of(from: usize, to: usize, mut f: impl FnMut(usize, usize)) {
    let mut at = from;
    while at < to {
        let next = ((at / PIECE + 1) * PIECE).min(to);
        f(at, next);
        at = next;
    }
}

/// Copies `len` bytes, on several threads if they are many: a snapshot of
/// the world's big heap is 100-170 MB per submission, 2-4 GB a frame, and
/// one thread copies some 8 GB/s.
///
/// # Safety
/// Both ranges are valid for `len` bytes and do not overlap.
unsafe fn copy_wide(src: *const u8, dst: *mut u8, len: usize) {
    const PER_THREAD: usize = 16 << 20;
    let threads = (len / PER_THREAD).clamp(1, 6);
    if threads == 1 {
        // SAFETY: the caller's.
        unsafe { std::ptr::copy_nonoverlapping(src, dst, len) };
        return;
    }
    let (src, dst, each) = (src as usize, dst as usize, len.div_ceil(threads));
    std::thread::scope(|s| {
        for i in 0..threads {
            let at = (i * each).min(len);
            let n = each.min(len - at);
            s.spawn(move || {
                // SAFETY: a part of the caller's ranges.
                unsafe { std::ptr::copy_nonoverlapping((src + at) as *const u8, (dst + at) as *mut u8, n) };
            });
        }
    });
}

/// Whether the snapshots of a submission's shader-written ranges, and the
/// compare that finds what the shaders wrote, run on several threads
/// across ranges (`VICTORY_WIDE_BACK=1`; off by default).
///
/// Both ran range by range on the submitting thread, a range on several
/// threads only if it was 16 MiB or more. The ranges left on the CPU's side
/// since the big buffers went to the card are small and many: in run 86,
/// 7,024 declared ranges a frame, 375 MB of them compared after the card
/// ran in 563 pieces of work, none of 16 MiB: 51 ms a frame of snapshots
/// and 35 ms of comparing, one thread, bound by one core's memory speed.
///
/// With the switch a submission's snapshots are noted as it is prepared
/// and taken together when its refreshes are done, just before it goes to
/// the card ([`take_snapshots`]), and the compares of everything declared
/// run together after the card ([`find_all`]), both cut into pieces of
/// work of about 1 MiB for a few threads that are kept ([`wide`]). The
/// bytes taken and the bytes compared are the same ones: a range's bytes
/// cannot change between the moment it is declared and the end of the
/// preparing (a declared range is left alone by every refresh, the title's
/// own copies write title memory and not the copy, and the card runs the
/// lists only afterwards).
pub(crate) fn wide_back() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    // On by default; `VICTORY_WIDE_BACK=0` turns it off.
    *ON.get_or_init(|| std::env::var_os("VICTORY_WIDE_BACK").is_none_or(|v| v != "0"))
}

type Job = Box<dyn FnOnce() + Send>;

/// Threads kept for [`wide`]: what they are to do, and the word that there
/// is something.
struct Workers {
    jobs: Mutex<std::collections::VecDeque<Job>>,
    more: std::sync::Condvar,
    /// How many jobs there are, for [`spin`].
    there: std::sync::atomic::AtomicUsize,
}

/// Waits awake until `there` says so, `VICTORY_WIDE_SPIN` microseconds at
/// most (0, the default: not at all): asleep, a thread is woken in 50 us and
/// more, 95 times a frame.
fn spin(there: impl Fn() -> bool) {
    static MOST: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let most = *MOST.get_or_init(|| std::env::var("VICTORY_WIDE_SPIN").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0));
    if most == 0 {
        return;
    }
    let began = std::time::Instant::now();
    while !there() && (began.elapsed().as_micros() as u64) < most {
        for _ in 0..16 {
            std::hint::spin_loop();
        }
    }
}

/// How many threads are kept for [`wide`]: three eighths of the logical processors, 2 to 8
/// (`VICTORY_WIDE_THREADS=<n>`, 1 to 32, in its place). A quarter of them, 2 to 6, until
/// 2026-11-27: on 16 logical processors 4 threads; with 8, the opening's cutscenes had 13
/// seconds of 256 at 40 ms a frame or more in place of 28, and the stretch in which a scene
/// streams in 38.9 ms a frame in place of 41.6 (runs v5q, v6q; gameplay not measured, the
/// title's own threads want processors there, hence 6 of 16).
fn wide_threads() -> usize {
    static ASKED: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    let asked = *ASKED.get_or_init(|| {
        let n = std::env::var("VICTORY_WIDE_THREADS").ok()?.trim().parse::<usize>().ok()?.clamp(1, 32);
        tracing::info!(n, "threads kept for refreshes on several threads (VICTORY_WIDE_THREADS)");
        Some(n)
    });
    asked.unwrap_or_else(|| std::thread::available_parallelism().map_or(4, |n| n.get() * 3 / 8).clamp(2, 8))
}

fn workers() -> &'static Workers {
    static WORKERS: std::sync::OnceLock<Workers> = std::sync::OnceLock::new();
    static STARTED: std::sync::Once = std::sync::Once::new();
    let workers = WORKERS.get_or_init(|| Workers {
        jobs: Mutex::new(std::collections::VecDeque::new()),
        more: std::sync::Condvar::new(),
        there: std::sync::atomic::AtomicUsize::new(0),
    });
    STARTED.call_once(|| {
        for i in 0..wide_threads() {
            let _ = std::thread::Builder::new().name(format!("victory-wide-{i}")).spawn(move || {
                crate::cores::keep_helper_on_fast_cores("victory-wide");
                let workers = WORKERS.get().expect("made above");
                loop {
                    let job = {
                        // A little while awake first: the next work comes
                        // within microseconds more often than not.
                        spin(|| workers.there.load(Ordering::Acquire) > 0);
                        let mut jobs = workers.jobs.lock().unwrap_or_else(|e| e.into_inner());
                        loop {
                            if let Some(job) = jobs.pop_front() {
                                workers.there.fetch_sub(1, Ordering::AcqRel);
                                break job;
                            }
                            jobs = workers.more.wait(jobs).unwrap_or_else(|e| e.into_inner());
                        }
                    };
                    let _working = crate::timeline::span("a job for another thread");
                    job();
                }
            });
        }
    });
    workers
}

/// Runs `jobs` on the kept threads and on this one, and returns when all
/// of them are done. The jobs copy and compare memory; they do not panic.
fn wide(jobs: Vec<Job>) {
    if jobs.len() < 2 {
        for job in jobs {
            job();
        }
        return;
    }
    let workers = workers();
    let _wide = crate::timeline::span("work spread over threads");
    // Helpers woken: one for each job beyond the one this thread takes
    // first, at most all of them. All were woken for every call (4 for 2
    // jobs), and those that found nothing went back to sleep; a helper busy
    // meanwhile looks at the queue before it sleeps again, and this thread
    // takes what nobody took.
    let wake = (jobs.len() - 1).min(wide_threads());
    let left = Arc::new((Mutex::new(jobs.len()), std::sync::Condvar::new()));
    {
        let mut queue = workers.jobs.lock().unwrap_or_else(|e| e.into_inner());
        for job in jobs {
            let left = left.clone();
            workers.there.fetch_add(1, Ordering::AcqRel);
            queue.push_back(Box::new(move || {
                job();
                let mut n = left.0.lock().unwrap_or_else(|e| e.into_inner());
                *n -= 1;
                if *n == 0 {
                    left.1.notify_all();
                }
            }));
        }
    }
    if wake >= wide_threads() {
        workers.more.notify_all();
    } else {
        (0..wake).for_each(|_| workers.more.notify_one());
    }
    loop {
        let job = workers.jobs.lock().unwrap_or_else(|e| e.into_inner()).pop_front();
        match job {
            Some(job) => {
                workers.there.fetch_sub(1, Ordering::AcqRel);
                job()
            }
            None => break,
        }
    }
    spin(|| left.0.try_lock().is_ok_and(|n| *n == 0));
    let mut n = left.0.lock().unwrap_or_else(|e| e.into_inner());
    while *n > 0 {
        n = left.1.wait(n).unwrap_or_else(|e| e.into_inner());
    }
}

/// [`wide`], for the host's own work on host copies (a submission's
/// refreshes, the merge of what shaders wrote to card copies).
pub(crate) fn wide_run(jobs: Vec<Box<dyn FnOnce() + Send>>) {
    wide(jobs);
}

/// Calls `work` with every number under `n`, on the kept threads and on
/// this one, the next number to whichever is free: for thousands of small
/// pieces of work, where a job each ([`wide`]) is mostly the jobs' queue.
pub(crate) fn wide_each(n: usize, work: impl Fn(usize) + Send + Sync + 'static) {
    let next = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let work = Arc::new(work);
    let threads = (wide_threads() + 1).min(n);
    let jobs = (0..threads)
        .map(|_| {
            let (next, work) = (next.clone(), work.clone());
            Box::new(move || {
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    if i >= n {
                        break;
                    }
                    work(i);
                }
            }) as Job
        })
        .collect();
    wide(jobs);
}

/// About this many bytes to a piece of work for [`wide`].
const WIDE_JOB: usize = 1 << 20;

/// With [`wide_back`]: the snapshots noted while a submission is prepared
/// (from, to, bytes), taken by [`take_snapshots`].
static SNAPS: Mutex<Vec<(usize, usize, usize)>> = Mutex::new(Vec::new());

/// With [`wide_back`], when a submission's refreshes are done and before
/// its lists go to the card: takes the snapshots [`Shadow::writing`] noted.
/// Nothing to do without the switch.
pub(crate) fn take_snapshots() {
    let snaps = std::mem::take(&mut *SNAPS.lock().unwrap_or_else(|e| e.into_inner()));
    if snaps.is_empty() {
        return;
    }
    wide(copy_jobs(snaps));
}

/// `copies` (from, to, bytes) as pieces of work of about [`WIDE_JOB`]
/// bytes each: long ones cut, short ones together.
fn copy_jobs(copies: Vec<(usize, usize, usize)>) -> Vec<Job> {
    let mut jobs: Vec<Job> = Vec::new();
    let mut group: Vec<(usize, usize, usize)> = Vec::new();
    let mut bytes = 0;
    let flush = |group: &mut Vec<(usize, usize, usize)>, jobs: &mut Vec<Job>| {
        let group = std::mem::take(group);
        if !group.is_empty() {
            jobs.push(Box::new(move || {
                for (src, dst, len) in group {
                    // SAFETY: the caller's ranges: a host copy's mapping and
                    // its snapshot, which do not overlap.
                    unsafe { std::ptr::copy_nonoverlapping(src as *const u8, dst as *mut u8, len) };
                }
            }));
        }
    };
    for (src, dst, len) in copies {
        let mut at = 0;
        while at < len {
            let n = (WIDE_JOB - bytes).min(len - at);
            group.push((src + at, dst + at, n));
            at += n;
            bytes += n;
            if bytes >= WIDE_JOB {
                flush(&mut group, &mut jobs);
                bytes = 0;
            }
        }
    }
    flush(&mut group, &mut jobs);
    jobs
}

/// With [`wide_back`]: for each of `work` (a copy not in the card's memory
/// and a range `[address, end)` its shaders may have written, declared and
/// not yet done), the 64 KiB pieces that differ from the snapshot, as
/// [`Shadow::copy_back_with`] takes them; found on several threads.
pub(crate) fn find_all(work: &[(Arc<Shadow>, usize, usize)]) -> Vec<Vec<(usize, usize)>> {
    let scans = work
        .iter()
        .map(|(shadow, address, end)| {
            // Card mirrors have a separate pinned readback path.
            if shadow.card.is_some() { return (0, 0, 0, 0, 0); }
            let (from, to) = shadow.inside(*address, end.saturating_sub(*address));
            // The snapshot's memory stays until the range is done with
            // (`copy_back_done`), which comes after this.
            match shadow.before.lock().unwrap_or_else(|e| e.into_inner()).as_ref() {
                Some(before) => (shadow.data as usize, before.as_ptr() as usize, shadow.start as usize, from, to),
                None => (0, 0, 0, 0, 0),
            }
        })
        .collect();
    find_pieces(scans)
}

/// For each of `scans` (where a copy's bytes are, where its snapshot's
/// are, the title address the copy starts at, offsets from and to): the
/// 64 KiB pieces (cut at multiples of 64 KiB of title memory, as
/// [`Shadow::differing`] cuts them) of `[from, to)` whose bytes differ, as
/// (offset, bytes) in order. On several threads ([`wide`]), in pieces of
/// work of about [`WIDE_JOB`] bytes that hold whole pieces.
fn find_pieces(scans: Vec<(usize, usize, usize, usize, usize)>) -> Vec<Vec<(usize, usize)>> {
    // What a job finds: (which scan, its place among that scan's jobs, the
    // pieces).
    type Found = Vec<(usize, usize, Vec<(usize, usize)>)>;
    // A job's part of a scan: the scan, then which and place.
    type Part = (usize, usize, usize, usize, usize, usize, usize);
    let found: Arc<Mutex<Found>> = Arc::default();
    let mut jobs: Vec<Job> = Vec::new();
    let mut group: Vec<Part> = Vec::new();
    let mut bytes = 0;
    let flush = |group: &mut Vec<Part>, jobs: &mut Vec<Job>| {
        let group = std::mem::take(group);
        if group.is_empty() {
            return;
        }
        let found = found.clone();
        jobs.push(Box::new(move || {
            let mut mine: Found = Vec::with_capacity(group.len());
            for (data, before, start, from, to, which, place) in group {
                let mut pieces = Vec::new();
                let mut at = from;
                while at < to {
                    let n = (PIECE - (start + at) % PIECE).min(to - at);
                    // SAFETY: inside the copy's mapping and its snapshot
                    // (which holds the copy's bytes at the copy's offsets);
                    // nothing writes either while a submission's results
                    // are compared.
                    let (now, old) = unsafe {
                        (
                            std::slice::from_raw_parts((data + at) as *const u8, n),
                            std::slice::from_raw_parts((before + at) as *const u8, n),
                        )
                    };
                    if now != old {
                        pieces.push((at, n));
                    }
                    at += n;
                }
                mine.push((which, place, pieces));
            }
            found.lock().unwrap_or_else(|e| e.into_inner()).extend(mine);
        }));
    };
    let count = scans.len();
    for (which, (data, before, start, from, to)) in scans.into_iter().enumerate() {
        let (mut at, mut place) = (from, 0);
        while at < to {
            // Cut where pieces end, so that every job sees whole pieces.
            let room = (WIDE_JOB - bytes).max(PIECE);
            let mut next = (at + room).min(to);
            if next < to {
                next -= (start + next) % PIECE;
                if next <= at {
                    next = (at + PIECE - (start + at) % PIECE).min(to);
                }
            }
            group.push((data, before, start, at, next, which, place));
            bytes += next - at;
            place += 1;
            at = next;
            if bytes >= WIDE_JOB {
                flush(&mut group, &mut jobs);
                bytes = 0;
            }
        }
    }
    flush(&mut group, &mut jobs);
    wide(jobs);
    let mut found = std::mem::take(&mut *found.lock().unwrap_or_else(|e| e.into_inner()));
    found.sort_unstable_by_key(|f| (f.0, f.1));
    let mut out = vec![Vec::new(); count];
    for (which, _, pieces) in found {
        out[which].extend(pieces);
    }
    out
}

/// Since the last frame-rate line, of the shader-written ranges looked for
/// on the CPU (copies not in the card's memory): bytes snapshotted in
/// windows outside buffers and in title buffers' copies; bytes compared in
/// windows, in buffers' copies, and of those in copies of 1 MiB or more;
/// ranges compared in windows and in buffers' copies.
static BACK_CLASS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];

/// For the frame-rate line: where the CPU's search for shader writes goes
/// (per frame). A copy of a title buffer can go to the card's memory,
/// where the card does the search (`VICTORY_CARD_BUFFERS_MIN_MB`); a
/// window outside buffers cannot as the code stands.
pub(crate) fn back_line(frames: f64) {
    let c: Vec<f64> = BACK_CLASS.iter().map(|c| c.swap(0, Ordering::Relaxed) as f64 / frames).collect();
    if c.iter().all(|&v| v == 0.0) {
        return;
    }
    let mb = |v: f64| v / (1 << 20) as f64;
    tracing::info!(
        "shader writes looked for on the CPU per frame: {:.1} MB compared in {:.0} ranges of windows outside buffers ({:.1} MB \
         snapshotted), {:.1} MB in {:.0} ranges of title buffers' copies ({:.1} MB snapshotted), of them {:.1} MB in copies \
         of 1 MiB or more (VICTORY_CARD_BUFFERS_MIN_MB=1 would have the card look there)",
        mb(c[2]),
        c[5],
        mb(c[0]),
        mb(c[3]),
        c[6],
        mb(c[1]),
        mb(c[4]),
    );
}

#[cfg(test)]
mod wide_tests {
    use super::{Job, PIECE, WIDE_JOB, copy_jobs, find_pieces, wide};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// Every job runs once, however many there are, and `wide` returns
    /// only when all have.
    #[test]
    fn all_jobs_run_before_wide_returns() {
        for n in [0usize, 1, 2, 7, 300] {
            let ran = Arc::new(AtomicUsize::new(0));
            let jobs: Vec<Job> = (0..n)
                .map(|i| {
                    let ran = ran.clone();
                    Box::new(move || {
                        ran.fetch_add(i + 1, Ordering::Relaxed);
                    }) as Job
                })
                .collect();
            wide(jobs);
            assert_eq!(ran.load(Ordering::Relaxed), n * (n + 1) / 2, "{n} jobs");
        }
    }

    /// Copies cut into jobs copy every byte once: long ones, short ones
    /// and empty ones.
    #[test]
    fn copies_cut_into_jobs_copy_the_same_bytes() {
        let len = 3 * WIDE_JOB + 12345;
        let src: Vec<u8> = (0..len).map(|i| (i * 31 + i / 977) as u8).collect();
        let mut dst = vec![0u8; len];
        let (s, d) = (src.as_ptr() as usize, dst.as_mut_ptr() as usize);
        // Ranges of the buffer, each to the same offsets of the other.
        let cuts = [0, 1, 1, 4096, 70_000, WIDE_JOB + 3, 2 * WIDE_JOB + 3, 2 * WIDE_JOB + 9, len];
        let copies: Vec<(usize, usize, usize)> = cuts.windows(2).map(|w| (s + w[0], d + w[0], w[1] - w[0])).collect();
        let jobs = copy_jobs(copies);
        assert!(jobs.len() >= 3);
        wide(jobs);
        assert!(src == dst);
    }

    /// The pieces found on several threads are the ones a walk piece by
    /// piece finds, for copies that start anywhere in a 64 KiB piece of
    /// title memory and ranges that start and end anywhere.
    #[test]
    fn pieces_found_wide_are_those_found_one_by_one() {
        let len = 5 * WIDE_JOB / 2 + 777;
        let old: Vec<u8> = (0..len).map(|i| (i * 7 + i / 513) as u8).collect();
        let mut now = old.clone();
        // Changes: single bytes at piece edges, a run across two pieces,
        // the last byte, and nothing in between.
        for at in [0usize, 1, PIECE - 1, PIECE, 3 * PIECE + 5, WIDE_JOB - 1, WIDE_JOB, WIDE_JOB + PIECE / 2, 2 * WIDE_JOB + 9, len - 1] {
            now[at] ^= 0x5a;
        }
        for byte in &mut now[9 * PIECE - 40..9 * PIECE + 40] {
            *byte ^= 0x01;
        }
        let (data, before) = (now.as_ptr() as usize, old.as_ptr() as usize);
        let mut scans = Vec::new();
        let mut wanted = Vec::new();
        for start in [0usize, 4096, PIECE - 16, 0xd_b790_df00] {
            for (from, to) in [(0, len), (0, 1), (1, 2), (PIECE - 1, PIECE + 1), (3 * PIECE, 3 * PIECE), (12345, len - 1), (WIDE_JOB - 3, 2 * WIDE_JOB + 10)] {
                scans.push((data, before, start, from, to));
                let mut pieces = Vec::new();
                let mut at = from;
                while at < to {
                    let n = (PIECE - (start + at) % PIECE).min(to - at);
                    if now[at..at + n] != old[at..at + n] {
                        pieces.push((at, n));
                    }
                    at += n;
                }
                wanted.push(pieces);
            }
        }
        // A scan of nothing (a range whose snapshot is gone).
        scans.push((0, 0, 0, 0, 0));
        wanted.push(Vec::new());
        assert_eq!(find_pieces(scans), wanted);
    }
}

/// What [`Shadow::copy_back`] does with a piece that differs from the
/// snapshot: `host` is the copy's bytes there, `old` the snapshot's. From
/// the first byte that differs to the last, title memory is read into
/// `title` (scratch, sized to that stretch) by `read` (the stretch's offset
/// in the piece, where to), the GPU's bytes are put in and `host` takes the
/// result. The stretch's offset in the piece and its length if that changed
/// title memory; none if nothing differs or title memory is not there.
/// `runs` takes the runs of the stretch (offsets into `title`, lengths)
/// whose bytes are the GPU's and differ from the title's as read: only
/// those are to be written, so a title write that lands between the read
/// and the write elsewhere in the stretch stays (upstream VIctory #2009).
/// `mask` is scratch.
fn back_piece(
    host: &mut [u8],
    old: &[u8],
    title: &mut Vec<u8>,
    mask: &mut Vec<u8>,
    runs: &mut Vec<(usize, usize)>,
    read: impl FnOnce(usize, &mut [u8]) -> bool,
) -> Option<(usize, usize)> {
    runs.clear();
    // From the first byte that differs to the last: title memory is read
    // and written there only (a shader that sets a few words of a piece
    // cost a read, a walk and a write of all 64 KiB of it).
    let first = first_difference(host, old)?;
    let last = last_difference(host, old).unwrap_or(first);
    let n = last + 1 - first;
    let (host, old) = (&mut host[first..=last], &old[first..=last]);
    title.clear();
    title.resize(n, 0);
    if !read(first, title) {
        return None;
    }
    // Title memory with the GPU's bytes put in; the copy takes the title's
    // bytes in turn.
    // Without a branch, so the loop runs many bytes at a time: the GPU's
    // byte where the copy's byte is not what it was before the submission
    // and the title left its byte as it was, else the title's. (With the
    // two searches above this was 44 ms a frame for 970 pieces.)
    // Where the shader and the title both changed a byte while the GPU ran,
    // the title's stays: the shader computed its byte from the copy's older
    // data (one cleared a bit of a record the title had already replaced,
    // and copying it back broke the title's object: an access violation
    // through 0xffffffff00000000; PalmVIDev e0b70476, VIctory f39c6c2).
    mask.clear();
    mask.resize(n, 0);
    let mut differs = 0u8;
    for (((t, h), o), m) in title.iter_mut().zip(host.iter_mut()).zip(old).zip(mask.iter_mut()) {
        let gpu = if (*h != *o) & (*t == *o) { 0xffu8 } else { 0 };
        let merged = (*t & !gpu) | (*h & gpu);
        *m = merged ^ *t;
        differs |= *m;
        *t = merged;
        *h = merged;
    }
    if differs == 0 {
        return None;
    }
    let mut i = 0;
    while i < n {
        while i < n && mask[i] == 0 {
            i += 1;
        }
        let start = i;
        while i < n && mask[i] != 0 {
            i += 1;
        }
        if i > start {
            runs.push((start, i - start));
        }
    }
    Some((first, n))
}

/// Since the last frame-rate line, of [`Shadow::merge_under_writes`]: pages
/// compared, changed runs put in, and their bytes.
static MERGED: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// Why [`Shadow::merge_under_writes`] last left the caller to wait.
static STALE_WHY: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

fn note_stale(why: usize) {
    STALE_WHY.store(why, Ordering::Relaxed);
}

/// [`STALE_WHY`] in words (diagnostics).
#[cfg(feature = "diagnostics")]
pub(crate) fn stale_why() -> &'static str {
    const WHY: [&str; 4] = [
        "the memory is not watched",
        "the journal does not say what was written",
        "more changed runs than a submission sends up",
        "no snapshot",
    ];
    WHY[STALE_WHY.load(Ordering::Relaxed).min(3)]
}

/// [`MERGED`], taken.
pub(crate) fn merged_stats() -> [u64; 3] {
    [0, 1, 2].map(|i| MERGED[i].swap(0, Ordering::Relaxed))
}

/// The runs of bytes where `now` differs from `was` (of one length), as
/// (offset, bytes) in order: every differing byte is in a run and no equal
/// byte is.
fn changed_runs(now: &[u8], was: &[u8]) -> Vec<(usize, usize)> {
    let n = now.len().min(was.len());
    let mut runs = Vec::new();
    let mut i = 0;
    while i < n {
        // Equal bytes, many at a time while they last (a page looked at
        // under a flight's writes hardly ever differs at all).
        while i + 512 <= n && now[i..i + 512] == was[i..i + 512] {
            i += 512;
        }
        while i + 8 <= n && now[i..i + 8] == was[i..i + 8] {
            i += 8;
        }
        while i < n && now[i] == was[i] {
            i += 1;
        }
        if i >= n {
            break;
        }
        let first = i;
        while i < n && now[i] != was[i] {
            i += 1;
        }
        runs.push((first, i - first));
    }
    runs
}

/// The kernel's page.
const KERNEL_PAGE: usize = 4096;

/// Whether a refresh looks if what counts as written is only what a landing
/// put there, and then sends nothing of it up (`VICTORY_LAND_ECHO=0`: it copies
/// and sends it, as before).
///
/// What shaders wrote comes down, goes into title memory and into the CPU's
/// side of the copy alike. In memory the kernel watches that is a write like
/// any other (it cannot be told as the guards' blocks can, `crate::land`), and
/// the next refresh of it copied the pages and sent them up again: in the dorm
/// 14.4 MB a frame of one copy of 90 MB whose 263 pieces were all fetched and
/// all sent, 28 of 72 MB over the bus in all (run submit-2). Only pages a
/// landing was noted in are compared, 4 KiB at a time: a page that is not the
/// same goes up whole, as before, and so does every other.
fn land_echo() -> bool {
    crate::toggled!("VICTORY_LAND_ECHO")
}

/// Since the last frame-rate line: bytes found to be a landing's alone, and
/// bytes a landing was noted in that were the title's too.
pub(crate) static ECHO: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Title memory the title asked for write-combined (the console's 0x400
/// protection bit), as `[start, end)` ([`title_memory_write_combined`]).
static WRITE_COMBINED: RwLock<Vec<(u64, u64)>> = RwLock::new(Vec::new());

/// The title asked for `[at, at + len)` write-combined: its CPU writes the
/// memory and does not read it (reads of such memory are uncached on the
/// console, the GDK's read-back memory is cacheable).
pub fn title_memory_write_combined(at: usize, len: usize) {
    if len == 0 {
        return;
    }
    let mut all = WRITE_COMBINED.write().unwrap_or_else(|e| e.into_inner());
    all.push((at as u64, (at + len) as u64));
}

/// The title let go of `[at, at + len)` (`len` 0: of the allocation at `at`):
/// write-combined regions in it are forgotten.
pub(crate) fn write_combined_freed(at: usize, len: usize) {
    let (at, end) = (at as u64, at.saturating_add(len) as u64);
    let mut all = WRITE_COMBINED.write().unwrap_or_else(|e| e.into_inner());
    all.retain(|&(from, to)| {
        if len == 0 {
            from != at
        } else {
            to <= at || from >= end
        }
    });
}

/// Whether all of `[start, start + len)` lies in write-combined title memory
/// (in one region the title asked for so: regions are hundreds of MB to GB).
fn is_write_combined(start: u64, len: u64) -> bool {
    let all = WRITE_COMBINED.read().unwrap_or_else(|e| e.into_inner());
    all.iter()
        .any(|&(from, to)| from <= start && start + len <= to)
}

/// Whether what shaders write into copies in the card's memory of
/// write-combined title memory stays on the card and is not compared,
/// fetched and merged into title memory (`VICTORY_WC_NO_BACK=1`; off by
/// default: an experiment).
///
/// The write-back of shader writes (`Shadow::gpu_writes`: hashes after
/// sends, compare passes after the lists, fetches of the pieces that differ
/// and their merge into title memory) keeps title memory the newest for the
/// title's CPU. Of what the gameplay frame compared (log
/// coolfox-20261126-184458), seven of the eight largest ranges, about 360 of
/// 730 MB a frame, lie in the title's write-combined memory (protection
/// 0x2404: 2.2 and 3.2 GB), and 36 MB a frame of it came back.
///
/// What it risks, and why it may hold:
/// - The title's CPU reading what shaders wrote there reads older bytes.
///   Write-combined memory is what the CPU writes and the GPU reads; read
///   back it is uncached on the console too, and results the CPU reads go
///   to cacheable memory.
/// - A page the CPU writes goes up whole from title memory (as before) and
///   so takes back what shaders wrote in the same 4 KiB page since: mixed
///   pages lose the shaders' bytes (with the write-back they were in title
///   memory). Not the dwords alone (`send_changed`): the title writing a
///   value it wrote before (a counter set to 0 again) would not go up.
/// - Another host copy of the same bytes (a texture placed there) does not
///   see what shaders wrote through title memory.
fn wc_no_back() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WC_NO_BACK").is_some_and(|v| v == "1"))
}

/// The smallest copy whose shader writes [`wc_no_back`] leaves on the card,
/// in bytes (`VICTORY_WC_NO_BACK_MIN_KB`, 0 unset: all). With every copy
/// left, the 4070 SUPER's cutscenes went near black (run xd-wcnoback,
/// 2026-11-26: small results the title reads back, such as exposure, came
/// back stale) while most of the saving is in a few ranges of hundreds of MB.
fn wc_no_back_min() -> u64 {
    static MIN: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MIN.get_or_init(|| {
        std::env::var("VICTORY_WC_NO_BACK_MIN_KB").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(0) * 1024
    })
}

/// Bytes shaders were declared to write in write-combined copies and that
/// were left on the card ([`wc_no_back`]), since the last frame-rate line.
pub(crate) static WC_LEFT: AtomicU64 = AtomicU64::new(0);

/// Whether a title buffer in write-combined memory gets one copy, in card
/// memory the CPU maps (`D3D12_HEAP_TYPE_GPU_UPLOAD`: a resizable BAR, this
/// PC's 4070 SUPER has a 16 GiB one) instead of two sides
/// (`VICTORY_WC_BAR=1`; off by default: an experiment).
///
/// Refreshes write title memory into the mapping through the bus (as they
/// write a CPU's side now); shaders read and write the card's memory; there
/// is no CPU's side, no send of what changed (a copy on the card before each
/// submission), no hashes and no compare, and what shaders write stays
/// there as with [`wc_no_back`], whose risks it takes: the CPU reading the
/// mapping would cross the bus a few bytes at a time, so nothing of ours
/// reads it for shader writes. A refresh writes whole pages, so a page the
/// title writes takes back what shaders wrote in it.
///
/// What it costs: the same card memory as the card's side of a copy with
/// two sides, counted with them ([`card_limits`]) and made only while a
/// fifth of the budget is free; the PC's memory of the CPU's side is saved.
/// Copies already made, or turned down for room, keep their two sides or
/// stay in the PC's memory.
fn wc_bar() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WC_BAR").is_some_and(|v| v == "1"))
}

/// A buffer of `size` bytes in card memory the CPU maps, for [`wc_bar`],
/// counted with the card sides of copies ([`card_limits`]).
fn wc_mapped_for(size: u64) -> Option<(ID3D12Resource, *mut u8)> {
    let (_, most) = card_limits();
    if size >= 1 << 30 {
        return None;
    }
    let host = host()?;
    if let Some([budget, used, ..]) = host.video_memory()
        && used + size > budget / 10 * 8
    {
        return None;
    }
    if !reserve_card_bytes(&CARD_BYTES[0], size, most) {
        return None;
    }
    let made = host.mapped_card_buffer(size, true);
    if made.is_none() {
        CARD_BYTES[0].fetch_sub(size, Ordering::Relaxed);
    }
    made
}

/// Whether a refresh of a copy in the card's memory takes, and sends up,
/// the dwords that title memory changed and no others
/// (`VICTORY_SEND_CHANGED=1`; off: the 64 KiB pages written since it last
/// took them, whole). Off since run tile1-0: the room lost its indirect light
/// and geometry exploded; run bis1-0, the same but for this, was right.
///
/// A page that counts as written is mostly not the title's doing, or not all
/// of it: a word the title wrote, and around it what shaders wrote and the
/// title never touched; or only what the relay put into title memory, which
/// the card and the CPU's side hold already ([`Shadow::card_merge_relay`]).
/// Sent up whole, such a page goes over whatever the card holds there that
/// did not come back yet, or never will (a write through a view nobody
/// declared): what stood on the card, newer, was gone.
///
/// What it rests on: the CPU's side is what the card's side was last known
/// to hold, for every range no shader may be writing (no refresh touches
/// the others). So a dword goes up only if title memory holds another value
/// of it than the CPU's side, which then holds it too; title memory is read
/// once, what is compared is what is stored and sent. Dwords, not bytes:
/// no shader writes less, and the title's bytes beside a changed one in its
/// dword are those the CPU's side holds.
///
/// A page never taken goes up whole as long as no shader's write was ever
/// declared for the copy. After that it is compared as any other: the CPU's
/// side and the card's began as zeros, both.
///
/// What it cannot know: that the title wrote a value over the same value.
/// Where a shader wrote in between, through a view nobody declared, the
/// shader's stays.
fn send_changed() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        #[cfg(feature = "diagnostics")]
        if crate::copystat::mode() != 0 {
            return false;
        }
        std::env::var_os("VICTORY_SEND_CHANGED").is_some_and(|v| v != "0")
    })
}

/// Since the last frame-rate line, of pages taken into copies in the
/// card's memory ([`send_changed`]): bytes compared, those of pages that
/// held the same, bytes to go up, and the runs they are.
static SEND: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// [`SEND`], taken.
#[cfg(feature = "diagnostics")]
pub(crate) fn send_stats() -> [u64; 4] {
    [0, 1, 2, 3].map(|i| SEND[i].swap(0, Ordering::Relaxed))
}

/// Whether what shaders wrote goes into title memory run by run
/// ([`put_changed`]; on by default, `VICTORY_EXACT_BACK=0` writes the whole
/// stretch from the first changed byte to the last, as before).
pub(crate) fn exact_back() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_EXACT_BACK").is_none_or(|v| v != "0"))
}

/// Since the last frame-rate line: pieces put back by [`put_changed`], the
/// writes they took, the bytes written, and the pieces whose runs were
/// joined over bytes that had not changed.
pub(crate) static PUT: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// The dwords (of title memory from `at` on) where `merged` differs from
/// `title`, as (offset, bytes) in order, joined where at most `gap` bytes
/// lie between.
fn dword_runs(at: usize, title: &[u8], merged: &[u8], gap: usize) -> Vec<(usize, usize)> {
    let mut runs: Vec<(usize, usize)> = Vec::new();
    for (from, n) in changed_runs(merged, title) {
        // Shaders write dwords: the whole of each.
        let lo = ((at + from) & !3).max(at) - at;
        let hi = ((at + from + n + 3) & !3).min(at + title.len()) - at;
        match runs.last_mut() {
            Some((a, len)) if lo <= *a + *len + gap => *len = (*len).max(hi - *a),
            _ => runs.push((lo, hi - lo)),
        }
    }
    runs
}

/// [`dword_runs`] with no gap, the fast way where it can be: a frame compares
/// 12 MB this way and finds 80,000 runs.
fn word_runs(at: usize, title: &[u8], held: &[u8]) -> Vec<(usize, usize)> {
    #[cfg(target_arch = "x86_64")]
    if at % 4 == 0 && title.len() % 4 == 0 && title.len() == held.len() && std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: the processor has AVX2, and the lengths are the same.
        return unsafe { word_runs_avx2(title, held) };
    }
    dword_runs(at, title, held, 0)
}

/// # Safety
/// AVX2, and two slices of one length, whole words.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn word_runs_avx2(title: &[u8], held: &[u8]) -> Vec<(usize, usize)> {
    use std::arch::x86_64::*;
    let mut runs: Vec<(usize, usize)> = Vec::new();
    let mut push = |from: usize, len: usize| match runs.last_mut() {
        Some((a, n)) if *a + *n == from => *n += len,
        _ => runs.push((from, len)),
    };
    let n = title.len();
    let mut i = 0;
    while i + 256 <= n {
        let mut differ = 0u64;
        for k in 0..8 {
            // SAFETY: inside both slices (`i + 256 <= n`).
            let same = unsafe {
                _mm256_cmpeq_epi32(
                    _mm256_loadu_si256(title.as_ptr().add(i + 32 * k).cast()),
                    _mm256_loadu_si256(held.as_ptr().add(i + 32 * k).cast()),
                )
            };
            differ |= u64::from(!_mm256_movemask_ps(_mm256_castsi256_ps(same)) as u8) << (8 * k);
        }
        while differ != 0 {
            let first = differ.trailing_zeros();
            let count = (differ >> first).trailing_ones();
            push(i + 4 * first as usize, 4 * count as usize);
            if first + count >= 64 {
                break;
            }
            differ &= u64::MAX << (first + count);
        }
        i += 256;
    }
    while i + 4 <= n {
        if title[i..i + 4] != held[i..i + 4] {
            push(i, 4);
        }
        i += 4;
    }
    runs
}

/// Whether the pages of [`Shadow::merge_under_writes`] are compared on several
/// threads (`VICTORY_UNDER_WIDE=0`: on the submitting one).
fn under_wide() -> bool {
    crate::toggled!("VICTORY_UNDER_WIDE")
}

/// What shaders wrote goes into title memory from `at` on: `title` is what
/// was read there, `merged` the same with their bytes put in. Only the
/// dwords that differ are written. The whole stretch from the first changed
/// byte to the last was: between the read and the write the title's own
/// threads, or data streamed in, may have written the bytes between (a heap
/// holds what shaders write beside what the CPU does), and those writes were
/// undone. Beside running title threads (the relay) that is a piece of
/// memory going back in time now and then: runs pool1, blame1 and seriess2
/// ended in the title decoding garbage.
///
/// shortcut: a piece with very many runs has them joined over small gaps,
/// where the old race is left.
fn put_changed(at: usize, title: &[u8], merged: &[u8]) -> usize {
    crate::watch::landing(at, title.len());
    if !exact_back() {
        crate::host::write_mapped(at as *mut u8, merged.as_ptr(), merged.len());
        return merged.len();
    }
    if crate::safecopy::on() {
        PUT[0].fetch_add(1, Ordering::Relaxed);
        PUT[2].fetch_add(merged.len() as u64, Ordering::Relaxed);
        let since = crate::watch::changes();
        // SAFETY: title memory; a page of it that is not there fails the
        // put, and the rest is put page by page.
        if unsafe { crate::safecopy::put_changed(at as *mut u8, title, merged) } {
            return merged.len();
        }
        let mut from = 0;
        while from < merged.len() {
            let n = (4096 - (at + from) % 4096).min(merged.len() - from);
            let (was, now) = (&title[from..from + n], &merged[from..from + n]);
            // SAFETY: as above.
            let put = || unsafe { crate::safecopy::put_changed((at + from) as *mut u8, was, now) };
            // A page that is away only while the runtime changes a mapping
            // beside it gets its bytes when that is done.
            if !put() && !crate::watch::again_after_change(since, put) {
                crate::watch::lost("what shaders wrote", at + from, n);
            }
            from += n;
        }
        return merged.len();
    }
    let mut runs = dword_runs(at, title, merged, 0);
    if runs.len() > 64 {
        runs = dword_runs(at, title, merged, 32);
        PUT[3].fetch_add(1, Ordering::Relaxed);
    }
    let mut written = 0;
    for &(from, n) in &runs {
        crate::host::write_mapped((at + from) as *mut u8, merged[from..].as_ptr(), n);
        written += n;
    }
    PUT[0].fetch_add(1, Ordering::Relaxed);
    PUT[1].fetch_add(runs.len() as u64, Ordering::Relaxed);
    PUT[2].fetch_add(written as u64, Ordering::Relaxed);
    written
}

/// Merge live portions in their original order. Retired portions still
/// take the card's result in the private baseline, just like absent title
/// pages, but never read or write their old title address.
fn card_merge_parts(gpu: &[u8], old: &mut [u8], retired: &[(usize, usize)],
    mut live: impl FnMut(usize, &[u8], &mut [u8]) -> usize) -> usize {
    let mut cursor = 0;
    let mut written = 0;
    for &(lo, hi) in retired {
        if cursor < lo {
            written += live(cursor, &gpu[cursor..lo], &mut old[cursor..lo]);
        }
        old[lo..hi].copy_from_slice(&gpu[lo..hi]);
        cursor = hi;
    }
    if cursor < gpu.len() {
        written += live(cursor, &gpu[cursor..], &mut old[cursor..]);
    }
    written
}

/// Take only the bytes the GPU changed, preserving title writes elsewhere.
/// The historical CPU baseline stays intact until destination admission and
/// the write attempt are resolved.
fn merge_card_title(gpu: &[u8], old: &[u8], title: &mut [u8]) -> bool {
    let mut changed = false;
    for ((t, g), o) in title.iter_mut().zip(gpu).zip(old) {
        if g != o {
            changed |= *t != *g;
            *t = *g;
        }
    }
    changed
}

/// CPU-backed snapshots use a different conflict policy from carded
/// mirrors: the title wins whenever it changed the historical byte.
/// Do not modify the GPU copy until the destination is resolved.
fn merge_cpu_title(host: &[u8], old: &[u8], title: &mut [u8]) -> bool {
    let mut changed = false;
    for ((t, h), o) in title.iter_mut().zip(host).zip(old) {
        if h != o && t == o {
            *t = *h;
            changed = true;
        }
    }
    changed
}

/// Retired CPU-backed ranges keep their GPU copy exactly as on an absent
/// title read; the immutable declaration snapshot is never overwritten.
fn cpu_back_parts(address: usize, host: &mut [u8], old: &[u8], retired: &[(usize, usize)],
    title: &mut Vec<u8>, epoch: u64, retries: u8, publish: &mut impl FnMut(usize, usize)) -> usize {
    let mut cursor = 0;
    let mut written = 0;
    for &(lo, hi) in retired {
        if cursor < lo {
            written += cpu_back_span(address + cursor, &mut host[cursor..lo], &old[cursor..lo],
                title, epoch, retries, publish);
        }
        cursor = hi;
    }
    if cursor < host.len() {
        written += cpu_back_span(address + cursor, &mut host[cursor..], &old[cursor..],
            title, epoch, retries, publish);
    }
    written
}

/// Preserve back_piece's trim and CPU conflict policy. Only a positive
/// private free authorizes skipping a title destination. Unknown history
/// and modes outside the direct contract retain the legacy merge.
fn cpu_back_owned(address: usize, host: &mut [u8], old: &[u8], title: &mut Vec<u8>,
    epoch: u64, retries: u8, publish: &mut impl FnMut(usize, usize)) -> usize {
    let Some(first) = first_difference(host, old) else { return 0; };
    let last = last_difference(host, old).unwrap_or(first);
    let (address, host, old) = (address + first, &mut host[first..=last], &old[first..=last]);
    cpu_back_span(address, host, old, title, epoch, retries, publish)
}

/// Children keep their entire share of the original trimmed interval.
/// Even unchanged GPU bytes inside that interval take the live title's
/// bytes into the CPU copy, as back_piece would without subdivision.
fn cpu_back_span(address: usize, host: &mut [u8], old: &[u8], title: &mut Vec<u8>,
    epoch: u64, retries: u8, publish: &mut impl FnMut(usize, usize)) -> usize {
    let retired = crate::watch::private_retired_parts_since(epoch, address, host.len());
    if !retired.is_empty() {
        return cpu_back_parts(address, host, old, &retired, title, epoch, retries, publish);
    }
    if retries != 0 && exact_back() && crate::host::direct_writes()
        && let Some(written) = cpu_back_private(address, host, old, title, epoch, retries, publish)
    {
        return written;
    }
    // The materializing read may itself change the mapping. Check again
    // before modifying the host copy, not after losing its GPU bytes.
    title.resize(host.len(), 0);
    let read = crate::host::read_into(address as *const u8, title);
    let retired = crate::watch::private_retired_parts_since(epoch, address, host.len());
    if !retired.is_empty() {
        return cpu_back_parts(address, host, old, &retired, title, epoch, retries, publish);
    }
    if read {
        let was = title.clone();
        let differs = merge_cpu_title(host, old, title);
        host.copy_from_slice(title);
        if differs { return put_changed(address, &was, title); }
    }
    0
}

/// Two-phase exact private writeback. No guard publication, fault handler
/// or materialization under a mapping lease. The fresh read and actual
/// kernel writes share the second lease, and the GPU copy takes the
/// merged bytes only after the corresponding write attempt.
fn cpu_back_private(address: usize, host: &mut [u8], old: &[u8], title: &mut Vec<u8>,
    epoch: u64, retries: u8, publish: &mut impl FnMut(usize, usize)) -> Option<usize> {
    use crate::watch::CardDestination;
    let reading = match crate::watch::card_destination(epoch, address, host.len()) {
        CardDestination::Retired(retired) => return Some(cpu_back_parts(address, host, old, &retired,
            title, epoch, retries, publish)),
        CardDestination::Private(reading) => reading,
        CardDestination::Unknown => return None,
    };
    title.resize(host.len(), 0);
    if !crate::host::read_private_landing(&reading, address, title) { return None; }
    if !merge_cpu_title(host, old, title) {
        host.copy_from_slice(title);
        return Some(0);
    }
    drop(reading);
    publish(address, host.len());
    let reading = match crate::watch::card_destination(epoch, address, host.len()) {
        CardDestination::Retired(retired) => return Some(cpu_back_parts(address, host, old, &retired,
            title, epoch, retries, publish)),
        CardDestination::Private(reading) => reading,
        CardDestination::Unknown => return None,
    };
    if !crate::host::read_private_landing(&reading, address, title) { return None; }
    let was = title.clone();
    if !merge_cpu_title(host, old, title) {
        host.copy_from_slice(title);
        return Some(0);
    }
    let runs = word_runs(address, &was, title);
    if runs.len() > PRIVATE_CARD_RUNS {
        drop(reading);
        // Strictly smaller dword-aligned children, each re-admitted from
        // the original epoch, no parent write or replay.
        let mid = ((address + host.len() / 2) & !3) - address;
        assert!(mid > 0 && mid < host.len());
        let (left, right) = host.split_at_mut(mid);
        return Some(cpu_back_span(address, left, &old[..mid], title, epoch, retries, publish)
            + cpu_back_span(address + mid, right, &old[mid..], title, epoch, retries, publish));
    }
    let mut failed = Vec::new();
    let mut written = 0;
    for &(offset, n) in &runs {
        if crate::host::write_private_landing(&reading, address + offset, &title[offset..offset + n]) {
            written += n;
        } else {
            failed.push((offset, offset + n));
        }
    }
    let mut cursor = 0;
    for &(lo, hi) in &failed {
        host[cursor..lo].copy_from_slice(&title[cursor..lo]);
        cursor = hi;
    }
    host[cursor..].copy_from_slice(&title[cursor..]);
    drop(reading);
    PUT[0].fetch_add(1, Ordering::Relaxed);
    PUT[1].fetch_add(runs.len() as u64, Ordering::Relaxed);
    PUT[2].fetch_add(written as u64, Ordering::Relaxed);
    for (lo, hi) in failed {
        written += cpu_back_span(address + lo, &mut host[lo..hi], &old[lo..hi],
            title, epoch, retries.saturating_sub(1), publish);
    }
    Some(written)
}

#[test]
fn cpu_b175_private_cpu_back_preserves_title_conflicts_and_retired_destination() {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_DECOMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
    };
    const PAGE: usize = 4096;
    let raw = unsafe { VirtualAlloc(std::ptr::null(), 2 * PAGE,
        MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
    assert!(!raw.is_null());
    let at = raw as usize;
    let old = vec![0; 2 * PAGE];
    let mut host = old.clone();
    host[0] = 7;
    host[1] = 8;
    host[PAGE] = 6;
    host[2 * PAGE - 1] = 5;
    let gpu = host.clone();
    let epoch = crate::watch::changes();
    let mut title = Vec::new();
    let mut published = 0;
    let written = cpu_back_private(at, &mut host, &old, &mut title, epoch, 2,
        &mut |address, len| {
            crate::watch::landing(address, len);
            published += 1;
            if len == 2 * PAGE {
                let tail = raw.wrapping_byte_add(PAGE);
                let mut free = crate::watch::title_memory_preparing_free(at + PAGE, PAGE, MEM_DECOMMIT);
                assert_ne!(unsafe { VirtualFree(tail, PAGE, MEM_DECOMMIT) }, 0);
                free.certify_private_free();
                drop(free);
                assert_eq!(unsafe { VirtualAlloc(tail, PAGE, MEM_COMMIT, PAGE_READWRITE) }, tail);
                unsafe {
                    tail.cast::<u8>().write_bytes(77, PAGE);
                    raw.cast::<u8>().add(1).write(99);
                    raw.cast::<u8>().add(2).write(55);
                    raw.cast::<u8>().add(PAGE - 1).write(44);
                }
            }
        });
    assert_eq!(written, Some(4));
    assert_eq!(published, 2);
    let actual = unsafe { std::slice::from_raw_parts(raw.cast::<u8>(), 2 * PAGE) };
    assert_eq!(&actual[..4], &[7, 99, 55, 0]);
    assert_eq!(actual[PAGE - 1], 44);
    assert!(actual[PAGE..].iter().all(|&b| b == 77));
    assert_eq!(&host[..PAGE], &actual[..PAGE]);
    assert_eq!(&host[PAGE..], &gpu[PAGE..]);
    assert!(old.iter().all(|&b| b == 0));
    let free = crate::watch::title_memory_preparing_free(at, 0, MEM_RELEASE);
    assert_ne!(unsafe { VirtualFree(raw, 0, MEM_RELEASE) }, 0);
    drop(free);
}

#[test]
fn cpu_b175_private_cpu_back_scatter_preserves_snapshot_and_live_gap() {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
    };
    const PAGE: usize = 4096;
    let raw = unsafe { VirtualAlloc(std::ptr::null(), PAGE,
        MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
    assert!(!raw.is_null());
    let at = raw as usize;
    let epoch = crate::watch::changes();
    let old = vec![0; PAGE];
    let mut host = old.clone();
    for offset in (0..PAGE).step_by(64) { host[offset] = 7; }
    host[PAGE - 1] = 7;
    let mut title = Vec::new();
    let mut published = Vec::new();
    let written = cpu_back_owned(at, &mut host, &old, &mut title, epoch, 2,
        &mut |address, len| {
            crate::watch::landing(address, len);
            published.push((address - at, len));
            if address == at + PAGE / 2 {
                // The earlier child has completed. A subsequent title
                // write in that child must not be replayed by the parent.
                assert_eq!(unsafe { raw.cast::<u8>().read() }, 7);
                unsafe {
                    raw.cast::<u8>().write(55);
                    raw.cast::<u8>().add(PAGE / 2).write(99);
                    raw.cast::<u8>().add(PAGE / 2 + 4).write(88);
                }
            }
        });
    assert_eq!(written, PAGE / 64 * 4);
    assert_eq!(published, [(0, PAGE), (0, PAGE / 2), (PAGE / 2, PAGE / 2)]);
    let actual = unsafe { std::slice::from_raw_parts(raw.cast::<u8>(), PAGE) };
    assert_eq!(actual[0], 55);
    assert_eq!(host[0], 7);
    assert_eq!(actual[PAGE / 2], 99);
    assert_eq!(actual[PAGE / 2 + 4], 88);
    assert_eq!(&host[1..], &actual[1..]);
    assert!(old.iter().all(|&b| b == 0));
    let free = crate::watch::title_memory_preparing_free(at, 0, MEM_RELEASE);
    assert_ne!(unsafe { VirtualFree(raw, 0, MEM_RELEASE) }, 0);
    drop(free);
}

// Bound kernel calls under one mapping lease. Scattered pieces are split
// at whole dword boundaries and re-admitted, never sent to the legacy
// path merely because the run count exceeds this budget.
const PRIVATE_CARD_RUNS: usize = 32;

#[test]
fn cpu_b170_card_merge_retired_bytes_do_not_touch_reused_title() {
    let gpu = [1, 2, 3, 4, 5, 6, 7, 8];
    let mut old = [0; 8];
    let mut title = [90; 8];
    let mut visited = Vec::new();
    let written = card_merge_parts(&gpu, &mut old, &[(2, 4), (6, 8)], |lo, gpu, old| {
        visited.push((lo, lo + gpu.len()));
        title[lo..lo + gpu.len()].copy_from_slice(gpu);
        old.copy_from_slice(gpu);
        gpu.len()
    });
    assert_eq!(visited, [(0, 2), (4, 6)]);
    assert_eq!(written, 4);
    assert_eq!(title, [1, 2, 90, 90, 5, 6, 90, 90]);
    assert_eq!(old, gpu);
    assert_eq!(card_merge_parts(&gpu, &mut old, &[(0, 8)], |_, _, _| panic!("retired title access")), 0);
    assert_eq!(card_merge_parts(&gpu, &mut old, &[], |_, gpu, _| gpu.len()), 8);
}

#[test]
fn cpu_b171_card_private_rechecks_after_publication_and_preserves_live_bytes() {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_DECOMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
    };
    const PAGE: usize = 4096;
    let raw = unsafe { VirtualAlloc(std::ptr::null(), 2 * PAGE,
        MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
    assert!(!raw.is_null());
    let at = raw as usize;
    unsafe { raw.cast::<u8>().write_bytes(9, 2 * PAGE) };
    let epoch = crate::watch::changes();
    let mut gpu = vec![0; 2 * PAGE];
    gpu[0] = 7;
    gpu[PAGE] = 8;
    let mut old = vec![0; gpu.len()];
    let mut title = Vec::new();
    let written = Shadow::card_merge_private(at, &gpu, &mut old, &mut title, epoch, 2,
        &mut |address, len| {
            crate::watch::landing(address, len);
            // Retire and recommit the second page between the first read
            // and the actual write. The adjacent page remains live.
            let tail = raw.wrapping_byte_add(PAGE);
            let mut free = crate::watch::title_memory_preparing_free(at + PAGE, PAGE, MEM_DECOMMIT);
            assert_ne!(unsafe { VirtualFree(tail, PAGE, MEM_DECOMMIT) }, 0);
            free.certify_private_free();
            drop(free);
            assert_eq!(unsafe { VirtualAlloc(tail, PAGE, MEM_COMMIT, PAGE_READWRITE) }, tail);
            unsafe {
                tail.cast::<u8>().write_bytes(77, PAGE);
                raw.cast::<u8>().add(1).write(99);
            }
        });
    assert_eq!(written, Some(4));
    let actual = unsafe { std::slice::from_raw_parts(raw.cast::<u8>(), 2 * PAGE) };
    assert_eq!(&actual[..4], &[7, 99, 9, 9]);
    assert!(actual[PAGE..].iter().all(|&b| b == 77));
    assert_eq!(&old[..4], &[7, 99, 9, 9]);
    assert_eq!(&old[PAGE..], &gpu[PAGE..]);
    let free = crate::watch::title_memory_preparing_free(at, 0, MEM_RELEASE);
    assert_ne!(unsafe { VirtualFree(raw, 0, MEM_RELEASE) }, 0);
    drop(free);
}

#[test]
fn cpu_b173_scattered_private_card_rechecks_each_child_without_replaying() {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_DECOMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
    };
    const PAGE: usize = 4096;
    let raw = unsafe { VirtualAlloc(std::ptr::null(), 2 * PAGE,
        MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
    assert!(!raw.is_null());
    let at = raw as usize;
    unsafe { raw.cast::<u8>().write_bytes(9, 2 * PAGE) };
    let epoch = crate::watch::changes();
    let mut gpu = vec![0; 2 * PAGE];
    for offset in (0..gpu.len()).step_by(64) { gpu[offset] = 7; }
    let mut old = vec![0; gpu.len()];
    let mut title = Vec::new();
    let mut published = Vec::new();
    let written = Shadow::card_merge_private(at, &gpu, &mut old, &mut title, epoch, 2,
        &mut |address, len| {
            crate::watch::landing(address, len);
            published.push((address - at, len));
            if address == at + PAGE / 2 {
                // The first child already landed. Preserve a newer CPU
                // write there and retire the as-yet-unprocessed tail.
                assert_eq!(unsafe { raw.cast::<u8>().read() }, 7);
                let tail = raw.wrapping_byte_add(PAGE);
                let mut free = crate::watch::title_memory_preparing_free(at + PAGE, PAGE, MEM_DECOMMIT);
                assert_ne!(unsafe { VirtualFree(tail, PAGE, MEM_DECOMMIT) }, 0);
                free.certify_private_free();
                drop(free);
                assert_eq!(unsafe { VirtualAlloc(tail, PAGE, MEM_COMMIT, PAGE_READWRITE) }, tail);
                unsafe {
                    tail.cast::<u8>().write_bytes(77, PAGE);
                    raw.cast::<u8>().write(55);
                    raw.cast::<u8>().add(PAGE / 2 + 1).write(99);
                }
            }
        });
    assert_eq!(written, Some(PAGE / 64 * 4));
    assert_eq!(published, [(0, PAGE / 2), (PAGE / 2, PAGE / 2)]);
    let actual = unsafe { std::slice::from_raw_parts(raw.cast::<u8>(), 2 * PAGE) };
    assert_eq!(actual[0], 55);
    assert_eq!(old[0], 7);
    for offset in 1..PAGE {
        let expected = if offset == PAGE / 2 + 1 { 99 }
            else if offset % 64 == 0 { 7 } else { 9 };
        assert_eq!(actual[offset], expected, "title at {offset}");
        assert_eq!(old[offset], expected, "baseline at {offset}");
    }
    assert!(actual[PAGE..].iter().all(|&b| b == 77));
    assert_eq!(&old[PAGE..], &gpu[PAGE..]);
    let free = crate::watch::title_memory_preparing_free(at, 0, MEM_RELEASE);
    assert_ne!(unsafe { VirtualFree(raw, 0, MEM_RELEASE) }, 0);
    drop(free);
}

#[test]
fn cpu_b173_private_card_scatter_can_appear_after_guard_publication() {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
    };
    const PAGE: usize = 4096;
    let raw = unsafe { VirtualAlloc(std::ptr::null(), PAGE,
        MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
    assert!(!raw.is_null());
    let at = raw as usize;
    let epoch = crate::watch::changes();
    let mut gpu = vec![0; PAGE];
    unsafe { raw.cast::<u8>().write_bytes(9, PAGE) };
    for offset in (0..PAGE).step_by(64) {
        gpu[offset] = 7;
        if offset != 0 { unsafe { raw.cast::<u8>().add(offset).write(7) }; }
    }
    let mut old = vec![0; PAGE];
    let mut title = Vec::new();
    let mut published = Vec::new();
    let written = Shadow::card_merge_private(at, &gpu, &mut old, &mut title, epoch, 2,
        &mut |address, len| {
            crate::watch::landing(address, len);
            published.push((address - at, len));
            if len == PAGE {
                // Only one dword initially differs; the later title
                // writes force the final classification to split.
                unsafe { raw.cast::<u8>().write_bytes(9, PAGE) };
            }
        });
    assert_eq!(written, Some(PAGE / 64 * 4));
    assert_eq!(published, [(0, PAGE), (0, PAGE / 2), (PAGE / 2, PAGE / 2)]);
    let actual = unsafe { std::slice::from_raw_parts(raw.cast::<u8>(), PAGE) };
    for offset in 0..PAGE {
        assert_eq!(actual[offset], if offset % 64 == 0 { 7 } else { 9 });
    }
    assert_eq!(old, actual);
    let free = crate::watch::title_memory_preparing_free(at, 0, MEM_RELEASE);
    assert_ne!(unsafe { VirtualFree(raw, 0, MEM_RELEASE) }, 0);
    drop(free);
}

/// For `crate::land`'s measurement: a piece as [`Shadow::card_merge_relay`]
/// lands it without `VICTORY_LAND`: `n` bytes at `now`, `held` what the CPU's
/// side held, both the caller's alone.
#[cfg(test)]
pub(crate) fn land_as_before(start: usize, now: usize, held: usize, n: usize, title: &mut Vec<u8>) {
    // SAFETY: the caller's.
    let (gpu, held) = unsafe { (std::slice::from_raw_parts(now as *const u8, n), std::slice::from_raw_parts_mut(held as *mut u8, n)) };
    let Some(first) = first_difference(gpu, held) else {
        return;
    };
    let last = last_difference(gpu, held).unwrap_or(first);
    let n = last + 1 - first;
    title.clear();
    title.resize(n, 0);
    assert!(crate::host::read_into((start + first) as *const u8, title));
    let was = title.clone();
    if merge_piece(&gpu[first..=last], &mut held[first..=last], title) {
        put_changed(start + first, &was, title);
    }
}

#[cfg(test)]
mod merge_tests {
    use super::{PIECE, back_piece, changed_runs, dword_runs, put_changed, word_runs};

    /// A piece put back takes the GPU's bytes where the copy changed and
    /// the title's everywhere else, reads and writes title memory only from
    /// the first change to the last, and its scratch holds that stretch and
    /// no more: not the 64 KiB per range it once was.
    #[test]
    fn a_piece_put_back_reads_only_its_stretch() {
        let old: Vec<u8> = (0..PIECE).map(|i| (i * 7 + i / 251) as u8).collect();
        // The title wrote 7 and 40,000 since the snapshot; the GPU wrote 5,
        // 9 and 40,000 (the GPU's byte wins where both wrote).
        let mut title_memory = old.clone();
        title_memory[7] ^= 0x11;
        title_memory[40_000] ^= 0x22;
        let mut host = old.clone();
        for at in [5, 9] {
            host[at] ^= 0x33;
        }
        let gpu = host.clone();
        let mut scratch = Vec::new();
        let (mut mask, mut runs) = (Vec::new(), Vec::new());
        let mut asked = None;
        let read = |first: usize, into: &mut [u8]| {
            asked = Some((first, into.len()));
            into.copy_from_slice(&title_memory[first..first + into.len()]);
            true
        };
        assert_eq!(back_piece(&mut host, &old, &mut scratch, &mut mask, &mut runs, read), Some((5, 5)));
        assert_eq!(asked, Some((5, 5)));
        let mut wanted = title_memory[5..10].to_vec();
        wanted[0] = gpu[5];
        wanted[4] = gpu[9];
        assert_eq!(scratch, wanted);
        assert_eq!(host[5..10], wanted);
        // Only the GPU's two bytes are written back (upstream #2009).
        assert_eq!(runs, [(0, 1), (4, 1)]);
        // The copy outside the stretch is left as it was.
        assert!(host[..5] == gpu[..5] && host[10..] == gpu[10..]);
        assert!(scratch.capacity() < PIECE / 2, "scratch of {} bytes for a stretch of 5", scratch.capacity());

        // Nothing differs: title memory is not read.
        let mut same = old.clone();
        assert_eq!(back_piece(&mut same, &old, &mut scratch, &mut mask, &mut runs, |_, _| unreachable!()), None);
        // Title memory not there: nothing to write, the copy unchanged.
        let mut host = gpu.clone();
        assert_eq!(back_piece(&mut host, &old, &mut scratch, &mut mask, &mut runs, |_, _| false), None);
        assert!(host == gpu);
        // The GPU wrote what the title holds already: nothing to write.
        let mut title_memory = old.clone();
        title_memory[5] = gpu[5];
        title_memory[9] = gpu[9];
        let mut host = gpu.clone();
        let read = |first: usize, into: &mut [u8]| {
            into.copy_from_slice(&title_memory[first..first + into.len()]);
            true
        };
        assert_eq!(back_piece(&mut host, &old, &mut scratch, &mut mask, &mut runs, read), None);
        // A whole piece changed: the scratch grows to it.
        let mut host: Vec<u8> = old.iter().map(|b| !b).collect();
        assert_eq!(back_piece(&mut host, &old, &mut scratch, &mut mask, &mut runs, |_, into| into.len() == PIECE), Some((0, PIECE)));
        assert_eq!(scratch.len(), PIECE);
    }

    /// A byte the shader and the title both changed while the GPU ran keeps
    /// the title's (the shader computed it from the copy's older data); a
    /// byte only the shader changed goes back, and only such bytes are in
    /// the runs to write (PalmVIDev e0b70476, upstream #2009).
    #[test]
    fn a_byte_both_changed_keeps_the_titles_and_only_gpu_bytes_are_written() {
        let old = vec![1u8, 2, 3, 4, 5, 6];
        let mut host = old.clone();
        host[1] = 20; // the GPU alone
        host[3] = 40; // both
        host[4] = 50; // the GPU alone
        let mut title_memory = old.clone();
        title_memory[3] = 44;
        title_memory[5] = 66; // the title alone
        let (mut scratch, mut mask, mut runs) = (Vec::new(), Vec::new(), Vec::new());
        let read = |first: usize, into: &mut [u8]| {
            into.copy_from_slice(&title_memory[first..first + into.len()]);
            true
        };
        assert_eq!(back_piece(&mut host, &old, &mut scratch, &mut mask, &mut runs, read), Some((1, 4)));
        assert_eq!(scratch, [20, 3, 44, 50], "the title's byte where both changed");
        assert_eq!(host[1..5], [20, 3, 44, 50], "the copy takes the result");
        assert_eq!(runs, [(0, 1), (3, 1)], "the GPU's bytes only");
    }


    /// What shaders wrote reaches a page that is away only while the runtime
    /// changes a mapping; a page that stays away loses it, and nothing else.
    #[test]
    fn a_put_waits_for_a_change_of_mapping() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        // SAFETY: a reservation of ours, nothing of it committed.
        let at = unsafe { VirtualAlloc(std::ptr::null(), 1 << 16, MEM_RESERVE, PAGE_NOACCESS) } as usize;
        assert_ne!(at, 0);
        put_changed(at, &[0; 64], &[3; 64]);
        let (began, wait) = std::sync::mpsc::channel();
        let change = std::thread::spawn(move || {
            let _changing = crate::watch::title_memory_remapping();
            began.send(()).unwrap();
            std::thread::sleep(std::time::Duration::from_millis(50));
            // SAFETY: the reservation's first page.
            assert!(!unsafe { VirtualAlloc(at as _, 4096, MEM_COMMIT, PAGE_READWRITE) }.is_null());
        });
        wait.recv().unwrap();
        put_changed(at, &[0; 64], &[1; 64]);
        change.join().unwrap();
        // SAFETY: committed by now.
        assert_eq!(unsafe { std::slice::from_raw_parts(at as *const u8, 64) }, [1; 64]);
        // SAFETY: our reservation.
        unsafe { VirtualFree(at as _, 0, MEM_RELEASE) };
    }

    /// Whole dwords around every changed byte and no other, whatever the
    /// alignment; small gaps joined only when asked.
    #[test]
    fn dword_runs_hold_the_dwords_that_changed() {
        let title: Vec<u8> = (0..200u32).map(|i| (i * 7 + 3) as u8).collect();
        for at in [0x1000usize, 0x1001, 0x1002, 0x1003] {
            for changes in [vec![0], vec![199], vec![5, 6], vec![8, 12, 40, 41, 43, 120]] {
                let mut merged = title.clone();
                for &c in &changes {
                    merged[c] ^= 0x55;
                }
                let runs = dword_runs(at, &title, &merged, 0);
                let held: Vec<usize> = runs.iter().flat_map(|&(a, n)| a..a + n).collect();
                let mut expect: Vec<usize> = (0..200).filter(|i| changes.iter().any(|c| (at + c) / 4 == (at + i) / 4)).collect();
                expect.dedup();
                assert_eq!(held, expect, "{at:#x} {changes:?}");
                let joined = dword_runs(at, &title, &merged, 32);
                assert!(joined.len() <= runs.len());
                assert!(runs.iter().all(|r| joined.iter().any(|j| j.0 <= r.0 && r.0 + r.1 <= j.0 + j.1)));
            }
        }
        assert!(dword_runs(0, &title, &title, 0).is_empty());
    }

    /// The runs hold exactly the bytes that differ: putting them into the
    /// old bytes gives the new ones, and no run holds an equal byte.
    /// What looking at a page that did not change costs, against the look
    /// eight bytes at a time that it was (a frame has some 250 of them, on
    /// the submitting thread). Run with `--ignored --nocapture`.
    #[test]
    #[ignore]
    fn runs_of_equal_pages() {
        let (a, b) = (vec![7u8; 64 << 10], vec![7u8; 64 << 10]);
        let eights = || {
            let (now, was) = (std::hint::black_box(&a), std::hint::black_box(&b));
            let mut i = 0;
            while i + 8 <= now.len() && now[i..i + 8] == was[i..i + 8] {
                i += 8;
            }
            std::hint::black_box(i);
        };
        let best = |f: &dyn Fn()| {
            (0..500)
                .map(|_| {
                    let t = std::time::Instant::now();
                    f();
                    t.elapsed().as_secs_f64() * 1e6
                })
                .fold(f64::MAX, f64::min)
        };
        let runs = || drop(std::hint::black_box(changed_runs(std::hint::black_box(&a), std::hint::black_box(&b))));
        println!("64 KiB that are the same: {:.1} us by eights, {:.1} us now", best(&eights), best(&runs));
    }

    #[test]
    fn word_runs_are_the_dword_runs() {
        let mut seed = 7u32;
        let mut random = move || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            seed >> 8
        };
        for round in 0..200 {
            let n = 4 * (random() as usize % 400);
            let was: Vec<u8> = (0..n).map(|_| random() as u8).collect();
            let mut now = was.clone();
            for _ in 0..random() % 200 {
                if n == 0 {
                    break;
                }
                let at = random() as usize % n;
                let len = (random() as usize % 24).min(n - at);
                for b in &mut now[at..at + len] {
                    *b = random() as u8;
                }
            }
            assert_eq!(word_runs(0x1000, &now, &was), dword_runs(0x1000, &now, &was, 0), "round {round}");
        }
    }

    #[test]
    fn changed_runs_are_exactly_the_bytes_that_differ() {
        let was: Vec<u8> = (0..300u32).map(|i| (i * 13 + 5) as u8).collect();
        for changes in [vec![], vec![0], vec![299], vec![7, 8, 9], vec![7, 9], vec![15, 16, 17, 23, 24, 64, 65, 66, 67, 68, 69, 70, 71, 72, 298, 299]] {
            let mut now = was.clone();
            for &at in &changes {
                now[at] ^= 0x41;
            }
            let runs = changed_runs(&now, &was);
            let mut put = was.clone();
            let mut held = Vec::new();
            for &(at, n) in &runs {
                assert!(n > 0);
                put[at..at + n].copy_from_slice(&now[at..at + n]);
                held.extend(at..at + n);
            }
            assert_eq!(put, now, "{changes:?}");
            assert_eq!(held, changes, "{changes:?}");
            // Runs do not touch: two that did would be one.
            assert!(runs.windows(2).all(|w| w[0].0 + w[0].1 < w[1].0), "{changes:?}");
        }
        assert!(changed_runs(&[], &[]).is_empty());
    }
}

/// Host copies alive (also those only a list, a descriptor pass or a
/// snapshot still holds) and the bytes of title memory they copy.
static LIVE: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

impl Drop for Shadow {
    fn drop(&mut self) {
        if self.direct {
            // Not counted with copies (`Shadow::native`). The owner releases
            // its mapping and native resource after the last list reference.
            return;
        }
        if self.place.is_some() {
            // Never counted with the copies (`Shadow::placed`).
            crate::inplace::gone(self.window, self.len);
            return;
        }
        LIVE[0].fetch_sub(1, Ordering::Relaxed);
        LIVE[1].fetch_sub(self.len, Ordering::Relaxed);
        if self.kept.get_mut().unwrap_or_else(|e| e.into_inner()).1 {
            KEPT_BYTES.fetch_sub(self.len, Ordering::Relaxed);
        }
        let window = self.window;
        if self.mapped && window {
            WINDOW_MAPPED_BYTES.fetch_sub(self.len, Ordering::Relaxed);
        } else if self.mapped {
            // A write-combined buffer's (`wc_bar`), counted with card sides.
            CARD_BYTES[0].fetch_sub(self.width(), Ordering::Relaxed);
        }
        if let Some(card) = &mut self.card {
            if window {
                WINDOW_CARD_BYTES.fetch_sub(card.size, Ordering::Relaxed);
            } else {
                CARD_BYTES[0].fetch_sub(card.size, Ordering::Relaxed);
            }
            if card.before.get_mut().unwrap_or_else(|e| e.into_inner()).is_some() {
                CARD_BYTES[1].fetch_sub(card_hash_bytes(card.size), Ordering::Relaxed);
            }
        }
    }
}

/// Whether a copy's snapshot is kept from one submission to the next and
/// only the pieces that changed in between are taken again
/// (`VICTORY_KEEP_SNAPSHOTS=1`; off by default).
///
/// A snapshot is the copy's bytes before a submission, to find what its
/// shaders wrote. Taken anew for every submission it is 1,050 MB of copying
/// a frame (72-86 ms in gameplay, runs 61 and 62) for buffers of which
/// 100 MB changed. Kept, a piece of it is taken again only after something
/// changed the copy there: a refresh from title memory ([`Shadow::copy`]),
/// shader writes found after a submission, or the bytes put back then
/// ([`Shadow::copy_back`]).
///
/// What it assumes, and why it is not on by default: that nothing else
/// writes a copy. A shader that writes a buffer through a view we did not
/// declare as written (we declare the unordered-access views of shaders
/// that can store) changes the copy unseen; with a fresh snapshot that
/// write is simply never put back, with a kept one it would be taken for a
/// write of a later submission and put back then, over whatever the title
/// wrote there since.
fn keeps() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_KEEP_SNAPSHOTS").is_some_and(|v| v == "1"))
}

/// Bytes of the snapshots kept, and the most that may be.
static KEPT_BYTES: AtomicU64 = AtomicU64::new(0);
/// `VICTORY_KEEP_SNAPSHOTS_MB`, 256 unless set (it was 768: run 80, with
/// kept snapshots beside copies in the card's memory, ran the PC out of
/// memory in 27 s; kept snapshots are the PC's memory, all of it resident).
fn kept_most() -> u64 {
    static MOST: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MOST.get_or_init(|| {
        std::env::var("VICTORY_KEEP_SNAPSHOTS_MB").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(256) << 20
    })
}

/// The 64 KiB pieces, cut at multiples of 64 KiB of title memory, that
/// hold offsets `[from, to)` of a copy of memory from `start` on
/// (`from < to`); piece 0 holds offset 0.
fn pieces_of(start: usize, from: usize, to: usize) -> std::ops::Range<usize> {
    let first = start / PIECE;
    (start + from) / PIECE - first..(start + to - 1) / PIECE - first + 1
}

/// The offsets that piece `piece` holds of a copy of `len` bytes of memory
/// from `start` on.
fn piece_at(start: usize, len: usize, piece: usize) -> (usize, usize) {
    let first = start / PIECE;
    let lo = ((first + piece) * PIECE).saturating_sub(start);
    let hi = ((first + piece + 1) * PIECE - start).min(len);
    (lo, hi)
}

#[cfg(test)]
mod piece_tests {
    use super::{PIECE, piece_at, pieces_of};

    /// The pieces cover a copy without gaps, each cut where the compare
    /// cuts (at multiples of 64 KiB of title memory).
    #[test]
    fn pieces_cover_the_copy_as_the_compare_cuts_it() {
        for start in [0usize, 1, 4096, PIECE - 1, PIECE, PIECE + 77, 5 * PIECE + 12345] {
            for len in [1usize, 100, PIECE - 1, PIECE, PIECE + 1, 3 * PIECE + 500] {
                let count = pieces_of(start, 0, len).end;
                let mut at = 0;
                for piece in 0..count {
                    let (lo, hi) = piece_at(start, len, piece);
                    assert_eq!(lo, at, "{start} {len} {piece}");
                    // As `Shadow::differing` cuts: to the next multiple.
                    let n = (PIECE - (start + at) % PIECE).min(len - at);
                    assert_eq!(hi, at + n, "{start} {len} {piece}");
                    assert_eq!(pieces_of(start, lo, hi), piece..piece + 1);
                    assert_eq!(pieces_of(start, hi - 1, hi), piece..piece + 1);
                    at = hi;
                }
                assert_eq!(at, len, "{start} {len}");
                assert_eq!(pieces_of(start, 0, len), 0..count);
            }
        }
    }
}

/// The pages of `[a, e)` (title addresses, `a < e`) that a copy whose
/// first page is `base` must take from title memory before it holds the
/// title's bytes: those it never took (`copied` 0), whether or not the
/// title wrote them since tracking began, and those `written` (as
/// `crate::watch::writes` gives it, by page in order) shows written after
/// the copy took them. As [`Shadow::copy_stale`] decides it.
///
/// [`Shadow::stale_under_writes`] and [`Shadow::merge_under_writes`] looked
/// at `written` alone, so a page of a range shaders may be writing that the
/// copy never took, and the title had not written lately, was neither
/// merged nor a reason to settle; the refresh leaves such ranges alone, and
/// shaders read zeros there (fxceless/victory-fork#206: missing geometry
/// with `VICTORY_LATE_WAIT`/`VICTORY_RELAY`).
fn stale_pages_in(base: usize, copied: &[u64], a: usize, e: usize, written: &[(usize, u64)]) -> Vec<usize> {
    (a / PAGE..e.div_ceil(PAGE))
        .filter(|&page| page >= base)
        .filter(|&page| match copied.get(page - base) {
            None => false,
            Some(0) => true,
            Some(&at) => written
                .binary_search_by_key(&page, |&(p, _)| p)
                .is_ok_and(|i| written[i].1 > at),
        })
        .collect()
}

/// `runs` (from, to, whether the copy held it before), cut in those of pages
/// held before (`pages`: page number and asking, in order) to the parts of
/// each page that were written since (`parts`: a bit for each 4 KiB).
fn by_parts(runs: Vec<(usize, usize, bool)>, pages: &[(usize, u64)], parts: &[u16]) -> Vec<(usize, usize, bool)> {
    const PART: usize = PAGE / 16;
    if parts.iter().all(|&p| p == u16::MAX) {
        return runs;
    }
    let mut out: Vec<(usize, usize, bool)> = Vec::with_capacity(runs.len() + pages.len());
    let mut pages = pages.iter().zip(parts).peekable();
    for (from, to, known) in runs {
        if !known {
            out.push((from, to, known));
            continue;
        }
        while let Some((&(page, _), &parts)) = pages.next_if(|((page, _), _)| page * PAGE < to) {
            for k in (0..16).filter(|k| parts >> k & 1 != 0) {
                let (a, b) = ((page * PAGE + k * PART).max(from), (page * PAGE + (k + 1) * PART).min(to));
                if a >= b {
                    continue;
                }
                match out.last_mut() {
                    Some((_, end, true)) if *end == a => *end = b,
                    _ => out.push((a, b, true)),
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod landing_tests {
    use super::{KERNEL_PAGE, Shadow};

    /// A page that only a landing wrote is not sent up again; one the title
    /// wrote too is, and so is every page no landing was noted in.
    #[test]
    fn what_a_landing_wrote_is_not_sent_up_again() {
        const PAGES: usize = 6;
        let room = vec![7u8; (PAGES + 1) * KERNEL_PAGE];
        let title = room.as_ptr() as usize;
        let title = title.next_multiple_of(KERNEL_PAGE);
        let mut side = vec![7u8; PAGES * KERNEL_PAGE];
        let copy = Shadow::unbacked(title as u64, side.as_mut_ptr(), side.len() as u64, true);
        let write = |page: usize| {
            // SAFETY: in `room`.
            unsafe { ((title + page * KERNEL_PAGE + 9) as *mut u8).write_volatile(8) }
        };
        let page = |from: usize, to: usize| (title + from * KERNEL_PAGE, title + to * KERNEL_PAGE);
        copy.note_landing(KERNEL_PAGE, 4 * KERNEL_PAGE);
        // Page 2: the title's too.
        write(2);
        let (from, to) = page(0, 6);
        copy.take_landed(from, to);
        let mut dirty = copy.take_dirty();
        dirty.sort_unstable();
        let part = |a: usize, b: usize| (a * KERNEL_PAGE, b * KERNEL_PAGE);
        assert_eq!(super::joined(dirty), [part(0, 1), part(2, 3), part(4, 6)]);
        assert_eq!(side[2 * KERNEL_PAGE + 9], 8);
        // Looked at: from here on as any other.
        let (from, to) = page(1, 2);
        copy.take_landed(from, to);
        assert_eq!(copy.take_dirty(), [part(1, 2)]);
        // In part: looked at again when the rest is.
        copy.note_landing(3 * KERNEL_PAGE, 3 * KERNEL_PAGE + 1);
        let (from, to) = page(3, 4);
        copy.take_landed(from, from + 100);
        copy.take_landed(from, to);
        assert_eq!(copy.take_dirty(), []);
        drop(room);
    }
}

#[cfg(test)]
mod parts_tests {
    use super::{PAGE, by_parts};

    #[test]
    fn runs_are_cut_to_the_parts_written() {
        const P: usize = PAGE / 16;
        let at = |page: usize, part: usize| page * PAGE + part * P;
        // Pages 10 and 11 again (from the middle of 10's part 1 on), 12
        // never taken, 14 again.
        let runs = vec![
            (at(10, 1) + 100, at(12, 0), true),
            (at(12, 0), at(13, 0), false),
            (at(14, 0), at(14, 9) + 7, true),
        ];
        let pages = [(10, 5), (11, 5), (14, 6)];
        assert_eq!(by_parts(runs.clone(), &pages, &[u16::MAX; 3]), runs);
        assert_eq!(
            by_parts(runs, &pages, &[0b1000_0000_0000_0011, 0b11, 0b10_0000_0000]),
            [
                (at(10, 1) + 100, at(10, 2), true),
                (at(10, 15), at(11, 2), true),
                (at(12, 0), at(13, 0), false),
                (at(14, 9), at(14, 9) + 7, true),
            ]
        );
    }
}

#[cfg(test)]
mod stale_tests {
    use super::*;

    #[test]
    fn pages_never_taken_are_stale_written_or_not() {
        let base = 0x100;
        let copied = [5, 0, 5, 5];
        let at = |page: usize| page * PAGE;
        // Page 0x101 was never taken; page 0x102 was written after it was
        // taken, page 0x103 before.
        let written = [(0x102, 6), (0x103, 4)];
        assert_eq!(stale_pages_in(base, &copied, at(0x100), at(0x104), &written), [0x101, 0x102]);
        // Part of a page counts as the page; pages outside the copy do not.
        assert_eq!(stale_pages_in(base, &copied, at(0x101) + 8, at(0x101) + 16, &[]), [0x101]);
        assert!(stale_pages_in(base, &copied, at(0x104), at(0x106), &[(0x104, 9)]).is_empty());
    }
}

/// Copies of windows outside buffers let go since the start, and their
/// bytes.
static LET_GO: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// For the memory line: the windows let go since the start and their
/// bytes, and of the bytes of the windows alive, how many lie between the
/// lowest and the highest address ever asked for in each.
#[cfg(feature = "diagnostics")]
pub(crate) fn windows() -> [u64; 3] {
    let asked: u64 = {
        let loose = LOOSE.write().unwrap_or_else(|e| e.into_inner());
        loose
            .values()
            .map(|s| {
                let low = s.asked[0].load(Ordering::Relaxed);
                let high = s.asked[1].load(Ordering::Relaxed);
                high.saturating_sub(low)
            })
            .sum()
    };
    [LET_GO[0].load(Ordering::Relaxed), LET_GO[1].load(Ordering::Relaxed), asked]
}

/// For the memory line, of the windows alive: the bytes of their pages
/// ever copied from title memory (the rest of each window is memory the
/// host zeroed and nothing read: what a window made no bigger than what is
/// read would not hold); the windows a descriptor slot shows and their
/// bytes (they stay until the title writes the slot again); the windows a
/// list or a pass over the heap holds and their bytes; the windows asked
/// for without a length (root views, which keep the 4 MiB grid) and their
/// bytes; and the window grid in bytes ([`window`]).
#[cfg(feature = "diagnostics")]
pub(crate) fn window_use() -> [u64; 8] {
    let mut out = [0u64; 8];
    let loose = LOOSE.write().unwrap_or_else(|e| e.into_inner());
    for s in loose.values() {
        let copied = s.copied.lock().unwrap_or_else(|e| e.into_inner());
        let pages = copied.iter().filter(|&&at| at != 0).count() as u64;
        out[0] += (pages * PAGE as u64).min(s.len);
        if crate::host::references(&s.buffer) > 1 {
            out[1] += 1;
            out[2] += s.len;
        }
        if Arc::strong_count(s) > 1 {
            out[3] += 1;
            out[4] += s.len;
        }
        if s.unsized_asks.load(Ordering::Relaxed) > 0 {
            out[5] += 1;
            out[6] += s.len;
        }
    }
    out[7] = window();
    out
}

// Independent adaptation of Hydra Stage 18's idle card-window recycling
// (ToLIManl/VIctory-Hydra, 60d36c7). Do not change the baseline retention
// policy or decommit the title's source backing. This experiment releases
// only independently reconstructible, fully idle duplicate windows.
fn hydra_window_reclaim() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_HYDRA_WINDOW_RECLAIM")
        .is_some_and(|v| v == "1"))
}

fn hydra_window_idle_policy(memory: Option<[u64; 4]>, normal_ms: u64, room_line: u64) -> Option<u64> {
    const SMALL_CARD: u64 = 12 << 30;
    const EARLY_MS: u64 = 20_000;
    let [budget, used, ..] = memory?;
    if budget == 0 || normal_ms <= EARLY_MS || room_line == 0 { return None; }
    // On small cards, start earlier when the working set grows; on
    // larger cards use the renderer's own live pressure boundary.
    let small_pressure = budget <= SMALL_CARD
        && u128::from(used) * 4 >= u128::from(budget) * 3;
    (small_pressure || used >= room_line).then_some(EARLY_MS)
}

fn hydra_idle_window_safe(window: bool, duplicate: bool, direct: bool,
    written: bool, unknown_stores: bool, unsized_ask: bool, busy: bool,
    staging_refs: u32) -> bool {
    window && duplicate && !direct && !written && !unknown_stores
        && !unsized_ask && !busy && staging_refs == 1
}

impl Shadow {
    fn hydra_idle_window_ready(&self) -> bool {
        let Some(card) = &self.card else { return false; };
        // No lock is waited for while the registry is held. Keep the
        // established pending->flights and dirty->sent lock order.
        let Ok(pending) = self.pending.try_lock() else { return false; };
        let Ok(flights) = self.flights.try_lock() else { return false; };
        let Ok(dirty) = card.dirty.try_lock() else { return false; };
        let Ok(sent) = card.sent.try_lock() else { return false; };
        let Ok(before) = card.before.try_lock() else { return false; };
        let busy = !pending.is_empty() || !flights.0.is_empty()
            || !dirty.is_empty() || !sent.0.is_empty() || before.is_some()
            || card.touched.load(Ordering::Acquire);
        hydra_idle_window_safe(self.window, true,
            self.direct || self.mapped || self.place.is_some(),
            self.written.load(Ordering::Acquire), self.changes_only.load(Ordering::Acquire),
            self.unsized_asks.load(Ordering::Acquire) != 0, busy,
            u32::from(card.staging.exclusive()))
    }
}

#[test]
fn cpu_b94_hydra_window_policy_scales_with_budget_without_extending_ram_retention() {
    const GIB: u64 = 1 << 30;
    for size in [8, 12, 16, 24] {
        let budget = size * GIB;
        let line = budget * 85 / 100;
        let sample = |used| Some([budget, used, 0, 0]);
        assert_eq!(hydra_window_idle_policy(sample(budget / 2), 300_000, line), None);
        assert_eq!(hydra_window_idle_policy(sample(budget * 3 / 4), 300_000, line),
            if size <= 12 { Some(20_000) } else { None });
        assert_eq!(hydra_window_idle_policy(sample(line), 300_000, line), Some(20_000));
        assert_eq!(hydra_window_idle_policy(sample(line), 10_000, line), None);
    }
    assert_eq!(hydra_window_idle_policy(None, 300_000, 1), None);
    assert_eq!(hydra_window_idle_policy(Some([0, 1, 0, 0]), 300_000, 1), None);
}

#[test]
fn cpu_b94_hydra_window_reclamation_excludes_every_unproved_source_or_owner() {
    let safe = [true, true, false, false, false, false, false];
    let check = |v: [bool; 7], refs| hydra_idle_window_safe(
        v[0], v[1], v[2], v[3], v[4], v[5], v[6], refs);
    assert!(check(safe, 1));
    for i in 0..safe.len() {
        let mut blocked = safe;
        blocked[i] = !blocked[i];
        assert!(!check(blocked, 1));
    }
    assert!(!check(safe, 0));
    assert!(!check(safe, 2));
}

/// Lets go of the copies of windows outside buffers that nothing names any
/// more. They were never freed, and the world's streaming keeps asking for
/// new ones: 648 windows (2.8 GB) when the cutscene began, 974 (4.3 GB)
/// eight minutes later (run 24). A window goes when
/// - only the table of windows holds its copy: no list not yet reset reads
///   or writes it, no pass over the heap keeps its range, no submission is
///   comparing it;
/// - only the copy holds its host buffer: no descriptor slot views it (a
///   slot keeps the buffer it views, `HostHeap::kept`), so no draw can read
///   it through a slot made earlier;
/// - nothing asked for it for `IDLE_MS` and `IDLE_FRAMES` frames.
///
/// The next read of that memory makes a new copy and copies the window
/// again. Called before a submission starts, by the thread that submits.
pub(crate) fn let_go_idle() {
    const IDLE_FRAMES: u64 = 4;
    // Query DXGI outside the registry lock, and only for the opt-in path.
    let card_budget = if hydra_window_reclaim() {
        crate::host::host_made().and_then(|h| h.video_memory())
            .map(|memory| (memory, crate::resource::room_line(memory[0])))
    } else { None };
    let (gone, early_bytes): (Vec<Arc<Shadow>>, u64) = {
        // Held from the look to the removal: `loose` hands a copy out
        // under the same lock, so none is handed out in between.
        let mut map = LOOSE.write().unwrap_or_else(|e| e.into_inner());
        if map.is_empty() {
            return;
        }
        let idle_ms = crate::host::ram_idle_ms(crate::host::available_physical_ram());
        let card_ms = card_budget.and_then(|(memory, line)|
            hydra_window_idle_policy(Some(memory), idle_ms, line));
        // Limit additional retirement work per sweep. Ordinary age-based
        // cleanup is unchanged, and this counts scheduled, not freed bytes.
        const EARLY_LIMIT: u64 = 128 << 20;
        let mut early_bytes = 0u64;
        let idle: Vec<(u64, u64)> = map
            .iter()
            .filter(|(_, s)| {
                if Arc::strong_count(s) != 1 { return false; }
                let used = s.used.load(Ordering::Relaxed);
                let normal = crate::host::long_ago(used, idle_ms, IDLE_FRAMES);
                if normal { return crate::host::references(&s.buffer) == 1; }
                let early = s.len != 0 && s.len <= EARLY_LIMIT.saturating_sub(early_bytes)
                    && card_ms.is_some_and(|ms|
                    crate::host::long_ago(used, ms, IDLE_FRAMES))
                    && s.hydra_idle_window_ready()
                    && Arc::strong_count(s) == 1
                    && crate::host::references(&s.buffer) == 1;
                if early { early_bytes += s.len; }
                early
            })
            .map(|(key, _)| *key)
            .collect();
        (idle.into_iter().filter_map(|key| map.remove(&key)).collect(), early_bytes)
    };
    if early_bytes != 0 {
        tracing::debug!(early_bytes, "early duplicate window retirement scheduled");
    }
    if !gone.is_empty() {
        let (went, bytes) = (gone.len(), gone.iter().map(|s| s.len).sum::<u64>());
        crate::host::trail(|| {
            format!("sweep: {went} host copies of windows of title memory let go ({} KiB), held by no list and no slot", bytes >> 10)
        });
    }
    for shadow in gone {
        LET_GO[0].fetch_add(1, Ordering::Relaxed);
        LET_GO[1].fetch_add(shadow.len, Ordering::Relaxed);
        // Nothing runs now and nothing names it: freed at once unless a
        // submission is running after all.
        crate::host::retire(shadow);
    }
}

/// For the memory line: host copies alive and their bytes, of them the
/// windows of memory outside buffers and their bytes, and the snapshot
/// buffers kept for reuse and the bytes they reserve.
#[cfg(feature = "diagnostics")]
pub(crate) fn memory() -> [u64; 6] {
    let (windows, window_bytes) = {
        let loose = LOOSE.write().unwrap_or_else(|e| e.into_inner());
        // Each copy once: a window may stand under several keys.
        let mut seen = std::collections::HashSet::new();
        let bytes: u64 = loose
            .values()
            .filter(|s| seen.insert(Arc::as_ptr(s) as usize))
            .map(|s| s.len)
            .sum();
        (seen.len() as u64, bytes)
    };
    let (kept, kept_bytes) = {
        let pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
        (pool.len() as u64, pool.iter().map(|v| v.capacity() as u64).sum::<u64>())
    };
    [
        LIVE[0].load(Ordering::Relaxed),
        LIVE[1].load(Ordering::Relaxed),
        windows,
        window_bytes,
        kept,
        kept_bytes,
    ]
}

// SAFETY: D3D12 resources are free-threaded; `data` is a persistent mapping
// written only on the submitting thread.
unsafe impl Send for Shadow {}
// SAFETY: as above.
unsafe impl Sync for Shadow {}

impl Shadow {
    /// The host GPU address of a title address inside the buffer.
    pub(crate) fn gpu(&self, address: u64) -> u64 {
        self.gpu + (address - self.start)
    }

    /// Required access to the CPU baseline. A demand-committed mirror
    /// cannot expose an uncommitted pointer. Preserve existing failure
    /// semantics on unrecoverable commit exhaustion instead of skipping
    /// bytes or recording stale data. The pin protects the restored range.
    fn data_range(&self, at: usize, len: usize) -> CpuAccess<'_> {
        let pin = if let Some(Card { staging: CardCpu::Private(cpu), .. }) = &self.card {
            let pin = cpu.pin();
            if !required_cpu_access(|| cpu.ensure(at, len), sweep_cold_private_cpu) {
                crate::host::fail(format_args!("required CPU mirror commitment failed at {at:#x}+{len:#x}"));
            }
            pin
        } else { None };
        CpuAccess { ptr: self.data.wrapping_add(at), _pin: pin }
    }

    /// The title memory the copy is of: its start and length.
    pub(crate) fn span(&self) -> (u64, u64) {
        (self.start, self.len)
    }

    /// The offset of a title address in the copy, if it lies in it.
    pub(crate) fn offset_in(&self, address: u64) -> Option<u64> {
        address.checked_sub(self.start).filter(|&at| at < self.len)
    }

    /// Bytes from a title address to the buffer's end.
    pub(crate) fn left(&self, address: u64) -> u64 {
        (self.start + self.len).saturating_sub(address)
    }

    /// Whether the memory behind the copy turned out not to be write-watched:
    /// every refresh then copies its whole range.
    pub(crate) fn unwatched(&self) -> bool {
        self.watched.load(Ordering::Relaxed) == NOT_WATCHED
    }

    /// Whether a submission asks the kernel about the copy's ranges ahead:
    /// not of memory that is not watched, nor of view memory, which the
    /// kernel would refuse (and with it the ranges asked about together).
    pub(crate) fn asked_ahead(&self) -> bool {
        let watched = self.watched.load(Ordering::Relaxed);
        watched != NOT_WATCHED && (watched != GUARDED || !crate::watch::light())
    }

    /// The copy's own number (see the field).
    pub(crate) fn id(&self) -> u64 {
        self.id
    }

    /// Whether it is no copy but title memory in place (`crate::inplace`).
    pub(crate) fn in_place(&self) -> bool {
        self.place.is_some() || self.direct
    }

    pub(crate) fn direct_title(&self) -> bool {
        self.direct
    }

    pub(crate) fn native_owner_matches(&self, owner: &Arc<crate::resource::NativeTitleBuffer>) -> bool {
        self._native_owner.as_ref().is_some_and(|held|
            held.generation == owner.generation && Arc::ptr_eq(held, owner))
    }

    pub(crate) fn native_generation(&self) -> Option<u64> {
        self._native_owner.as_ref().map(|owner| owner.generation)
    }

    /// The ordinary destination must publish to its CPU owner on landing.
    /// Never silently select a write-combined no-copyback route.
    pub(crate) fn ordered_copy_writable(&self) -> bool {
        self.ordered_shared() || !self.in_place()
            && !((self.card.is_some() && wc_no_back() && self.len >= wc_no_back_min()
                || self.mapped && !self.window) && self.write_combined())
    }

    /// Only the established section-owned placements have a native
    /// resource whose retained COM owner also retains the mapped pages.
    pub(crate) fn section_backed(&self) -> bool {
        self.place.as_ref().is_some_and(|p| p.2)
    }

    /// Actual shared writable memory, with a pinned native owner.
    /// Ordinary private in-place placements have no such admission.
    pub(crate) fn ordered_shared(&self) -> bool {
        self.direct || self.ordered_section()
    }

    pub(crate) fn ordered_section(&self) -> bool {
        self.section.is_some() && self.section_backed() && crate::port::ordering()
    }

    pub(crate) fn section_bytes(&self, address: usize, len: usize) -> Option<crate::inplace::SectionBytes> {
        let offset = self.offset_in(address as u64)?;
        if offset.checked_add(len as u64)? > self.len { return None; }
        self.section?.subrange(offset, len as u64)
    }

    pub(crate) fn ring_occurrence(&self)->Option<crate::port::RingOccurrence> {
        self.ring_occurrence
    }

    pub(crate) fn ring_recording_current(&self)->bool {
        self.section.is_none_or(|bytes|crate::port::ring_shadow_current(
            self.start,self.len,bytes,self.ring_occurrence))
    }

    /// Descriptor bounds remain those of the guest view, even when the
    /// native resource covers the entire physical section.
    pub(crate) fn view_width(&self) -> u64 {
        let width = self.width();
        if self.ordered_section() {
            width.min(self.offset(self.start).saturating_add(self.len))
        } else {
            width
        }
    }

    /// A direct CBV may name the same section only for a complete,
    /// 256-byte-aligned view within the logical and physical bounds.
    /// Do not round into neighbouring guest bytes or create a new alias.
    pub(crate) fn section_constant_address(&self, address: u64, len: u64) -> Option<u64> {
        if !self.section_backed() || len == 0 || len > 65536 || !len.is_multiple_of(256) {
            return None;
        }
        let at = self.offset_in(address)?;
        if at.checked_add(len)? > self.len { return None; }
        let physical = at.checked_add(self.place.as_ref()?.1)?;
        if physical.checked_add(len)? > self.width() { return None; }
        let gpu = self.gpu.checked_add(at)?;
        (gpu != 0 && gpu.is_multiple_of(256) && gpu.checked_add(len).is_some()).then_some(gpu)
    }

    /// Offset of a title address from the buffer's start.
    pub(crate) fn offset(&self, address: u64) -> u64 {
        address - self.start + self.place.as_ref().map_or(0, |place| place.1)
            + self._native_owner.as_ref().map_or(0, |owner| self.start - owner.cpu as u64)
    }

    /// Title memory `[start, start + len)` in place: `placed` is a buffer
    /// over it in a heap opened on it. Shaped as a copy so that everything
    /// that binds, views or keeps a copy works on it unchanged; what
    /// copies does nothing ([`Shadow::update`], [`Shadow::gpu_writes`]).
    fn placed(placed: crate::inplace::Placed, start: u64, len: u64, window: bool) -> Shadow {
        crate::host::name(&placed.buffer, || format!("title memory {start:#x}+{len:#x} in place"));
        let mut shadow = Shadow::new(placed.buffer, start as *mut u8, placed.gpu, start, len);
        // Not a copy: not counted with them, and nothing asks what the
        // title wrote there.
        LIVE[0].fetch_sub(1, Ordering::Relaxed);
        LIVE[1].fetch_sub(len, Ordering::Relaxed);
        *shadow.watched.get_mut() = NOT_WATCHED;
        shadow.window = window;
        shadow.section = placed.section;
        shadow.ring_occurrence=placed.ring_occurrence;
        shadow.place = Some((placed.heap, placed.bias, placed.section_backed));
        shadow
    }

    /// A recording-local raw view of a previously admitted physical
    /// section. Unlike loose windows this has exactly the consumer's
    /// extent and is never published in an address cache.
    pub(crate) fn raw_section_view(placed: crate::inplace::Placed, start: u64, len: u64) -> Option<Arc<Self>> {
        if !placed.section_backed || placed.section.is_none() || len == 0
            || start.checked_add(len).is_none() { return None; }
        crate::inplace::counted(true, len);
        Some(Arc::new(Self::placed(placed, start, len, true)))
    }

    /// A title buffer whose original allocator now returns a native mapped
    /// resource. CPU and GPU already see the same bytes, so it is shaped like
    /// a Shadow for binding and lifetime but never refreshed or copied back.
    fn native(native: Arc<crate::resource::NativeTitleBuffer>, start: u64, len: u64) -> Shadow {
        crate::host::name(native.buffer(), || {
            format!("native title buffer {start:#x}+{len:#x}")
        });
        // The Resource may describe an interior view of the original
        // allocation. Keep the same physical buffer and include its bias in
        // GPUVA, CPU access and every resource-relative descriptor/copy.
        let bias = start - native.cpu as u64;
        debug_assert!(bias.checked_add(len).is_some_and(|end| end <= native.size));
        let data = unsafe { native.data.add(bias as usize) };
        let mut shadow = Shadow::new(native.buffer().clone(), data, native.gpu + bias, start, len);
        LIVE[0].fetch_sub(1, Ordering::Relaxed);
        LIVE[1].fetch_sub(len, Ordering::Relaxed);
        // The mapped allocation may be rounded for the title allocator's
        // alignment. Views must remain bounded by the logical resource width.
        let _ = shadow.width.set(bias + len);
        *shadow.watched.get_mut() = NOT_WATCHED;
        shadow.direct = true;
        shadow._native_owner = Some(native);
        shadow
    }

    /// Brings `len` bytes at `address` up to date when `list` is submitted,
    /// and keeps the copy alive until the list is reset.
    pub(crate) fn refresh(self: &Arc<Self>, list: &HostList, address: u64, len: u64) {
    #[cfg(all(windows, feature = "diagnostics"))]
    let _census = crate::heapcensus::scope(crate::heapcensus::Sub::Shadow);
        let len = len.min(self.start + self.len - address);
        list.defer_refresh(self, address as usize, len as usize);
    }

    /// The bytes of the host buffer.
    pub(crate) fn width(&self) -> u64 {
        // SAFETY: a live buffer.
        *self.width.get_or_init(|| unsafe { self.buffer.GetDesc() }.Width)
    }

    fn new(buffer: ID3D12Resource, data: *mut u8, gpu: u64, start: u64, len: u64) -> Shadow {
        let pages = (start + len).div_ceil(PAGE as u64) - start / PAGE as u64;
        LIVE[0].fetch_add(1, Ordering::Relaxed);
        LIVE[1].fetch_add(len, Ordering::Relaxed);
        Shadow {
            _alias_span: crate::resource::alias_ownership::track(start, Some(len)),
            landings: Mutex::default(),
            landing: Default::default(),
            width: Default::default(),
            buffer,
            data,
            gpu,
            start,
            len,
            copied: Mutex::new(vec![0; pages as usize]),
            ranged: Mutex::default(),
            watched: AtomicU8::new(0),
            pending: Mutex::default(),
            flights: Mutex::default(),
            before: Mutex::default(),
            merging: RwLock::default(),
            kept: Mutex::default(),
            used: AtomicU64::new(crate::host::moment()),
            asked: [AtomicU64::new(u64::MAX), AtomicU64::new(0)],
            unsized_asks: AtomicU64::new(0),
            written: Default::default(),
            id: {
                static NEXT: AtomicU64 = AtomicU64::new(1);
                NEXT.fetch_add(1, Ordering::Relaxed)
            },
            card: None,
            window: false,
            changes_only: Default::default(),
            wc: AtomicU8::new(0),
            mapped: false,
            direct: false,
            _native_owner: None,
            place: None,
            section: None,
            ring_occurrence: None,
        }
    }

    /// `[address, address + len)` cut to the buffer, as offsets in the copy.
    fn inside(&self, address: usize, len: usize) -> (usize, usize) {
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let from = address.clamp(start, end);
        (from - start, (address + len).clamp(from, end) - start)
    }

    /// Shaders of `list` may write `[address, address + len)` of the copy
    /// (unordered access): after the list's submission has run, the range
    /// is copied back into title memory, where the title reads it; until
    /// then no refresh copies title memory over it. Call after the
    /// [`Shadow::refresh`] that gives the shaders the title's data.
    ///
    /// shortcut: what shaders wrote is found by keeping the range's bytes
    /// before the submission (a copy per declared range and submission);
    /// a GPU-side dirty mask would save that if big ranges make it slow.
    pub(crate) fn gpu_writes(self: &Arc<Self>, list: &HostList, address: u64, len: u64) {
        // In place the shaders write title memory itself: no snapshot, no
        // compare, nothing to copy back, and no wait on its account.
        // shortcut: another host copy of the same bytes (a title buffer
        // inside this one with a copy of its own, a texture in it) is not
        // told: the card's writes are not seen by write watching.
        if self.ordered_shared() {
            // Shared bytes need no copy-back, but CPU consumers of later
            // submissions must wait for these GPU writes just the same.
            let len = len.min(self.left(address));
            if len != 0 {
                self.written.store(true, Ordering::Relaxed);
                list.defer_gpu_write(self, address as usize, len as usize);
            }
            return;
        }
        if self.place.is_some() {
            return;
        }
        // Write-combined title memory, which the title's CPU does not read
        // (`VICTORY_WC_NO_BACK`, and always for `VICTORY_WC_BAR`'s copies,
        // which the CPU would read through the bus): what shaders write stays
        // on the card.
        if (self.card.is_some() && wc_no_back() && self.len >= wc_no_back_min() || self.mapped && !self.window)
            && self.write_combined()
        {
            self.written.store(true, Ordering::Relaxed);
            WC_LEFT.fetch_add(len.min(self.left(address)), Ordering::Relaxed);
            return;
        }
        self.written.store(true, Ordering::Relaxed);
        let len = len.min(self.left(address));
        list.defer_gpu_write(self, address as usize, len as usize);
    }

    /// Whether all of the copy's title memory was asked for write-combined
    /// ([`title_memory_write_combined`]); found once.
    fn write_combined(&self) -> bool {
        // 0 unknown, 1 no, 2 yes.
        match self.wc.load(Ordering::Relaxed) {
            1 => false,
            2 => true,
            _ => {
                let wc = is_write_combined(self.start, self.len);
                self.wc.store(if wc { 2 } else { 1 }, Ordering::Relaxed);
                if wc {
                    tracing::info!(
                        start = format_args!("{:#x}", self.start),
                        len = format_args!("{:#x}", self.len),
                        "write-combined title memory: what shaders write in its copy is not copied back (VICTORY_WC_NO_BACK)"
                    );
                }
                wc
            }
        }
    }

    /// At submission, after the range's refresh: a submitted list's shaders
    /// write this range. Its bytes are kept to tell later what the GPU wrote:
    /// one snapshot per copy and submission, each byte taken once, when the
    /// first range holding it is declared (the world declares overlapping
    /// views of its 174 MB heap dozens of times, from different offsets: a
    /// snapshot grown to cover each was copied whole every time), in reused
    /// memory (fresh snapshots cost ~2.3 million page faults per world
    /// frame).
    pub(crate) fn writing(&self, address: usize, len: usize) {
        self.writing_for(address, len, PREPARED.load(Ordering::Relaxed));
    }

    pub(crate) fn writing_for(&self, address: usize, len: usize, number: u64) {
        if self.place.is_some() || self.direct {
            return;
        }
        let range = (address, address + len);
        let mut pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        // With the copy-back on its own thread: counted for this submission
        // (once), whether or not an earlier one still holds the range.
        if relay() {
            self.flights.lock().unwrap_or_else(|e| e.into_inner()).declare(range, number);
        }
        // Dispatches declare the same ranges thousands of times.
        if pending.contains(&range) {
            return;
        }
        // In the card's memory: no snapshot. What shaders wrote is found on
        // the card (`Host::card_before` reads the declared ranges from the
        // lists).
        if self.card.is_some() {
            // Reserve the exact historical bytes needed by writeback
            // before the GPU submission can be issued.
            let (from, to) = self.inside(address, len);
            self.data_range(from, to - from);
            pending.push(range);
            return;
        }
        // The parts no declared range holds yet: their bytes are taken now,
        // just after the range's refresh (a part declared earlier has not
        // been refreshed since, and keeps the bytes taken then).
        let mut parts = vec![self.inside(address, len)];
        for &(a, e) in pending.iter() {
            let (a, e) = self.inside(a, e - a);
            let mut rest = Vec::with_capacity(parts.len() + 1);
            for (from, to) in parts {
                if e <= from || a >= to {
                    rest.push((from, to));
                    continue;
                }
                if from < a {
                    rest.push((from, a));
                }
                if e < to {
                    rest.push((e, to));
                }
            }
            parts = rest;
        }
        pending.push(range);
        let taken: usize = parts.iter().map(|&(from, to)| to.saturating_sub(from)).sum();
        BACK_CLASS[usize::from(!self.window)].fetch_add(taken as u64, Ordering::Relaxed);
        let total = self.len as usize;
        let mut before = self.before.lock().unwrap_or_else(|e| e.into_inner());
        let snapshot = before.get_or_insert_with(|| pooled(total));
        if keeps() {
            // Piece by piece, and only the pieces not known current. A
            // piece the part holds whole is current from now on; of a
            // piece it holds partly only the part's bytes are taken, as
            // without the switch, and it is taken again next time (the
            // rest of it may belong to a range declared earlier, whose
            // bytes stay as they were taken).
            let mut kept = self.kept.lock().unwrap_or_else(|e| e.into_inner());
            if kept.0.is_empty() {
                kept.0 = vec![false; self.pieces(0, total.max(1)).end];
            }
            for (from, to) in parts {
                if from >= to {
                    continue;
                }
                for piece in self.pieces(from, to) {
                    if kept.0[piece] {
                        continue;
                    }
                    let (lo, hi) = self.piece(piece);
                    let whole = from <= lo && hi <= to;
                    let (lo, hi) = (lo.max(from), hi.min(to));
                    // SAFETY: as below; `hi <= total`.
                    unsafe {
                        std::ptr::copy_nonoverlapping(self.data.add(lo), snapshot.as_mut_ptr().add(lo), hi - lo);
                    }
                    kept.0[piece] = whole;
                }
            }
            return;
        }
        if wide_back() {
            // Noted, and taken with the submission's other snapshots when
            // its refreshes are done (`take_snapshots`): the range is
            // declared from here on, so nothing changes its bytes before
            // then. The snapshot's memory stays where it is until the
            // range is done with (`copy_back_done`).
            let mut snaps = SNAPS.lock().unwrap_or_else(|e| e.into_inner());
            let (data, snapshot) = (self.data as usize, snapshot.as_mut_ptr() as usize);
            snaps.extend(parts.into_iter().filter(|&(from, to)| from < to).map(|(from, to)| (data + from, snapshot + from, to - from)));
            return;
        }
        for (from, to) in parts {
            if from < to {
                // SAFETY: the copy's mapping and the snapshot's allocation
                // (`pooled`) both hold `total` bytes, and `to <= total`.
                unsafe {
                    copy_wide(self.data.add(from), snapshot.as_mut_ptr().add(from), to - from);
                }
            }
        }
    }

    /// After the submission ran: copies the bytes its shaders wrote back
    /// into title memory (unmapped pages left alone), and only those: the
    /// title's threads write the same buffers while the GPU runs (its
    /// command memory shares the big GPU heap with what shaders write), and
    /// putting back the copy's older bytes there broke the title's own
    /// records (a fence list read as -1, title+0x4e9b54a). Returns the bytes
    /// written. The range must lie in ranges declared with
    /// [`Shadow::writing`] and not yet done: `Host::execute` passes the
    /// union of a submission's ranges, each byte once, then calls
    /// [`Shadow::copy_back_done`].
    pub(crate) fn copy_back(&self, address: usize, len: usize, write_epoch: Option<u64>) -> usize {
        self.copy_back_with(address, len, None, write_epoch)
    }

    /// [`Shadow::copy_back`]; `found`, if given, is the pieces of the range
    /// that differ from the snapshot, found beforehand ([`find_all`]).
    pub(crate) fn copy_back_with(&self, address: usize, len: usize, found: Option<Vec<(usize, usize)>>,
        write_epoch: Option<u64>) -> usize {
        if self.place.is_some() || self.direct || self.card.is_some() {
            return 0;
        }
        let snapshot = self.before.lock().unwrap_or_else(|e| e.into_inner());
        let mut written = 0;
        let (from, to) = self.inside(address, len);
        let start = self.start as usize;
        self.compared(from, to);
        if let Some(before) = &*snapshot
            && from < to
        {
            // SAFETY: `writing` set the snapshot's bytes of every declared
            // range, at the copy's offsets.
            let before = unsafe { std::slice::from_raw_parts(before.as_ptr().add(from), to - from) };
            // By 64 KiB piece: the copy compared with its bytes before the
            // submission (on several threads: gigabytes a frame, bound by
            // memory speed), title memory read only where the GPU wrote.
            #[cfg(feature = "diagnostics")]
            let scanning = std::time::Instant::now();
            let differing = match found {
                Some(found) => found,
                None => self.differing(from, to, before),
            };
            #[cfg(feature = "diagnostics")]
            let syncing = {
                use crate::copystat::{C, add};
                add(C::BackScanUs, scanning.elapsed().as_micros() as u64);
                add(C::BackDiffer, differing.len() as u64);
                std::time::Instant::now()
            };
            // Where the copy changes (the GPU wrote, and below the title's
            // bytes come in), a kept snapshot is no longer current.
            for &(at, n) in &differing {
                self.changed(at, at + n);
            }
            // Sized to each stretch read (`back_piece`): a zeroed 64 KiB per
            // range, most of whose ranges differ nowhere, was most of the
            // work for small ranges.
            let (mut title, mut mask, mut runs) = (Vec::new(), Vec::new(), Vec::new());
            for (at, n) in differing {
                // SAFETY: inside the mapping; only the submitting thread
                // writes it.
                let host = unsafe { std::slice::from_raw_parts_mut(self.data.add(at), n) };
                let old = &before[at - from..at - from + n];
                if let Some(epoch) = write_epoch {
                    written += cpu_back_owned(start + at, host, old, &mut title,
                        epoch, 2, &mut crate::watch::landing);
                    continue;
                }
                let read = |first: usize, title: &mut [u8]| crate::host::read_into((start + at + first) as *const u8, title);
                let Some((first, n)) = back_piece(host, old, &mut title, &mut mask, &mut runs, read) else {
                    continue;
                };
                // Title memory as read, beside it with the card's bytes put
                // in: only the dwords that differ are written.
                let was: Vec<u8> = title.iter().zip(&mask).map(|(now, changed)| now ^ changed).collect();
                if !runs.is_empty() {
                    written += put_changed(start + at + first, &was[..n], &title[..n]);
                }
            }
            // Our write shows as a title write at the copy's next refresh,
            // which copies those pages once more (some dozens of MB a
            // frame). Asking about the whole range here, to note them
            // current, cost more: 19-31 askings a frame over 110-174 MB of
            // view memory, each a walk of its guards.
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::BackSyncUs, syncing.elapsed().as_micros() as u64);
        }
        written
    }

    /// Offsets `[from, to)` of the copy are compared with the snapshot: for
    /// the frame line's counts.
    fn compared(&self, from: usize, to: usize) {
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::BackCompared, (to - from) as u64);
        let (bytes, ranges) = if self.window { (2, 5) } else { (3, 6) };
        BACK_CLASS[bytes].fetch_add((to - from) as u64, Ordering::Relaxed);
        BACK_CLASS[ranges].fetch_add(1, Ordering::Relaxed);
        if !self.window && self.len >= 1 << 20 {
            BACK_CLASS[4].fetch_add((to - from) as u64, Ordering::Relaxed);
        }
    }

    /// [`relay`]: the declared range `[address, address + len)` of a copy
    /// in the PC's memory is about to be looked through
    /// (`crate::shadow::find_all`) by the thread that settles: counted as
    /// [`Shadow::copy_back_with`] counts it.
    pub(crate) fn relay_compared(&self, address: usize, len: usize) {
        let (from, to) = self.inside(address, len);
        self.compared(from, to);
    }

    /// [`relay`], for a copy in the PC's memory: offsets `[at, at + n)`
    /// are a 64 KiB piece of a declared range that differed from the
    /// snapshot when it was looked through. What the card wrote there
    /// since the snapshot was last brought up goes into title memory, from
    /// the first to the last such byte, and into the snapshot, so that the
    /// next flight's merge finds only what the card writes from now on.
    /// The copy is read once and never written: a later flight's shaders
    /// may be writing it at this moment. Under the snapshot's lock, which
    /// [`Shadow::merge_under_writes`] holds while it reads title memory
    /// and puts the title's bytes into the copy and the snapshot: the two
    /// never see each other half done. `now` and `title` are scratch
    /// memory. Returns the bytes written to title memory.
    pub(crate) fn relay_merge(&self, at: usize, n: usize, now: &mut Vec<u8>, title: &mut Vec<u8>) -> usize {
        let start = self.start as usize;
        if self.card.is_some() || n == 0 || at + n > self.len as usize {
            return 0;
        }
        let mut snapshot = self.before.lock().unwrap_or_else(|e| e.into_inner());
        let Some(before) = snapshot.as_mut() else {
            return 0;
        };
        now.clear();
        now.reserve(n);
        // SAFETY: inside the copy's mapping (checked above), read into
        // room just reserved; the card may write the mapping meanwhile, and
        // each byte read is one it held at some moment.
        unsafe {
            std::ptr::copy_nonoverlapping(self.data.add(at), now.as_mut_ptr(), n);
            now.set_len(n);
        }
        // SAFETY: the snapshot's allocation holds the copy's length
        // (`writing`), and these offsets are in a range declared and not
        // done with, whose bytes it holds; nothing else touches them
        // without the lock held here.
        let held = unsafe { std::slice::from_raw_parts_mut(before.as_mut_ptr().add(at), n) };
        let Some(first) = first_difference(now, held) else {
            return 0;
        };
        let last = last_difference(now, held).unwrap_or(first);
        let (at, n) = (at + first, last + 1 - first);
        let (now, held) = (&now[first..=last], &mut held[first..=last]);
        title.clear();
        title.resize(n, 0);
        // Title memory not there: looked at again when the next flight
        // that declared the range lands (the snapshot stays as it is).
        if !crate::host::read_into((start + at) as *const u8, title) {
            return 0;
        }
        let was = title.clone();
        if !merge_piece(now, held, title) {
            return 0;
        }
        put_changed(start + at, &was, title)
    }

    /// The 64 KiB pieces (cut at multiples of 64 KiB of title memory) of
    /// `[from, to)` of the copy that differ from `before` (the bytes from
    /// `from` on), as (offset, bytes) in order; compared on several threads
    /// when the range is big.
    fn differing(&self, from: usize, to: usize, before: &[u8]) -> Vec<(usize, usize)> {
        let (start, data) = (self.start as usize, self.data as usize);
        let scan = |a: usize, b: usize| -> Vec<(usize, usize)> {
            let mut found = Vec::new();
            let mut at = a;
            while at < b {
                let n = (PIECE - (start + at) % PIECE).min(b - at);
                // SAFETY: inside the mapping, which nothing writes while a
                // submission's results are compared.
                let host = unsafe { std::slice::from_raw_parts((data + at) as *const u8, n) };
                if host != &before[at - from..at - from + n] {
                    found.push((at, n));
                }
                at += n;
            }
            found
        };
        const PER_THREAD: usize = 16 << 20;
        let threads = ((to - from) / PER_THREAD).clamp(1, 8);
        if threads == 1 {
            return scan(from, to);
        }
        // Cut on piece boundaries, so that every thread sees whole pieces.
        let cut = |i: usize| {
            if i == threads {
                return to;
            }
            let at = from + (to - from) / threads * i;
            (at - (start + at) % PIECE).max(from)
        };
        let scan = &scan;
        std::thread::scope(|s| {
            let parts: Vec<_> = (0..threads)
                .map(|i| {
                    let (a, b) = (cut(i), cut(i + 1));
                    s.spawn(move || scan(a, b))
                })
                .collect();
            parts
                .into_iter()
                .flat_map(|part| match part.join() {
                    Ok(found) => found,
                    Err(panic) => std::panic::resume_unwind(panic),
                })
                .collect()
        })
    }

    /// After [`Shadow::copy_back`] of a submission's ranges: every submitted
    /// step that declared one of `ranges` (`(address, end)`, as declared) is
    /// done with it (one submission runs at a time), and the snapshot with
    /// the last range.
    ///
    /// With [`relay`] several submissions may hold a range: `ranges` are
    /// those of one of them (each once), and a range is done with when the
    /// last submission that declared it is ([`Flights`]).
    pub(crate) fn copy_back_done(&self, number: u64, ranges: &[(usize, usize)]) {
        if self.place.is_some() || self.direct {
            return;
        }
        let mut pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        if relay() {
            let free = self.flights.lock().unwrap_or_else(|e| e.into_inner()).done(number, ranges);
            pending.retain(|r| free.binary_search(r).is_err());
        } else {
            pending.retain(|r| !ranges.contains(r));
        }
        if !pending.is_empty() || self.card.is_some() {
            return;
        }
        if keeps() {
            // Kept for the next submission, if it is worth it (a megabyte
            // or more) and there is room.
            let mut kept = self.kept.lock().unwrap_or_else(|e| e.into_inner());
            if !kept.1 && self.len >= 1 << 20 {
                if KEPT_BYTES.fetch_add(self.len, Ordering::Relaxed) + self.len <= kept_most() {
                    kept.1 = true;
                } else {
                    KEPT_BYTES.fetch_sub(self.len, Ordering::Relaxed);
                }
            }
            if kept.1 {
                return;
            }
            // Given back: nothing of it is current next time. (The lock
            // on the pieces ends here: `copy_back` takes it while it holds
            // the snapshot's.)
            kept.0.clear();
        }
        if let Some(bytes) = self.before.lock().unwrap_or_else(|e| e.into_inner()).take() {
            give_back(bytes);
        }
    }

    /// The actual retained shadow and every exact declaration must still
    /// belong to this occurrence before coalescing any relay source bytes.
    pub(crate) fn owns_copy_back(&self, number: u64, ranges: &[(usize, usize)]) -> bool {
        self.place.is_some() || self.direct || !relay()
            || self.flights.lock().unwrap_or_else(|e| e.into_inner()).owns(number, ranges)
    }

    /// The 64 KiB pieces (cut at multiples of 64 KiB of title memory, as
    /// [`Shadow::differing`] cuts them) that hold offsets `[from, to)` of
    /// the copy; `from < to`.
    fn pieces(&self, from: usize, to: usize) -> std::ops::Range<usize> {
        pieces_of(self.start as usize, from, to)
    }

    /// The offsets in the copy that piece `piece` holds.
    fn piece(&self, piece: usize) -> (usize, usize) {
        piece_at(self.start as usize, self.len as usize, piece)
    }

    /// The copy's bytes at offsets `[from, to)` change: a kept snapshot is
    /// not current there any more.
    fn changed(&self, from: usize, to: usize) {
        if !keeps() || from >= to {
            return;
        }
        let mut kept = self.kept.lock().unwrap_or_else(|e| e.into_inner());
        if kept.0.is_empty() {
            return;
        }
        for piece in self.pieces(from, to) {
            kept.0[piece] = false;
        }
    }

    /// Whether shaders of a submission not yet copied back may be writing
    /// the copy.
    pub(crate) fn writes_pending(&self) -> bool {
        !self.pending.lock().unwrap_or_else(|e| e.into_inner()).is_empty()
    }

    /// Whether one of those submissions may be writing in title memory
    /// `[from, to)`.
    pub(crate) fn writes_pending_in(&self, from: usize, to: usize) -> bool {
        self.pending.lock().unwrap_or_else(|e| e.into_inner()).iter().any(|&(a, e)| a < to && e > from)
    }

    /// Whether [`Shadow::update`] of `[address, address + len)` would leave
    /// title bytes behind: a range shaders may be writing holds a page the
    /// title wrote since the copy last took it. The answer comes from the
    /// write-watch journal alone, as the submission's one asking left it
    /// (`crate::watch::asked`); where the journal cannot say (memory not
    /// write-watched, a range not asked about) it is yes. A page the copy
    /// never took whole counts as written if the title ever wrote it.
    ///
    /// For submissions sent to the card without a wait
    /// (`crate::host::late`): the ranges are those of flights in the air,
    /// which are then settled before this refresh.
    pub(crate) fn stale_under_writes(&self, address: usize, len: usize) -> bool {
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (address.max(start), (address + len).min(end));
        if from >= to {
            return false;
        }
        let busy: Vec<(usize, usize)> = self
            .pending
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .filter(|&&(a, e)| a < to && e > from)
            .map(|&(a, e)| (a.max(from), e.min(to)))
            .collect();
        if busy.is_empty() {
            return false;
        }
        if self.watched.load(Ordering::Relaxed) == NOT_WATCHED {
            return true;
        }
        let base = start / PAGE;
        let copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
        busy.into_iter().any(|(a, e)| match crate::watch::asked(a, e) {
            Some((_, written)) => !stale_pages_in(base, &copied, a, e, &written).is_empty(),
            None => true,
        })
    }

    /// Where [`Shadow::stale_under_writes`] says yes: puts the bytes the
    /// title changed into the copy, in the ranges shaders may be writing,
    /// and only those bytes, so that what the shaders write beside them
    /// stays (`crate::host::late_exact`). For each page of such a range
    /// that the title wrote since the copy last took it, title memory as
    /// it is now is compared with what the copy held when the range was
    /// given to the shaders: the copy's CPU side for a copy in the card's
    /// memory (the changed runs go up before the next submission, each a
    /// copy of its own bytes, `runs_left` of them at most), the snapshot
    /// for the others (the changed bytes go into the copy and into the
    /// snapshot, so the compare after the card ran takes them for the
    /// title's and not the shaders').
    ///
    /// Whether the caller must still settle the flights: the journal
    /// cannot say what was written, a snapshot is missing, or `runs_left`
    /// ran out. Pages done before that stay done.
    pub(crate) fn merge_under_writes(&self, address: usize, len: usize, runs_left: &mut usize) -> bool {
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (address.max(start), (address + len).min(end));
        if from >= to {
            return false;
        }
        let busy: Vec<(usize, usize)> = self
            .pending
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .filter(|&&(a, e)| a < to && e > from)
            .map(|&(a, e)| (a.max(from), e.min(to)))
            .collect();
        if busy.is_empty() {
            return false;
        }
        if self.watched.load(Ordering::Relaxed) == NOT_WATCHED {
            note_stale(0);
            return true;
        }
        // The declared ranges overlap (views of the title's whole heap from
        // dozens of offsets): as one range each page is asked about and
        // compared once. Every byte of it is in a declared range, and of a
        // copy in the PC's memory in the snapshot.
        let busy = if crate::watch::light() { joined(busy) } else { busy };
        let base = start / PAGE;
        for (a, e) in busy {
            // As the refresh itself asks (`update_free`): the journal if
            // the submission's asking covered the range, else the kernel,
            // else the guards. The journal alone said nothing for copies
            // of view memory, which is guarded and not write-watched, and
            // those were all of run 99's cases: the flights were settled
            // 4-5 times a frame for "0 pages looked at".
            let Some((now, written)) = crate::watch::writes(a, e, true) else {
                note_stale(1);
                return true;
            };
            let stale: Vec<usize> = {
                let copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
                stale_pages_in(base, &copied, a, e, &written)
            };
            if stale.is_empty() {
                continue;
            }
            // The lock of the copy's reference (the snapshot, or the
            // CPU's side of a copy in the card's memory), from before
            // title memory is read until the title's bytes are in: with
            // the copy-back on its own thread ([`relay`]) that thread
            // puts what the card wrote into title memory and into the
            // reference under the same lock, and a page read before
            // such a merge and compared after it would take the card's
            // bytes for the title's.
            let merging = self.merging.write().unwrap_or_else(|e| e.into_inner());
            let mut before = self.before.lock().unwrap_or_else(|e| e.into_inner());
            let held = if self.card.is_some() {
                self.data as usize
            } else {
                before.as_mut().map_or(0, |snapshot| snapshot.as_mut_ptr() as usize)
            };
            if held == 0 {
                note_stale(3);
                return true;
            }
            // A page's part in the range, compared and put in: the runs it
            // changed; none for a page that is not there (left as it is, and
            // looked at again next time) or that had too many.
            type Done = Option<Vec<(usize, usize)>>;
            let left = std::sync::atomic::AtomicI64::new(*runs_left as i64);
            let over = std::sync::atomic::AtomicBool::new(false);
            let done: Vec<Mutex<Done>> = stale.iter().map(|_| Mutex::new(None)).collect();
            let page_of = |i: usize| -> (usize, usize) { ((stale[i] * PAGE).max(a), ((stale[i] + 1) * PAGE).min(e)) };
            let one = |i: usize| {
                let (lo, hi) = page_of(i);
                if lo < hi && !over.load(Ordering::Relaxed) {
                    // SAFETY: the reference holds the copy's bytes at the
                    // copy's offsets, and these are in a declared range; the
                    // locks held above keep out what else writes them, and
                    // no two pages are the same.
                    let runs = unsafe { self.merge_page_under_writes(lo, hi - lo, held as *mut u8, &left) };
                    match runs {
                        Ok(runs) => *done[i].lock().unwrap_or_else(|e| e.into_inner()) = runs,
                        Err(()) => over.store(true, Ordering::Relaxed),
                    }
                }
            };
            // (Not on the threads of `wide`: the thread that waits there
            // takes whatever work comes, and a landing's takes the lock.)
            if stale.len() > 2 && under_wide() {
                crate::land::each_under(stale.len(), &one);
            } else {
                (0..stale.len()).for_each(one);
            }
            *runs_left = left.into_inner().max(0) as usize;
            let mut taken = Vec::new();
            for (i, runs) in done.into_iter().enumerate() {
                let Some(runs) = runs.into_inner().unwrap_or_else(|e| e.into_inner()) else {
                    continue;
                };
                let (lo, hi) = ((stale[i] * PAGE).max(a), ((stale[i] + 1) * PAGE).min(e));
                MERGED[1].fetch_add(runs.len() as u64, Ordering::Relaxed);
                MERGED[2].fetch_add(runs.iter().map(|r| r.1 as u64).sum(), Ordering::Relaxed);
                self.card_changed_runs(runs.into_iter().map(|(r, m)| (lo - start + r, lo - start + r + m)));
                // Taken, if the range holds all of the page that is in the
                // copy; else the rest of it is the refresh's, which notes
                // only whole pages, and the page is looked at again.
                if lo < hi && (stale[i] * PAGE).max(start) >= a && ((stale[i] + 1) * PAGE).min(end) <= e {
                    taken.push(stale[i]);
                }
            }
            drop(before);
            drop(merging);
            {
                let mut copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
                for page in taken {
                    if let Some(at) = copied.get_mut(page - base) {
                        *at = now;
                    }
                }
            }
            if over.into_inner() {
                note_stale(2);
                return true;
            }
        }
        false
    }

    /// Of [`Shadow::merge_under_writes`]: title memory `[lo, lo + n)`, in one
    /// page, compared with the reference, which begins at `held`, and put in.
    /// The runs that changed, none if it cannot be read, and an error if
    /// there were more to copy one by one than `left`.
    ///
    /// # Safety
    /// The reference holds the copy's length, and nothing else writes these
    /// bytes of it during the call.
    unsafe fn merge_page_under_writes(
        &self,
        lo: usize,
        n: usize,
        held: *mut u8,
        left: &std::sync::atomic::AtomicI64,
    ) -> Result<Option<Vec<(usize, usize)>>, ()> {
        thread_local! {
            static TITLE: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
        }
        TITLE.with_borrow_mut(|title| {
            title.resize(PAGE, 0);
            let title = &mut title[..n];
            if !crate::host::read_into(lo as *const u8, title) {
                return Ok(None);
            }
            MERGED[0].fetch_add(1, Ordering::Relaxed);
            let at = lo - self.start as usize;
            // SAFETY: the caller's.
            let access = self.card.is_some().then(|| self.data_range(at, n));
            let ptr = access.as_ref().map_or_else(|| unsafe { held.add(at) }, CpuAccess::ptr);
            let held = unsafe { std::slice::from_raw_parts_mut(ptr, n) };
            if self.card.is_some() {
                // Whole words go up as pairs, all of them in one
                // dispatch: only what is a copy of its own counts.
                let runs = if crate::host::words_under() { word_runs(lo, title, held) } else { changed_runs(title, held) };
                let own = |&&(r, m): &&(usize, usize)| !crate::host::words_under() || !crate::host::goes_as_words(at + r, m);
                let copies = runs.iter().filter(own).count() as i64;
                if copies > 0 && left.fetch_sub(copies, Ordering::Relaxed) < copies {
                    return Err(());
                }
                let was = (!runs.is_empty() && crate::host::upcheck::on()).then(|| held.to_vec());
                for &(r, m) in &runs {
                    held[r..r + m].copy_from_slice(&title[r..r + m]);
                }
                if let Some(was) = was {
                    crate::host::upcheck::note(self.id, at, &was, held);
                }
                return Ok(Some(runs));
            }
            let runs = changed_runs(title, held);
            for &(r, m) in &runs {
                // SAFETY: inside the copy's mapping. The card may be
                // writing the copy beside these bytes; they are
                // written here and nothing around them.
                unsafe { std::ptr::copy_nonoverlapping(title.as_ptr().add(r), self.data.add(at + r), m) };
                held[r..r + m].copy_from_slice(&title[r..r + m]);
            }
            Ok(Some(runs))
        })
    }

    /// At submission: copies what changed of `[address, address + len)`
    /// since it was last copied (all of it if the memory is not
    /// write-watched). Returns the bytes copied.
    pub(crate) fn update(&self, address: usize, len: usize) -> usize {
        // In place: the card reads title memory itself.
        if self.place.is_some() || self.direct {
            return 0;
        }
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (address.max(start), (address + len).min(end));
        if from >= to {
            return 0;
        }
        let mut busy: Vec<(usize, usize)> = self
            .pending
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .copied()
            .filter(|&(a, e)| a < to && e > from)
            .collect();
        if !busy.is_empty() {
            // Around ranges shaders are writing: the gaps, each as below
            // (in the world most submissions have such ranges; copying the
            // gaps whole cost ~1 s per frame).
            busy.sort_unstable();
            let (mut at, mut bytes) = (from, 0);
            for (a, e) in busy {
                if a > at {
                    bytes += self.update_free(at, a);
                }
                at = at.max(e);
            }
            if at < to {
                bytes += self.update_free(at, to);
            }
            return bytes;
        }
        self.update_free(from, to)
    }

    /// Whether [`Shadow::update`] of `[address, address + len)` would copy
    /// nothing, and knows it without asking anything
    /// (`crate::watch::nothing_new`). `false` if it would have to ask.
    pub(crate) fn nothing_new(&self, address: usize, len: usize) -> bool {
        if self.place.is_some() || self.direct {
            return true;
        }
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (address.max(start), (address + len).min(end));
        if from >= to {
            return true;
        }
        if !matches!(self.watched.load(Ordering::Relaxed), 1 | GUARDED) {
            return false;
        }
        // Around ranges shaders are writing the refresh asks gap by gap.
        if self.pending.lock().unwrap_or_else(|e| e.into_inner()).iter().any(|&(a, e)| a < to && e > from) {
            return false;
        }
        let copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
        let same = crate::watch::nothing_new(from, to, start / PAGE, &copied, self.ranged(from, to));
        #[cfg(feature = "diagnostics")]
        if same {
            use crate::copystat::{C, add};
            add(C::Checked, (to - from) as u64);
            add(C::Unchanged, (to - from) as u64);
        }
        same
    }

    /// The latest asking after which a range that holds `[from, to)` was
    /// taken whole (0: none is known). The caller holds `copied`'s lock.
    fn ranged(&self, from: usize, to: usize) -> u64 {
        let ranged = self.ranged.lock().unwrap_or_else(|e| e.into_inner());
        ranged.iter().filter(|r| r.0 <= from && to <= r.1).map(|r| r.2).max().unwrap_or(0)
    }

    /// [`Shadow::update`] of `[from, to)` (inside the buffer) where no
    /// shader writes.
    fn update_free(&self, from: usize, to: usize) -> usize {
        if self.watched.load(Ordering::Relaxed) != NOT_WATCHED {
            if let Some((now, written)) = crate::watch::writes(from, to, true) {
                // (A range whose blocks rest after a write has no guard now.)
                let guarded = crate::watch::guarded(from, to) || self.watched.load(Ordering::Relaxed) == GUARDED;
                self.watched.store(if guarded { GUARDED } else { 1 }, Ordering::Relaxed);
                let copied = self.copy_stale(from, to, now, &written);
                self.refresh_check(from, to);
                #[cfg(feature = "diagnostics")]
                {
                    use crate::copystat::{C, add};
                    add(C::Checked, (to - from) as u64);
                    add(C::Unchanged, (to - from).saturating_sub(copied) as u64);
                }
                return copied;
            }
            self.watched.store(NOT_WATCHED, Ordering::Relaxed);
        }
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::WholeBytes, (to - from) as u64);
        #[cfg(feature = "diagnostics")]
        let started = std::time::Instant::now();
        self.copy(from, to);
        #[cfg(feature = "diagnostics")]
        crate::copystat::whole(from, to - from, started.elapsed().as_micros() as u64);
        to - from
    }

    /// Diagnostic (`VICTORY_REFRESH_CHECK=1`; off by default): after a
    /// refresh of `[from, to)` that trusted the write watch or the guards,
    /// the first 256 bytes of every 64 KiB block of it are read from title
    /// memory and compared with the copy. A block that differs on three
    /// refreshes in a row was changed with nothing to tell of it (a write
    /// through another view of its pages, as DirectStorage's page
    /// destinations make) and the card reads old bytes there: said with
    /// the copy and the address. One that differs once is a write of the
    /// title's that arrived between the refresh and the look.
    fn refresh_check(&self, from: usize, to: usize) {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !*ON.get_or_init(|| std::env::var_os("VICTORY_REFRESH_CHECK").is_some_and(|v| v == "1")) {
            return;
        }
        const SAMPLE: usize = 256;
        // Blocks found differing: how many refreshes in a row.
        static DIFFERING: Mutex<Option<std::collections::HashMap<usize, u32>>> = Mutex::new(None);
        static SAID: AtomicU64 = AtomicU64::new(0);
        let start = self.start as usize;
        let mut title = [0u8; SAMPLE];
        let mut at = from;
        while at < to {
            let n = SAMPLE.min(to - at);
            if crate::host::read_into(at as *const u8, &mut title[..n]) {
                // SAFETY: `[from, to)` lies inside the buffer (`update`),
                // so these bytes are inside the copy's mapping.
                let access = self.data_range(at - start, n);
                let copy = unsafe { std::slice::from_raw_parts(access.ptr().cast_const(), n) };
                let mut map = DIFFERING.lock().unwrap_or_else(|e| e.into_inner());
                let map = map.get_or_insert_with(Default::default);
                if copy == &title[..n] {
                    map.remove(&at);
                } else {
                    let times = map.entry(at).or_insert(0);
                    *times += 1;
                    if *times == 3 {
                        let said = SAID.fetch_add(1, Ordering::Relaxed) + 1;
                        if said <= 64 || said.is_power_of_two() {
                            tracing::warn!(
                                said,
                                copy = self.id,
                                copy_start = format_args!("{start:#x}"),
                                copy_bytes = self.len,
                                address = format_args!("{at:#x}"),
                                refreshed = format_args!("{from:#x}..{to:#x}"),
                                on_the_card = self.card.is_some(),
                                window = self.window,
                                "a host copy of title memory is stale after its refresh, three times in a row:                                  the memory changed with nothing to tell of it (VICTORY_REFRESH_CHECK=1)"
                            );
                        }
                    }
                }
            }
            // The first bytes of the next 64 KiB block.
            at = (at / PAGE + 1) * PAGE;
        }
    }

    /// Copies the pages of `[from, to)` written after their last copy
    /// (`written`: last writes by page, in page order; `now`: this
    /// asking), whole pages within the buffer.
    fn copy_stale(&self, from: usize, to: usize, now: u64, written: &[(usize, u64)]) -> usize {
        let base = self.start as usize / PAGE;
        let mut copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
        let mut writes = written.iter().peekable();
        // Pages the range holds in part are never noted in `copied`, and
        // were copied again at every refresh of the range, written or not:
        // of the heap's buffer views alone two ends for each of 4,400
        // copies, every frame. A range that was taken whole, and not written
        // since, is as it was.
        let ranged = if crate::watch::light() { self.ranged(from, to) } else { 0 };
        let (mut runs, mut run) = (Vec::new(), None::<(usize, bool)>);
        // Pages taken before and written since: in the order of their runs.
        let mut again_at: Vec<(usize, u64)> = Vec::new();
        let last = (to - 1) / PAGE;
        for page in from / PAGE..=last {
            let write = match writes.peek() {
                Some(&&(p, w)) if p == page => {
                    writes.next();
                    w
                }
                _ => 0,
            };
            let at = &mut copied[page - base];
            let taken = (*at).max(ranged);
            if taken == 0 || write > taken {
                // A page only partly in the range is copied in part: it
                // stays stale for the rest.
                let (start, end) = (self.start as usize, (self.start + self.len) as usize);
                if (page * PAGE).max(start) >= from && ((page + 1) * PAGE).min(end) <= to {
                    *at = now;
                }
                // Cut where pages taken before meet pages never taken.
                let again = taken != 0;
                if again {
                    again_at.push((page, taken));
                }
                if let Some((first, known)) = run
                    && known != again
                {
                    runs.push(((first * PAGE).max(from), (page * PAGE).min(to), known));
                    run = None;
                }
                run.get_or_insert((page, again));
            } else if let Some((first, known)) = run.take() {
                runs.push(((first * PAGE).max(from), (page * PAGE).min(to), known));
            }
        }
        // Cut to the range: next to it shaders may be writing the copy.
        if let Some((first, known)) = run {
            runs.push(((first * PAGE).max(from), ((last + 1) * PAGE).min(to), known));
        }
        let runs = by_parts(runs, &again_at, &crate::watch::parts_written(&again_at));
        let bytes = self.take_all(runs);
        if crate::watch::light() {
            // All of the range is in the copy as of this asking.
            let mut ranged = self.ranged.lock().unwrap_or_else(|e| e.into_inner());
            ranged[0] = (from, to, now);
            if to - from >= ranged[1].1 - ranged[1].0 {
                ranged[1] = (from, to, now);
            }
        }
        bytes
    }

    /// [`Shadow::take`] of `runs` (from, to, known), on several threads if
    /// they are long: the big heap's copy has some 4 MB of them in each of
    /// 14 refreshes a frame, on one thread while the others had nothing.
    fn take_all(&self, runs: Vec<(usize, usize, bool)>) -> usize {
        const LONG: usize = 1 << 20;
        const PART: usize = 256 << 10;
        let bytes = runs.iter().map(|r| r.1 - r.0).sum();
        if bytes < LONG || !crate::watch::light() {
            for (from, to, known) in runs {
                self.take(from, to, known);
            }
            return bytes;
        }
        let mut parts = Vec::with_capacity(bytes / PART + runs.len());
        for (from, to, known) in runs {
            let mut at = from;
            while at < to {
                // Whole pages to a part.
                let next = ((at / PAGE) * PAGE + PART).min(to);
                parts.push((at, next, known));
                at = next;
            }
        }
        let this = std::ptr::from_ref(self) as usize;
        wide_each(parts.len(), move |i| {
            // SAFETY: `wide_each` returns when every part is done, before
            // the borrow of `self` ends. The parts lie apart.
            let this = unsafe { &*(this as *const Shadow) };
            let (from, to, known) = parts[i];
            this.take(from, to, known);
        });
        bytes
    }

    /// What shaders wrote in `[from, to)` (offsets) was put into title memory.
    fn note_landing(&self, from: usize, to: usize) {
        let first = self.start as usize / KERNEL_PAGE;
        let pages = (self.start as usize + from) / KERNEL_PAGE - first..(self.start as usize + to).div_ceil(KERNEL_PAGE) - first;
        let mut bits = self.landings.lock().unwrap_or_else(|e| e.into_inner());
        if bits.is_empty() {
            let all = (self.start + self.len).div_ceil(KERNEL_PAGE as u64) as usize - first;
            bits.resize(all.div_ceil(64), 0);
        }
        for page in pages {
            bits[page / 64] |= 1 << (page % 64);
        }
        self.landing.store(true, Ordering::Release);
    }

    /// [`Shadow::take`] of `[from, to)`, which the copy held before and which
    /// is written since: where it may be only the landing that wrote it, the
    /// 4 KiB that title memory and the CPU's side have alike are left as they
    /// are, and nothing of them is sent ([`land_echo`]).
    fn take_landed(&self, from: usize, to: usize) -> usize {
        thread_local! {
            static TITLE: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
        }
        let start = self.start as usize;
        let first = start / KERNEL_PAGE;
        // Runs of pages noted, and not noted (any more).
        let mut runs: Vec<(usize, usize, bool)> = Vec::new();
        {
            let mut bits = self.landings.lock().unwrap_or_else(|e| e.into_inner());
            let mut at = from;
            while at < to {
                let next = ((at / KERNEL_PAGE + 1) * KERNEL_PAGE).min(to);
                let page = at / KERNEL_PAGE - first;
                let noted = bits.get(page / 64).is_some_and(|word| word >> (page % 64) & 1 != 0);
                // (A page looked at in part is looked at again.)
                if noted && next - at == KERNEL_PAGE {
                    bits[page / 64] &= !(1 << (page % 64));
                }
                match runs.last_mut() {
                    Some(last) if last.2 == noted && next - last.0 <= PAGE => last.1 = next,
                    _ => runs.push((at, next, noted)),
                }
                at = next;
            }
        }
        TITLE.with_borrow_mut(|title| {
            for (from, to, noted) in runs {
                if !noted {
                    self.copy(from, to);
                    continue;
                }
                title.resize(to - from, 0);
                // (Pages that are not there read as zeros.)
                crate::host::copy_mapped(title.as_mut_ptr(), from as *const u8, to - from, false);
                let mut at = from;
                while at < to {
                    let next = ((at / KERNEL_PAGE + 1) * KERNEL_PAGE).min(to);
                    let title = &title[at - from..next - from];
                    // SAFETY: inside the mapping of the copy's CPU side, which
                    // nothing else reads or writes there: no shader's range
                    // holds it, and the parts of a refresh lie apart.
                    let access = self.data_range(at - start, next - at);
                    let held = unsafe { std::slice::from_raw_parts_mut(access.ptr(), next - at) };
                    if title == held {
                        ECHO[0].fetch_add((next - at) as u64, Ordering::Relaxed);
                    } else {
                        ECHO[1].fetch_add((next - at) as u64, Ordering::Relaxed);
                        held.copy_from_slice(title);
                        self.changed(at - start, next - start);
                        self.card_changed(at - start, next - start);
                    }
                    at = next;
                }
            }
        });
        to - from
    }

    /// Copies title memory `[from, to)` (inside the buffer) into the copy;
    /// `known`: the copy held it before ([`send_changed`]).
    fn take(&self, from: usize, to: usize, known: bool) -> usize {
        thread_local! {
            /// A page of title memory, as read.
            static TITLE: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
        }
        let Some(card) = self.card.as_ref().filter(|_| self.changes_only.load(Ordering::Relaxed) || send_changed()) else {
            if known && self.card.is_some() && self.landing.load(Ordering::Acquire) && land_echo() && !crate::host::upcheck::on() {
                return self.take_landed(from, to);
            }
            return self.copy(from, to);
        };
        let whole = !known && card.before.lock().unwrap_or_else(|e| e.into_inner()).is_none();
        let start = self.start as usize;
        TITLE.with_borrow_mut(|title| {
            title.resize(PAGE, 0);
            let mut at = from;
            while at < to {
                let n = (PAGE - at % PAGE).min(to - at);
                let title = &mut title[..n];
                // (Pages that are not there read as zeros.)
                crate::host::copy_mapped(title.as_mut_ptr(), at as *const u8, n, false);
                // SAFETY: inside the mapping of the copy's CPU side, which
                // nothing else reads or writes there (the card copies from
                // it): no shader's range holds it, and the parts of a
                // refresh lie apart.
                let access = self.data_range(at - start, n);
                let held = unsafe { std::slice::from_raw_parts_mut(access.ptr(), n) };
                let was = crate::host::upcheck::on().then(|| held.to_vec());
                let runs = if whole { vec![(0, n)] } else { dword_runs(at, held, title, 0) };
                for &(a, len) in &runs {
                    held[a..a + len].copy_from_slice(&title[a..a + len]);
                    self.changed(at - start + a, at - start + a + len);
                }
                self.card_changed_runs(runs.iter().map(|&(a, len)| (at - start + a, at - start + a + len)));
                if let Some(was) = was {
                    crate::host::upcheck::note(self.id, at - start, &was, held);
                }
                SEND[0].fetch_add(n as u64, Ordering::Relaxed);
                if runs.is_empty() {
                    SEND[1].fetch_add(n as u64, Ordering::Relaxed);
                }
                SEND[2].fetch_add(runs.iter().map(|r| r.1 as u64).sum(), Ordering::Relaxed);
                SEND[3].fetch_add(runs.len() as u64, Ordering::Relaxed);
                at += n;
            }
        });
        to - from
    }

    /// Copies title memory `[from, to)`, cut to the buffer, into the copy.
    fn copy(&self, from: usize, to: usize) -> usize {
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (from.max(start), to.min(end));
        if from >= to { return 0; }
        // SAFETY: inside the mapping (`from` and `to` are within the buffer).
        let access = self.data_range(from - start, to - from);
        let at = access.ptr();
        if self.card.is_some() && from < to && crate::host::upcheck::on() {
            for_pieces_of(from - start, to - start, |a, b| {
                let was = self.card_held(a, b - a);
                // SAFETY: inside the mapping, as above.
                let access = self.data_range(a, b - a);
                crate::host::copy_mapped(access.ptr(), (start + a) as *const u8, b - a, false);
                crate::host::upcheck::note(self.id, a, &was, &self.card_held(a, b - a));
            });
        } else {
            crate::host::copy_mapped(at, from as *const u8, to - from, false);
        }
        // After the bytes are in: a snapshot taken meanwhile is not current.
        self.changed(from - start, to - start);
        self.card_changed(from - start, to - start);
        to - from
    }

    /// Whether shaders read and write this copy in the card's own memory
    /// ([`cards`]).
    pub(crate) fn carded(&self) -> bool {
        self.card.is_some()
    }

    /// Shaders store in it what is not declared: from here on only the dwords
    /// the title changes go up ([`by_address`]).
    pub(crate) fn keep_stores(&self) {
        self.changes_only.store(true, Ordering::Relaxed);
    }

    /// Offsets `[from, to)` go up again whole, as the CPU's side has them.
    pub(crate) fn resend(&self, from: usize, to: usize) {
        self.card_changed(from, to);
    }

    /// The CPU side's bytes at offsets `[from, to)` changed: they go to the
    /// card's side before the next submission.
    fn card_changed(&self, from: usize, to: usize) {
        self.card_changed_runs(std::iter::once((from, to)));
    }

    /// [`Shadow::card_changed`] of each of `runs`.
    fn card_changed_runs(&self, runs: impl Iterator<Item = (usize, usize)>) {
        let Some(card) = &self.card else {
            return;
        };
        let mut runs = runs.filter(|r| r.0 < r.1).peekable();
        if runs.peek().is_none() {
            return;
        }
        let mut dirty = card.dirty.lock().unwrap_or_else(|e| e.into_inner());
        for (from, to) in runs {
            match dirty.last_mut() {
                Some(last) if from <= last.1 && to >= last.0 => *last = (last.0.min(from), last.1.max(to)),
                _ => dirty.push((from, to)),
            }
        }
        // (Under the lock: what takes the list sees it or finds it set.)
        if !card.touched.swap(true, Ordering::AcqRel)
            && let Some(me) = card.me.get()
        {
            TOUCHED.lock().unwrap_or_else(|e| e.into_inner()).push(me.clone());
        }
    }

    /// Whether shaders were ever declared to write it.
    pub(crate) fn written(&self) -> bool {
        self.written.load(Ordering::Relaxed)
    }

    /// `bytes` were put into title memory at `address`, and the submission
    /// being prepared copies the same to the copy at that copy's place in its
    /// list: the reference (the CPU's side of a copy in the card's memory, the
    /// snapshot) takes them and nothing is sent. What the card makes of them
    /// is then what differs from them when the submission has run. The range
    /// is declared written by it, and its sends are taken.
    pub(crate) fn placed_copy(&self, address: usize, bytes: &[u8]) {
        let (from, to) = self.inside(address, bytes.len());
        if from >= to || self.place.is_some() || self.direct {
            return;
        }
        let bytes = &bytes[self.start as usize + from - address..][..to - from];
        let _merging = self.merging.write().unwrap_or_else(|e| e.into_inner());
        if self.card.is_some() {
            // SAFETY: inside the mapping of the CPU's side, in a range no
            // refresh writes; the lock keeps the landing out.
            let access = self.data_range(from, bytes.len());
            unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), access.ptr(), bytes.len()) };
        } else if let Some(snapshot) = self.before.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
            // SAFETY: the snapshot's allocation holds the copy's length.
            unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), snapshot.as_mut_ptr().add(from), bytes.len()) };
        }
        self.changed(from, to);
    }

    /// Of a copy in the card's memory: where its CPU side is.
    pub(crate) fn card_data(&self, ranges: &[(usize, usize)]) -> CpuAccess<'_> {
        let pin = if let Some(Card { staging: CardCpu::Private(cpu), .. }) = &self.card {
            let pin = cpu.pin();
            if !ensure_send_pages(cpu.size, ranges, |at, len|
                required_cpu_access(|| cpu.ensure(at, len), sweep_cold_private_cpu)) {
                crate::host::fail(format_args!("required CPU mirror send commitment failed"));
            }
            pin
        } else { None };
        CpuAccess { ptr: self.data, _pin: pin }
    }

    /// Diagnostics: of a copy in the card's memory, what its CPU side holds
    /// at offsets `[at, at + len)` (cut to the copy).
    pub(crate) fn card_held(&self, at: usize, len: usize) -> Vec<u8> {
        let to = (at + len).min(self.len as usize);
        if self.card.is_none() || at >= to {
            return Vec::new();
        }
        // SAFETY: inside the mapping; the caller holds the submission lock,
        // under which it is written but for what is being landed.
        let access = self.data_range(at, to - at);
        unsafe { std::slice::from_raw_parts(access.ptr().cast_const(), to - at) }.to_vec()
    }

    /// Diagnostics: the offsets whose bytes have not gone to the card's side
    /// yet.
    pub(crate) fn card_dirty_now(&self) -> Vec<(usize, usize)> {
        self.card.as_ref().map_or_else(Vec::new, |c| c.dirty.lock().unwrap_or_else(|e| e.into_inner()).clone())
    }

    /// Of a copy in the card's memory: the CPU's side (PC memory), the
    /// card side's bytes from before if made yet, and their size.
    pub(crate) fn card_sides(&self) -> Option<(Option<&ID3D12Resource>, Option<ID3D12Resource>, u64)> {
        let card = self.card.as_ref()?;
        let before = card.before.lock().unwrap_or_else(|e| e.into_inner()).clone();
        Some((card.staging.resource(), before, card.size))
    }

    pub(crate) fn private_card_cpu(&self) -> bool {
        self.card.as_ref().is_some_and(|card| matches!(card.staging, CardCpu::Private(_)))
    }

    /// Shader writes are declared for a copy in the card's memory: makes
    /// its "before" twin with `make` (bytes to buffer) if it has none.
    /// Whether one was made now: the caller fills it, whole, from the
    /// card's side before the submission's lists run. Without one (no
    /// memory) every piece of a declared range is fetched.
    pub(crate) fn card_make_before(&self, make: impl FnOnce(u64) -> Option<ID3D12Resource>) -> bool {
        let Some(card) = &self.card else {
            return false;
        };
        let mut before = card.before.lock().unwrap_or_else(|e| e.into_inner());
        if before.is_some() {
            return false;
        }
        *before = make(card.size);
        if before.is_some() {
            CARD_BYTES[1].fetch_add(card_hash_bytes(card.size), Ordering::Relaxed);
        }
        before.is_some()
    }

    /// The declared range `[address, end)` as the compare on the card
    /// takes it; `None` if none of it lies in the copy.
    pub(crate) fn card_span(&self, address: usize, end: usize) -> Option<CardSpan> {
        let (from, to) = self.inside(address, end.saturating_sub(address));
        (from < to).then(|| card_span_of(self.start as usize, from, to))
    }

    /// The pieces that hold offsets `[from, to)` of the copy (cut to it),
    /// as the card's hashing takes them.
    pub(crate) fn card_run(&self, from: usize, to: usize) -> CardSpan {
        let to = to.min(self.len as usize);
        card_span_of(self.start as usize, from.min(to.saturating_sub(1)), to)
    }

    /// The offsets of piece `i` of `span` that lie in the span.
    pub(crate) fn card_piece(&self, span: &CardSpan, i: u32) -> (usize, usize) {
        card_piece_of(self.start as usize, self.len as usize, span, i)
    }

    /// The piece that holds offset `at`.
    pub(crate) fn card_piece_of(&self, at: usize) -> u32 {
        self.pieces(at, at + 1).start as u32
    }

    /// The offsets the compare on the card hashes of a piece: what lies of
    /// it in the card's buffer (which may be longer than the copy), widened
    /// to 16 bytes.
    pub(crate) fn card_hashed(&self, piece: u32) -> (usize, usize) {
        let size = self.card_hash_size() as usize;
        card_hashed_of(self.start as usize, size, piece as usize)
    }

    /// The bytes of the copy the card's hashes cover: the title buffer's own,
    /// rounded up to the hash's 16-byte step. The card's buffer is the title
    /// buffer rounded up to 64 KiB, of which a title buffer of 288 bytes can
    /// give nothing back but those (after fxceless c36971b2).
    /// `VICTORY_CARD_HASH_LEN=0`: the whole buffer.
    pub(crate) fn card_hash_size(&self) -> u64 {
        static OWN: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let size = self.card.as_ref().map_or(self.len, |c| c.size);
        if *OWN.get_or_init(|| std::env::var_os("VICTORY_CARD_HASH_LEN").is_none_or(|v| v != "0")) {
            self.len.next_multiple_of(16).min(size)
        } else {
            size
        }
    }

    /// The walls trace (`crate::host::walls_trace`): a piece of `fetched`
    /// bytes of this copy came back from the card and `written` of them
    /// went into title memory. Summed per buffer and logged once a frame:
    /// which shader-written buffers the title's CPU could see fresh in
    /// that frame, and how much of each changed.
    pub(crate) fn walls_merged(&self, fetched: usize, written: usize) {
        if !crate::host::walls_trace() {
            return;
        }
        static SEEN: Mutex<(u64, BTreeMap<u64, (u64, u32, u64, u64)>)> = Mutex::new((0, BTreeMap::new()));
        let frame = crate::frame::current();
        let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
        if seen.0 != frame {
            let buffers: Vec<String> = seen
                .1
                .iter()
                .map(|(at, v)| format!("{at:#x}+{:#x}: {} pieces, {} fetched, {} written", v.0, v.1, v.2, v.3))
                .take(32)
                .collect();
            if !buffers.is_empty() {
                tracing::info!(
                    frame = seen.0,
                    count = seen.1.len(),
                    buffers = ?buffers,
                    "walls trace: shader-written card buffers merged into title memory in this frame"
                );
            }
            seen.1.clear();
            seen.0 = frame;
        }
        let entry = seen.1.entry(self.start).or_insert((self.len, 0, 0, 0));
        entry.1 += 1;
        entry.2 += fetched as u64;
        entry.3 += written as u64;
    }

    /// After a submission, for a copy in the card's memory: `gpu` is what
    /// the card's side holds at offset `at` on, in a piece the compare
    /// found differing. The bytes shaders wrote (those that differ from the
    /// CPU's side, which is what the card's side held when they started)
    /// go into title memory, from the first to the last of them, as
    /// [`Shadow::copy_back`] puts them; the CPU's side takes the result and
    /// sends it up before the next submission. `title` is scratch memory.
    /// Returns the bytes written to title memory.
    pub(crate) fn card_merge(&self, at: usize, gpu: &[u8], title: &mut Vec<u8>, write_epoch: Option<u64>) -> usize {
        let start = self.start as usize;
        if self.card.is_none() || at + gpu.len() > self.len as usize {
            return 0;
        }
        // SAFETY: inside the mapping (checked above); only the submitting
        // thread writes it.
        let access = self.data_range(at, gpu.len());
        let old = unsafe { std::slice::from_raw_parts_mut(access.ptr(), gpu.len()) };
        let Some(first) = first_difference(gpu, old) else {
            return 0;
        };
        let last = last_difference(gpu, old).unwrap_or(first);
        let (at, n) = (at + first, last + 1 - first);
        let (gpu, old) = (&gpu[first..=last], &mut old[first..=last]);
        let retired = write_epoch.map_or_else(Vec::new, |epoch|
            crate::watch::private_retired_parts_since(epoch, start + at, n));
        let written = card_merge_parts(gpu, old, &retired, |offset, gpu, old|
            Self::card_merge_live(start + at + offset, gpu, old, title, write_epoch, 2));
        // The card's side and its "before" take the result, including
        // retired portions, with the same dirty ordering as absent pages.
        self.card_changed(at, at + n);
        written
    }

    /// The ordinary path remains for unknown history, materializable
    /// views, contention and kernel failures. Recheck positive retirement
    /// before using it, including after any direct attempt.
    fn card_merge_live(address: usize, gpu: &[u8], old: &mut [u8], title: &mut Vec<u8>,
        epoch: Option<u64>, retries: u8) -> usize {
        if let Some(epoch) = epoch {
            if retries != 0 && exact_back() && crate::host::direct_writes()
                && let Some(written) = Self::card_merge_private(address, gpu, old, title, epoch,
                    retries, &mut crate::watch::landing)
            {
                return written;
            }
            let retired = crate::watch::private_retired_parts_since(epoch, address, gpu.len());
            if !retired.is_empty() {
                return card_merge_parts(gpu, old, &retired, |offset, gpu, old|
                    Self::card_merge_live(address + offset, gpu, old, title, Some(epoch), retries));
            }
        }
        title.clear();
        title.resize(gpu.len(), 0);
        let mut written = 0;
        if crate::host::read_into(address as *const u8, title) {
            // The stretch as read: what the card did not change is the
            // title's, and may have been written again since.
            // As in `copy_back`: the card's byte where it is not what it
            // was before the submission, else the title's.
            let was = title.clone();
            if let Some(epoch) = epoch {
                let retired = crate::watch::private_retired_parts_since(epoch, address, gpu.len());
                if !retired.is_empty() {
                    return card_merge_parts(gpu, old, &retired, |offset, gpu, old|
                        Self::card_merge_live(address + offset, gpu, old, title, Some(epoch), retries));
                }
            }
            let differs = merge_card_title(gpu, old, title);
            old.copy_from_slice(title);
            if differs {
                written = put_changed(address, &was, title);
            }
        } else {
            // Title memory is not mapped there: the copy keeps what the
            // card wrote, as before.
            old.copy_from_slice(gpu);
        }
        written
    }

    /// The exact synchronous private destination. Guard opening and the
    /// descriptor notification happen outside both leases. After that
    /// potentially blocking work, classify again and read fresh title
    /// bytes under the same lease as the actual kernel writes.
    fn card_merge_private(address: usize, gpu: &[u8], old: &mut [u8], title: &mut Vec<u8>,
        epoch: u64, retries: u8, publish: &mut impl FnMut(usize, usize)) -> Option<usize> {
        use crate::watch::CardDestination;
        let reading = match crate::watch::card_destination(epoch, address, gpu.len()) {
            CardDestination::Retired(retired) => return Some(card_merge_parts(gpu, old, &retired,
                |offset, gpu, old| Self::card_merge_live(address + offset, gpu, old, title, Some(epoch), retries))),
            CardDestination::Private(reading) => reading,
            CardDestination::Unknown => return None,
        };
        title.resize(gpu.len(), 0);
        if !crate::host::read_private_landing(&reading, address, title) { return None; }
        let was = title.clone();
        if !merge_card_title(gpu, old, title) {
            old.copy_from_slice(title);
            return Some(0);
        }
        let runs = word_runs(address, &was, title);
        if runs.len() > PRIVATE_CARD_RUNS {
            drop(reading);
            return Some(Self::card_merge_private_split(address, gpu, old, title, epoch, retries, publish));
        }
        drop(reading);
        publish(address, gpu.len());

        let reading = match crate::watch::card_destination(epoch, address, gpu.len()) {
            CardDestination::Retired(retired) => return Some(card_merge_parts(gpu, old, &retired,
                |offset, gpu, old| Self::card_merge_live(address + offset, gpu, old, title, Some(epoch), retries))),
            CardDestination::Private(reading) => reading,
            CardDestination::Unknown => return None,
        };
        if !crate::host::read_private_landing(&reading, address, title) { return None; }
        let was = title.clone();
        if !merge_card_title(gpu, old, title) {
            old.copy_from_slice(title);
            return Some(0);
        }
        let runs = word_runs(address, &was, title);
        if runs.len() > PRIVATE_CARD_RUNS {
            drop(reading);
            return Some(Self::card_merge_private_split(address, gpu, old, title, epoch, retries, publish));
        }
        let mut failed = Vec::new();
        let mut written = 0;
        for &(offset, n) in &runs {
            if crate::host::write_private_landing(&reading, address + offset, &title[offset..offset + n]) {
                written += n;
            } else {
                failed.push((offset, offset + n));
            }
        }
        // Do not retry already successful runs, or take a failed run's
        // new baseline before retrying it against its historical bytes.
        let mut cursor = 0;
        for &(lo, hi) in &failed {
            old[cursor..lo].copy_from_slice(&title[cursor..lo]);
            cursor = hi;
        }
        old[cursor..].copy_from_slice(&title[cursor..]);
        drop(reading);
        PUT[0].fetch_add(1, Ordering::Relaxed);
        PUT[1].fetch_add(runs.len() as u64, Ordering::Relaxed);
        PUT[2].fetch_add(written as u64, Ordering::Relaxed);
        for (lo, hi) in failed {
            // One bounded retry can reopen a guard that a refresh installed
            // since publication. Never retry a successful neighboring run.
            let (gpu, old) = (&gpu[lo..hi], &mut old[lo..hi]);
            written += Self::card_merge_live(address + lo, gpu, old, title, Some(epoch), retries.saturating_sub(1));
        }
        Some(written)
    }

    /// A positively admitted piece may contain thousands of small writes.
    /// Split before any write, so each child can independently acquire a
    /// short lease, reclassify retirement, and read current title bytes.
    /// The midpoint is dword aligned: no dword is divided or replayed.
    /// A split strictly shrinks both children and >32 disjoint dword runs
    /// cannot fit in a range too small to split.
    fn card_merge_private_split(address: usize, gpu: &[u8], old: &mut [u8], title: &mut Vec<u8>,
        epoch: u64, retries: u8, publish: &mut impl FnMut(usize, usize)) -> usize {
        let mid = ((address + gpu.len() / 2) & !3) - address;
        assert!(mid > 0 && mid < gpu.len());
        let (left_gpu, right_gpu) = gpu.split_at(mid);
        let (left_old, right_old) = old.split_at_mut(mid);
        let mut written = 0;
        for (at, gpu, old) in [(address, left_gpu, left_old), (address + mid, right_gpu, right_old)] {
            // Do not retry the parent once a child has landed. Only a child
            // whose own identity or kernel access is unproved retains the
            // existing fallback, with its untouched historical baseline.
            written += match Self::card_merge_private(at, gpu, old, title, epoch, retries, publish) {
                Some(written) => written,
                None => Self::card_merge_live(at, gpu, old, title, Some(epoch), retries.saturating_sub(1)),
            };
        }
        written
    }

    /// [`relay`], for a copy in the card's memory: `gpu` is what the
    /// card's side held at offset `at` on when a fetch sent after send
    /// `fetched_after` (`crate::host`'s order of the queue) ran, in a piece
    /// the compare found differing. The bytes that differ from the CPU's
    /// side are what shaders wrote; they go into title memory, from the
    /// first to the last of them, and into the CPU's side. Nothing is sent
    /// up afterwards (the card holds these bytes or newer ones: sending
    /// them up could undo a later flight's write), and the title's other
    /// bytes are left to the refresh.
    ///
    /// Left out: bytes of the CPU's side that hold title bytes the card
    /// had not received when the fetch ran, those still to go up and those
    /// that went up with a later send. There the card's side is the older
    /// one, and taking it for a shader's write would put it over what the
    /// title wrote. Under the CPU side's lock (the snapshot's, which such
    /// a copy has no other use for), as [`Shadow::merge_under_writes`].
    /// `title` is scratch memory. Returns the bytes written to title
    /// memory.
    pub(crate) fn card_merge_relay(&self, at: usize, gpu: &[u8], fetched_after: u64, title: &mut Vec<u8>) -> usize {
        let start = self.start as usize;
        let Some(card) = &self.card else {
            return 0;
        };
        if at + gpu.len() > self.len as usize {
            return 0;
        }
        let _side = self.before.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: inside the mapping (checked above). The offsets are in a
        // range declared and not done with, which no refresh writes; what
        // does write it (the title's bytes put in under shader writes)
        // holds the lock held here.
        let access = self.data_range(at, gpu.len());
        let held = unsafe { std::slice::from_raw_parts_mut(access.ptr(), gpu.len()) };
        let Some(first) = first_difference(gpu, held) else {
            return 0;
        };
        let last = last_difference(gpu, held).unwrap_or(first);
        let (at, n) = (at + first, last + 1 - first);
        let (gpu, held) = (&gpu[first..=last], &mut held[first..=last]);
        let skip: Vec<(usize, usize)> = {
            let dirty = card.dirty.lock().unwrap_or_else(|e| e.into_inner());
            let sent = card.sent.lock().unwrap_or_else(|e| e.into_inner());
            let mut skip: Vec<(usize, usize)> = dirty.iter().copied().filter(|&(a, b)| a < at + n && b > at).collect();
            sent.near(fetched_after, at, at + n, &mut skip);
            skip
        };
        title.clear();
        title.resize(n, 0);
        let mapped = crate::host::read_into((start + at) as *const u8, title);
        let was = title.clone();
        let mut changed = false;
        for (a, b) in outside(at, at + n, skip) {
            let (a, b) = (a - at, b - at);
            // Title memory that is not mapped: the CPU's side keeps what
            // the card wrote, as before; `title` is scratch then.
            changed |= merge_piece(&gpu[a..b], &mut held[a..b], &mut title[a..b]);
        }
        if !mapped || !changed {
            return 0;
        }
        put_changed(start + at, &was, title)
    }
}

/// For tests: copies with no host buffer behind them.
#[cfg(test)]
impl Shadow {
    /// A copy at `data` of title memory `[start, start + len)`, with a card
    /// side if `card`. It is never let go: there is no buffer to release.
    pub(crate) fn unbacked(start: u64, data: *mut u8, len: u64, card: bool) -> Arc<Shadow> {
        // SAFETY: an interface pointer nothing calls.
        let none = || unsafe { std::mem::transmute::<usize, ID3D12Resource>(8) };
        let mut shadow = Shadow::new(none(), data, 0, start, len);
        if card {
            shadow.card = Some(Card {
                staging: CardCpu::Mapped(none()),
                before: Mutex::default(),
                dirty: Mutex::default(),
                sent: Mutex::default(),
                touched: Default::default(),
                me: std::sync::OnceLock::new(),
                size: len.next_multiple_of(PIECE as u64),
            });
        }
        let shadow = Arc::new(shadow);
        std::mem::forget(shadow.clone());
        shadow
    }

    /// What shaders wrote goes into title memory ([`put_changed`]).
    pub(crate) fn put(at: usize, title: &[u8], merged: &[u8]) {
        put_changed(at, title, merged);
    }

    /// What is to go up to the card, noted as sent with `number`, as
    /// [`card_dirty`] does; notes of sends up to `merged` go.
    pub(crate) fn send_up(&self, number: u64, merged: u64) -> Vec<(usize, usize)> {
        let card = self.card.as_ref().unwrap();
        let mut dirty = card.dirty.lock().unwrap();
        let ranges = std::mem::take(&mut *dirty);
        let mut sent = card.sent.lock().unwrap();
        sent.forget(merged);
        sent.note(number, ranges.clone());
        ranges
    }

    /// What is to go up to the card, taken.
    pub(crate) fn take_dirty(&self) -> Vec<(usize, usize)> {
        std::mem::take(&mut *self.card.as_ref().unwrap().dirty.lock().unwrap())
    }
}

impl Shadow {
    /// [`Shadow::card_merge_relay`] of several pieces, each within one
    /// 64 KiB block of title memory: from and to (offsets in the copy), and
    /// where the fetched bytes are. On any thread: several may land pieces
    /// of one copy, no two the same bytes. Returns the bytes put into title
    /// memory.
    ///
    /// What is left out is as there, asked once for all of them: the notes
    /// of bytes that went up (or are to go up) behind the fetch only move
    /// from `dirty` to `sent`, with a later number, and grow only by
    /// [`Shadow::merge_under_writes`], which the lock held here keeps out.
    ///
    /// # Safety
    /// The third of each piece is the address of its bytes, which stay as
    /// they are during the call.
    pub(crate) unsafe fn land_card(&self, pieces: &[(usize, usize, usize)], fetched_after: u64, notes: &mut crate::land::Notes) -> u64 {
        let Some(card) = &self.card else {
            return 0;
        };
        let waiting = std::time::Instant::now();
        let _merging = self.merging.read().unwrap_or_else(|e| e.into_inner());
        crate::land::spent(crate::land::stat::LOCK, waiting);
        let (from, to) = pieces.iter().fold((usize::MAX, 0), |(a, b), p| (a.min(p.0), b.max(p.1)));
        let mut skip: Vec<(usize, usize)> = {
            let dirty = card.dirty.lock().unwrap_or_else(|e| e.into_inner());
            let sent = card.sent.lock().unwrap_or_else(|e| e.into_inner());
            let mut skip: Vec<(usize, usize)> = dirty.iter().copied().filter(|&(a, b)| a < to && b > from).collect();
            sent.near(fetched_after, from, to, &mut skip);
            skip
        };
        let joined = join_landing_skips(&mut skip);
        let mut scratch = Vec::new();
        let mut put = 0;
        for &(lo, hi, now) in pieces {
            if lo >= hi || hi > self.len as usize {
                continue;
            }
            let whole = [(0, hi - lo)];
            let parts = if skip.is_empty() {
                &whole[..]
            } else {
                if joined {
                    landing_parts(lo, hi, &skip, &mut scratch);
                } else {
                    let near = skip.iter().copied().filter(|&(a, b)| a < hi && b > lo).collect();
                    scratch = outside(lo, hi, near).into_iter().map(|(a, b)| (a - lo, b - lo)).collect();
                }
                &scratch[..]
            };
            // land::piece does nothing for an empty parts list. Avoid
            // recommitting private CPU mirror pages that this landing
            // will never read or write.
            if parts.is_empty() {
                self.walls_merged(hi - lo, 0);
                continue;
            }
            // SAFETY: inside the mapping (checked above), in a range
            // declared and not done with, which no refresh writes; the
            // title's bytes are kept out by the lock; the caller's.
            // Where title memory is not mapped the CPU's side keeps what
            // the card wrote, as before.
            let access = self.data_range(lo, hi - lo);
            let merged =
                unsafe { crate::land::piece(self.start as usize + lo, now as *const u8, access.ptr(), parts, true, notes, self) };
            self.walls_merged(hi - lo, merged as usize);
            if merged > 0 {
                self.note_landing(lo, hi);
            }
            put += merged;
        }
        put
    }

    /// [`Shadow::relay_merge`] of a piece `[at, at + n)` (within one 64 KiB
    /// block of title memory) of a copy in the PC's memory; on any thread,
    /// as [`Shadow::land_card`]. The copy is read once and never written.
    /// Returns the bytes put into title memory.
    pub(crate) fn land_back(&self, at: usize, n: usize, notes: &mut crate::land::Notes) -> u64 {
        if self.card.is_some() || n == 0 || at + n > self.len as usize {
            return 0;
        }
        let waiting = std::time::Instant::now();
        let _merging = self.merging.read().unwrap_or_else(|e| e.into_inner());
        crate::land::spent(crate::land::stat::LOCK, waiting);
        // The snapshot's memory stays where it is until the range is done
        // with (`copy_back_done`), which comes after this.
        let Some(held) = self.before.lock().unwrap_or_else(|e| e.into_inner()).as_mut().map(Vec::as_mut_ptr) else {
            return 0;
        };
        // SAFETY: inside the copy's mapping (checked above), which only the
        // card writes there, and inside the snapshot's allocation, which
        // holds the copy's length (`writing`): these offsets are in a range
        // declared and not done with, whose bytes it holds, and the lock
        // keeps out what else writes them. Title memory that is not there
        // is looked at again when the next flight that declared the range
        // lands.
        unsafe { crate::land::piece(self.start as usize + at, self.data.add(at), held.add(at), &[(0, n)], false, notes, self) }
    }

    /// What shaders wrote in 64 KiB block `block` (of title memory) of this
    /// copy was put into title memory beside the guard, which was noted as a
    /// write with number `now`, `before` the number of the block's last write
    /// before. If the copy held title memory's bytes of the block ahead of
    /// that it holds them still, and is noted to ([`crate::land`] says why);
    /// whether it was.
    ///
    /// That it did: it took the whole block after that write, and no other
    /// came that is not noted yet. Looked at after the note, whatever comes
    /// later has a number above it: a write of the title's takes the block's
    /// bit, until an asking has noted it.
    pub(crate) fn landed(&self, block: usize, before: u64, now: u64) -> bool {
        let Some(page) = block.checked_sub(self.start as usize / PAGE) else {
            return false;
        };
        let mut copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
        let Some(at) = copied.get_mut(page) else {
            return false;
        };
        let held = *at != 0 && *at >= before && crate::watch::block_published(block);
        if held {
            *at = (*at).max(now);
        }
        held
    }
}

#[cfg(test)]
mod land_tests {
    use super::{Card, CardCpu, PIECE, Shadow};
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

    /// A copy in the card's memory of title memory at `title` (its card side
    /// is never looked at here), all bytes 0 on the CPU's side.
    fn copy_of(title: usize, len: usize) -> Option<Shadow> {
        let (buffer, data) = crate::host::host()?.shared_buffer(len as u64)?;
        // SAFETY: the mapping, `len` bytes.
        unsafe { std::ptr::write_bytes(data, 0, len) };
        let mut shadow = Shadow::new(buffer.clone(), data, 0, title as u64, len as u64);
        shadow.card = Some(Card {
            staging: CardCpu::Mapped(buffer),
            before: Mutex::default(),
            dirty: Mutex::default(),
            sent: Mutex::default(),
                touched: Default::default(),
                me: std::sync::OnceLock::new(),
            size: len as u64,
        });
        Some(shadow)
    }

    /// Memory that stays (`crate::watch` knows its addresses): private, or a
    /// view noted as the runtime notes the title's.
    fn memory(len: usize, view: bool) -> usize {
        use windows_sys::Win32::System::Memory as mem;
        // SAFETY: plain allocations of our own.
        unsafe {
            if !view {
                return mem::VirtualAlloc(std::ptr::null(), len, mem::MEM_RESERVE | mem::MEM_COMMIT, mem::PAGE_READWRITE) as usize;
            }
            let section = mem::CreateFileMappingW(-1isize as _, std::ptr::null(), mem::PAGE_READWRITE, 0, len as u32, std::ptr::null());
            let at = mem::MapViewOfFile(section, mem::FILE_MAP_WRITE, 0, 0, len).Value as usize;
            crate::inplace::title_memory_section(section as usize, len as u64, true);
            crate::title_memory_remapped(at, len);
            crate::inplace::title_memory_view(at, len, section as usize, 0);
            at
        }
    }

    fn random(seed: &mut u64) -> usize {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 7;
        *seed ^= *seed << 17;
        (*seed >> 8) as usize
    }

    /// [`Shadow::land_card`] leaves title memory and the CPU's side as
    /// [`Shadow::card_merge_relay`] does, with title bytes that went up
    /// behind the fetch, or have not gone up, left out.
    #[test]
    fn pieces_land_as_the_merge_one_by_one_lands_them() {
        assert!(crate::safecopy::on());
        const LEN: usize = 3 * PIECE;
        let mut seed = 0x1234_5678_9abcu64;
        for view in [false, true] {
            let (a, b) = (memory(LEN, view), memory(LEN, view));
            let (Some(one), Some(many)) = (copy_of(a, LEN), copy_of(b, LEN)) else {
                return; // no host GPU
            };
            // SAFETY: the two memories and the two mappings.
            let bytes = |at: usize| unsafe { std::slice::from_raw_parts_mut(at as *mut u8, LEN) };
            for round in 0..40u32 {
                let base: Vec<u8> = (0..LEN).map(|_| random(&mut seed) as u8).collect();
                let (mut held, mut title, mut now) = (base.clone(), base.clone(), base);
                let (mut dirty, mut sent) = (Vec::new(), Vec::new());
                for k in 0..120 {
                    let at = random(&mut seed) % LEN / 4 * 4;
                    let n = (random(&mut seed) % 900 / 4 * 4).min(LEN - at);
                    match k % 4 {
                        0 | 1 => now[at..at + n].fill(random(&mut seed) as u8),
                        2 => title[at..at + n].fill(random(&mut seed) as u8),
                        // Title bytes put into the CPU's side meanwhile.
                        _ => {
                            let byte = random(&mut seed) as u8;
                            held[at..at + n].fill(byte);
                            title[at..at + n].fill(byte);
                            if k % 8 == 3 {
                                dirty.push((at, at + n));
                            } else {
                                sent.push((at, at + n, u64::from(round % 3) + (k as u64 / 16)));
                            }
                        }
                    }
                }
                let after = 4u64;
                for (shadow, at) in [(&one, a), (&many, b)] {
                    crate::watch::writing(at, LEN);
                    bytes(at).copy_from_slice(&title);
                    bytes(shadow.data as usize).copy_from_slice(&held);
                    let card = shadow.card.as_ref().expect("made with one");
                    *card.dirty.lock().unwrap() = dirty.clone();
                    *card.sent.lock().unwrap() = super::SentRuns::of(&sent);
                }
                let pieces: Vec<(usize, usize)> = (0..3).map(|p| (p * PIECE + 16, (p + 1) * PIECE - 4)).collect();
                let mut scratch = Vec::new();
                for &(lo, hi) in &pieces {
                    one.card_merge_relay(lo, &now[lo..hi], after, &mut scratch);
                }
                let addressed: Vec<(usize, usize, usize)> =
                    pieces.iter().map(|&(lo, hi)| (lo, hi, now.as_ptr() as usize + lo)).collect();
                let mut notes = crate::land::Notes::default();
                // SAFETY: the fetched bytes are `now`'s.
                unsafe { many.land_card(&addressed, after, &mut notes) };
                notes.flush();
                assert!(bytes(a) == bytes(b), "title memory, round {round}");
                assert!(bytes(one.data as usize) == bytes(many.data as usize), "the CPU's side, round {round}");
            }
        }
    }

    /// Landings of one copy on several threads, the title writing dwords of
    /// the same blocks, and the title's bytes put into the CPU's side under
    /// the shaders' writes ([`Shadow::merge_under_writes`]), all at once. The
    /// card has never received the title's bytes: what is fetched holds older
    /// ones there, which must not be taken for shaders' writes.
    #[test]
    fn landings_and_title_bytes_going_in_keep_each_others_bytes() {
        assert!(crate::safecopy::on());
        const BLOCKS: usize = 16;
        const LEN: usize = BLOCKS * PIECE;
        let title = memory(LEN, true);
        let Some(shadow) = copy_of(title, LEN) else {
            return; // no host GPU
        };
        shadow.pending.lock().unwrap().push((title, title + LEN));
        // SAFETY: committed, aligned; touched as atomics or by the landing's
        // stores of whole dwords.
        let dword = |i: usize| unsafe { &*((title + i * 4) as *const AtomicU32) };
        let stop = AtomicBool::new(false);
        std::thread::scope(|s| {
            let writer = s.spawn(|| {
                let mut value = 1u32;
                while !stop.load(Ordering::Relaxed) {
                    for i in (1..LEN / 4).step_by(4 * 331) {
                        assert_eq!(dword(i).swap(value, Ordering::Relaxed), value - 1, "dword {i}: undone");
                    }
                    value += 1;
                    std::thread::sleep(std::time::Duration::from_micros(200));
                }
                value - 1
            });
            s.spawn(|| {
                while !stop.load(Ordering::Relaxed) {
                    let mut runs = usize::MAX;
                    assert!(!shadow.merge_under_writes(title, LEN, &mut runs));
                    // Sent up, as the preparing of a submission would: noted
                    // with a number behind the fetches'.
                    let card = shadow.card.as_ref().expect("made with one");
                    let mut dirty = card.dirty.lock().unwrap();
                    let mut sent = card.sent.lock().unwrap();
                    sent.note(9, std::mem::take(&mut *dirty));
                }
            });
            let mut now = vec![0u8; LEN];
            for round in 1..200u32 {
                for block in (0..BLOCKS).filter(|b| (*b as u32 * 5 + round) % 3 != 0) {
                    for i in (block * PIECE / 4 + 3..(block + 1) * PIECE / 4).step_by(4) {
                        now[i * 4..i * 4 + 4].copy_from_slice(&(round << 20 | i as u32).to_le_bytes());
                    }
                }
                let at = now.as_ptr() as usize;
                crate::land::each(BLOCKS, &|b| {
                    let mut notes = crate::land::Notes::default();
                    let (lo, hi) = (b * PIECE, (b + 1) * PIECE);
                    // SAFETY: the fetched bytes are `now`'s; each block once.
                    unsafe { shadow.land_card(&[(lo, hi, at + lo)], 8, &mut notes) };
                    notes.flush();
                });
                for i in (3..LEN / 4).step_by(4 * 53) {
                    let expect = u32::from_le_bytes(now[i * 4..i * 4 + 4].try_into().expect("four"));
                    assert_eq!(dword(i).load(Ordering::Relaxed), expect, "round {round} dword {i}");
                }
            }
            stop.store(true, Ordering::Relaxed);
            let last = writer.join().expect("nothing undone");
            assert!((1..LEN / 4).step_by(4 * 331).all(|i| dword(i).load(Ordering::Relaxed) == last));
        });
    }
}

struct Entry {
    end: u64,
    shadow: Option<Arc<Shadow>>,
    // Whether this Resource object owns its allocation. Address-backed
    // resources can also have a stable identity when renderer port 1 has
    // already placed their exact section-backed range.
    committed: bool,
    // The resource itself is already a native mapped host buffer. The first
    // Shadow for it uses this exact resource rather than allocating a copy.
    native: Option<Arc<crate::resource::NativeTitleBuffer>>,
}

/// A registered resource's identity, not an arbitrary address. Thin
/// recordings keep the corresponding live Resource referenced separately.
/// Non-owning address resources are admitted only by an existing section
/// backing or the opt-in port path that can create one.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct BufferKey {
    pub(crate) start: u64,
    pub(crate) resource: usize,
}

/// Title buffers by (start address, resource), with their copy once made.
///
/// Read by every view a draw names, on all recording threads at once, and
/// written when a buffer comes, goes or gets its copy: readers share it.
static BUFFERS: std::sync::RwLock<BTreeMap<(u64, usize), Entry>> = std::sync::RwLock::new(BTreeMap::new());

fn buffers() -> std::sync::RwLockWriteGuard<'static, BTreeMap<(u64, usize), Entry>> {
    let map = BUFFERS.write().unwrap_or_else(|e| e.into_inner());
    // What threads remember of it ([`FOUND`]) is of before.
    BUFFERS_CHANGED.fetch_add(1, Ordering::SeqCst);
    map
}

/// How often [`BUFFERS`] was taken to be changed.
static BUFFERS_CHANGED: AtomicU64 = AtomicU64::new(1);

/// Answers a thread remembers.
const FOUND_MOST: usize = 1024;

/// An ask (address, bytes), the count of changes it was answered at, and the
/// answer.
type Found = (u64, u64, u64, std::sync::Weak<Shadow>);
type FoundOwner = (u64, u64, u64, Option<BufferKey>);

thread_local! {
    /// The last answers of [`lookup`] out of [`BUFFERS`], by a hash of the
    /// ask: the same buffers are asked about draw after draw, from five
    /// threads, each time through the map's lock and a dozen of its nodes
    /// (7 % of the recording threads' time, profile waits-1).
    static FOUND: std::cell::RefCell<Vec<Found>> = const { std::cell::RefCell::new(Vec::new()) };
    // A full overlap scan is needed on a miss, never on each repeated bind.
    // Unlike a reference, this classification is safe to cache only under
    // the registry's read lock and while its mutation generation matches.
    static FOUND_OWNER: std::cell::RefCell<Vec<Option<FoundOwner>>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Whether [`FOUND`] is kept (`VICTORY_QUICK_FIND=0`: not).
fn quick_find() -> bool {
    crate::toggled!("VICTORY_QUICK_FIND")
}

fn found_at(address: u64, len: u64) -> usize {
    let h = (address ^ len.rotate_left(32)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    (h >> 54) as usize % FOUND_MOST
}

/// What this thread remembers of an ask, if nothing changed since.
fn found(address: u64, len: u64) -> Option<Arc<Shadow>> {
    let changed = BUFFERS_CHANGED.load(Ordering::SeqCst);
    let shadow = FOUND.with(|f| {
        let f = f.borrow();
        let (a, n, at, shadow) = f.get(found_at(address, len))?;
        ((*a, *n, *at) == (address, len, changed)).then(|| shadow.upgrade()).flatten()
    })?;
    // Whoever takes the map to let a copy go that nobody holds finds it held
    // now, or had counted before: then it is not handed out.
    std::sync::atomic::fence(Ordering::SeqCst);
    (BUFFERS_CHANGED.load(Ordering::SeqCst) == changed).then_some(shadow)
}

/// Remembers an answer given while `changed` was the count.
fn remember(address: u64, len: u64, changed: u64, shadow: &Arc<Shadow>) {
    FOUND.with(|f| {
        let mut f = f.borrow_mut();
        if f.is_empty() {
            f.resize_with(FOUND_MOST, || (0, 0, 0, std::sync::Weak::new()));
        }
        f[found_at(address, len)] = (address, len, changed, Arc::downgrade(shadow));
    });
}

fn buffers_read() -> std::sync::RwLockReadGuard<'static, BTreeMap<(u64, usize), Entry>> {
    BUFFERS.read().unwrap_or_else(|e| e.into_inner())
}

/// A title buffer exists at `start` (`len` bytes).
pub(crate) fn register(resource: usize, start: u64, len: u64) {
    register_entry(resource, start, len, false, None);
}

pub(crate) fn register_resource(
    resource: usize,
    start: u64,
    len: u64,
    committed: bool,
    native: Option<Arc<crate::resource::NativeTitleBuffer>>,
) {
    // Native allocation admission explicitly requires CPU/guest identity.
    // Register the actual view, not another entry at the owner's base.
    debug_assert!(native.as_ref().is_none_or(|owner| owner.cpu == owner.mapped));
    register_entry(resource, start, len, committed, native);
}

fn register_entry(
    resource: usize,
    start: u64,
    len: u64,
    committed: bool,
    native: Option<Arc<crate::resource::NativeTitleBuffer>>,
) {
    #[cfg(all(windows, feature = "diagnostics"))]
    let _census = crate::heapcensus::scope(crate::heapcensus::Sub::Shadow);
    let Some(end) = start.checked_add(len) else { return };
    buffers().insert(
        (start, resource),
        Entry {
            end,
            shadow: None,
            committed,
            native,
        },
    );
}

/// Find a unique live resource for an address binding and take one reference
/// before releasing the registry lock. Committed allocations are always
/// eligible; non-owning address resources require an existing section-backed
/// shadow or the opt-in port path. A root address has no declared byte count:
/// identify its owner by containment, rejecting aliases anywhere in the
/// allocation. This does not infer a shader access range.
pub(crate) fn pin_buffer(address: u64, len: Option<u64>) -> Option<BufferKey> {
    if address == 0 || len == Some(0) { return None; }
    let end = address.checked_add(len.unwrap_or(1))?;
    match crate::resource::native_title_lease(address, len.unwrap_or(1)) {
        crate::resource::NativeRange::Owned(owner, _) => {
            // Strong lease outlives free and pins this generation only.
            // Do not use the ordinary cached owner classifier here.
            let map = buffers_read();
            let key = buffer_owner(&map, address, end, len.is_none())?;
            let entry = map.get(&(key.start, key.resource))?;
            if !native_entry_matches(entry, &owner) { return None; }
            return unsafe { crate::object::try_add_live_ref(key.resource as crate::object::This) }.then_some(key);
        }
        crate::resource::NativeRange::Conflict => return None,
        crate::resource::NativeRange::Unknown => {}
    }
    let map = buffers_read();
    let size = len.unwrap_or(0);
    let changed = BUFFERS_CHANGED.load(Ordering::SeqCst);
    let key = FOUND_OWNER.with(|cache| {
        let mut cache = cache.borrow_mut();
        if cache.is_empty() { cache.resize(FOUND_MOST, None); }
        let slot = &mut cache[found_at(address, size)];
        if let Some((a, n, generation, key)) = *slot
            && (a, n, generation) == (address, size, changed)
        {
            return key;
        }
        let key = buffer_owner(&map, address, end, len.is_none());
        *slot = Some((address, size, changed, key));
        key
    })?;
    let entry = map.get(&(key.start, key.resource))?;
    // A newly published native Resource must not be acquired via an older
    // Unknown classification; restart at the caller with a fresh lease.
    if entry.native.is_some() { return None; }
    if entry.committed || section_backed_entry(entry) {
        // The Resource unregisters before its Box storage is freed. The lock
        // prevents that removal; try_add_live_ref cannot resurrect refcount 0.
        return unsafe { crate::object::try_add_live_ref(key.resource as crate::object::This) }.then_some(key);
    }
    drop(map);

    // A first draw may be the first use of an address-backed buffer in the
    // title's 32-bit graphics heap. Materialize only the native section view
    // here: if it cannot be placed, leave the ordinary address lookup and its
    // copy fallback untouched. Do not allocate a second intermediate copy
    // merely to manufacture an owner key.
    let mut map = buffers();
    let entry = map.get_mut(&(key.start, key.resource))?;
    if entry.native.is_some() { return None; }
    let len = entry.end.checked_sub(key.start)?;
    if !entry.committed && entry.shadow.is_none() {
        if !crate::port::wanted(key.start, len) || make_section_shadow(key, entry).is_none() {
            return None;
        }
    }
    if !entry.committed && !section_backed_entry(entry) {
        return None;
    }
    // SAFETY: the write lock still prevents unregister/free of the Resource.
    unsafe { crate::object::try_add_live_ref(key.resource as crate::object::This) }.then_some(key)
}

fn native_entry_matches(entry: &Entry, owner: &Arc<crate::resource::NativeTitleBuffer>) -> bool {
    entry.native.as_ref().is_some_and(|held|
        held.generation == owner.generation && Arc::ptr_eq(held, owner))
}

/// Legacy deferred CPU stores can retain a uniquely registered committed
/// allocation without creating a shadow or materializing a section view.
/// Address-backed aliases are not a proof of the allocation's ownership.
pub(crate) fn pin_committed_buffer(address: u64, len: u64) -> Option<BufferKey> {
    if address == 0 || len == 0 { return None; }
    let end = address.checked_add(len)?;
    let map = buffers_read();
    // The existing owner cache is generation-scoped and includes the exact
    // requested length. Repeated timestamp/value writes should not rescan
    // every preceding registered range.
    let changed = BUFFERS_CHANGED.load(Ordering::SeqCst);
    let key = FOUND_OWNER.with(|cache| {
        let mut cache = cache.borrow_mut();
        if cache.is_empty() { cache.resize(FOUND_MOST, None); }
        let slot = &mut cache[found_at(address, len)];
        if let Some((a, n, generation, key)) = *slot
            && (a, n, generation) == (address, len, changed) {
            return key;
        }
        let key = buffer_owner(&map, address, end, false);
        *slot = Some((address, len, changed, key));
        key
    })?;
    let entry = map.get(&(key.start, key.resource))?;
    if !entry.committed || entry.native.is_some() { return None; }
    // The registry read lock excludes unregister/free during the pin.
    unsafe { crate::object::try_add_live_ref(key.resource as crate::object::This) }.then_some(key)
}

/// Called with the original object's live Resource pointer (not a naked
/// address). The registry lock protects the entry through cloning its owner.
/// A destructor can then release the Resource without losing that identity.
pub(crate) fn native_resource_owner(resource: usize, start: u64, width: Option<u64>) -> Option<Arc<crate::resource::NativeTitleBuffer>> {
    let map = buffers_read();
    let entry = map.get(&(start, resource))?;
    if width.is_some_and(|width| start.checked_add(width) != Some(entry.end)) {
        return None;
    }
    entry.native.clone()
}

fn section_backed_entry(entry: &Entry) -> bool {
    entry.shadow.as_ref().is_some_and(|shadow| shadow.place.as_ref().is_some_and(|place| place.2))
}

/// A port candidate may be selected for materialization, but it is not an
/// owner until its exact section-backed placement exists.
fn buffer_owner_candidate(entry: &Entry, port_candidate: bool) -> bool {
    entry.committed || port_candidate || section_backed_entry(entry)
}

/// Whether a previously pinned identity still has backing that recorded
/// consumers can safely name. A configured address range alone is not it.
fn owned_entry(entry: &Entry) -> bool {
    entry.committed || section_backed_entry(entry)
}

/// Materializes only renderer port 1's exact native section backing. A
/// normal copied shadow is deliberately not created from this owner path.
fn make_section_shadow(key: BufferKey, entry: &mut Entry) -> Option<Arc<Shadow>> {
    if entry.shadow.is_none() {
        let len = entry.end.checked_sub(key.start)?;
        let placed = crate::port::place_for(key.start, len, false)?;
        entry.shadow = Some(Arc::new(Shadow::placed(placed, key.start, len, false)));
    }
    entry.shadow.as_ref().filter(|shadow| shadow.place.as_ref().is_some_and(|place| place.2)
        && shadow.ring_recording_current()).cloned()
}

fn buffer_owner(map: &BTreeMap<(u64, usize), Entry>, address: u64, end: u64, root: bool) -> Option<BufferKey> {
    let mut candidates = map.range(..=(address, usize::MAX))
        .filter(|((start, _), e)| e.end > *start && e.end >= end);
    let (&(start, resource), entry) = candidates.next()?;
    if candidates.next().is_some()
        || !buffer_owner_candidate(entry, crate::port::wanted(start, entry.end.checked_sub(start)?))
    { return None; }
    let (lo, hi) = if root { (start, entry.end) } else { (address, end) };
    // No bounded lookback: a containing/overlapping allocation could begin
    // arbitrarily far before the requested address.
    if map.range(..(hi, 0)).any(|(key, e)| {
        *key != (start, resource) && e.end > key.0 && e.end > lo
    }) { return None; }
    Some(BufferKey { start, resource })
}

/// The title released it; lists that still hold its copy keep it alive.
pub(crate) fn unregister(resource: usize, start: u64) {
    let entry = buffers().remove(&(start, resource));
    // Native backing must not disappear under a pending submission when the
    // title resource is released. Recorded lists and descriptors retain
    // their existing owners; this covers the queued completion watermark.
    if let Some(entry) = entry {
        if let Some(shadow) = entry.shadow
            && (shadow.direct || shadow.place.as_ref().is_some_and(|p| p.2))
        {
            crate::host::retire(shadow);
        }
    }
}

/// The title buffer holding `address`, as (start, length), without making
/// its copy (diagnostics: which buffer a dropped program's root view names).
#[cfg(feature = "diagnostics")]
pub(crate) fn extent(address: u64) -> Option<(u64, u64)> {
    buffers()
        .range(..=(address, usize::MAX))
        .rev()
        .take(64)
        .find(|(_, e)| e.end > address)
        .map(|(k, e)| (k.0, e.end - k.0))
}

fn windows_overlapping<T>(map: &BTreeMap<(u64, u64), T>, at: u64, end: u64) -> impl Iterator<Item = (&(u64, u64), &T)> {
    // A sized ask can span arbitrarily many cells. No fixed lookback can
    // establish that a window beginning earlier does not overlap.
    map.range(..(end, 0)).filter(move |(key, _)| at < end && key.1 != 0 && key.0.saturating_add(key.1) > at)
}

fn buffers_overlapping(map: &mut BTreeMap<(u64, usize), Entry>, at: u64, end: u64) -> impl Iterator<Item = (&(u64, usize), &mut Entry)> {
    map.range_mut(..(end, 0)).filter(move |(key, entry)| at < end && entry.end > key.0 && entry.end > at)
}

/// Title memory `[at, at + len)` is about to show something else or be
/// given up: what is in place there (`crate::inplace`) is taken out of the
/// tables, so that the next ask makes a copy or opens the memory anew, and
/// goes when no list and no slot holds it any more. Returns how many.
pub(crate) fn in_place_let_go(at: u64, len: u64) -> u64 {
    let end = at.saturating_add(len);
    if at == end {
        return 0;
    }
    let mut gone: Vec<Arc<Shadow>> = Vec::new();
    {
        let mut map = LOOSE.write().unwrap_or_else(|e| e.into_inner());
        let keys: Vec<(u64, u64)> = windows_overlapping(&map, at, end)
            .filter(|(_, shadow)| shadow.place.is_some())
            .map(|(key, _)| *key)
            .collect();
        gone.extend(keys.into_iter().filter_map(|key| map.remove(&key)));
    }
    {
        // Unlike a lookup, invalidation must visit every overlapping entry:
        // an older large buffer may lie behind any number of smaller ones.
        let mut map = buffers();
        for (_, entry) in buffers_overlapping(&mut map, at, end) {
            if entry.shadow.as_ref().is_some_and(|s| s.place.is_some()) {
                gone.extend(entry.shadow.take());
            }
        }
    }
    let n = gone.len() as u64;
    for shadow in gone {
        crate::host::retire(shadow);
    }
    n
}

/// A fresh original renderer publication must not inherit old canonical
/// Shadows, even when it reuses the same section/VA and native COM
/// resource. This removes address-cache entries only; lists/descriptors
/// retaining them still own the old immutable stamp and physical buffer.
pub(crate) fn invalidate_ring_placements(section:crate::inplace::RingSection,
    occurrence:crate::port::RingOccurrence) {
    let stale=|shadow:&Shadow|shadow.section.is_some_and(|bytes|
        (section.owns_bytes(bytes) || section.overlaps(shadow.start as usize,
            shadow.start.saturating_add(shadow.len) as usize))
        && shadow.ring_occurrence!=Some(occurrence));
    let mut gone=Vec::new();
    {
        let mut map=LOOSE.write().unwrap_or_else(|e|e.into_inner());
        let keys:Vec<_>=map.iter().filter(|(_,s)|stale(s)).map(|(&key,_)|key).collect();
        gone.extend(keys.into_iter().filter_map(|key|map.remove(&key)));
    }
    {
        // Invalidate the thread-local weak lookup cache as well.
        let mut map=buffers();
        for entry in map.values_mut() {
            if entry.shadow.as_ref().is_some_and(|s|stale(s)) {
                gone.extend(entry.shadow.take());
            }
        }
    }
    for shadow in gone {crate::host::retire(shadow);}
}

/// For the in-place census (`crate::inplace`): the title buffers (start,
/// bytes, false) and the windows outside buffers that have a copy (start,
/// bytes, true).
pub(crate) fn spans() -> Vec<(u64, u64, bool)> {
    let mut spans: Vec<(u64, u64, bool)> = buffers_read().iter().map(|(key, entry)| (key.0, entry.end - key.0, false)).collect();
    let loose = LOOSE.write().unwrap_or_else(|e| e.into_inner());
    spans.extend(loose.keys().map(|&(start, len)| (start, len, true)));
    spans
}

/// The copy of the innermost title buffer holding `[address, address +
/// len)`, made on first use. A `len` of 0 or 1 is an ask without a length
/// (a root view: the caller reads on to the copy's end).
pub(crate) fn find(address: u64, len: u64) -> Option<Arc<Shadow>> {
    lookup(address, len, false)
}

/// Resolve a previously pinned resource without selecting a newer alias
/// at the same address. No fallback to a different allocation on failure.
pub(crate) fn find_bound(key: Option<BufferKey>, address: u64, len: u64, any: bool) -> Option<Arc<Shadow>> {
    let Some(key) = key else {
        return if any { find_any(address, len) } else { find(address, len) };
    };
    let end = address.checked_add(len.max(1))?;
    if address < key.start { return None; }
    let key = (key.start, key.resource);
    {
        let map = buffers_read();
        let entry = map.get(&key)?;
        if entry.end < end
            || !owned_entry(entry)
        { return None; }
        if let Some(shadow) = &entry.shadow {
            return shadow.ring_recording_current().then(||shadow.clone());
        }
    }
    let mut map = buffers();
    let entry = map.get_mut(&key)?;
    if entry.end < end
        || !owned_entry(entry)
    { return None; }
    make_buffer_shadow(key, entry)
}

/// As [`find`], for an ask that is done with the copy when its list has
/// run (a draw's vertex and index buffers, indirect arguments): outside
/// buffer objects it takes a window that is there already and holds the
/// range ([`holder`]), and makes one of its own only if none does.
///
/// [`find`] names a window by the ask alone, which a descriptor slot needs
/// (the slot shows the window its view found when it was made, and the
/// pass that brings it up to date must find the same one). A draw needs no
/// such thing: it binds the copy it found and brings that copy up to date.
/// Named by the ask alone, every draw's range was a window of its own
/// wherever the windows are cut finer than 4 MiB: draws that bind
/// different ranges of the same memory then each copied their range, and
/// windows nothing asked for again for ten seconds were let go and made
/// (and copied) anew. Run 71, on a 256 KiB grid: 350 MB copied per frame
/// against 120 MB, 7,087 write-watch askings against 2,600, and 5,263
/// windows (4.5 GB) let go in two minutes against 393 in a whole run.
pub(crate) fn find_any(address: u64, len: u64) -> Option<Arc<Shadow>> {
    // With whole windows (the default) there is one window to a cell and
    // nothing to choose: exactly `find`.
    if !fine() {
        return find(address, len);
    }
    lookup(address, len, true)
}

/// The copy [`find`] gives for a range inside a title buffer, if it was made.
pub(crate) fn peek(address: u64, len: u64) -> Option<Arc<Shadow>> {
    let end = address.checked_add(len.max(1))?;
    let lease = crate::resource::native_title_lease(address, len);
    let map = buffers_read();
    match lease {
        crate::resource::NativeRange::Owned(owner, _) => map.range(..=(address, usize::MAX)).rev()
            .find(|(_, e)| e.end >= end && native_entry_matches(e, &owner))
            .and_then(|(_, e)| e.shadow.clone())
            .filter(|s| s.native_owner_matches(&owner)),
        crate::resource::NativeRange::Conflict => None,
        crate::resource::NativeRange::Unknown => map.range(..=(address, usize::MAX)).rev().take(64)
            .find(|(_, e)| e.end >= end && e.native.is_none()).and_then(|(_, e)| e.shadow.clone())
            .filter(|s|s.ring_recording_current()),
    }
}

/// An already opened section-backed buffer belonging to the explicit live
/// resource of a copy command. Do not substitute an overlapping allocation,
/// open a new heap, or extend the copy to the rounded host allocation.
pub(crate) fn peek_section_source(resource: usize, start: u64, address: u64, len: u64) -> Option<Arc<Shadow>> {
    section_source(&buffers_read(), resource, start, address, len)
}

/// Resolve the explicit live resource for an ordered section command.
/// First use may open the canonical section, but never create an ordinary
/// mirror just to discover whether this is a shared resource.
pub(crate) fn ordered_section_resource(resource: usize, start: u64, address: u64, len: u64) -> Option<Arc<Shadow>> {
    if !crate::port::ordering() || resource == 0 || len == 0 || address < start { return None; }
    let end = address.checked_add(len)?;
    let mut map = buffers();
    let entry = map.get_mut(&(start, resource))?;
    if end > entry.end || entry.native.is_some() { return None; }
    make_section_shadow(BufferKey { start, resource }, entry).filter(|s| s.ordered_section())
}

/// Resolve a live explicit copy resource, not whichever address alias
/// happens to be first in the registry. Native allocations need no
/// separate host copy and can be materialized here before their first use.
pub(crate) fn explicit_copy_shadow(resource: usize, start: u64, address: u64, len: u64, native_only: bool) -> Option<Arc<Shadow>> {
    let end = address.checked_add(len)?;
    if resource == 0 || len == 0 || address < start { return None; }
    let key = (start, resource);
    {
        let map = buffers_read();
        let entry = map.get(&key)?;
        if end > entry.end || native_only && entry.native.is_none() { return None; }
        if let Some(shadow) = &entry.shadow {
            return shadow.ring_recording_current().then(||shadow.clone());
        }
    }
    let mut map = buffers();
    let entry = map.get_mut(&key)?;
    if end > entry.end || native_only && entry.native.is_none() { return None; }
    make_buffer_shadow(key, entry)
}

/// Take the exact Resource reference for an already resolved copy endpoint.
/// The ordinary mirror's CPU address is only stable if the Resource owns
/// its allocation. Shared section shadows hold their physical backing,
/// but also pin the live resource to avoid object/descriptor identity reuse.
pub(crate) fn pin_copy_endpoint(resource: usize, start: u64, address: u64, len: u64, shadow: &Arc<Shadow>) -> bool {
    if resource == 0 || len == 0 || address < start { return false; }
    let Some(end) = address.checked_add(len) else { return false; };
    let map = buffers_read();
    let Some(entry) = map.get(&(start, resource)) else { return false; };
    entry.end >= end && owned_entry(entry)
        && shadow.ring_recording_current()
        && entry.shadow.as_ref().is_some_and(|held| Arc::ptr_eq(held, shadow))
        && unsafe { crate::object::try_add_live_ref(resource as crate::object::This) }
}

/// A descriptor can race final release of its original buffer object.
/// Resolve extent from the registered identity, without dereferencing
/// an address record that may no longer describe a live Resource.
pub(crate) fn registered_buffer_extent(resource: usize) -> Option<(u64, u64)> {
    if resource == 0 { return None; }
    let map = buffers_read();
    let mut matches = map.iter().filter(|((_, r), _)| *r == resource);
    let (&(start, _), entry) = matches.next()?;
    if matches.next().is_some() { return None; }
    Some((start, entry.end.checked_sub(start)?))
}

/// A recorded BufferKey already names the exact registry entry. No
/// linear resource search, ambiguous alias selection or new mirror.
pub(crate) fn bound_buffer_extent(key: BufferKey) -> Option<u64> {
    let map=buffers_read();
    let entry=map.get(&(key.start,key.resource))?;
    owned_entry(entry).then_some(())?;
    entry.end.checked_sub(key.start)
}

/// The caller retains the title Resource. Check its current backing
/// without creating another Shadow or churning a Resource reference.
pub(crate) fn bound_shadow_current(key:BufferKey,width:u64,shadow:&Arc<Shadow>)->bool {
    let map=buffers_read();
    map.get(&(key.start,key.resource)).is_some_and(|entry|
        key.start.checked_add(width)==Some(entry.end) && owned_entry(entry)
            && entry.shadow.as_ref().is_some_and(|current|Arc::ptr_eq(current,shadow))
            && shadow.ring_recording_current())
}

fn section_source(map: &BTreeMap<(u64, usize), Entry>, resource: usize, start: u64, address: u64, len: u64) -> Option<Arc<Shadow>> {
    if resource == 0 || len == 0 || address < start { return None; }
    let end = address.checked_add(len)?;
    let entry = map.get(&(start, resource))?;
    let shadow = entry.shadow.as_ref()?;
    if entry.end < end || shadow.start != start || shadow.len != entry.end.checked_sub(start)? ||
        !shadow.place.as_ref().is_some_and(|p| p.2) || !shadow.ring_recording_current() {
        return None;
    }
    Some(shadow.clone())
}

fn lookup(address: u64, len: u64, any: bool) -> Option<Arc<Shadow>> {
    let end = address.checked_add(len.max(1))?;
    match crate::resource::native_title_lease(address, len) {
        crate::resource::NativeRange::Owned(owner, _) => {
            // The lease was linearized before free. Even if the allocation
            // has since been retired, only this exact owner may be selected.
            // No ordinary loose window or stale quick-cache answer is legal.
            let mut map = buffers();
            let key = map.range(..=(address, usize::MAX)).rev()
                .find(|(_, e)| e.end >= end && native_entry_matches(e, &owner))
                .map(|(&key, _)| key)?;
            let entry = map.get_mut(&key)?;
            let shadow = make_buffer_shadow(key, entry)?;
            return shadow.native_owner_matches(&owner).then_some(shadow);
        }
        crate::resource::NativeRange::Conflict => return None,
        crate::resource::NativeRange::Unknown => {}
    }
    let quick = quick_find();
    if quick && let Some(shadow) = found(address, len) {
        return (!shadow.direct_title() && shadow.ring_recording_current()).then_some(shadow);
    }
    {
        let map = buffers_read();
        match map.range(..=(address, usize::MAX)).rev().take(64).find(|(_, e)| e.end >= end) {
            // The copy is made already (nearly always).
            Some((_, Entry { native: Some(_), .. })) => return None,
            Some((_, Entry { shadow: Some(shadow), .. })) => {
                if !shadow.ring_recording_current() {return None;}
                if quick {
                    // (Nobody changes the map while this lock is held.)
                    remember(address, len, BUFFERS_CHANGED.load(Ordering::SeqCst), shadow);
                }
                return Some(shadow.clone());
            }
            Some(_) => {}
            None => {
                drop(map);
                return loose(address, end, len <= 1, any);
            }
        }
    }
    let mut map = buffers();
    let key = map
        .range(..=(address, usize::MAX))
        .rev()
        .take(64)
        .find(|(_, e)| e.end >= end)
        .map(|(k, _)| *k);
    let Some(key) = key else {
        drop(map);
        return loose(address, end, len <= 1, any);
    };
    let entry = map.get_mut(&key)?;
    if entry.native.is_some() { return None; }
    make_buffer_shadow(key, entry)
}

fn make_buffer_shadow(key: (u64, usize), entry: &mut Entry) -> Option<Arc<Shadow>> {
    if entry.shadow.as_ref().is_some_and(|s|!s.ring_recording_current()) {return None;}
    if entry.shadow.is_none() {
        let len = entry.end - key.0;
        if let Some(native) = entry.native.clone() {
            entry.shadow = Some(Arc::new(Shadow::native(native, key.0, len)));
            return entry.shadow.clone();
        }
        // Rounded up so that views ending in the buffer's last 256 bytes fit.
        // Shaders write some buffers (unordered access), so not upload memory.
        let size = len.next_multiple_of(1 << 16);
        // In place, if asked for and the memory can be opened
        // (`crate::inplace::place_for`): the buffer is the title's own
        // memory. Not the big ones `cards` puts in the card's memory: those
        // are read too often to stay in the PC's.
        let big = cards() && (size >= card_limits().0 || card_all());
        // Renderer port 1 (`crate::port`, `VICTORY_PORT_CONSTANTS=1`): the
        // title's 32-bit graphics heap in place, big or not.
        if let Some(placed) = crate::port::place_for(key.0, len, false) {
            entry.shadow = Some(Arc::new(Shadow::placed(placed, key.0, len, false)));
            return entry.shadow.clone();
        }
        if !big && let Some(placed) = crate::inplace::place_for(key.0, len, false) {
            entry.shadow = Some(Arc::new(Shadow::placed(placed, key.0, len, false)));
            return entry.shadow.clone();
        }
        // Write-combined memory with `VICTORY_WC_BAR`: one buffer in the card's
        // memory that the CPU maps, no CPU's side, nothing sent, and what
        // shaders write stays there ([`wc_bar`]).
        if wc_bar()
            && is_write_combined(key.0, len)
            && let Some((buffer, data)) = wc_mapped_for(size)
        {
            crate::host::name(&buffer, || {
                format!("title buffer {:#x}+{len:#x} mapped on the card", key.0)
            });
            tracing::info!(
                start = format_args!("{:#x}", key.0),
                len,
                "a write-combined buffer's host copy is in card memory the CPU maps"
            );
            // SAFETY: a live buffer.
            let gpu = unsafe { buffer.GetGPUVirtualAddress() };
            let mut shadow = Shadow::new(buffer, data, gpu, key.0, len);
            shadow.mapped = true;
            *shadow.wc.get_mut() = 2;
            entry.shadow = Some(Arc::new(shadow));
            return entry.shadow.clone();
        }
        if let Some(shadow) = private_card_shadow(key.0, len, size, false) {
            entry.shadow = Some(shadow);
            return entry.shadow.clone();
        }
        let (buffer, data) = host()?.title_shared_buffer(size)?;
        crate::host::name(&buffer, || format!("title buffer {:#x}+{len:#x}", key.0));
        // A big one, with `cards`: shaders get a buffer in the card's own
        // memory, and the one just made is the CPU's side.
        let (buffer, card) = match card_for(size) {
            Some(on_card) => {
                crate::host::name(&on_card, || format!("title buffer {:#x}+{len:#x} on the card", key.0));
                tracing::info!(
                    start = format_args!("{:#x}", key.0),
                    len,
                    "a buffer's host copy is in the card's memory"
                );
                let card = Card {
                    staging: CardCpu::Mapped(buffer),
                    before: Mutex::default(),
                    dirty: Mutex::default(),
                    sent: Mutex::default(),
                touched: Default::default(),
                me: std::sync::OnceLock::new(),
                    size,
                };
                (on_card, Some(card))
            }
            None => (buffer, None),
        };
        // SAFETY: a live buffer.
        let gpu = unsafe { buffer.GetGPUVirtualAddress() };
        if len >= 16 << 20 {
            tracing::info!(
                start = format_args!("{:#x}", key.0),
                len,
                "large buffer copied to the host"
            );
        } else {
            tracing::debug!(
                start = format_args!("{:#x}", key.0),
                len,
                "buffer copied to the host"
            );
        }
        let mut shadow = Shadow::new(buffer, data, gpu, key.0, len);
        shadow.card = card;
        let shadow = Arc::new(shadow);
        if shadow.card.is_some() {
            carded(&shadow);
        }
        entry.shadow = Some(shadow);
    }
    entry.shadow.clone()
}

/// Titles also use memory outside any buffer object as GPU memory (
/// the title's interface vertices, from its own allocator). Such memory
/// gets copies of the aligned windows it touches.
/// A window nothing names any more is let go ([`let_go_idle`]).
/// shortcut: a window is 4 MiB however little of it is read (the memory
/// line says how much was ever asked for, and how much was ever copied);
/// [`window`] cuts the windows of asks that give a length on a finer grid.
const WINDOW: u64 = 4 << 20;

/// The grid the windows of asks with a length are cut on, in bytes: 4 MiB
/// unless `VICTORY_WINDOW_KB` names a smaller power of two (64 at least).
/// A window is the PC's memory, all of it, however little of it is read:
/// 803 windows held 3.3 GB in run 60's gameplay, and all that was ever
/// asked for in them lay within 1.6 GB. On a grid of 1 MiB or 256 KiB a
/// window ends nearer to what is read. An ask without a length keeps the
/// 4 MiB grid whatever is set: a root view reads from its address to its
/// window's end, and mesh streams bound that way reach megabytes.
/// shortcut: the default stays 4 MiB until a run with the memory line's
/// window counts has shown what the finer grids give; the same memory
/// asked for with different ranges then lies in more than one window.
fn window() -> u64 {
    static GRID: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *GRID.get_or_init(|| {
        let kb = std::env::var("VICTORY_WINDOW_KB").ok().and_then(|v| v.trim().parse::<u64>().ok());
        grid(kb)
    })
}

/// The window grid in bytes for a setting in KiB: a power of two from
/// 64 KiB to 4 MiB, 4 MiB for anything else.
fn grid(kb: Option<u64>) -> u64 {
    match kb {
        Some(kb) if kb.is_power_of_two() && (64..=4096).contains(&kb) => kb << 10,
        _ => WINDOW,
    }
}

/// The window (start, bytes) of title memory for an ask of `[address,
/// end)` on a grid of `grid` bytes.
fn window_of(address: u64, end: u64, grid: u64) -> (u64, u64) {
    let start = address & !(grid - 1);
    (start, end.next_multiple_of(grid) - start)
}

/// Whether the window of an ask without a length begins at the ask instead
/// of at the 4 MiB line below it. Such an ask (a root view) reads from its
/// address to the end of its 4 MiB cell; what lies below the lowest
/// address ever asked for in the cell is memory the host zeroed and nothing
/// reads (513 of run 65's 782 windows were asked for that way, 2,052 MB;
/// of all windows' 3,236 MB, 1,988 MB were ever copied). With this on, the
/// window is the cell's tail from the ask's step on ([`TAIL_STEP`]); an ask
/// lower in the cell later makes a longer tail, which every ask from then
/// on takes, and the shorter one goes when nothing holds it any more.
/// shortcut: off unless `VICTORY_WINDOW_TAILS=1`. A longer tail is another
/// host buffer than the shorter one: what was bound to the shorter stays
/// right only because every list brings up to date the copy it bound
/// (`draw.rs` keeps a root view's copy with its slot). It pays only
/// together with `VICTORY_WINDOW_KB` below 4096: on the 4 MiB grid an ask
/// with a length in the same cell makes the whole cell's window, and the
/// tail is that.
fn tails() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WINDOW_TAILS").is_some_and(|v| v == "1"))
}

/// Tails begin on multiples of this. A longer tail is a new host buffer,
/// filled from title memory from its first byte to its last: begun on the
/// 64 KiB page of each ask, a cell whose asks came from the top down made
/// up to 63 of them, one after the other (part of run 71's copies). On
/// this step it is 15 at most, and a tail holds up to 192 KiB it did not
/// need.
const TAIL_STEP: u64 = 256 << 10;

/// The window (start, bytes) a tail ask at `address` makes: from the ask's
/// step ([`TAIL_STEP`]) to the end of its 4 MiB cell.
fn tail_of(address: u64, end: u64) -> (u64, u64) {
    let (cell, len) = window_of(address, end, WINDOW);
    let start = address & !(TAIL_STEP - 1);
    (start, cell + len - start)
}

/// Of `windows` (start, bytes), the one an ask of `[address, end)` that
/// may take any window takes ([`find_any`]): the longest that holds the
/// whole range.
fn holder(windows: impl Iterator<Item = (u64, u64)>, address: u64, end: u64) -> Option<(u64, u64)> {
    windows
        .filter(|&(start, bytes)| start <= address && start + bytes >= end)
        .max_by_key(|&(start, bytes)| (bytes, std::cmp::Reverse(start)))
}

/// Whether windows may be smaller than their 4 MiB cell (a finer grid, or
/// tails): only then is there more than one window to choose from.
fn fine() -> bool {
    tails() || window() < WINDOW
}

/// For the memory line: the bytes of title memory the windows alive lie
/// over (each byte once), beside the windows' own bytes in
/// [`memory`]: the difference is memory that is in more than one window,
/// which is copied once for each.
#[cfg(feature = "diagnostics")]
pub(crate) fn window_cover() -> u64 {
    let loose = LOOSE.write().unwrap_or_else(|e| e.into_inner());
    cover(loose.keys().copied())
}

/// The bytes `windows` (start, bytes; in order of start) lie over, each
/// byte once.
#[cfg_attr(not(any(test, feature = "diagnostics")), allow(dead_code))]
fn cover(windows: impl Iterator<Item = (u64, u64)>) -> u64 {
    let (mut covered, mut reached) = (0, 0);
    for (start, bytes) in windows {
        let end = start + bytes;
        if end > reached {
            covered += end - start.max(reached);
            reached = end;
        }
    }
    covered
}

/// Of `windows` (start, bytes; in order), the longest tail a tail ask at
/// `address` can take: the first that begins in the ask's cell at or below
/// the ask's page and ends where the cell ends.
fn longest_tail(windows: impl Iterator<Item = (u64, u64)>, address: u64, end: u64) -> Option<(u64, u64)> {
    let (cell, len) = window_of(address, end, WINDOW);
    let step = address & !(TAIL_STEP - 1);
    windows
        .filter(|&(start, bytes)| start >= cell && start <= step && start + bytes == cell + len)
        .min()
}

/// Whether `[address, address + len)` lies in one title buffer.
pub(crate) fn in_buffer(address: u64, len: u64) -> Option<(u64, u64)> {
    let end = address.checked_add(len)?;
    let map = buffers_read();
    let found = map.range(..=(address, usize::MAX)).rev().take(64).find(|(_, e)| e.end >= end);
    found.map(|(k, e)| (k.0, e.end - k.0))
}

/// Whether a title buffer of at most `most` bytes lies in `[address, address
/// + len)`, all of it or in part.
pub(crate) fn small_buffer_in(address: u64, len: u64, most: u64) -> bool {
    let map = buffers_read();
    map.range((address.saturating_sub(most), 0)..(address + len, 0))
        .any(|(key, entry)| entry.end > address && entry.end - key.0 <= most)
}

/// A copy of the memory `[start, start + len)` (an arena of
/// [`crate::memory`]'s, its directory, title memory around a small buffer)
/// for the programs that find memory by address, on the card: the structures
/// rays are traced through, read with every step of every ray.
///
/// What shaders write there by address is not brought back, so the copy is
/// the only place that has it. The CPU's side holds the bytes as they were
/// last taken, and only dwords that changed since go up.
pub(crate) fn by_address(start: u64, len: u64) -> Option<Arc<Shadow>> {
    // The by-address arena path creates a new independent host copy, not
    // a view of the exact native owner. It has no native UAV state contract.
    if !matches!(crate::resource::native_title_lease(start, len), crate::resource::NativeRange::Unknown) {
        return None;
    }
    let host = host()?;
    if !cards() || !host.card_ready() {
        return None;
    }
    // At most so much on the card's own memory (4 GiB unless
    // `VICTORY_MEMORY_CARD_MB` says otherwise), and while it has room; past
    // that the side shaders see is in the PC's memory.
    static MOST: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    static USED: AtomicU64 = AtomicU64::new(0);
    let most = *MOST.get_or_init(|| {
        let mb = std::env::var("VICTORY_MEMORY_CARD_MB").ok().and_then(|v| v.trim().parse::<u64>().ok());
        mb.unwrap_or(4096) << 20
    });
    let room = host.video_memory().is_none_or(|[budget, used, ..]| used + len < budget / 100 * 97);
    let (staging, data) = host.window_shared_buffer(len)?;
    let on_card = if room && USED.fetch_add(len, Ordering::Relaxed) + len <= most {
        host.uav_buffer(len)
    } else {
        None
    };
    let buffer = match on_card {
        Some(buffer) => buffer,
        None => host.window_shared_buffer(len)?.0,
    };
    crate::host::name(&staging, || format!("title memory {start:#x}+{len:#x} by address, the CPU's side"));
    crate::host::name(&buffer, || format!("title memory {start:#x}+{len:#x} by address"));
    // (Counted down with the windows' on the card when it goes.)
    WINDOW_CARD_BYTES.fetch_add(len, Ordering::Relaxed);
    // SAFETY: a live buffer.
    let gpu = unsafe { buffer.GetGPUVirtualAddress() };
    let mut shadow = Shadow::new(buffer, data, gpu, start, len);
    shadow.window = true;
    shadow.changes_only.store(true, Ordering::Relaxed);
    shadow.card = Some(Card {
        staging: CardCpu::Mapped(staging),
        before: Mutex::default(),
        dirty: Mutex::default(),
        sent: Mutex::default(),
        touched: Default::default(),
        me: std::sync::OnceLock::new(),
        size: len,
    });
    let shadow = Arc::new(shadow);
    carded(&shadow);
    Some(shadow)
}

/// Copies of title memory outside buffers, by (start, length).
static LOOSE: std::sync::RwLock<BTreeMap<(u64, u64), Arc<Shadow>>> = std::sync::RwLock::new(BTreeMap::new());

fn loose(address: u64, end: u64, unsized_ask: bool, any: bool) -> Option<Arc<Shadow>> {
    let (cell, _) = window_of(address, end, WINDOW);
    let named = window_of(address, end, if unsized_ask { WINDOW } else { window() });
    // Under the lock, with the handing out: see `let_go_idle`.
    let note = |shadow: &Shadow| {
        // (Read first: the lines are shared by all recording threads.)
        let now = crate::host::moment();
        if shadow.used.load(Ordering::Relaxed) != now {
            shadow.used.store(now, Ordering::Relaxed);
        }
        if shadow.asked[0].load(Ordering::Relaxed) > address {
            shadow.asked[0].fetch_min(address, Ordering::Relaxed);
        }
        if shadow.asked[1].load(Ordering::Relaxed) < end {
            shadow.asked[1].fetch_max(end, Ordering::Relaxed);
        }
        if unsized_ask {
            shadow.unsized_asks.fetch_add(1, Ordering::Relaxed);
        }
    };
    // The window is there already (nearly always): readers share the lock.
    if !(unsized_ask && tails()) && !(any && fine() && !unsized_ask) {
        let map = LOOSE.read().unwrap_or_else(|e| e.into_inner());
        if let Some(shadow) = map.get(&named) {
            if !shadow.ring_recording_current() {return None;}
            note(shadow);
            return Some(shadow.clone());
        }
    }
    let mut map = LOOSE.write().unwrap_or_else(|e| e.into_inner());
    let (start, len) = if unsized_ask && tails() {
        let there = map.range((cell, 0)..=(address, u64::MAX)).map(|(key, _)| *key);
        longest_tail(there, address, end).unwrap_or_else(|| tail_of(address, end))
    } else if any && fine() && !unsized_ask {
        // The windows that begin in the ask's cell at or below the ask (one
        // that begins in a cell below and reaches this far is passed over:
        // the ask then makes its own).
        let there = map.range((cell, 0)..=(address, u64::MAX)).map(|(key, _)| *key);
        holder(there, address, end).unwrap_or(named)
    } else {
        named
    };
    if let Some(shadow) = map.get(&(start, len)) {
        if !shadow.ring_recording_current() {return None;}
        note(shadow);
        return Some(shadow.clone());
    }
    // In place, if asked for and the window's memory can be opened: the
    // window is the title's own memory, with nothing to copy.
    if let Some(placed) = crate::port::place_for(start, len, true).or_else(|| crate::inplace::place_for(start, len, true)) {
        let shadow = Arc::new(Shadow::placed(placed, start, len, true));
        note(&shadow);
        map.insert((start, len), shadow.clone());
        return Some(shadow);
    }
    // One buffer in the card's memory, filled by the CPU through the bus.
    if let Some((buffer, data)) = window_mapped_for(len) {
        crate::host::name(&buffer, || format!("title memory {start:#x}+{len:#x} mapped on the card"));
        // SAFETY: a live buffer.
        let gpu = unsafe { buffer.GetGPUVirtualAddress() };
        let mut shadow = Shadow::new(buffer, data, gpu, start, len);
        shadow.window = true;
        shadow.mapped = true;
        let shadow = Arc::new(shadow);
        note(&shadow);
        map.insert((start, len), shadow.clone());
        return Some(shadow);
    }
    if let Some(shadow) = private_card_shadow(start, len, len, true) {
        note(&shadow);
        map.insert((start, len), shadow.clone());
        return Some(shadow);
    }
    let (buffer, data) = host()?.window_shared_buffer(len)?;
    crate::host::name(&buffer, || format!("title memory {start:#x}+{len:#x}"));
    // With room for windows on the card (`window_card_most`): shaders get a
    // buffer there, and the one just made is the CPU's side.
    let (buffer, card) = match window_card_for(len) {
        Some(on_card) => {
            crate::host::name(&on_card, || format!("title memory {start:#x}+{len:#x} on the card"));
            let card = Card {
                staging: CardCpu::Mapped(buffer),
                before: Mutex::default(),
                dirty: Mutex::default(),
                sent: Mutex::default(),
                touched: Default::default(),
                me: std::sync::OnceLock::new(),
                size: len,
            };
            (on_card, Some(card))
        }
        None => (buffer, None),
    };
    // SAFETY: a live buffer.
    let gpu = unsafe { buffer.GetGPUVirtualAddress() };
    tracing::debug!(
        start = format_args!("{start:#x}"),
        len,
        "loose memory copied to the host"
    );
    let mut shadow = Shadow::new(buffer, data, gpu, start, len);
    shadow.window = true;
    shadow.card = card;
    let shadow = Arc::new(shadow);
    if shadow.card.is_some() {
        carded(&shadow);
    }
    note(&shadow);
    map.insert((start, len), shadow.clone());
    Some(shadow)
}

/// Copies of single buffer views' own bytes ([`exact`]), by (start,
/// bytes), each with the asking that last took it; and the askings so far.
#[allow(clippy::type_complexity)]
static EXACT: Mutex<(u64, BTreeMap<(u64, u64), (Arc<Shadow>, u64)>)> = Mutex::new((0, BTreeMap::new()));

/// Since the last frame line: askings for such copies, and copies made.
static EXACT_STATS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// A copy of the title memory `[address, address + len)` that starts at
/// `address` itself: for a buffer view whose bytes do not start on an
/// element of the copy its buffer has (`descriptor/host.rs` `view_home`).
/// A host view counts its first element from its buffer's start; a console
/// view starts at any address, and the title places views at ring
/// positions inside its big GPU heap. Such a view was refused and its slot
/// read zeros ("buffer view not on an element of its host copy", in every
/// run; upstream VIctory 86a5ed6 found its meshlet culling constants and
/// colour-bake parameter blocks among them and gives each a copy of its
/// own bytes, as here).
///
/// The copy is brought up to date and written back like any other (a list
/// refreshes the copy its view's slot shows, `buffer_copy`). Kept by
/// (start, bytes) for as long as a list or a slot holds it; of the others,
/// those not asked for lately go once there are many (ring positions
/// change every frame).
pub(crate) fn exact(address: u64, len: u64) -> Option<Arc<Shadow>> {
    /// Copies kept before the idle ones are looked for, and the askings an
    /// idle one stays for.
    const MANY: usize = 256;
    const LATELY: u64 = 512;
    /// The largest, and no view the title made on purpose: off its dwords.
    const MOST: u64 = 64 << 20;
    if len == 0 || len > MOST || !address.is_multiple_of(4) {
        return None;
    }
    // The ordinary exact-view cache must not manufacture a second backing
    // for a native allocation, even on a cache hit.
    if !matches!(crate::resource::native_title_lease(address, len), crate::resource::NativeRange::Unknown) {
        return None;
    }
    EXACT_STATS[0].fetch_add(1, Ordering::Relaxed);
    let mut guard = EXACT.lock().unwrap_or_else(|e| e.into_inner());
    let (tick, map) = &mut *guard;
    *tick += 1;
    let now = *tick;
    if let Some((shadow, used)) = map.get_mut(&(address, len)) {
        *used = now;
        shadow.used.store(crate::host::moment(), Ordering::Relaxed);
        return Some(shadow.clone());
    }
    if map.len() >= MANY {
        // Held by the map alone (no list), its buffer by the copy alone (no
        // slot shows it), and not asked for lately.
        map.retain(|_, (shadow, used)| {
            Arc::strong_count(shadow) > 1 || crate::host::references(&shadow.buffer) > 1 || *used + LATELY > now
        });
    }
    let (buffer, data) = host()?.window_shared_buffer(len.next_multiple_of(256))?;
    crate::host::name(&buffer, || format!("title view {address:#x}+{len:#x}"));
    // SAFETY: a live buffer.
    let gpu = unsafe { buffer.GetGPUVirtualAddress() };
    let shadow = Arc::new(Shadow::new(buffer, data, gpu, address, len));
    map.insert((address, len), (shadow.clone(), now));
    EXACT_STATS[1].fetch_add(1, Ordering::Relaxed);
    OWN_MADE.fetch_add(1, Ordering::Relaxed);
    Some(shadow)
}

/// Copies of single views' bytes made since the start.
pub(crate) static OWN_MADE: AtomicU64 = AtomicU64::new(0);

/// With the frame line: the buffer views that got a copy of their own
/// bytes ([`exact`]), per frame over `frames`, and the copies kept now.
/// Nothing while there are none.
pub(crate) fn exact_line(frames: f64) {
    let [asked, made] = [0, 1].map(|i| EXACT_STATS[i].swap(0, Ordering::Relaxed));
    if asked == 0 {
        return;
    }
    let kept = EXACT.lock().unwrap_or_else(|e| e.into_inner()).1.len();
    tracing::info!(
        "buffer views off their copy's elements (they were refused and read zeros; VICTORY_VIEW_BYTES=0 refuses them again): \
         {:.1} asked for per frame, {:.1} copies of their own bytes made per frame, {kept} kept",
        asked as f64 / frames,
        made as f64 / frames
    );
}

#[cfg(test)]
mod write_combined_tests {
    use super::{is_write_combined, title_memory_write_combined, write_combined_freed};

    /// A copy counts as write-combined only inside one such region, and not
    /// after the region is let go (part of it or the whole allocation).
    #[test]
    fn write_combined_regions() {
        // Addresses of their own: other tests share the registry.
        let base = 0x7f00_0000_0000usize;
        title_memory_write_combined(base, 0x100_0000);
        assert!(is_write_combined(base as u64, 0x1000));
        assert!(is_write_combined(base as u64 + 0xff_f000, 0x1000));
        assert!(
            !is_write_combined(base as u64 + 0xff_f000, 0x2000),
            "past its end"
        );
        assert!(
            !is_write_combined(base as u64 - 0x1000, 0x2000),
            "before its start"
        );
        write_combined_freed(base + 0x10_0000, 0x1000);
        assert!(
            !is_write_combined(base as u64, 0x1000),
            "part of it decommitted"
        );
        let other = base + 0x1000_0000;
        title_memory_write_combined(other, 0x10_0000);
        write_combined_freed(other, 0);
        assert!(
            !is_write_combined(other as u64, 0x1000),
            "the allocation released"
        );
    }
}

#[cfg(test)]
mod native_window_test;

#[cfg(test)]
mod window_tests {
    use super::{
        WINDOW, cover, default_card_limits_mb, grid, holder, longest_tail, resolve_card_limits,
        tail_of, window_of,
    };

    #[test]
    fn card_limits_scale_with_local_vram_budget() {
        const GIB: u64 = 1 << 30;
        const MIB: u64 = 1 << 20;

        // Unknown (WARP / query failure): the old baseline. <= 12 GiB: 18% of
        // the budget, 512 to 2048 MiB.
        assert_eq!(default_card_limits_mb(None), (16, 512));
        assert_eq!(default_card_limits_mb(Some(2 * GIB)), (16, 512));
        assert_eq!(default_card_limits_mb(Some(8 * GIB)), (16, 1474));
        assert_eq!(default_card_limits_mb(Some(11229 * MIB)), (16, 2021));
        assert_eq!(default_card_limits_mb(Some(12 * GIB)), (16, 2048));

        // 16 GB tier (> 12 GiB, < 20 GiB), including WDDM budgets around 13.5–15 GiB.
        assert_eq!(default_card_limits_mb(Some(13 * GIB)), (4, 2048));
        assert_eq!(default_card_limits_mb(Some(14 * GIB)), (4, 2048));
        assert_eq!(default_card_limits_mb(Some(15 * GIB)), (4, 2048));
        assert_eq!(default_card_limits_mb(Some(16 * GIB)), (4, 2048));

        // 24–32+ GB tier (>= 20 GiB): 1 MiB min, 25% of budget capped at 8192 MiB.
        assert_eq!(default_card_limits_mb(Some(20 * GIB)), (1, 5120));
        assert_eq!(default_card_limits_mb(Some(24 * GIB)), (1, 6144));
        assert_eq!(default_card_limits_mb(Some(32 * GIB)), (1, 8192));
        assert_eq!(default_card_limits_mb(Some(48 * GIB)), (1, 8192));

        // Explicit env overrides always win, clamp min to >= 1 MiB, and saturate on overflow.
        assert_eq!(resolve_card_limits(Some(32 * GIB), Some(8), Some(4096)), (8 * MIB, 4096 * MIB));
        assert_eq!(resolve_card_limits(Some(12 * GIB), Some(0), Some(1024)), (MIB, 1024 * MIB));
        assert_eq!(resolve_card_limits(None, Some(u64::MAX), Some(u64::MAX)), (u64::MAX, u64::MAX));
        assert_eq!(resolve_card_limits(None, None, None), (16 * MIB, 512 * MIB));
    }

    #[test]
    fn window_room_follows_the_budget() {
        const GIB: u64 = 1 << 30;
        assert_eq!(super::default_window_card_mb(None), 0);
        assert_eq!(super::default_window_card_mb(Some(6 * GIB)), 0);
        assert_eq!(super::default_window_card_mb(Some(8 * GIB)), 737);
        assert_eq!(super::default_window_card_mb(Some(11229 << 20)), 1010);
        assert_eq!(super::default_window_card_mb(Some(24 * GIB)), 1024);
    }

    /// An ask that may take any window takes the longest that holds all of
    /// it, and none that holds only a part.
    #[test]
    fn an_ask_takes_the_longest_window_that_holds_it() {
        let cell = 0xd_1200_0000u64;
        let (ask, end) = (cell + 0x9_0000, cell + 0xb_0000);
        assert_eq!(holder([].into_iter(), ask, end), None);
        let there = [
            (cell, 0x4_0000),            // ends below the ask
            (cell + 0x8_0000, 0x2_0000), // holds its first half only
            (cell + 0x8_0000, 0x4_0000), // holds it
            (cell + 0x4_0000, 0x10_0000), // holds it, longer
            (cell + 0xa_0000, 0x40_0000), // begins above it
        ];
        assert_eq!(holder(there.into_iter(), ask, end), Some((cell + 0x4_0000, 0x10_0000)));
        // Of two as long, the one that begins lower.
        let two = [(cell + 0x8_0000, 0x8_0000), (cell + 0x4_0000, 0x8_0000)];
        assert_eq!(holder(two.into_iter(), ask, end), Some((cell + 0x4_0000, 0x8_0000)));
    }

    /// What windows lie over counts each byte once.
    #[test]
    fn overlapping_windows_cover_their_memory_once() {
        assert_eq!(cover([].into_iter()), 0);
        let apart = [(0x10_0000u64, 0x4_0000u64), (0x20_0000, 0x4_0000)];
        assert_eq!(cover(apart.into_iter()), 0x8_0000);
        // One inside another, one overlapping its end, one touching.
        let over = [
            (0x10_0000u64, 0x10_0000u64),
            (0x14_0000, 0x4_0000),
            (0x1c_0000, 0x8_0000),
            (0x24_0000, 0x4_0000),
        ];
        assert_eq!(cover(over.into_iter()), 0x18_0000);
    }

    /// A tail runs from the ask's page to the end of its 4 MiB cell, and an
    /// ask takes the longest tail there is that holds it.
    #[test]
    fn tails_run_to_the_cells_end_and_the_longest_is_taken() {
        let cell = 0xd_1200_0000u64;
        let ask = cell + 0x12_3456;
        assert_eq!(tail_of(ask, ask + 1), (cell + 0x10_0000, WINDOW - 0x10_0000));
        // The cell's first page: the whole cell, the window there always was.
        assert_eq!(tail_of(cell + 0xffff, cell + 0x1_0000), (cell, WINDOW));
        let end = cell + WINDOW;
        let tail = |from: u64| (cell + from, WINDOW - from);
        // Nothing there, or only tails that begin above the ask.
        assert_eq!(longest_tail([].into_iter(), ask, ask + 1), None);
        assert_eq!(longest_tail([tail(0x20_0000)].into_iter(), ask, ask + 1), None);
        // The longest of those that hold the ask; windows that do not reach
        // the cell's end (cut on a finer grid for asks with a length) and
        // windows of other cells are not tails.
        let there = [
            (cell - WINDOW, WINDOW),
            (cell, 0x4_0000),
            tail(0x8_0000),
            tail(0x10_0000),
            (cell + 0x10_0000, 0x4_0000),
            tail(0x20_0000),
        ];
        assert_eq!(longest_tail(there.into_iter(), ask, ask + 1), Some(tail(0x8_0000)));
        let (start, bytes) = tail(0x8_0000);
        assert!(start <= ask && start + bytes == end);
        // The whole cell's window is the longest tail of all.
        let with_whole = [(cell, WINDOW), tail(0x8_0000)];
        assert_eq!(longest_tail(with_whole.into_iter(), ask, ask + 1), Some((cell, WINDOW)));
    }

    /// The setting takes powers of two from 64 KiB to 4 MiB; anything else
    /// leaves the grid as it was.
    #[test]
    fn the_grid_is_a_power_of_two_or_the_default() {
        assert_eq!(grid(None), WINDOW);
        assert_eq!(grid(Some(4096)), WINDOW);
        assert_eq!(grid(Some(1024)), 1 << 20);
        assert_eq!(grid(Some(256)), 256 << 10);
        assert_eq!(grid(Some(64)), 64 << 10);
        for bad in [0, 32, 100, 1000, 8192] {
            assert_eq!(grid(Some(bad)), WINDOW, "{bad}");
        }
    }

    /// A window holds its ask and is cut on the grid; on the default grid
    /// it is the window there always was.
    #[test]
    fn windows_hold_their_ask_on_the_grid() {
        let (address, end) = (0xd_1234_5678u64, 0xd_1234_5678u64 + 0x9000);
        assert_eq!(window_of(address, end, WINDOW), (0xd_1200_0000, 4 << 20));
        assert_eq!(window_of(address, end, 1 << 20), (0xd_1230_0000, 1 << 20));
        assert_eq!(window_of(address, end, 256 << 10), (0xd_1234_0000, 256 << 10));
        // An ask across a grid line takes both cells.
        let end = address + 0x4_0000;
        assert_eq!(window_of(address, end, 256 << 10), (0xd_1234_0000, 512 << 10));
        for g in [64u64 << 10, 256 << 10, 1 << 20, WINDOW] {
            let (start, len) = window_of(address, end, g);
            assert!(start <= address && start + len >= end);
            assert!(start % g == 0 && len % g == 0);
        }
    }
}

/// For device-removed reports: the copy of title memory whose host range
/// starts closest below host GPU address `va`, and where `va` is in it.
pub(crate) fn near(va: u64) -> String {
    let mut all: Vec<(u64, u64, u64)> = buffers()
        .values()
        .filter_map(|e| e.shadow.as_deref().map(|s| (s.gpu, s.start, s.len)))
        .collect();
    all.extend(
        LOOSE
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .values()
            .map(|s| (s.gpu, s.start, s.len)),
    );
    let below = all.iter().filter(|c| c.0 <= va).max();
    let above = all.iter().filter(|c| c.0 > va).min();
    let mut text = match below {
        Some(&(gpu, start, len)) => format!(
            "; the nearest title memory copy below it: {start:#x}+{len:#x} at host {gpu:#x}, offset {:#x}",
            va - gpu
        ),
        None => "; no title memory copy below it".into(),
    };
    if let Some(&(gpu, start, len)) = above {
        text.push_str(&format!(
            "; the nearest above: {start:#x}+{len:#x} at host {gpu:#x} ({} copies in all)",
            all.len()
        ));
    }
    text
}
#[cfg(test)]
mod remap_tests {
    use super::*;

    #[test]
    fn section_constant31_exact_section_identity_and_bounds() {
        // Metadata fixture only: never call or release these dummy interfaces.
        let make = |owned, bias, gpu, width| {
            let buffer = unsafe { std::mem::transmute::<usize, ID3D12Resource>(8) };
            let heap = unsafe { std::mem::transmute::<usize, windows::Win32::Graphics::Direct3D12::ID3D12Heap>(8) };
            let mut shadow = Shadow::new(buffer, std::ptr::null_mut(), gpu, 0x10000, 1024);
            shadow.place = Some((heap, bias, owned));
            shadow.width.set(width).unwrap();
            std::mem::ManuallyDrop::new(shadow)
        };
        let native = make(true, 256, 0x20100, 1280);
        assert_eq!(native.section_constant_address(0x10000, 256), Some(0x20100));
        assert_eq!(native.section_constant_address(0x10300, 256), Some(0x20400));
        for (at, len) in [(0x10000, 0), (0x10000, 64), (0x10010, 256),
            (0x0ff00, 256), (0x10300, 512), (0x10400, 256), (0x10000, 65537)] {
            assert_eq!(native.section_constant_address(at, len), None);
        }
        assert_eq!(make(false, 256, 0x20100, 1280).section_constant_address(0x10000, 256), None);
        assert_eq!(make(true, 256, 0x20100, 1024).section_constant_address(0x10300, 256), None);
        assert_eq!(make(true, 256, 0x20110, 1280).section_constant_address(0x10000, 256), None);
        assert_eq!(make(true, 256, u64::MAX - 255, 1280).section_constant_address(0x10000, 256), None);
        assert_eq!(make(true, 256, 0, 1280).section_constant_address(0x10000, 256), None);
    }

    #[test]
    fn native_source25_selects_exact_section_and_bounds() {
        // Authored metadata only: neither fake interface is ever called or
        // released. This exercises the same registry admission as recording.
        let start = 0x10000;
        let make = |section_backed| {
            let buffer = unsafe { std::mem::transmute::<usize, ID3D12Resource>(8) };
            let heap = unsafe { std::mem::transmute::<usize, windows::Win32::Graphics::Direct3D12::ID3D12Heap>(8) };
            let mut shadow = Shadow::new(buffer, std::ptr::null_mut(), 0, start, 1024);
            shadow.place = Some((heap, 128, section_backed));
            let shadow = Arc::new(shadow);
            std::mem::forget(shadow.clone());
            shadow
        };
        let native = make(true);
        let other = make(false);
        let mut map = BTreeMap::from([
            (
                (start, 1),
                Entry {
                    end: start + 1024,
                    shadow: Some(native.clone()),
                    committed: false,
                    native: None,
                },
            ),
            (
                (start, 2),
                Entry {
                    end: start + 1024,
                    shadow: Some(other),
                    committed: false,
                    native: None,
                },
            ),
            (
                (start, 3),
                Entry {
                    end: start + 1024,
                    shadow: None,
                    committed: false,
                    native: None,
                },
            ),
        ]);
        let selected = section_source(&map, 1, start, start + 32, 992).unwrap();
        assert!(Arc::ptr_eq(&selected, &native));
        assert_eq!(selected.offset(start + 32), 160);
        for (resource, base, at, len) in [
            (2, start, start, 1), (3, start, start, 1), (4, start, start, 1),
            (1, start + 1, start + 1, 1), (1, start, start - 1, 1),
            (1, start, start, 0), (1, start, start + 1023, 2),
            (1, start, u64::MAX, 2),
        ] {
            assert!(section_source(&map, resource, base, at, len).is_none());
        }
        // A remap removes the registry's old native owner. Already recorded
        // commands retain that owner, but new commands must not select it.
        map.get_mut(&(start, 1)).unwrap().shadow = None;
        assert!(section_source(&map, 1, start, start, 1).is_none());
        assert!(Arc::ptr_eq(&selected, &native));
    }

    #[test]
    fn native26_address_resource_identity_requires_section_backing_after_port_candidate() {
        let start = 0x20_0000;
        let make = |section_backed| {
            // Metadata-only COM values: this test never calls or releases
            // either fake interface.
            let buffer = unsafe { std::mem::transmute::<usize, ID3D12Resource>(8) };
            let heap = unsafe { std::mem::transmute::<usize, windows::Win32::Graphics::Direct3D12::ID3D12Heap>(8) };
            let mut shadow = Shadow::new(buffer, std::ptr::null_mut(), 0, start, 1024);
            shadow.place = Some((heap, 128, section_backed));
            let shadow = Arc::new(shadow);
            std::mem::forget(shadow.clone());
            shadow
        };
        let section = make(true);
        let private = make(false);
        let committed = Entry { end: start + 0x6000 + 1024, shadow: None, committed: true, native: None };
        let section_entry = Entry { end: start + 1024, shadow: Some(section), committed: false, native: None };
        let private_entry = Entry { end: start + 0x2000 + 1024, shadow: Some(private), committed: false, native: None };
        let address_entry = Entry { end: start + 0x4000 + 1024, shadow: None, committed: false, native: None };

        assert!(owned_entry(&committed));
        assert!(owned_entry(&section_entry));
        assert!(!owned_entry(&private_entry), "private in-place memory is not a section owner");
        assert!(!owned_entry(&address_entry), "an address alone is not ownership");
        assert!(buffer_owner_candidate(&address_entry, true), "the opt-in section placement may materialize an exact owner");
        assert!(buffer_owner_candidate(&private_entry, true), "a port candidate may be selected for placement, not pinned yet");
        assert!(!owned_entry(&private_entry), "an existing private shadow must not be pinned as section backing");

        let map = BTreeMap::from([
            ((start, 1), section_entry),
            ((start + 0x2000, 2), private_entry),
            ((start + 0x4000, 3), address_entry),
            ((start + 0x6000, 4), committed),
        ]);
        assert_eq!(
            buffer_owner(&map, start + 32, start + 48, false),
            Some(BufferKey { start, resource: 1 }),
            "an existing section-backed address resource has an exact stable identity"
        );
        assert!(buffer_owner(&map, start + 0x2000 + 32, start + 0x2000 + 48, false).is_none());
        assert!(buffer_owner(&map, start + 0x4000 + 32, start + 0x4000 + 48, false).is_none());
        assert_eq!(
            buffer_owner(&map, start + 0x6000 + 32, start + 0x6000 + 48, false),
            Some(BufferKey { start: start + 0x6000, resource: 4 })
        );
        let mut aliased = map;
        aliased.insert((start + 40, 9), Entry { end: start + 512, shadow: None, committed: true, native: None });
        assert!(buffer_owner(&aliased, start + 48, start + 64, false).is_none(), "overlapping owners remain ambiguous");
    }

    #[test]
    fn remapping_finds_windows_that_span_more_than_one_cell() {
        let at = 3 * WINDOW;
        let end = at + 64;
        let map = BTreeMap::from([
            ((0, 4 * WINDOW), ()),
            ((WINDOW, 2 * WINDOW), ()), // ends exactly at at
            ((at - 32, 64), ()),
            ((at, 0), ()), // empty
            ((at, 64), ()),
            ((end, 64), ()), // begins exactly at end
        ]);
        let found: Vec<_> = windows_overlapping(&map, at, end).map(|(key, _)| *key).collect();
        assert_eq!(found, vec![(0, 4 * WINDOW), (at - 32, 64), (at, 64)]);
        assert_eq!(windows_overlapping(&map, at, at).count(), 0);
    }

    #[test]
    fn remapping_finds_buffers_behind_more_than_256_other_entries() {
        let mut map = BTreeMap::from([(
            (0, 0),
            Entry {
                end: 1000,
                shadow: None,
                committed: false,
                native: None,
            },
        )]);
        for start in 1..=300u64 {
            map.insert(
                (start, 0),
                Entry {
                    end: start + 1,
                    shadow: None,
                    committed: false,
                    native: None,
                },
            );
        }
        map.insert(
            (399, 0),
            Entry {
                end: 400,
                shadow: None,
                committed: false,
                native: None,
            },
        );
        map.insert(
            (400, 0),
            Entry {
                end: 401,
                shadow: None,
                committed: false,
                native: None,
            },
        );
        map.insert(
            (400, 1),
            Entry {
                end: 400,
                shadow: None,
                committed: false,
                native: None,
            },
        );
        map.insert(
            (401, 0),
            Entry {
                end: 402,
                shadow: None,
                committed: false,
                native: None,
            },
        );
        let mut found: Vec<_> = buffers_overlapping(&mut map, 400, 401).map(|(key, _)| *key).collect();
        found.sort_unstable();
        assert_eq!(found, vec![(0, 0), (400, 0)]);
        assert_eq!(buffers_overlapping(&mut map, 400, 400).count(), 0);
    }

    #[test]
    fn thin_address22_bound_lookup_does_not_switch_to_later_alias() {
        let object = crate::resource::test_buffer(256);
        let data = crate::resource::buffer_bytes(object).unwrap().0;
        let at = data as u64;
        let key = pin_buffer(at + 32, Some(16)).unwrap();
        // These existing authored fixtures have no usable D3D12 interface;
        // only compare Arc identity, never call their fake interface.
        let original = Shadow::unbacked(at, data, 256, false);
        let alias = Shadow::unbacked(at + 16, data, 64, false);
        register(1, at + 16, 64);
        {
            let mut map = buffers();
            map.get_mut(&(at, object as usize)).unwrap().shadow = Some(original.clone());
            map.get_mut(&(at + 16, 1)).unwrap().shadow = Some(alias.clone());
        }
        assert!(pin_buffer(at + 32, Some(16)).is_none(), "cached positive invalidated by alias");
        assert!(Arc::ptr_eq(&find(at + 32, 16).unwrap(), &alias));
        assert!(Arc::ptr_eq(&find_bound(Some(key), at + 32, 16, true).unwrap(), &original));
        assert!(Arc::ptr_eq(&find_bound(Some(key), at + 32, 1, false).unwrap(), &original));
        assert!(find_bound(Some(BufferKey { start: at, resource: 2 }), at + 32, 16, true).is_none());
        assert!(find_bound(Some(key), at + 255, 2, true).is_none());
        unregister(1, at + 16);
        assert_eq!(pin_buffer(at + 32, Some(16)), Some(key), "cached negative invalidated by removal");
        assert_eq!(crate::resource::resource_release(object), 2);
        assert_eq!(crate::resource::resource_release(object), 1);
        assert_eq!(crate::resource::resource_release(object), 0);
        assert!(pin_buffer(at + 32, Some(16)).is_none());
        // The same numeric key/address reused for a non-resource window
        // must not hit a stale classification or dereference the old Box.
        register(object as usize, at, 256);
        assert!(pin_buffer(at + 32, Some(16)).is_none());
        unregister(object as usize, at);
    }
}
