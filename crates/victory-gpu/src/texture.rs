//! Texture contents the title writes itself (decision 0007, "Texture
//! memory"): streamed pages, layout-library copies, movie frames, glyph
//! atlases. Such a texture lives in console memory in its tiled layout;
//! before a submission samples its host copy, the memory is detiled into a
//! staging buffer when its content changed, and the staging buffer is
//! copied into the host texture.
//!
//! "Changed" means a page of the memory was written since the last detiling
//! ([`crate::watch`]), in write-watched memory; in physical-page views,
//! which cannot be watched, a content hash of the whole memory at every
//! submission that samples it.
//!
//! shortcut: a change detiles the whole texture, not the pages written.
//! Only textures read through descriptor tables are brought up to date
//! (directly indexed views are not known per draw); plane 0 is uploaded
//! (every mip and array slice), depth and stencil planes are not.

pub(crate) mod ahead;

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use windows::Win32::Graphics::Direct3D12::*;
use windows::core::Interface;

use crate::host::{HostList, TextureWrite, TextureWriteRegion, host};
use crate::object::This;

macro_rules! once {
    ($($arg:tt)*) => {{
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::warn!($($arg)*));
    }};
}

/// A texture's upload state: the staging buffer laid out as the host
/// texture's subresources, and what was last detiled.
pub(crate) struct Staging {
    /// A buffer of its own, or the block [`Staging::piece`] is part of.
    // Reserved entries cache only geometry and source ownership. Their
    // upload bytes are allocated exclusively for an actual submission.
    buffer: Option<ID3D12Resource>,
    /// Where in `buffer` it begins (the footprints count from there).
    base: u64,
    /// Back in the pool with the last list that names it.
    _piece: Option<crate::pool::StagingPiece>,
    /// Its bytes.
    #[cfg(feature = "diagnostics")]
    size: u64,
    data: *mut u8,
    footprints: Vec<D3D12_PLACED_SUBRESOURCE_FOOTPRINT>,
    rows: Vec<u32>,
    row_bytes: Vec<u64>,
    layout: victory_formats::texture::Layout,
    /// Mips per array slice, of the title's texture.
    mips: u32,
    /// The first of them that is read and uploaded
    /// (`crate::resource::held_only`), the one the host copy begins at, and
    /// the bytes of title memory read.
    first: u32,
    level0: u32,
    read: usize,
    /// Which host copy it uploads into, and what that is told to hold.
    serial: u64,
    holds: Arc<crate::resource::Holds>,
    /// Made by the pass over textures picked by index, for one upload
    /// ([`once`]): read when the list is submitted, and never looked at again.
    once: std::sync::atomic::AtomicBool,
    /// The staging buffer's bytes (counted in `STAGED` while it lives).
    bytes: u64,
    memory: *const u8,
    // Actual committed or device-placed local allocation. Deferred direct
    // uploads and movie-plane fills can outlive the title Resource, and
    // keeping memory rather than the wrapper avoids a Staging cache cycle.
    _heap_backing: Option<Arc<crate::resource::Memory>>,
    last: Mutex<Last>,
    /// Whether the staging buffer was detiled since a submitted list last
    /// uploaded it, and whether one has uploaded it at all: a list records
    /// the upload only then. (Every list that sampled a title texture
    /// uploaded all of it again, changed or not: 5,411 subresource copies
    /// of 1,120 textures in one frame of run 18.)
    dirty: std::sync::atomic::AtomicBool,
    uploaded: std::sync::atomic::AtomicBool,
    /// A worker/recovery-derived native identity always takes the strict
    /// prelude path, including after its staging cache is replaced.
    strict_snapshot: bool,
    /// Geometry made exclusively for a fresh settled required fallback.
    /// Unlike an optional mirrorless cache entry, this recording-local
    /// source may keep its legacy allocation policy on nonsettled replay.
    required_geometry: bool,
    /// When a list last recorded a use of it (`crate::host::moment`).
    used: std::sync::atomic::AtomicU64,
    /// How many bytes of the texture's memory were mapped when a list last
    /// recorded an upload of it ([`fill_unlocked`]; 0: not asked).
    expected: std::sync::atomic::AtomicU64,
    /// Levels on demand (`crate::tiles`): the texture's host copy was made
    /// without memory of its own when the staging buffer was made.
    on_demand: bool,
    /// Recorded for a one-shot decoration bake (`BAKING`): submission-time
    /// refresh must wait for title memory to stop remapping
    /// (`title_memory_reading`) instead of taking `no_wait()` /
    /// `refresh_unlocked()` or the 30-frame partial-read throttle.
    exact: std::sync::atomic::AtomicBool,
}

/// What a texture's staging buffer holds: the hash of the memory detiled
/// (memory not watched), or the write-watch asking it was detiled after.
#[derive(Default)]
struct Last {
    hash: Option<Digest>,
    asked: u64,
    /// The frame a partly mapped texture was last read in.
    partial: Option<u64>,
    /// Until this frame a guarded texture is hashed at every check: its
    /// first checks, and after the hash found a change the guard had not
    /// seen ([`hot_textures`]). 0: not checked under the guard yet.
    hot_until: u64,
}

/// Frames a guarded texture is hashed at every check from its first check,
/// and after the hash found a change the guard did not see.
const HOT_FRAMES: u64 = 64;

/// Whether a guarded texture whose memory the hash found changed although
/// the guard saw no write is hashed at every check for a while
/// ([`HOT_FRAMES`]), not every eighth frame. A title that writes such a
/// texture through another view of its pages (the guard sees none of it)
/// every frame, a video's frames in a ring of three, showed each one up
/// to eight frames late and in turns: the boot logo video and the loading
/// animation flickered between old and new pictures (fx-flicker run 1441:
/// the presented picture cycled through three, a new one every eight
/// frames). A texture also starts hot, for the ones written that way from
/// the start (the six-star screen of the first seconds, which the hash
/// never caught changing). `VICTORY_TEXTURE_HOT=0`: every eighth frame
/// only, as before.
fn hot_textures() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_HOT").is_none_or(|v| v != "0"))
}

// SAFETY: the staging mapping is written only at submission, under
// `last`'s lock; the title memory is only read.
unsafe impl Send for Staging {}
// SAFETY: as above.
unsafe impl Sync for Staging {}

static STAGING: Mutex<Option<HashMap<usize, Arc<Staging>>>> = Mutex::new(None);

/// Hydra-inspired removal of redundant active texture upload mirrors.
/// Keep the title's authoritative pages and the immutable submission
/// upload; geometry-only cache entries have no persistent mapped buffer.
fn strict_mirrorless_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_HYDRA_STRICT_MIRRORLESS").is_some_and(|v| v == "1"))
}

static MIRRORLESS: [std::sync::atomic::AtomicU64; 3] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// Logical mirror footprint avoided, active geometry entries, and
/// direct immutable upload bytes prepared (not completed GPU traffic).
pub(crate) fn mirrorless_stats() -> [u64; 3] {
    MIRRORLESS.each_ref().map(|n| n.load(std::sync::atomic::Ordering::Relaxed))
}

fn strict_mirrorless_eligible(enabled: bool, strict: bool, reserved: bool,
    required_recovery: bool, state: u8) -> bool {
    enabled && strict && !reserved && !required_recovery
        && matches!(state, ahead::DONE | ahead::RECOVERED)
}

fn strict_frozen_bounded(has_buffer: bool, required_geometry: bool) -> bool {
    !has_buffer && !required_geometry
}

#[test]
fn cpu_b201_required_geometry_origin_preserves_mirrorless_policy() {
    // A consumer becoming mandatory does not change a cached source's
    // origin. Only the newly constructed recording-local geometry has
    // the legacy replay policy.
    assert!(strict_frozen_bounded(false, false));
    assert!(!strict_frozen_bounded(false, true));
    assert!(!strict_frozen_bounded(true, false));
}

#[test]
fn cpu_b98_mirrorless_only_admits_completed_strict_nonfallback_identity() {
    assert!(strict_mirrorless_eligible(true, true, false, false, ahead::DONE));
    assert!(strict_mirrorless_eligible(true, true, false, false, ahead::RECOVERED));
    for state in [ahead::PENDING, ahead::REFUSED, ahead::RECOVERY_NEEDED, ahead::NONE] {
        assert!(!strict_mirrorless_eligible(true, true, false, false, state));
    }
    assert!(!strict_mirrorless_eligible(false, true, false, false, ahead::DONE));
    assert!(!strict_mirrorless_eligible(true, false, false, false, ahead::DONE));
    assert!(!strict_mirrorless_eligible(true, true, true, false, ahead::DONE));
    assert!(!strict_mirrorless_eligible(true, true, false, true, ahead::DONE));
}

/// The buffer a texture the host writes is copied through into the texture
/// of a view the title placed in its memory in another format
/// ([`alias`]): every level of every layer as each of the two formats lays
/// it out for a copy (the same bytes: the texels are as wide), the written
/// texture's layout first.
struct Through {
    buffer: ID3D12Resource,
    source_serial: u64,
    destination_serial: u64,
    parts: Vec<(
        D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
        D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
    )>,
}

/// The most levels times layers [`alias`] copies (a cube of nine levels).
const ALIAS_PARTS: u32 = 54;

// SAFETY: a device-local buffer only lists record copies with.
unsafe impl Send for Through {}
// SAFETY: as above.
unsafe impl Sync for Through {}

/// The copy buffers of [`alias`], by the placed view's texture.
static THROUGH: Mutex<Option<HashMap<usize, Arc<Through>>>> = Mutex::new(None);

/// Brings `placed`, the texture of a view the title placed in the memory
/// of `source` in another format (`crate::resource::alias_of`), up to date
/// with what the host wrote to `source`: the texels of every level and
/// layer are copied as they are, through a buffer (the host copies between
/// two formats of one texel width in no other way). Recorded the first time
/// the list reads the view
/// and again whenever the list used `source` in another way since (wrote
/// it, or read it itself). Leaves `placed` in the copy destination state,
/// as [`upload`] does. False if the copy cannot be made: the caller fills
/// the texture from title memory, as before.
pub(crate) fn alias(list: &HostList, placed: This, source: crate::resource::AliasSource) -> bool {
    const TARGET_OR_UNORDERED: u32 = 0x4 | 0x8;
    const COPY_DEST: u32 = 0x400;
    const COPY_SOURCE: u32 = 0x800;
    // (All of its levels: the copy is level by level.)
    crate::resource::want_level(placed, 0);
    let Some(destination) = crate::resource::host_copy(placed) else {
        return false;
    };
    let Some(current_source) = crate::resource::made_copy(source.owner as This) else {
        return false;
    };
    if !Arc::ptr_eq(&current_source, &source.native) {
        return false;
    }
    if ahead::publication_deferred(&source.native)
        && !upload(list, source.owner as This, &source.native.texture)
    {
        return false;
    }
    // A full native alias copy is not a title snapshot proof. A refused
    // destination must first be initialized by the exact ordinary prelude.
    if ahead::publication_deferred(&destination)
        && !upload(list, placed, &destination.texture)
    {
        return false;
    }
    let to = &destination.texture;
    let from = &source.native.texture;
    if windows::core::Interface::as_raw(to) == windows::core::Interface::as_raw(from) {
        return false;
    }
    let Some(host) = host() else { return false };
    let through = {
        let mut map = THROUGH.lock().unwrap_or_else(|e| e.into_inner());
        let map = map.get_or_insert_with(HashMap::new);
        match map.get(&(placed as usize)) {
            Some(through) if through.source_serial == source.native.serial
                && through.destination_serial == destination.serial => through.clone(),
            _ => {
                // SAFETY: live textures.
                let (of_from, of_to) = unsafe { (from.GetDesc(), to.GetDesc()) };
                // Levels times layers (a volume's slices are one part).
                let count = |d: &D3D12_RESOURCE_DESC| {
                    let layers = if d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D {
                        1
                    } else {
                        u32::from(d.DepthOrArraySize)
                    };
                    u32::from(d.MipLevels) * layers
                };
                let parts = count(&of_from);
                if parts == 0 || parts > ALIAS_PARTS || parts != count(&of_to) {
                    return false;
                }
                let mut rows = [(); 2]
                    .map(|()| vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); parts as usize]);
                let mut bytes = [0u64; 2];
                // SAFETY: plain queries; the out pointers are ours and
                // hold `parts` layouts each.
                unsafe {
                    host.device.GetCopyableFootprints(
                        &of_from,
                        0,
                        parts,
                        0,
                        Some(rows[0].as_mut_ptr()),
                        None,
                        None,
                        Some(&mut bytes[0]),
                    );
                    host.device.GetCopyableFootprints(
                        &of_to,
                        0,
                        parts,
                        0,
                        Some(rows[1].as_mut_ptr()),
                        None,
                        None,
                        Some(&mut bytes[1]),
                    );
                }
                let alike = rows[0].iter().zip(&rows[1]).all(|(a, b)| {
                    let (fa, fb) = (a.Footprint, b.Footprint);
                    a.Offset == b.Offset
                        && (fa.Width, fa.Height, fa.Depth, fa.RowPitch)
                            == (fb.Width, fb.Height, fb.Depth, fb.RowPitch)
                });
                if bytes[0] == 0 || bytes[0] != bytes[1] || !alike {
                    return false;
                }
                let Some(buffer) = host.uav_buffer(bytes[0]) else {
                    return false;
                };
                crate::host::name(&buffer, || {
                    format!(
                        "alias copy {}x{} f{} to f{}",
                        of_from.Width, of_from.Height, of_from.Format.0, of_to.Format.0
                    )
                });
                tracing::info!(
                    view = ?placed,
                    texture = source.owner,
                    width = of_from.Width,
                    height = of_from.Height,
                    parts,
                    written_as = of_from.Format.0,
                    read_as = of_to.Format.0,
                    "a view placed in the memory of a texture the host writes, in another format: read from that texture by a copy on the host"
                );
                let [of_written, of_read] = rows;
                let through = Arc::new(Through {
                    buffer,
                    source_serial: source.native.serial,
                    destination_serial: destination.serial,
                    parts: of_written.into_iter().zip(of_read).collect(),
                });
                map.insert(placed as usize, through.clone());
                through
            }
        }
    };
    // The native serial pair, not the guest resource address or a temporary
    // Through buffer pointer, determines whether this generation was copied.
    let first = list.first_alias_pair(source.native.serial, destination.serial);
    let recovering = ahead::publication_deferred(&destination);
    // The source's first use in the list records nothing (its prelude
    // brings it to the state); a use in another way since the last copy
    // shows as a change of state.
    let before = list.transition_copy(source.native.clone(), COPY_SOURCE).map(|(texture, before)| {
        let state = crate::host::legal_state(texture, COPY_SOURCE);
        let barrier = crate::host::transition(
            texture,
            D3D12_RESOURCE_STATES(before as i32),
            D3D12_RESOURCE_STATES(state as i32),
        );
        // SAFETY: an open list and a live texture.
        unsafe { list.list.ResourceBarrier(&[barrier]) };
        before
    });
    if !first && before.is_none() && !recovering {
        return true;
    }
    card_writes(list, &destination, None);
    if let Some((texture, before)) = list.transition_copy(destination.clone(), COPY_DEST) {
        let state = crate::host::legal_state(texture, COPY_DEST);
        let barrier = crate::host::transition(texture, D3D12_RESOURCE_STATES(before as i32), D3D12_RESOURCE_STATES(state as i32));
        // SAFETY: an open list owns the exact native destination.
        unsafe { list.list.ResourceBarrier(&[barrier]) };
    }
    let part = |texture: &ID3D12Resource, index: usize| D3D12_TEXTURE_COPY_LOCATION {
        // SAFETY: a borrowed pointer the location never releases.
        pResource: unsafe { std::mem::transmute_copy(texture) },
        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            SubresourceIndex: index as u32,
        },
    };
    let rows = |row: &D3D12_PLACED_SUBRESOURCE_FOOTPRINT| D3D12_TEXTURE_COPY_LOCATION {
        // SAFETY: as above.
        pResource: unsafe { std::mem::transmute_copy(&through.buffer) },
        Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            PlacedFootprint: *row,
        },
    };
    let (common, read, written) = (
        D3D12_RESOURCE_STATE_COMMON,
        D3D12_RESOURCE_STATE_COPY_SOURCE,
        D3D12_RESOURCE_STATE_COPY_DEST,
    );
    #[cfg(feature = "diagnostics")]
    list.note_op(|| format!("alias copy of {:#x} into {placed:?}", source.owner));
    // SAFETY: an open list and live resources; the buffer is as big as
    // the footprints and rests in the common state between copies.
    unsafe {
        list.list
            .ResourceBarrier(&[crate::host::transition(&through.buffer, common, written)]);
        for (index, (of_written, _)) in through.parts.iter().enumerate() {
            list.list
                .CopyTextureRegion(&rows(of_written), 0, 0, 0, &part(from, index), None);
        }
        list.list
            .ResourceBarrier(&[crate::host::transition(&through.buffer, written, read)]);
        for (index, (_, of_read)) in through.parts.iter().enumerate() {
            list.list
                .CopyTextureRegion(&part(to, index), 0, 0, 0, &rows(of_read), None);
        }
        list.list
            .ResourceBarrier(&[crate::host::transition(&through.buffer, read, common)]);
    }
    list.keep(&through.buffer);
    if crate::resource::texture_subresources(placed) == Some(through.parts.len() as u32) {
        full_host_write(list, placed, &destination);
    } else {
        for subresource in 0..through.parts.len() as u32 {
            host_written_on_list(list, placed, &destination, TextureWrite::Subresource(subresource));
        }
    }
    // A draw that also writes the source (a view of it handled before
    // this one) needs it in that state again; the next read of the alias
    // then copies once more, as it must after a write.
    if let Some(before) = before
        && before & TARGET_OR_UNORDERED != 0
    {
        if let Some((texture, old)) = list.transition_copy(source.native.clone(), before) {
            let state = crate::host::legal_state(texture, before);
            let barrier = crate::host::transition(texture, D3D12_RESOURCE_STATES(old as i32), D3D12_RESOURCE_STATES(state as i32));
            // SAFETY: an open list owns the exact native source.
            unsafe { list.list.ResourceBarrier(&[barrier]) };
        }
    }
    true
}

/// Whether a texture refresh that finds the runtime remapping title memory
/// goes on without waiting for it (`VICTORY_TEXTURE_NO_WAIT=1`; off by
/// default).
///
/// A texture whose memory is all mapped is read in place, under a lock
/// the runtime takes alone while it changes a mapping
/// (`crate::watch::title_memory_reading`), so that no page goes away under
/// the read. While the world streams in the runtime remaps all the time,
/// and each of the frame's 150-360 refreshes waited for it: runs 99-101
/// have 4, 15 and 16 frame lines with over 300 ms of "textures", up to
/// 3,708 ms, and on every one of them the wait for this lock is the whole
/// of it (1,345 of 1,381 ms; 3,630 of 3,708; the write-watch askings 3-12
/// ms, the texture's own lock 0).
///
/// With the switch the refresh asks for the lock without waiting. If the
/// runtime has it, the texture is read through the kernel instead, which
/// needs no lock: a missing page or a changed mapping generation rejects
/// the snapshot, and then the texture is
/// left as it is and read at its next refresh, a frame later. A read
/// through the kernel costs about 0.6 ms a megabyte against 0.3 in place.
///
/// What changes for the picture: a texture that arrives while the runtime
/// is remapping may show a frame later. A staging buffer that holds nothing
/// yet is filled with what is there all the same ([`fill_unlocked`]): a list
/// has recorded the upload from it by then.
fn no_wait() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_NO_WAIT").is_some_and(|v| v == "1"))
}

/// Whether a refresh that does not wait ([`no_wait`]) and finds a page
/// missing fills a staging buffer that was never filled from the pages that
/// are there (`VICTORY_TEXTURE_FILL=0`: it was left as it was made).
///
/// Left for the next refresh, it was uploaded as it was: the upload is
/// recorded before the refresh, and a texture picked by index has no next
/// refresh (its staging buffer goes with the upload). A texture the title
/// holds only the smaller levels of is never all there, so whenever the
/// runtime was remapping at that moment, its levels became zeros on the
/// card, good ones too: of 16,135 textures a recorded frame's slots show,
/// 2,382 had zeros in the first level shown; 137 of that frame's 787 repeated
/// uploads put zeros over a filled level (run pic1-1; 68,700 refreshes left
/// in the 150 s of world of run play1).
fn fill_unlocked() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_FILL").is_none_or(|v| v != "0"))
}

/// Since the last frame-rate line, with [`no_wait`]: refreshes that read
/// through the kernel because title memory was being remapped, and those
/// left for the next refresh because a page was not there; staging buffers
/// filled from the pages there ([`fill_unlocked`]), and of them those that
/// got less than was mapped (their slots are looked at again).
pub(crate) static UNLOCKED: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// Since the last frame-rate line, exact refreshes (for a bake) that found
/// the runtime remapping title memory ([`exact_unlocked`]): read whole
/// through the kernel without waiting, and those that had to wait (a page
/// was not there).
pub(crate) static EXACT_UNLOCKED: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Whether an exact refresh (the uploads before a bake, `BAKING`) that
/// finds the runtime remapping title memory first reads the texture whole
/// through the kernel, and waits for the remapping to end only if a page of
/// it is not there (`VICTORY_EXACT_NO_WAIT=0`: it always waits, as before).
/// A successful kernel read is accepted only across one even mapping
/// generation. A missing page or a remap during the read falls back to
/// waiting. Waiting made the
/// texture refreshes of a cutscene second 866 ms a frame, 808 of them
/// waiting for title memory to hold still (diag run of 2026-11-26 15:58,
/// with `VICTORY_TEXTURE_NO_WAIT=1`, where only exact refreshes wait).
fn exact_unlocked() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_EXACT_NO_WAIT").is_none_or(|v| v != "0"))
}

/// Since the last frame-rate line, of texture refreshes on every thread, in
/// microseconds: waiting for the texture's own lock (another thread is
/// refreshing the same texture), asking the write watch and the guards,
/// waiting for title memory to hold still (the lock the runtime takes
/// alone while it remaps, `crate::watch::title_memory_reading`), and the
/// refreshes in all.
///
/// While the world streams in, the frame line's "textures" is seconds a
/// frame in some runs and tenths in others for the same megabytes (2,566
/// ms for 110 MB in run 93, 314 ms for 132 MB in run 91; before these
/// counters, runs 81, 83, 85 and 94 each had lines of 1.5-2.9 s), and the
/// submitting thread is not running while it lasts (run 93: 240-310 ms of
/// its own time a frame beside 1,100-1,800 ms of "textures"): it waits.
/// These say for what.
pub(crate) static REFRESH_WAITS: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// `f`'s result, its time added to [`REFRESH_WAITS`]' place `slot`.
fn waited<T>(slot: usize, f: impl FnOnce() -> T) -> T {
    let started = std::time::Instant::now();
    let out = f();
    REFRESH_WAITS[slot].fetch_add(started.elapsed().as_micros() as u64, std::sync::atomic::Ordering::Relaxed);
    out
}

const CAPTURE_KEEP: usize = 4 << 20;
static CAPTURE_CAPACITY: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// This scratch is never a texture's authoritative backing. Its bytes
/// are consumed only inside a capture callback. Track retained allocator
/// capacity rather than pretending every byte is physical process RAM.
struct CaptureScratch {
    bytes: Vec<u8>,
    accounted: usize,
}

impl CaptureScratch {
    const fn new() -> Self { Self { bytes: Vec::new(), accounted: 0 } }

    fn account(&mut self) {
        use std::sync::atomic::Ordering::Relaxed;
        let next = self.bytes.capacity();
        if next > self.accounted {
            CAPTURE_CAPACITY.fetch_add((next - self.accounted) as u64, Relaxed);
        } else if next < self.accounted {
            CAPTURE_CAPACITY.fetch_sub((self.accounted - next) as u64, Relaxed);
        }
        self.accounted = next;
    }

    fn trim(&mut self, keep: usize) -> u64 {
        if self.bytes.capacity() <= keep { return 0; }
        let before = self.bytes.capacity() as u64;
        self.bytes = Vec::new();
        self.account();
        crate::residency::note_host_commit_changed();
        before
    }

    // Keep the common working set, not a previous capture's high-water
    // mark. A large capture followed by another of comparable size
    // should not repeatedly allocate under sustained pressure.
    fn finish_capture(&mut self, used: usize, pressure: bool) {
        if pressure {
            let keep = if used <= CAPTURE_KEEP { CAPTURE_KEEP }
                else { used.saturating_mul(4) };
            self.trim(keep);
        }
    }

    fn required<R>(&mut self, size: usize, f: impl FnOnce(&mut [u8]) -> R) -> R {
        if self.bytes.len() < size {
            // Existing infallible callers keep their native allocation
            // contract. Coordinate requested peak when it can be charged.
            let growth = if size > self.bytes.capacity() {
                let peak = size.max(self.bytes.capacity().saturating_mul(2));
                crate::residency::begin_upload_growth(peak as u64,
                    crate::residency::UploadGrowth::ExistingRequired)
            } else { None };
            self.bytes.resize(size, 0);
            drop(growth);
        }
        self.account();
        let result = f(&mut self.bytes[..size]);
        self.finish_capture(size, capture_trim_on() && crate::residency::pressured());
        result
    }
}

impl Drop for CaptureScratch {
    fn drop(&mut self) {
        let retired = self.accounted != 0;
        self.bytes = Vec::new();
        CAPTURE_CAPACITY.fetch_sub(self.accounted as u64, std::sync::atomic::Ordering::Relaxed);
        if retired { crate::residency::note_host_commit_changed(); }
    }
}

fn capture_trim_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_HYDRA_CAPTURE_TRIM").is_some_and(|v| v == "1"))
}

pub(crate) fn capture_capacity() -> u64 {
    CAPTURE_CAPACITY.load(std::sync::atomic::Ordering::Relaxed)
}

/// Only the current thread's idle buffer can be retired. In particular
/// emergency recovery inside a live capture must never clear its source.
pub(crate) fn trim_capture_scratch(required_relief: bool) -> u64 {
    if !capture_trim_on() || (!required_relief && !crate::residency::pressured()) { return 0; }
    READ.try_with(|read| read.try_borrow_mut().ok().map_or(0, |mut read| read.trim(CAPTURE_KEEP)))
        .unwrap_or(0)
}

thread_local! {
    /// Room to read a texture's memory into: one buffer per submitting
    /// thread. Each texture kept its own, a second copy in memory of every
    /// write-watched or partly mapped texture ever sampled, for the run.
    static READ: std::cell::RefCell<CaptureScratch> = const { std::cell::RefCell::new(CaptureScratch::new()) };
}

/// Calls `f` with `size` bytes of this thread's read buffer (their
/// contents are whatever the last texture left).
fn with_read<R>(size: usize, f: impl FnOnce(&mut [u8]) -> R) -> R {
    READ.with(|read| read.borrow_mut().required(size, f))
}

/// Reuse the normal capture scratch. The source receipt is revalidated
/// both before the complete kernel read and after the private transform.
fn with_ring_texture_bytes<R>(size:usize,source:crate::port::RingFillSource,
    finish:impl FnOnce(&[u8])->Option<R>)->Option<R> {
    with_reserved_read(size,|read|source.with_host_scratch(read,finish)?)
}

#[cfg(test)]
pub(crate) fn test_ring_texture_capture(layout:&victory_formats::texture::Layout,
    source:crate::port::RingFillSource,dest:&mut [u8],pitch:u32)->Option<Digest> {
    let mip=&layout.mips[0];
    let footprint=D3D12_PLACED_SUBRESOURCE_FOOTPRINT {Offset:0,
        Footprint:D3D12_SUBRESOURCE_FOOTPRINT {Width:mip.width,Height:mip.height,Depth:1,RowPitch:pitch,
            ..Default::default()}};
    with_ring_texture_bytes(layout.size as usize,source,|read|
        detile_into_footprints(layout,0,1,&[footprint],&[mip.height],read,dest).then(||digest(read)))
}

/// Geometry-only CPU fixture. No native buffer or resource is created;
/// the real Deferred recording path still owns the staging reference.
#[cfg(test)]
pub(crate) fn test_ring_staging(at:usize,len:usize,serial:u64,late:bool)->Arc<Staging> {
    use victory_formats::texture::{Desc,Dimension,Layout,Swizzle};
    use std::sync::atomic::{AtomicBool,AtomicU64};
    let layout=Layout::new(&Desc {dimension:Dimension::Tex2d,width:16,height:4,depth:1,
        mips:1,element_bytes:1,block:1,samples:1,swizzle:Swizzle::LINEAR}).unwrap();
    Arc::new(Staging {buffer:None,base:0,_piece:None,
        #[cfg(feature="diagnostics")]
        size:0,
        data:std::ptr::null_mut(),footprints:Vec::new(),rows:Vec::new(),row_bytes:Vec::new(),layout,
        mips:1,first:0,level0:0,read:len,serial,holds:Arc::new(Mutex::new(None)),
        once:AtomicBool::new(false),bytes:0,memory:at as *const u8,_heap_backing:None,
        last:Mutex::default(),dirty:AtomicBool::new(false),uploaded:AtomicBool::new(false),
        strict_snapshot:false,required_geometry:false,used:AtomicU64::new(0),expected:AtomicU64::new(0),on_demand:late,exact:AtomicBool::new(false)})
}

/// A texture writeback shares the existing CPU capture allocation when
/// idle. Never retain a new large writeback-only high-water mark, and
/// never overwrite a capture that is still in use. Local overflow
/// scratch has identical growth accounting and releases on drop.
pub(crate) fn with_readback_scratch<R>(size: usize, f: impl FnOnce(&mut [u8]) -> R) -> R {
    let mut f = Some(f);
    if let Ok(Some(result)) = READ.try_with(|read| {
        let mut scratch = read.try_borrow_mut().ok()?;
        if size > CAPTURE_KEEP && size > scratch.bytes.capacity() { return None; }
        Some(scratch.required(size, f.take().expect("readback callback")))
    }) {
        return result;
    }
    CaptureScratch::new().required(size, f.take().expect("local readback callback"))
}

#[test]
fn cpu_b167_readback_scratch_reuses_idle_capture_without_overwriting_live_source() {
    let first = with_read(128, |bytes| {
        bytes.fill(0x31);
        bytes.as_ptr() as usize
    });
    with_readback_scratch(128, |bytes| {
        assert_eq!(bytes.as_ptr() as usize, first);
        bytes.fill(0x42);
        with_readback_scratch(128, |other| {
            assert_ne!(other.as_ptr() as usize, first);
            other.fill(0x75);
        });
        assert!(bytes.iter().all(|&byte| byte == 0x42));
    });
    let before = READ.with(|read| read.borrow().bytes.capacity());
    let large = before.max(CAPTURE_KEEP) + 1;
    with_readback_scratch(large, |bytes| {
        assert_eq!(bytes.len(), large);
        assert_ne!(bytes.as_ptr() as usize, first);
        bytes[large - 1] = 0x12;
    });
    assert_eq!(READ.with(|read| read.borrow().bytes.capacity()), before);
    with_read(128, |bytes| assert!(bytes.iter().all(|&byte| byte == 0x42)));
}

/// Sparse arrays may require a large capture. Unlike an infallible
/// resize, this can refuse the refresh before disturbing any live copy.
#[cfg(test)]
fn reserve_read(read: &mut Vec<u8>, size: usize) -> Option<&mut [u8]> {
    reserve_read_with(read, size, |bytes| crate::residency::begin_upload_growth(
        bytes as u64, crate::residency::UploadGrowth::ExistingRequired))
}

fn reserve_read_with<P>(read: &mut Vec<u8>, size: usize,
    admit: impl FnOnce(usize) -> Option<P>) -> Option<&mut [u8]> {
    if size == 0 || size > isize::MAX as usize { return None; }
    if read.len() < size {
        // A realloc may allocate the entire new extent before freeing
        // the old one. Account peak requested backing, not the delta.
        // Existing capacity has already been committed or reserved.
        let growth = if size > read.capacity() {
            Some(admit(size)?)
        } else { None };
        read.try_reserve_exact(size - read.len()).ok()?;
        read.resize(size, 0);
        drop(growth);
    }
    Some(&mut read[..size])
}

fn with_reserved_read<R>(size: usize, f: impl FnOnce(&mut [u8]) -> Option<R>) -> Option<R> {
    with_reserved_read_policy(size, crate::residency::UploadGrowth::ExistingRequired, f)
}

/// Only a caller with a safe nonpublication fallback may use this.
/// Optional ahead work runs without the title's picking TLS.
fn with_speculative_read<R>(size: usize, f: impl FnOnce(&mut [u8]) -> Option<R>) -> Option<R> {
    with_reserved_read_policy(size, crate::residency::UploadGrowth::Speculative, f)
}

fn with_reserved_read_policy<R>(size: usize, policy: crate::residency::UploadGrowth,
    f: impl FnOnce(&mut [u8]) -> Option<R>) -> Option<R> {
    READ.with(|read| {
        let mut read = read.try_borrow_mut().ok()?;
        reserve_read_with(&mut read.bytes, size, |bytes|
            crate::residency::begin_upload_growth(bytes as u64, policy))?;
        read.account();
        let result = f(&mut read.bytes[..size]);
        read.finish_capture(size, capture_trim_on() && crate::residency::pressured());
        result
    })
}

#[test]
fn cpu_reserved_read_allocation_refusal_preserves_previous_capture() {
    let mut buffer = vec![1, 2, 3];
    assert!(reserve_read(&mut buffer, 0).is_none());
    assert!(reserve_read(&mut buffer, usize::MAX).is_none());
    assert_eq!(buffer, [1, 2, 3]);
    assert_eq!(reserve_read(&mut buffer, 2), Some(&mut [1, 2][..]));
    assert_eq!(reserve_read(&mut buffer, 5), Some(&mut [1, 2, 3, 0, 0][..]));
}

#[test]
fn cpu_b78_predictive_scratch_refusal_does_not_corrupt_outer_capture() {
    let result = with_reserved_read(32, |outer| {
        outer.fill(0x5a);
        assert!(with_reserved_read(64, |inner| {
            inner.fill(0xff);
            Some(())
        }).is_none());
        assert_eq!(outer, &[0x5a; 32]);
        Some(digest(outer))
    });
    assert_eq!(result, Some(digest(&[0x5a; 32])));
    assert!(with_reserved_read(usize::MAX, |_| Some(())).is_none());
    assert_eq!(with_reserved_read(32, |read| Some(digest(read))), result);
}

#[test]
fn cpu_b109_capture_capacity_retires_only_idle_owned_scratch() {
    let before = capture_capacity();
    {
        let mut scratch = CaptureScratch::new();
        scratch.bytes.resize(8192, 0x5a);
        scratch.account();
        let bytes = scratch.bytes.capacity() as u64;
        assert_eq!(capture_capacity() - before, bytes);
        assert_eq!(scratch.trim(usize::MAX), 0);
        assert!(scratch.bytes.iter().all(|&b| b == 0x5a));
        assert_eq!(scratch.trim(4096), bytes);
        assert_eq!(capture_capacity(), before);
        scratch.bytes.resize(4096, 7);
        scratch.account();
        assert!(capture_capacity() > before);
    }
    assert_eq!(capture_capacity(), before);
    READ.with(|read| {
        let _pin = read.borrow_mut();
        assert!(read.try_borrow_mut().is_err());
        assert_eq!(trim_capture_scratch(true), 0);
    });
}

#[test]
fn cpu_b159_capture_growth_charges_peak_and_reuses_admitted_capacity() {
    let mut bytes = Vec::with_capacity(64);
    bytes.extend_from_slice(&[7; 16]);
    let cap = bytes.capacity();
    assert!(reserve_read_with(&mut bytes, cap, |_| -> Option<()> {
        panic!("existing capacity must not request new backing")
    }).is_some());
    let target = cap + 1;
    assert!(reserve_read_with(&mut bytes, target, |charge| -> Option<()> {
        assert_eq!(charge, target);
        None
    }).is_none());
    assert_eq!(bytes.len(), cap);
    assert_eq!(&bytes[..16], &[7; 16]);
    assert!(reserve_read_with(&mut bytes, target, |charge| {
        assert_eq!(charge, target);
        Some(())
    }).is_some());
    assert_eq!(bytes[target - 1], 0);
}

#[test]
fn cpu_b159_capture_retains_working_set_but_releases_historical_peak() {
    let mut scratch = CaptureScratch::new();
    scratch.bytes.resize(24 << 20, 1);
    scratch.account();
    let held = scratch.bytes.capacity();
    scratch.finish_capture(8 << 20, true);
    assert_eq!(scratch.bytes.capacity(), held);
    scratch.finish_capture(5 << 20, false);
    assert_eq!(scratch.bytes.capacity(), held);
    scratch.finish_capture(5 << 20, true);
    assert_eq!(scratch.bytes.capacity(), 0);
    assert_eq!(scratch.accounted, 0);
    scratch.bytes.resize(8 << 20, 0);
    scratch.account();
    scratch.finish_capture(CAPTURE_KEEP, true);
    assert_eq!(scratch.bytes.capacity(), 0);
}

/// A kernel copy can succeed while a physical view is being replaced, or
/// span two different mappings. Accept its result only if the runtime's
/// mapping sequence stayed even and unchanged throughout the operation.
/// Include any mapping-dependent metadata in `read`, and never publish
/// its result from inside that closure. This is not a lease on a title
/// allocation, nor does it exclude ordinary writes to mapped pages.
fn stable_source<R>(read: impl FnOnce() -> R) -> Option<R> {
    let before = crate::watch::changes();
    if !before.is_multiple_of(2) {
        return None;
    }
    let value = read();
    (crate::watch::changes() == before).then_some(value)
}

/// A kernel snapshot of one exact contiguous source need not be thrown
/// away merely because another private allocation was released. All
/// physical remaps and any unknown/overlapping native change still
/// invalidate it. Keep the generic stable_source for compound reads.
fn stable_source_range<R>(at: usize, len: usize, read: impl FnOnce() -> R) -> Option<R> {
    at.checked_add(len).filter(|&end| end > at)?;
    let before = crate::watch::changes();
    if !before.is_multiple_of(2) { return None; }
    let value = read();
    crate::watch::private_changes_disjoint(before, at, len).then_some(value)
}

/// Each partial attempt overwrites the scratch bytes. Return only metadata
/// from the last attempt, never metadata for a discarded earlier buffer.
fn stable_partial<R>(mut read: impl FnMut() -> R, enough: impl Fn(&R) -> bool) -> Option<R> {
    let mut sample = None;
    for _ in 0..4 {
        sample = stable_source(&mut read);
        if sample.as_ref().is_some_and(&enough) {
            break;
        }
        crate::watch::change_over();
    }
    sample
}

/// Whether a texture all of whose memory is mapped is read through the
/// kernel's copy instead of in place (`VICTORY_TEXTURE_COPY=1`; off by
/// default). Round 3 of the memory work read every such texture that way
/// to be safe from pages taken away under the read; it cost 0.6 ms per MB
/// against 0.3 in place (90-105 ms a frame while the world streams in, runs
/// 72 and 73, against 20-40), and both runs with it lost the graphics
/// device, for a reason not found. The read in place is safe now for
/// another reason (`crate::watch::title_memory_reading`); this switch is
/// left to tell whether the copy was what lost the device.
fn through_copy() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_COPY").is_some_and(|v| v == "1"))
}

/// Calls `f` with the `size` bytes of title memory at `memory`, read
/// through the kernel into this thread's read buffer; pages that are not
/// there read as zeros. The bytes are those a read in place would see.
fn with_title<R>(memory: *const u8, size: usize, f: impl FnOnce(&[u8]) -> R) -> R {
    with_read(size, |read| {
        crate::host::copy_mapped(read.as_mut_ptr(), memory, size, false);
        f(read)
    })
}

/// Staging buffers alive (also those only a list still holds) and their
/// bytes.
static STAGED: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

pub(crate) fn live_staging_bytes() -> u64 {
    STAGED[1].load(std::sync::atomic::Ordering::Relaxed)
}

impl Drop for Staging {
    fn drop(&mut self) {
        use std::sync::atomic::Ordering::Relaxed;
        if self.buffer.is_some() {
            STAGED[0].fetch_sub(1, Relaxed);
            STAGED[1].fetch_sub(self.bytes, Relaxed);
        } else if self.strict_snapshot && !self.on_demand {
            MIRRORLESS[0].fetch_sub(self.bytes, Relaxed);
            MIRRORLESS[1].fetch_sub(1, Relaxed);
        }
    }
}

/// For the memory line: staging buffers alive, their bytes, and how many
/// of them their texture still has (the others wait for a list's reset).
#[cfg(feature = "diagnostics")]
pub(crate) fn memory() -> [u64; 3] {
    use std::sync::atomic::Ordering::Relaxed;
    let kept = STAGING
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .map_or(0, |map| map.values().filter(|s| s.buffer.is_some()).count() as u64);
    [STAGED[0].load(Relaxed), STAGED[1].load(Relaxed), kept]
}

/// Staging buffers let go as idle since the start, and their bytes.
static LET_GO: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// For the memory line: staging buffers let go as idle, and their bytes.
#[cfg(feature = "diagnostics")]
pub(crate) fn let_go() -> [u64; 2] {
    use std::sync::atomic::Ordering::Relaxed;
    [LET_GO[0].load(Relaxed), LET_GO[1].load(Relaxed)]
}

/// Lets go of the staging buffers no list recorded a use of for `IDLE_MS`
/// and `IDLE_FRAMES` frames and no list holds: a staging buffer is system memory the size of its
/// texture, kept so that an unchanged texture is not uploaded again, and
/// those of textures no longer sampled were kept for the run (2,246 of
/// them, 2.1 GB, at the end of run 24). The next list that samples such a
/// texture makes a staging buffer anew, detiles and uploads once more.
/// Called before a submission starts, by the thread that submits.
pub(crate) fn let_go_idle() {
    use std::sync::atomic::Ordering::Relaxed;
    const IDLE_FRAMES: u64 = 4;
    let mut map = STAGING.lock().unwrap_or_else(|e| e.into_inner());
    let Some(map) = map.as_mut() else {
        return;
    };
    if map.is_empty() {
        return;
    }
    let idle_ms = crate::host::ram_idle_ms(crate::residency::headroom());
    // A list that recorded an upload or a check holds the staging until it
    // is reset: one only the table holds is named by no list, recorded or
    // running.
    let (mut went, mut bytes) = (0u64, 0u64);
    map.retain(|_, s| {
        let keep = Arc::strong_count(s) > 1
            || !crate::host::long_ago(s.used.load(Relaxed), idle_ms, IDLE_FRAMES);
        if !keep && s.buffer.is_some() {
            LET_GO[0].fetch_add(1, Relaxed);
            LET_GO[1].fetch_add(s.bytes, Relaxed);
            went += 1;
            bytes += s.bytes;
        }
        keep
    });
    if went > 0 {
        crate::host::trail(|| format!("sweep: {went} staging buffers of textures let go ({} KiB), held by no list", bytes >> 10));
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct HostWrittenInfo {
    at: u64,
    bytes: u64,
    width: u32,
    height: u32,
    layers_levels: u32,
    format: u32,
    resource: usize,
}

struct HostWrittenRecord {
    info: HostWrittenInfo,
    token: u64,
    generation: u64,
    baseline: u64,
    submission: u64,
    list_epoch: std::sync::Arc<std::sync::atomic::AtomicU64>,
    list_generation: u64,
    copy: std::sync::Weak<crate::resource::HostTexture>,
}

fn pending_host_write_matches(
    record: Option<&HostWrittenRecord>,
    token: u64,
    generation: u64,
    list_epoch: &std::sync::Arc<std::sync::atomic::AtomicU64>,
    list_generation: u64,
    current_generation: u64,
) -> bool {
    record.is_some_and(|record| {
        record.submission == 0
            && record.token == token
            && record.generation == generation
            && std::sync::Arc::ptr_eq(&record.list_epoch, list_epoch)
            && record.list_generation == list_generation
            && list_epoch.load(std::sync::atomic::Ordering::Acquire) == list_generation
            && current_generation == generation
    })
}

// Each recording has its own token. A pending replacement must not evict
// the last submitted output before the replacement is actually submitted.
static HOST_WRITTEN_AT: Mutex<std::collections::BTreeMap<(u64, u64), HostWrittenRecord>> =
    Mutex::new(std::collections::BTreeMap::new());
static HOST_WRITTEN_TOKEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn host_written_info(resource: This) -> Option<HostWrittenInfo> {
    let (at, desc) = crate::resource::texture_memory(resource)?;
    // SAFETY: 56 bytes in the description's layout.
    let words = unsafe { std::ptr::from_ref(&desc).cast::<[u32; 14]>().read_unaligned() };
    let bytes = crate::resource::placed_bytes(&words).unwrap_or(0);
    (!at.is_null() && bytes > 0).then_some(HostWrittenInfo {
        at: at as u64,
        bytes,
        width: words[4],
        height: words[6],
        layers_levels: words[7],
        format: words[8],
        resource: resource as usize,
    })
}

fn host_written_range_overlaps(info: HostWrittenInfo, at: u64, bytes: u64) -> bool {
    let end = at.saturating_add(bytes);
    info.at < end && at < info.at.saturating_add(info.bytes)
}

fn host_write_watch_valid(baseline: u64, written: Option<&[(usize, u64)]>) -> bool {
    written.is_some_and(|pages| pages.iter().all(|&(_, asking)| asking <= baseline))
}

fn invalidate_host_written_state(flag: &std::sync::atomic::AtomicBool, generation: &std::sync::atomic::AtomicU64) {
    generation.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
    flag.store(false, std::sync::atomic::Ordering::Release);
}

pub(crate) struct PendingHostWrite {
    info: HostWrittenInfo,
    token: u64,
    generation: u64,
    baseline: u64,
    list_epoch: std::sync::Arc<std::sync::atomic::AtomicU64>,
    list_generation: u64,
    copy: Arc<crate::resource::HostTexture>,
    pin: Arc<crate::resource::TextureIdentityPin>,
    prepared: bool,
    committed: bool,
}

impl PendingHostWrite {
    fn new(
        info: HostWrittenInfo,
        copy: Arc<crate::resource::HostTexture>,
        expected_generation: u64,
        list_epoch: crate::host::TextureWriteEpoch,
    ) -> Option<Self> {
        let pin = Arc::new(crate::resource::pin_texture_identity(info.resource as This, &copy)?);
        Self::new_pinned(info, copy, expected_generation, list_epoch, pin)
    }

    fn new_pinned(
        info: HostWrittenInfo,
        copy: Arc<crate::resource::HostTexture>,
        expected_generation: u64,
        list_epoch: crate::host::TextureWriteEpoch,
        pin: Arc<crate::resource::TextureIdentityPin>,
    ) -> Option<Self> {
        if pin.resource() as usize != info.resource {
            return None;
        }
        if copy.host_written_generation.load(std::sync::atomic::Ordering::Acquire) != expected_generation {
            return None;
        }
        if !crate::resource::existing_copy_for(info.resource as This, &copy).is_some()
            || host_written_info(info.resource as This) != Some(info)
        {
            return None;
        }
        let generation = expected_generation;
        let mut map = HOST_WRITTEN_AT.lock().unwrap_or_else(|e| e.into_inner());
        if copy.host_written_generation.load(std::sync::atomic::Ordering::Acquire) != generation
            || list_epoch.epoch.load(std::sync::atomic::Ordering::Acquire) != list_epoch.generation
        {
            return None;
        }
        let token = HOST_WRITTEN_TOKEN.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
        map.insert((info.at, token), HostWrittenRecord {
            info,
            token,
            generation,
            baseline: 0,
            submission: 0,
            list_epoch: list_epoch.epoch.clone(),
            list_generation: list_epoch.generation,
            copy: Arc::downgrade(&copy),
        });
        let pending = Self {
            info,
            token,
            generation,
            baseline: 0,
            list_epoch: list_epoch.epoch,
            list_generation: list_epoch.generation,
            copy,
            pin,
            prepared: false,
            committed: false,
        };
        Some(pending)
    }

    /// Captures the write-watch baseline after this list's deferred title
    /// steps have run, but before its GPU commands are sent.
    fn prepare(&mut self) {
        use std::sync::atomic::Ordering::Acquire;
        if self.prepared
            || self.copy.host_written_generation.load(Acquire) != self.generation
            || self.list_epoch.load(Acquire) != self.list_generation
        {
            return;
        }
        let Ok(start) = usize::try_from(self.info.at) else { return };
        let Some(end) = usize::try_from(self.info.bytes).ok().and_then(|bytes| start.checked_add(bytes)) else { return };
        let Some((baseline, _)) = crate::watch::writes_fresh(start, end, true) else {
            invalidate_host_written_range(start, end - start);
            return;
        };
        if !crate::resource::existing_copy_for(self.info.resource as This, &self.copy).is_some()
            || host_written_info(self.info.resource as This) != Some(self.info)
        {
            invalidate_host_written_range(start, end - start);
            invalidate_host_written_resource(self.info.resource);
            return;
        }
        let mut map = HOST_WRITTEN_AT.lock().unwrap_or_else(|e| e.into_inner());
        let Some(record) = map.get_mut(&(self.info.at, self.token)) else { return };
        if !pending_host_write_matches(
            Some(record),
            self.token,
            self.generation,
            &self.list_epoch,
            self.list_generation,
            self.copy.host_written_generation.load(Acquire),
        ) {
            return;
        }
        record.baseline = baseline;
        self.baseline = baseline;
        self.prepared = true;
    }

    pub(crate) fn commit(&mut self, submission: u64) {
        use std::sync::atomic::Ordering::Acquire;
        if submission == 0 || !self.prepared
            || self.copy.host_written_generation.load(Acquire) != self.generation
            || self.list_epoch.load(Acquire) != self.list_generation
        {
            return;
        }
        let Ok(start) = usize::try_from(self.info.at) else { return };
        let Some(end) = usize::try_from(self.info.bytes).ok().and_then(|bytes| start.checked_add(bytes)) else { return };
        // Persistent skipping is safe only while the title's exact backing
        // range can be watched. Otherwise the next consumer must upload it.
        let Some((_, written)) = crate::watch::writes_fresh(start, end, true) else {
            invalidate_host_written_range(start, end - start);
            return;
        };
        if !host_write_watch_valid(self.baseline, Some(&written)) {
            invalidate_host_written_range(start, end - start);
            return;
        }
        if !crate::resource::existing_copy_for(self.info.resource as This, &self.copy).is_some()
            || host_written_info(self.info.resource as This) != Some(self.info)
        {
            invalidate_host_written_range(start, end - start);
            invalidate_host_written_resource(self.info.resource);
            return;
        }
        let mut map = HOST_WRITTEN_AT.lock().unwrap_or_else(|e| e.into_inner());
        let key = (self.info.at, self.token);
        let Some(record) = map.get(&key) else { return };
        if !pending_host_write_matches(
            Some(record),
            self.token,
            self.generation,
            &self.list_epoch,
            self.list_generation,
            self.copy.host_written_generation.load(Acquire),
        ) {
            return;
        }
        // Submission order, not recording order, determines which output
        // supersedes earlier committed overlapping outputs.
        if !commit_pending_host_write(&mut map, key, submission) {
            return;
        }
        self.copy.host_written.store(true, std::sync::atomic::Ordering::Release);
        self.committed = true;
    }
}

/// Consume the original recording-time token only on the first execution.
/// A later execution may allocate a fresh token, but never for a write
/// canceled by a subsequent recorded title-memory step. Keep the original
/// epoch (not the host list's current epoch) for every occurrence.
fn next_host_write_occurrence<T>(
    first: &Mutex<Option<T>>,
    recorded: &crate::host::TextureWriteEpoch,
    fresh: impl FnOnce() -> Option<T>,
) -> Option<T> {
    let initial = first.lock().unwrap_or_else(|e| e.into_inner()).take();
    if recorded.epoch.load(std::sync::atomic::Ordering::Acquire) != recorded.generation {
        return None;
    }
    match initial {
        Some(initial) => Some(initial),
        None => fresh(),
    }
}

/// The immutable write recipe belongs to the closed recording. Each
/// submission receives its own prepared token and baseline; abandoning
/// that submission cannot cancel another occurrence or the last committed
/// output. Pin the exact guest wrapper and native copy through Reset.
pub(crate) struct RecordedHostWrite {
    info: HostWrittenInfo,
    copy: Arc<crate::resource::HostTexture>,
    pin: Arc<crate::resource::TextureIdentityPin>,
    recorded: crate::host::TextureWriteEpoch,
    first: Mutex<Option<PendingHostWrite>>,
}

impl RecordedHostWrite {
    pub(crate) fn native_copy(&self) -> &crate::resource::HostTexture { &self.copy }

    fn new(first: PendingHostWrite) -> Self {
        Self {
            info: first.info,
            copy: first.copy.clone(),
            pin: first.pin.clone(),
            recorded: crate::host::TextureWriteEpoch {
                epoch: first.list_epoch.clone(),
                generation: first.list_generation,
            },
            first: Mutex::new(Some(first)),
        }
    }

    pub(crate) fn prepare_occurrence(&self) -> Option<PendingHostWrite> {
        let mut pending = next_host_write_occurrence(&self.first, &self.recorded, || {
            // The title may have overwritten the backing memory between
            // executions. Use the newly observed invalidation generation,
            // but never adopt a different guest wrapper or native copy.
            let generation = self.copy.host_written_generation.load(std::sync::atomic::Ordering::Acquire);
            PendingHostWrite::new_pinned(self.info, self.copy.clone(), generation,
                self.recorded.clone(), self.pin.clone())
        })?;
        pending.prepare();
        pending.prepared.then_some(pending)
    }
}

impl Drop for PendingHostWrite {
    fn drop(&mut self) {
        if self.committed {
            return;
        }
        let mut map = HOST_WRITTEN_AT.lock().unwrap_or_else(|e| e.into_inner());
        cancel_pending_host_write(&mut map, (self.info.at, self.token));
    }
}

fn cancel_pending_host_write(
    map: &mut std::collections::BTreeMap<(u64, u64), HostWrittenRecord>,
    key: (u64, u64),
) {
    if map.get(&key).is_some_and(|record| record.submission == 0) {
        map.remove(&key);
    }
}

fn commit_pending_host_write(
    map: &mut std::collections::BTreeMap<(u64, u64), HostWrittenRecord>,
    key: (u64, u64),
    submission: u64,
) -> bool {
    if submission == 0 { return false; }
    let Some(record) = map.get(&key).filter(|record| record.submission == 0) else {
        return false;
    };
    let info = record.info;
    let copy = record.copy.clone();
    let keys: Vec<_> = map.iter()
        .filter(|(other, record)| **other != key && record.submission != 0
            && host_written_range_overlaps(record.info, info.at, info.bytes))
        .map(|(&other, _)| other)
        .collect();
    // Never let a delayed callback supersede a newer ordered write.
    if keys.iter().any(|key| map[key].submission > submission) { return false; }
    for other in keys {
        if let Some(record) = map.remove(&other)
            && let Some(old) = record.copy.upgrade()
            && !std::sync::Weak::ptr_eq(&record.copy, &copy)
        {
            // Do not invalidate other pending recordings of that identity:
            // their own later submission can establish a new valid output.
            old.host_written.store(false, std::sync::atomic::Ordering::Release);
        }
    }
    map.get_mut(&key).expect("validated pending write").submission = submission;
    true
}

/// Invalidates host-written output when title memory in `[at, at + len)` is
/// written or remapped. The recorded address range is exact; the native copy
/// is cleared before a later consumer can skip its upload.
pub(crate) fn invalidate_host_written_range(at: usize, len: usize) {
    if len == 0 {
        return;
    }
    let start = at as u64;
    let Some(end) = start.checked_add(len as u64) else {
        invalidate_all_host_written();
        return;
    };
    let mut map = HOST_WRITTEN_AT.lock().unwrap_or_else(|e| e.into_inner());
    let keys: Vec<_> = map.iter()
        .filter(|(_, record)| host_written_range_overlaps(record.info, start, end.saturating_sub(start)))
        .map(|(&base, _)| base)
        .collect();
    for key in keys {
        if let Some(record) = map.remove(&key)
            && let Some(copy) = record.copy.upgrade()
        {
            invalidate_host_written_state(&copy.host_written, &copy.host_written_generation);
        }
    }
}

/// A deferred title-memory step runs before the GPU command lists in its
/// submission. It invalidates committed outputs from earlier submissions;
/// pending outputs in other lists will execute after the step and survive.
pub(crate) fn invalidate_committed_host_written_range(at: usize, len: usize) {
    if len == 0 {
        return;
    }
    let start = at as u64;
    let Some(end) = start.checked_add(len as u64) else {
        invalidate_committed_all_host_written();
        return;
    };
    let mut map = HOST_WRITTEN_AT.lock().unwrap_or_else(|e| e.into_inner());
    let keys: Vec<_> = map.iter()
        .filter(|(_, record)| record.submission != 0
            && host_written_range_overlaps(record.info, start, end.saturating_sub(start)))
        .map(|(&base, _)| base)
        .collect();
    for key in keys {
        if let Some(record) = map.remove(&key)
            && let Some(copy) = record.copy.upgrade()
        {
            // Pending writes execute after this step. Do not invalidate
            // their generation merely because the earlier output is gone.
            copy.host_written.store(false, std::sync::atomic::Ordering::Release);
        }
    }
}

/// Cancels pending host-written publications from earlier
/// generations of one list. A write recorded after the title step carries
/// the new generation and remains eligible for publication.
pub(crate) fn invalidate_host_written_list(
    epoch: &std::sync::Arc<std::sync::atomic::AtomicU64>,
    generation: u64,
) {
    let mut map = HOST_WRITTEN_AT.lock().unwrap_or_else(|e| e.into_inner());
    let keys: Vec<_> = map.iter()
        .filter(|(_, record)| {
            record.submission == 0 && std::sync::Arc::ptr_eq(&record.list_epoch, epoch)
                && record.list_generation != generation
        })
        .map(|(&base, _)| base)
        .collect();
    for key in keys {
        cancel_pending_host_write(&mut map, key);
    }
}

/// A write whose destination cannot be identified invalidates every
/// persistent host-written result because no safe range can be proved.
pub(crate) fn invalidate_all_host_written() {
    let mut map = HOST_WRITTEN_AT.lock().unwrap_or_else(|e| e.into_inner());
    for (_, record) in std::mem::take(&mut *map) {
        if let Some(copy) = record.copy.upgrade() {
            invalidate_host_written_state(&copy.host_written, &copy.host_written_generation);
        }
    }
}

/// Unknown deferred writes cancel committed outputs from earlier submissions;
/// pending outputs in other lists still execute after the deferred step.
pub(crate) fn invalidate_committed_all_host_written() {
    let mut map = HOST_WRITTEN_AT.lock().unwrap_or_else(|e| e.into_inner());
    let keys: Vec<_> = map.iter()
        .filter(|(_, record)| record.submission != 0)
        .map(|(&base, _)| base)
        .collect();
    for key in keys {
        if let Some(record) = map.remove(&key)
            && let Some(copy) = record.copy.upgrade()
        {
            copy.host_written.store(false, std::sync::atomic::Ordering::Release);
        }
    }
}

pub(crate) fn invalidate_host_written_resource(resource: usize) {
    let mut map = HOST_WRITTEN_AT.lock().unwrap_or_else(|e| e.into_inner());
    let keys: Vec<_> = map.iter()
        .filter(|(_, record)| record.info.resource == resource)
        .map(|(&base, _)| base)
        .collect();
    for key in keys {
        if let Some(record) = map.remove(&key)
            && let Some(copy) = record.copy.upgrade()
        {
            invalidate_host_written_state(&copy.host_written, &copy.host_written_generation);
        }
    }
}

/// A list-local GPU write is visible to reads in that same list immediately,
/// but its native serial becomes globally host-written only at submission.
pub(crate) fn host_written_on_list(
    list: &HostList,
    resource: This,
    copy: &std::sync::Arc<crate::resource::HostTexture>,
    write: TextureWrite,
) {
    let list_epoch = list.note_texture_written_generation(copy.serial, write);
    list.note_snapshot_write(copy);
    if write != TextureWrite::Whole {
        return;
    }
    let identity_generation = copy.host_written_generation.load(std::sync::atomic::Ordering::Acquire);
    let Some(info) = host_written_info(resource) else {
        return;
    };
    if copy.host_written_generation.load(std::sync::atomic::Ordering::Acquire) != identity_generation {
        return;
    }
    let Some(pending) = PendingHostWrite::new(info, copy.clone(), identity_generation, list_epoch.clone()) else {
        return;
    };
    list.record_host_write(RecordedHostWrite::new(pending));
}

/// Whether this exact current native serial has a host write from a list
/// that was submitted. Unlike the old title-address set, this cannot be
/// poisoned by a dropped recording or a replaced native resource.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum HostWriteVisibility {
    Missing,
    Ordered(u64),
    GpuComplete(u64),
}

fn host_write_visibility_at(submission: u64, finished: u64) -> HostWriteVisibility {
    if submission == 0 {
        HostWriteVisibility::Missing
    } else if submission <= finished {
        HostWriteVisibility::GpuComplete(submission)
    } else {
        HostWriteVisibility::Ordered(submission)
    }
}

// Ordered output is safe to retain and to consume on the same direct queue.
// It is not proof of completion for a different queue or CPU reader.
pub(crate) fn host_wrote(resource: usize) -> bool {
    host_write_visibility(resource) != HostWriteVisibility::Missing
}

pub(crate) fn host_wrote_exact(resource: usize, expected: &Arc<crate::resource::HostTexture>) -> bool {
    host_write_visibility_exact(resource, expected) != HostWriteVisibility::Missing
}

pub(crate) fn host_write_visibility(resource: usize) -> HostWriteVisibility {
    let Some(copy) = crate::resource::existing_ordinary_copy(resource as This) else { return HostWriteVisibility::Missing };
    host_write_visibility_exact(resource, &copy)
}

fn host_write_visibility_exact(resource: usize, expected: &Arc<crate::resource::HostTexture>) -> HostWriteVisibility {
    use std::sync::atomic::Ordering::Acquire;
    let record = HOST_WRITTEN_AT.lock().unwrap_or_else(|e| e.into_inner()).values()
        .find(|record| record.info.resource == resource && record.submission != 0
            && record.copy.as_ptr() == Arc::as_ptr(expected))
        .and_then(|record| record.copy.upgrade().map(|copy| (
            record.info,
            record.baseline,
            record.generation,
            record.token,
            record.submission,
            copy,
        )));
    let Some((info, baseline, generation, token, submission, copy)) = record else { return HostWriteVisibility::Missing };
    if !copy.host_written.load(Acquire) || copy.host_written_generation.load(Acquire) != generation {
        return HostWriteVisibility::Missing;
    }
    let Ok(start) = usize::try_from(info.at) else {
        invalidate_host_written_resource(resource);
        return HostWriteVisibility::Missing;
    };
    let Some(end) = usize::try_from(info.bytes).ok().and_then(|bytes| start.checked_add(bytes)) else {
        invalidate_host_written_resource(resource);
        return HostWriteVisibility::Missing;
    };
    let Some((_, written)) = crate::watch::writes_fresh(start, end, true) else {
        invalidate_host_written_range(start, end - start);
        return HostWriteVisibility::Missing;
    };
    if !host_write_watch_valid(baseline, Some(&written)) {
        invalidate_host_written_range(start, end - start);
        return HostWriteVisibility::Missing;
    }
    if copy.host_written.load(Acquire)
        && copy.host_written_generation.load(Acquire) == generation
        && HOST_WRITTEN_AT.lock().unwrap_or_else(|e| e.into_inner())
            .get(&(info.at, token)).is_some_and(|record| record.submission == submission)
    {
        host_write_visibility_at(submission, crate::host::submissions().1)
    } else {
        HostWriteVisibility::Missing
    }
}

/// The title memory of textures the host copied into, by address: bytes
/// and description words 4, 6, 7 and 8 (width, height, layers and levels,
/// format).

/// A texture the title placed at `address` (description words `desc`) was
/// made: says so once if it lies in the memory of a texture the host
/// copied into ([`host_written`]). Its own host copy is filled from title
/// memory, which the copy never reached: the copied texels are on the
/// card in the other texture, where no shader that reads this view finds
/// them.
pub(crate) fn placed_in_host_written(address: u64, desc: &[u32; 14]) {
    let hit = {
        let map = HOST_WRITTEN_AT.lock().unwrap_or_else(|e| e.into_inner());
        map.range(..=(address, u64::MAX))
            .rev()
            .find(|((at, _), record)| {
                record.submission != 0
                    && address < at.saturating_add(record.info.bytes)
            })
            .map(|((at, _), record)| (*at, record.info))
    };
    if let Some((at, info)) = hit {
        static SAID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        if SAID.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 200 {
            tracing::warn!(
                view_address = format_args!("{address:#x}"),
                view_offset = address - at,
                view_width = desc[4],
                view_height = desc[6],
                view_layers_levels = format_args!("{:#x}", desc[7]),
                view_format = desc[8],
                copied_address = format_args!("{at:#x}"),
                copied_bytes = info.bytes,
                copied_width = info.width,
                copied_height = info.height,
                copied_layers_levels = format_args!("{:#x}", info.layers_levels),
                copied_format = info.format,
                "HERO LEAD: a placed texture view lies in the memory of a texture the host copied into: it is filled from title memory, which the copy never reached"
            );
        }
    }
}

/// The title released a resource.
pub(crate) fn forget(resource: usize) {
    // Releasing a view is not a notification that its backing allocation
    // was freed. Only invalidate this resource's own record here.
    invalidate_host_written_resource(resource);
    let mut map = STAGING.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(map) = map.as_mut() {
        map.remove(&resource);
    }
    // Its memory may be given to other textures now (run 177: most of the
    // "HERO LEAD" lines were views in memory a released texture had held).
    let mut through = THROUGH.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(through) = through.as_mut() {
        through.remove(&resource);
    }
}

/// Whether `resource`'s host copy takes its contents from title memory:
/// a texture the host GPU does not render to or write.
pub(crate) fn title_written(texture: &ID3D12Resource) -> bool {
    const TARGET_DEPTH_UNORDERED: i32 = 0x7;
    // SAFETY: a live resource.
    unsafe { texture.GetDesc() }.Flags.0 & TARGET_DEPTH_UNORDERED == 0
}

fn host_write_ready(list_written: bool, submitted_written: bool) -> bool {
    list_written || submitted_written
}

/// Records, once per list, the copy of `resource`'s staging buffer into
/// its host copy, and the detiling that refreshes the staging buffer at
/// submission if the memory changed. Leaves the texture in the copy
/// destination state.
pub(crate) fn upload(list: &HostList, resource: This, texture: &ID3D12Resource) -> bool {
    use windows::core::Interface;
    let Some(copy) = crate::resource::host_copy(resource) else { return false };
    if copy.texture.as_raw() != texture.as_raw() {
        return false;
    }
    upload_from_copy(list, resource, 0, copy.clone());
    list.texture_prepared(copy.serial, 0)
        || (!ahead::publication_deferred(&copy)
            && host_write_ready(list.has_whole_texture_write(copy.serial), host_wrote_exact(resource as usize, &copy)))
}

/// A recorded whole-resource write establishes list-local content, but
/// cannot itself promote an uninitialized worker/recovery identity.
pub(crate) fn full_host_write(list: &HostList, resource: This, copy: &std::sync::Arc<crate::resource::HostTexture>) {
    if !ahead::publication_deferred(copy) || list.texture_prepared(copy.serial, 0) {
        list.note_texture_prepared(copy.serial, 0);
    }
    host_written_on_list(list, resource, copy, TextureWrite::Whole);
}

thread_local! {
    /// The thread records uploads for a draw that bakes from them.
    pub(crate) static BAKING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// The thread records the upload of a texture picked by index, of which
    /// that many bytes were found mapped just now (`u64::MAX`: not asked).
    pub(crate) static PICKING: std::cell::Cell<Option<u64>> = const { std::cell::Cell::new(None) };
}

/// Whether a staging buffer made for one upload of a texture picked by index
/// is filled without asking the write watch and the guards
/// (`VICTORY_TEXTURE_ONCE=0`: with, as before). What they say is for the next
/// refresh, and there is none: the buffer goes with the upload. Asking guards
/// the texture's blocks (a change of protection, under the lock every other
/// refresh wants), and the title's next write there faults to open them.
fn once() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_ONCE").is_none_or(|v| v != "0"))
}

/// A 128-bit digest of `bytes`, to tell a texture's memory changed: four
/// lanes of folded multiplications over 64 bytes at a time. (Not a
/// cryptographic one, which took 0.27 ms a megabyte, four times the detiling
/// it was to spare; nobody makes up textures to collide.)
pub(crate) fn digest(bytes: &[u8]) -> Digest {
    let mut state = DigestLanes::new();
    let mut blocks = bytes.chunks_exact(64);
    for block in &mut blocks {
        state.step(block.try_into().unwrap_or(&[0; 64]));
    }
    state.finish(blocks.remainder(), bytes.len())
}

struct DigestLanes([u64; 4]);

impl DigestLanes {
    const K: [u64; 8] = [
        0xa076_1d64_78bd_642f,
        0xe703_7ed1_a0b4_28db,
        0x8ebc_6af0_9c88_c6e3,
        0x5899_65cc_7537_4cc3,
        0x1d8e_4e27_c47d_124f,
        0xeb44_acca_b455_d165,
        0x9e37_79b9_7f4a_7c15,
        0xc2b2_ae3d_27d4_eb4f,
    ];
    #[inline]
    fn fold(a: u64, b: u64) -> u64 {
        let p = u128::from(a) * u128::from(b);
        p as u64 ^ (p >> 64) as u64
    }

    fn new() -> Self { Self([Self::K[0], Self::K[1], Self::K[2], Self::K[3]]) }

    #[inline]
    fn step(&mut self, block: &[u8; 64]) {
        let k = Self::K;
        for (i, lane) in self.0.iter_mut().enumerate() {
            let a = u64::from_le_bytes(block[16 * i..16 * i + 8].try_into().unwrap());
            let b = u64::from_le_bytes(block[16 * i + 8..16 * i + 16].try_into().unwrap());
            // (What went in is added again: a product with a factor of zero
            // forgets neither the lane nor the block.)
            *lane = Self::fold(a ^ k[4 + i], b ^ *lane).wrapping_add(a.rotate_left(23) ^ lane.rotate_left(41)) ^ b;
        }
    }

    fn finish(mut self, rest: &[u8], len: usize) -> Digest {
        let mut last = [0u8; 64];
        last[..rest.len()].copy_from_slice(rest);
        self.step(&last);
        let lanes = self.0;
        let k = Self::K;
        let len = len as u64;
        let low = Self::fold(lanes[0] ^ k[1], lanes[1] ^ len) ^ Self::fold(lanes[2] ^ k[3], lanes[3] ^ k[5]);
        let high = Self::fold(lanes[0].rotate_left(32) ^ k[6], lanes[2] ^ len) ^ Self::fold(lanes[1].rotate_left(32) ^ k[7], lanes[3] ^ k[2]);
        Digest(u128::from(low) << 64 | u128::from(high))
    }
}

/// Hash exactly one canonical source block using a bounded scratch.
/// All nonfinal reads are aligned to the digest's 64-byte steps.
/// Keep one padded terminal step even when the length is a multiple of 64.
fn digest_read(len: usize, scratch: &mut [u8],
    mut read: impl FnMut(usize, &mut [u8]) -> Option<()>) -> Option<Digest> {
    if len <= scratch.len() {
        let out = &mut scratch[..len];
        if len != 0 { read(0, out)?; }
        return Some(digest(out));
    }
    let stride = scratch.len() / 64 * 64;
    if stride == 0 { return None; }
    let mut state = DigestLanes::new();
    let mut at = 0;
    while at < len {
        let bytes = (len - at).min(stride);
        let out = &mut scratch[..bytes];
        read(at, out)?;
        let mut blocks = out.chunks_exact(64);
        for block in &mut blocks { state.step(block.try_into().ok()?); }
        at += bytes;
        if at == len { return Some(state.finish(blocks.remainder(), len)); }
    }
    None
}

/// See [`digest`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Digest(u128);

/// [`upload`] of the levels from `first` on, the ones a view shows: of a
/// texture the title placed there may be no memory of the larger ones, and
/// what lies there is another texture's. (After victory-amd 4436f8f1.)
/// Whether `list` has recorded [`upload_from`]'s upload of `resource`
/// from level `first` (or been asked to: see [`UPLOAD_STAGED`]).
pub(crate) fn upload_listed(list: &HostList, resource: This, first: u32) -> bool {
    let first = if crate::resource::held_only() { first } else { 0 };
    crate::resource::made_copy(resource).is_some_and(|copy| list.texture_prepared(copy.serial, first))
}

thread_local! {
    /// Set by [`upload_from`] when it found or made the texture's staging
    /// buffer (its upload is recorded or checked at submission): for a
    /// caller that must know the upload happened.
    pub(crate) static UPLOAD_STAGED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

pub(crate) fn upload_from(list: &HostList, resource: This, first: u32) {
    let Some(copy) = crate::resource::host_copy(resource) else {
        crate::residency::note_staging_deferred();
        return;
    };
    upload_from_copy(list, resource, first, copy);
}

/// Queues a required ordinary-generation upload on this submission's
/// prelude, regardless of `VICTORY_PRELUDE_UPLOADS`. Used only after a sparse
/// descriptor was rewritten in an unsubmitted private span: the main list is
/// already closed, so the generic direct-to-main-list path is not valid.
pub(crate) fn upload_from_copy_required(
    list: &HostList,
    resource: This,
    first: u32,
    copy: Arc<crate::resource::HostTexture>,
    identity: Arc<crate::resource::TextureIdentityPin>,
    settled: Option<&crate::host::SettledPrivateSubmission<'_>>,
) -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    // This intent is appended after submission admission. A fresh ring
    // receipt here would restamp an already recorded sparse consumer.
    if crate::port::ring_fill_tracking() { return false; }
    if first != 0 {
        return false;
    }
    let state = copy.ahead.load(std::sync::atomic::Ordering::Acquire);
    if copy.tiled.is_some()
        || copy.base != 0
        || copy.pooled
        || !copy.ahead_committed
        || !ahead::snapshot_owned(state)
        || !ahead::ordinary_upload_allowed(&copy.ahead)
        || !crate::resource::existing_copy_for(resource, &copy).is_some()
        || crate::resource::has_alias_target(resource)
    {
        return false;
    }
    if list.has_required_ordinary_prelude(&copy) {
        return true;
    }
    let Some(staging) = staging_for_recovery(resource, &copy, 0, settled)
        .filter(|staging| staging.strict_snapshot && ahead_snapshot_covers(resource, &copy, staging, 0))
    else {
        crate::residency::note_staging_deferred();
        return false;
    };
    staging.once.store(false, Relaxed);
    staging.used.store(crate::host::moment(), Relaxed);
    if no_wait() && fill_unlocked() {
        let there = match PICKING.get() {
            Some(there) if there != u64::MAX => there,
            _ => mapped_bytes(staging.memory, staging.read),
        };
        staging.expected.store(there, Relaxed);
    }
    list.defer_prelude_upload(PreludeUpload {
        staging: staging.clone(),
        copy: copy.clone(),
        reserved: None,
        reserved_coverage: None,
        reserved_mapped: None,
        reserved_refresh: None,
        reserved_mapping: None,
        strict: true,
        required_fallback: true,
        strict_source: None,
        reserved_source: None,
        reserved_transfer: None,
        _identity: Some(identity),
    });
    list.note_texture_prepared(copy.serial, 0);
    list.first_use(resource as usize);
    UPLOAD_STAGED.set(true);
    true
}

pub(crate) fn upload_from_copy(list: &HostList, resource: This, first: u32, copy: Arc<crate::resource::HostTexture>) {
    if copy.tiled.is_some() && copy.sparse_source.is_some() {
        // Published immutable sparse snapshots are read only through
        // range-pinned SRVs. Generic uploads must not mark their entire
        // mip chain prepared, or overwrite it for a different consumer.
        crate::residency::note_staging_deferred();
        return;
    }
    // Ordinary prelude uploads also refresh title-backed staging at submit.
    // Acquire the Resource lease before inspecting or mapping its backing;
    // the sparse-fallback path has its own required lease handoff below.
    let deferred_identity = if prelude_uploads() && !BAKING.get()
        && !ahead::snapshot_owned(copy.ahead.load(std::sync::atomic::Ordering::Acquire))
        && crate::resource::OnDemand::from_copy(&copy).is_none()
    {
        let Some(pin) = crate::resource::pin_texture_identity(resource, &copy) else {
            crate::residency::note_staging_deferred();
            return;
        };
        Some(Arc::new(pin))
    } else {
        None
    };
    let first = if crate::resource::held_only() { first } else { 0 };
    if !ahead::ordinary_upload_allowed(&copy.ahead)
        || !crate::resource::existing_copy_for(resource, &copy).is_some()
    {
        crate::residency::note_staging_deferred();
        return;
    }
    if list.texture_prepared(copy.serial, first) {
        UPLOAD_STAGED.set(true);
        return;
    }
    // Same-list writes are visible to later reads in this recording. A
    // submitted write is visible to later lists on the same ordered queue.
    // Neither shortcut is allowed to bypass a refused ahead recovery.
    if !ahead::publication_deferred(&copy)
        && host_write_ready(list.has_whole_texture_write(copy.serial), host_wrote_exact(resource as usize, &copy))
    {
        // A qualified whole native write is already prepared. The strict
        // dynamic descriptor check must distinguish this from a failed upload.
        if ahead::snapshot_owned(copy.ahead.load(std::sync::atomic::Ordering::Acquire)) {
            list.note_texture_prepared(copy.serial, first);
            UPLOAD_STAGED.set(true);
        }
        return;
    }
    // Provenance belongs to the native identity, not a cache entry or its
    // first ordinary consumer. Always take a full immutable snapshot.
    if ahead::snapshot_owned(copy.ahead.load(std::sync::atomic::Ordering::Acquire)) {
        let Some(identity) = crate::resource::pin_texture_identity(resource, &copy).map(Arc::new) else {
            crate::residency::note_staging_deferred();
            return;
        };
        let Some(staging) = staging(resource, &copy, 0)
            .filter(|s| s.strict_snapshot && ahead_snapshot_covers(resource, &copy, s, first))
        else {
            crate::residency::note_staging_deferred();
            return;
        };
        use std::sync::atomic::Ordering::Relaxed;
        staging.once.store(false, std::sync::atomic::Ordering::Relaxed);
        staging.used.store(crate::host::moment(), std::sync::atomic::Ordering::Relaxed);
        if no_wait() && fill_unlocked() {
            let there = match PICKING.get() {
                Some(there) if there != u64::MAX => there,
                _ => mapped_bytes(staging.memory, staging.read),
            };
            staging.expected.store(there, Relaxed);
        }
        // Refresh at submission, after all preceding title-memory writes.
        // The prelude records this upload before the list executes and notes
        // exactly the bytes it copied, even when wide texture refresh is on.
        list.defer_prelude_upload(PreludeUpload { staging: staging.clone(), copy: copy.clone(), reserved: None, reserved_coverage: None, reserved_mapped: None, reserved_refresh: None, reserved_mapping: None, strict: true, required_fallback: false, strict_source: None, reserved_source: None, reserved_transfer: None, _identity: Some(identity) });
        list.note_texture_prepared(copy.serial, 0);
        list.first_use(resource as usize);
        UPLOAD_STAGED.set(true);
        return;
    }
    // host_copy admitted this exact identity to ordinary consumers before
    // exposing it. Never bypass that gate using a native pointer.
    let Some(staging) = staging(resource, &copy, first) else {
        crate::residency::note_staging_deferred();
        return;
    };
    // Reserved textures never use the mutable ordinary staging buffer as
    // a copy source. Their physical mapping must be paired with a complete,
    // independently frozen source at the corresponding queue boundary.
    if let Some(on_demand) = crate::resource::OnDemand::from_copy(&copy) {
        let Some(pin) = crate::resource::pin_texture_identity(resource, &copy) else {
            crate::residency::note_staging_deferred();
            return;
        };
        if !staging.reserved_shape(&copy, &on_demand) {
            crate::residency::note_staging_deferred();
            return;
        }
        staging.used.store(crate::host::moment(), std::sync::atomic::Ordering::Relaxed);
        list.defer_prelude_upload(PreludeUpload {
            staging, copy: copy.clone(),
            reserved: Some(Arc::new(ReservedRecording {
                resource: resource as usize, _pin: pin, on_demand, bake: BAKING.get(),
            })),
            reserved_coverage: None, reserved_mapped: None, reserved_refresh: None, reserved_mapping: None, strict: false, required_fallback: false, strict_source: None, reserved_source: None, reserved_transfer: None, _identity: None,
        });
        list.note_texture_prepared(copy.serial, 0);
        list.first_use(resource as usize);
        UPLOAD_STAGED.set(true);
        return;
    }
    let prepared = || {
        list.note_texture_prepared(copy.serial, first);
        list.first_use(resource as usize);
        UPLOAD_STAGED.set(true);
    };
    use std::sync::atomic::Ordering::Relaxed;
    let baking = BAKING.get();
    if baking {
        staging.exact.store(true, Relaxed);
    }
    let picking = PICKING.get();
    if picking.is_none() {
        // A draw samples it through a table: kept and checked from here on.
        staging.once.store(false, Relaxed);
    }
    staging.used.store(crate::host::moment(), Relaxed);
    // The video decoder cycles CPU-written linear plane buffers. Keep a
    // dedicated per-list upload buffer through the list's GPU fence so
    // concurrent frames never overwrite each other or stall on staging hashes.
    if staging.movie_plane() {
        let (at, len) = staging.memory();
        let footprint = staging.footprints[0].Footprint;
        let pitch = footprint.RowPitch as usize;
        let bytes = pitch * staging.rows[0] as usize;
        let plane = staging.clone();
        let Some((source, base)) = list.plane_upload(bytes as u64, (at, len), move |dst,receipt| {
            fill_plane(&plane.layout, at, len, dst, bytes, pitch,receipt);
        }) else {
            once!("no upload buffer for a CPU-written movie plane");
            crate::residency::note_staging_deferred();
            return;
        };
        record_upload(list, resource, &copy, &staging, &source, base);
        staging.uploaded.store(true, Relaxed);
        prepared();
        return;
    }
    prepared();
    // With `VICTORY_PRELUDE_UPLOADS=1`: whether to upload is decided when
    // the list is submitted, after the check that refreshes the staging
    // buffer, and the copy goes on the list's prelude ([`PreludeUpload`]).
    if prelude_uploads() && !baking {
        if no_wait() && fill_unlocked() {
            let there = match picking {
                Some(there) if there != u64::MAX => there,
                _ => mapped_bytes(staging.memory, staging.read),
            };
            staging.expected.store(there, Relaxed);
        }
        list.defer_prelude_upload(PreludeUpload { staging, copy, reserved: None, reserved_coverage: None, reserved_mapped: None, reserved_refresh: None, reserved_mapping: None, strict: false, required_fallback: false, strict_source: None, reserved_source: None, reserved_transfer: None, _identity: deferred_identity });
        return;
    }
    // The host texture has the staging buffer's contents: only the check
    // at submission is left, and what it finds changed the next list that
    // samples the texture uploads (a frame late where every list of the
    // frame was recorded before that check). During a one-shot bake we
    // always record the copy so any change found at submission lands in
    // VRAM before the bake draw executes.
    if !crate::port::ring_fill_tracking() && !baking && staging.uploaded.load(Relaxed) && !staging.dirty.load(Relaxed) {
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::TexSkipped, 1);
        list.defer_texture(staging);
        return;
    }
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(crate::copystat::C::TexUploads, 1);
    if no_wait() && fill_unlocked() {
        let there = match picking {
            Some(there) if there != u64::MAX => there,
            _ => mapped_bytes(staging.memory, staging.read),
        };
        staging.expected.store(there, Relaxed);
    }
    record_upload(list, resource, &copy, &staging, staging.normal_buffer(), staging.base);
    // When the list is submitted, its copy takes what the staging buffer
    // holds by then: noted before the check below, which sets `dirty`
    // again if it detiles (the next list then uploads once more).
    {
        let staging = staging.clone();
        list.defer_host(move || {
            staging.uploaded.store(true, Relaxed);
            staging.dirty.store(false, Relaxed);
        });
    }
    // A host copy that took the place of one with fewer levels: the slots
    // that show that one are made again once this upload has run.
    if staging.first == staging.level0 && copy.grown.swap(false, Relaxed) {
        let start = staging.memory as u64;
        list.defer_host(move || crate::descriptor::host::levels_changed_after(start));
    }
    let noted = staging.clone();
    // Levels on demand (`crate::tiles`): after the check below, in the
    // order of this list's steps, and before the list is executed, the
    // levels the staging buffer holds as the title's are given the card's
    // memory if they have none. The list copies every level, so each one
    // given here is written whole by it (the rest are copies into no
    // memory, which the card drops).
    // Once per submission however many of its lists sample the texture.
    list.defer_texture(staging);
    list.defer_host(move || noted.note_held());
}

/// Whether title textures that lists sample are uploaded on each list's
/// prelude at submission, when the check that refreshes the staging buffer
/// has run, if it changed or was never uploaded (`VICTORY_PRELUDE_UPLOADS=1`;
/// off: the list records the upload when it samples the texture, if the
/// staging buffer was changed then, as before; bakes and movie planes keep
/// that either way).
///
/// Ported from Belobug/VIctory-Belobug-AMD 5d6bd84 ("Upload title textures
/// in submission prelude to fix frame-order & flickering"), where it is the
/// only way. Recorded when the list samples a texture, an upload is left out
/// if the staging buffer held what the host copy holds at that moment; the
/// check at submission may then find the memory changed and detile it, and
/// only the next list that samples the texture uploads that: a frame late
/// when every list of the frame was recorded before the check (a ring of
/// video buffers then shows an old picture, a texture streamed in shows the
/// last one for a frame). Decided at submission, the copy takes what the
/// check found, in the submission that samples it. A candidate of the
/// flicker at scene loads (analysis 6.12).
pub(crate) fn prelude_uploads() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PRELUDE_UPLOADS").is_some_and(|v| v == "1"))
}

/// Whether the prelude of the list being submitted records the upload into
/// a host texture ([`PreludeUpload::finish_refresh`]): `Some(first upload)`
/// when it was never uploaded or its staging buffer was detiled since the
/// last upload; `None` when the host texture holds what the staging buffer
/// holds. (Ported from Belobug/VIctory-Belobug-AMD 5d6bd84.)
fn claim_upload(uploaded: &std::sync::atomic::AtomicBool, dirty: &std::sync::atomic::AtomicBool) -> Option<bool> {
    use std::sync::atomic::Ordering::AcqRel;
    let was_uploaded = uploaded.swap(true, AcqRel);
    let was_dirty = dirty.swap(false, AcqRel);
    (!was_uploaded || was_dirty).then_some(!was_uploaded)
}

/// Full title-byte proof for one native identity, in ordinary queue order.
/// A sparse (zero-filled) upload initializes the texture but is not reusable
/// as evidence of unchanged title content.
type SnapshotProof = Option<(u32, Digest)>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SnapshotDecision {
    Copy(SnapshotProof),
    Reuse((u32, Digest)),
}

fn snapshot_decision(prior: SnapshotProof, current: SnapshotProof) -> SnapshotDecision {
    match current {
        Some(proof) if prior == Some(proof) => SnapshotDecision::Reuse(proof),
        _ => SnapshotDecision::Copy(current),
    }
}

/// Freeze only changed or partially readable bytes. A reused native
/// digest needs no upload allocation; a failed freeze supplies no proof.
fn freeze_snapshot_payload<T>(prior: SnapshotProof, first: u32, read: &[u8], got: usize,
    freeze: impl FnOnce(&[u8]) -> Option<T>) -> Option<(SnapshotDecision, Option<T>)> {
    let current = (got == read.len()).then(|| (first, digest(read)));
    let decision = snapshot_decision(prior, current);
    match decision {
        SnapshotDecision::Reuse(_) => Some((decision, None)),
        SnapshotDecision::Copy(_) => Some((decision, Some(freeze(read)?))),
    }
}

/// Assembly is serialized under the host submission lock. The prior
/// submission's proof is committed only after its signal; within a batch
/// earlier planned copies/writes override it in actual list order.
#[derive(Default)]
pub(crate) struct SnapshotPlan {
    planned: HashMap<u64, SnapshotProof>,
    reserved_sources: HashMap<u64, ReservedCoverage>,
}

/// A single native identity's state on entry to this occurrence. Rollback
/// must restore both the ordinary proof entry (including explicit None)
/// and the ordered sparse mapping predecessor, without touching another
/// serial or forgetting an earlier recording in the batch.
pub(crate) struct ReservedPlanCheckpoint {
    serial: u64,
    planned: Option<SnapshotProof>,
    source: Option<ReservedCoverage>,
}

impl SnapshotPlan {
    pub(crate) fn checkpoint_reserved(&self, serial: u64) -> ReservedPlanCheckpoint {
        ReservedPlanCheckpoint {
            serial,
            planned: self.planned.get(&serial).copied(),
            source: self.reserved_sources.get(&serial).copied(),
        }
    }

    /// Only after every frozen occurrence of this serial since the
    /// checkpoint has been dropped, BEFORE any mapping or queue send.
    pub(crate) fn rollback_reserved(&mut self, checkpoint: ReservedPlanCheckpoint) {
        let ReservedPlanCheckpoint { serial, planned, source } = checkpoint;
        match planned {
            Some(proof) => { self.planned.insert(serial, proof); },
            None => { self.planned.remove(&serial); },
        }
        match source {
            Some(coverage) => { self.reserved_sources.insert(serial, coverage); },
            None => { self.reserved_sources.remove(&serial); },
        }
    }

    fn prior(&self, serial: u64, submitted: SnapshotProof) -> SnapshotProof {
        self.planned.get(&serial).copied().unwrap_or(submitted)
    }

    fn copied(&mut self, serial: u64, held: SnapshotProof) {
        self.planned.insert(serial, held);
        self.reserved_sources.remove(&serial);
    }

    pub(crate) fn written(&mut self, serial: u64) {
        self.planned.insert(serial, None);
        self.reserved_sources.remove(&serial);
    }

    fn reserved_may_reuse(&self, serial: u64) -> bool {
        !self.planned.contains_key(&serial)
    }

    fn reserved_copied(&mut self, coverage: ReservedCoverage) {
        self.written(coverage.serial);
        self.reserved_sources.insert(coverage.serial, coverage);
    }
}

pub(crate) fn commit_snapshot(copy: &crate::resource::HostTexture, submission: u64, held: SnapshotProof) {
    if submission != 0 && submission != u64::MAX {
        let mut proof = copy.holds.lock().unwrap_or_else(|e| e.into_inner());
        *proof = held;
        copy.snapshot_after.store(submission, std::sync::atomic::Ordering::Release);
    }
}

/// A title texture a list samples, its upload decided at the list's
/// submission ([`prelude_uploads`]): its staging buffer, its host copy (both
/// held by the list until it is reset), and its levels on demand. (Ported
/// from Belobug/VIctory-Belobug-AMD 5d6bd84, without its texture store's
/// prefill, which this tree does not have.)
#[derive(Clone)]
pub(crate) struct PreludeUpload {
    staging: Arc<Staging>,
    pub(crate) copy: Arc<crate::resource::HostTexture>,
    reserved: Option<Arc<ReservedRecording>>,
    reserved_coverage: Option<ReservedCoverage>,
    // Fresh per frozen submission occurrence, not shared by the original
    // recording and every execution of that recording.
    reserved_mapped: Option<Arc<std::sync::atomic::AtomicU32>>,
    reserved_refresh: Option<Arc<crate::tiles::RefreshPermit>>,
    // One physical reservation per frozen occurrence. Cloning the
    // PreludeUpload cannot duplicate ownership or send the mapping twice.
    reserved_mapping: Option<Arc<Mutex<Option<FrozenMapping>>>>,
    /// A worker/recovery handoff is re-read at submission, and any changed
    /// upload has its own fence-retained immutable source.
    strict: bool,
    // Only sealed sparse-to-ordinary recovery requires this additional
    // replay proof. Normal ahead uploads also retain an identity pin.
    required_fallback: bool,
    strict_source: Option<StrictPreludeSource>,
    // One shared source slot per fresh reserved occurrence. Only an
    // accepted native recording pins it to the list. A COPY-only transfer
    // retains its own clone and can clear it after its exact fence lands.
    reserved_source: Option<Arc<Mutex<Option<crate::host::FrozenCopySource>>>>,
    reserved_transfer: Option<Arc<ahead::ReservedTransfer>>,
    /// Keeps the guest resource and its backing alive through strict
    /// submission-time source refresh for an ordinary sparse fallback.
    _identity: Option<Arc<crate::resource::TextureIdentityPin>>,
}

/// The direct prelude is the first native recording to name this source.
/// Retain its exact owner before recording, not during fallible preparation.
fn record_reserved_direct_source<T>(source: &Arc<Mutex<Option<T>>>,
    retain: impl FnOnce(Arc<Mutex<Option<T>>>), record: impl FnOnce(&mut T)) -> Option<()> {
    // Do not nest the source lock with the recording's deferred lock.
    retain(source.clone());
    let mut source = source.lock().unwrap_or_else(|e| e.into_inner());
    record(source.as_mut()?);
    Some(())
}

/// The exact immutable source of one strict ordinary occurrence. A
/// pooled slice is just as exclusive as a ring lease, but cannot be
/// returned to the pool until the ordinary list's readers retire.
pub(crate) struct StrictCopySource {
    buffer: ID3D12Resource,
    base: u64,
    bytes: u64,
    owner: StrictCopyOwner,
}

#[derive(Clone)]
enum StrictPreludeSource {
    Legacy(ID3D12Resource, u64),
    Pooled(Arc<Mutex<Option<StrictPooledSource>>>),
}

enum StrictCopyOwner {
    Frozen(crate::host::FrozenCopySource),
    Pooled(StrictStagingOwner),
}

struct StrictStagingOwner {
    piece: Option<crate::pool::StagingPiece>,
    published: bool,
}

/// A prepared strict pool slice, distinct from ring and dedicated sources.
/// Moving it into a receipt cannot accidentally retire a legacy source.
struct StrictPooledSource {
    buffer: ID3D12Resource,
    base: u64,
    owner: StrictStagingOwner,
}

impl StrictPooledSource {
    fn mark_recorded(&mut self) {
        assert!(!self.owner.published && self.owner.piece.is_some(), "strict pooled source recorded twice");
        self.owner.published = true;
    }

    /// Only the exact accepted native DIRECT fence may invoke this.
    fn release_completed(mut self) {
        assert!(self.owner.published, "strict pooled source was not recorded");
        let piece = self.owner.piece.take().expect("strict pooled receipt consumed twice");
        drop(self);
        // SAFETY: the only native reader was the occurrence's prelude;
        // its successful queue signal has completed. No replay uses it.
        unsafe { piece.return_private_completed(); }
    }
}

impl Drop for StrictStagingOwner {
    fn drop(&mut self) {
        if !self.published && let Some(piece) = self.piece.take() {
            // SAFETY: no command recording has been given this exact
            // slice. The only potential reader was its local CPU detile.
            unsafe { piece.return_private_completed(); }
        }
        // Published pieces use the normal conservative staging Drop.
    }
}

impl StrictCopySource {
    pub(crate) fn frozen(source: crate::host::FrozenCopySource, bytes: u64) -> Self {
        Self { buffer: source.buffer.clone(), base: source.base, bytes,
            owner: StrictCopyOwner::Frozen(source) }
    }

    pub(crate) fn pooled(piece: crate::pool::StagingPiece, buffer: ID3D12Resource,
        base: u64, bytes: u64, data: *mut u8) -> Option<(Self, *mut u8)> {
        let source = Self { buffer, base, bytes, owner: StrictCopyOwner::Pooled(
            StrictStagingOwner { piece: Some(piece), published: false }) };
        if data.is_null() || !source.matches(bytes, true) { return None; }
        Some((source, data))
    }

    fn matches(&self, bytes: u64, bounded: bool) -> bool {
        if self.bytes != bytes { return false; }
        match &self.owner {
            StrictCopyOwner::Frozen(source) => {
                if !source.matches(bytes) { return false; }
            }
            StrictCopyOwner::Pooled(owner) => {
                if owner.piece.is_none() { return false; }
            }
        }
        if bounded || matches!(&self.owner, StrictCopyOwner::Pooled(_)) {
            ahead::immutable_copy_source(&self.buffer, self.base, bytes)
        } else {
            ahead::private_source_bounds(self.base, bytes, unsafe { self.buffer.GetDesc() }.Width)
        }
    }

    fn retain(self, list: &HostList) -> StrictPreludeSource {
        let Self { buffer, base, bytes, owner } = self;
        match owner {
            StrictCopyOwner::Pooled(owner) => {
                // Only the prepared occurrence owns this unissued piece.
                // Recording, not preparation, establishes its list pin.
                StrictPreludeSource::Pooled(Arc::new(Mutex::new(Some(
                    StrictPooledSource { buffer, base, owner }))))
            }
            owner => {
                let region = StrictPreludeSource::Legacy(buffer.clone(), base);
                list.keep_descriptor_pin(Arc::new(Self { buffer, base, bytes, owner }));
                region
            }
        }
    }
}

/// Result of preparing a deferred texture upload. Reuse is a valid no-op;
/// Refused means the recorded consumer needs an ordinary descriptor fallback
/// before its command list may be submitted.
pub(crate) enum PreludeRefresh {
    Reuse,
    Upload(bool),
    Refused,
}

/// The source wrapper, heap backing and native destination stay alive until
/// the actual recording lands. A title address is never a generation token.
struct ReservedRecording {
    resource: usize,
    _pin: crate::resource::TextureIdentityPin,
    on_demand: crate::resource::OnDemand,
    bake: bool,
}

/// Evidence produced only after every destination subresource was initialized
/// in a private upload allocation. Held bits refer only to fully read source
/// levels; missing levels (including siblings in the packed tail) are zero.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ReservedCoverage {
    serial: u64,
    initialized: u32,
    held: u32,
    digest: Digest,
}

/// Earlier frozen occurrences in this submission can supply a mapping
/// predecessor for the SAME held mask, but not for a larger/changed mask.
/// Content equality and physical ownership are separate decisions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ReservedSourceDecision {
    First,
    ReuseOrdered,
    CopyOrdered,
    Refuse,
}

fn reserved_source_decision(prior: Option<ReservedCoverage>, may_reuse: bool,
    serial: u64, held: u32, digest: Digest) -> ReservedSourceDecision {
    match prior {
        Some(prior) if prior.serial == serial && prior.held == held && held != 0 => {
            if prior.digest == digest { ReservedSourceDecision::ReuseOrdered }
            else { ReservedSourceDecision::CopyOrdered }
        }
        None if may_reuse => ReservedSourceDecision::First,
        _ => ReservedSourceDecision::Refuse,
    }
}

enum FrozenMapping {
    New(crate::tiles::MappingReservation),
    Ordered,
}

enum ReservedFreeze {
    Reuse,
    Copy {
        coverage: ReservedCoverage,
        source: crate::host::FrozenCopySource,
        permit: crate::tiles::RefreshPermit,
        mapping: FrozenMapping,
    },
}

static RESERVED_SUBMITTED_UPLOAD_BYTES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Logical copy payload, excluding alignment/pitch padding. An unsupported
/// copy is counted separately rather than silently estimating its bytes.
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub(crate) struct UploadTraffic {
    bytes: u64,
    unmeasured: u64,
}

impl UploadTraffic {
    fn add_copy(&mut self, bytes: Option<u64>) {
        match bytes {
            Some(bytes) => self.bytes = self.bytes.saturating_add(bytes),
            None => self.unmeasured = self.unmeasured.saturating_add(1),
        }
    }

    pub(crate) fn add(&mut self, other: Self) {
        self.bytes = self.bytes.saturating_add(other.bytes);
        self.unmeasured = self.unmeasured.saturating_add(other.unmeasured);
    }

    pub(crate) fn publish(self, counters: &[std::sync::atomic::AtomicU64; 2]) {
        use std::sync::atomic::Ordering::Relaxed;
        for (counter, value) in counters.iter().zip([self.bytes, self.unmeasured]) {
            counter.fetch_add(value, Relaxed);
        }
    }
}

static ORDINARY_LOGICAL_UPLOAD: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];
static RESERVED_LOGICAL_UPLOAD: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];

pub(crate) fn read_upload_traffic(counters: &[std::sync::atomic::AtomicU64; 2]) -> [u64; 2] {
    counters.each_ref().map(|counter| counter.load(std::sync::atomic::Ordering::Relaxed))
}

/// [logical copy bytes, unmeasured copy commands], after queue signal.
pub(crate) fn ordinary_submitted_upload_payload() -> [u64; 2] {
    read_upload_traffic(&ORDINARY_LOGICAL_UPLOAD)
}

/// Same metric for the reserved texture prelude (including zero-filled mips).
pub(crate) fn reserved_submitted_upload_payload() -> [u64; 2] {
    read_upload_traffic(&RESERVED_LOGICAL_UPLOAD)
}

pub(crate) fn note_ordinary_submitted(traffic: UploadTraffic) {
    traffic.publish(&ORDINARY_LOGICAL_UPLOAD);
}

/// One submission run's ordinary upload traffic and exact pooled prelude
/// sources. Only the host's successful native signal consumes these receipts.
pub(crate) struct OrdinaryUploads {
    traffic: UploadTraffic,
    pooled: Vec<Arc<Mutex<Option<StrictPooledSource>>>>,
}

impl OrdinaryUploads {
    pub(crate) fn new(mut traffic: UploadTraffic, uploads: &[(PreludeUpload, bool)]) -> Self {
        let mut pooled = Vec::new();
        for (upload, _) in uploads {
            traffic.add(upload.ordinary_traffic());
            if let Some(StrictPreludeSource::Pooled(source)) = &upload.strict_source {
                pooled.push(source.clone());
            }
        }
        Self { traffic, pooled }
    }

    pub(crate) fn submitted(&mut self, fence: &ID3D12Fence, after: u64) {
        note_ordinary_submitted(std::mem::take(&mut self.traffic));
        for source in self.pooled.drain(..) {
            ahead::register_strict_direct_source(&source, fence, after);
        }
    }
}

/// Sum of immutable copy footprint spans whose ordinary queue submission
/// received a successful signal. Excludes refused freezes; not completed
/// transfer bytes or a measurement of bandwidth.
pub(crate) fn reserved_submitted_upload_bytes() -> u64 {
    RESERVED_SUBMITTED_UPLOAD_BYTES.load(std::sync::atomic::Ordering::Relaxed)
}

impl ReservedCoverage {
    fn mapping(self, serial: u64, all: u32) -> Option<u32> {
        (serial != 0 && self.serial == serial && all != 0
            && self.initialized == all && self.held & !all == 0).then_some(self.held)
    }
}

fn reserved_transfer_shape(layers: u32, native_layers: u32, mips: u32, footprints: usize) -> bool {
    layers != 0 && layers == native_layers && mips != 0
        && layers.checked_mul(mips).and_then(|n| usize::try_from(n).ok()) == Some(footprints)
}

#[test]
fn cpu_reserved_transfer_array_shape_requires_every_slice_and_mip() {
    assert!(reserved_transfer_shape(4, 4, 10, 40));
    assert!(reserved_transfer_shape(1, 1, 10, 10));
    assert!(!reserved_transfer_shape(4, 4, 10, 39));
    assert!(!reserved_transfer_shape(4, 3, 10, 40));
    assert!(!reserved_transfer_shape(0, 0, 10, 0));
    assert!(!reserved_transfer_shape(u32::MAX, u32::MAX, 2, 0));
}

fn fallback_replay_allowed(required: bool, validate: impl FnOnce() -> bool) -> bool {
    !required || validate()
}

#[test]
fn cpu_b90_required_fallback_replay_revalidates_exact_owner_and_backing() {
    use std::cell::Cell;
    // Ordinary strict uploads are not subject to fallback-only validation.
    assert!(fallback_replay_allowed(false, || panic!("ordinary replay must not run fallback checks")));
    let exact_owner = Cell::new(true);
    let backing_current = Cell::new(true);
    let validate = || exact_owner.get() && backing_current.get();
    assert!(fallback_replay_allowed(true, validate));
    // A matching old digest cannot justify reusing a replaced owner.
    exact_owner.set(false);
    assert!(!fallback_replay_allowed(true, validate));
    exact_owner.set(true);
    backing_current.set(false);
    assert!(!fallback_replay_allowed(true, validate));
    backing_current.set(true);
    assert!(fallback_replay_allowed(true, validate));
    // Source capture can race a backing change; the second validation
    // must reject it rather than inherit the first validation.
    backing_current.set(false);
    assert!(!fallback_replay_allowed(true, validate));
}

impl PreludeUpload {
    /// A preparation flag alone may describe a main-list upload or a
    /// GPU write. A sealed-list fallback needs a replayable strict source
    /// intent for this exact full ordinary destination.
    pub(crate) fn required_ordinary_for(&self, copy: &Arc<crate::resource::HostTexture>) -> bool {
        self.required_fallback && self.strict && self.reserved.is_none()
            && self._identity.is_some()
            && self.staging.strict_snapshot
            && self.staging.first == 0
            && self.staging.serial == copy.serial
            && Arc::ptr_eq(&self.copy, copy)
    }

    fn fallback_replay_current(&self) -> bool {
        fallback_replay_allowed(self.required_fallback, || {
            let Some(identity) = self._identity.as_ref() else { return false; };
            let resource = identity.resource();
            self.required_ordinary_for(&self.copy)
                && crate::resource::is_current_copy(resource, &self.copy)
                && self.staging.initial_source_current(resource)
                && ahead_snapshot_covers(resource, &self.copy, &self.staging, 0)
                && crate::resource::is_current_copy(resource, &self.copy)
        })
    }

    /// The staging buffer, for the submission's check (`Step::Texture`).
    pub(crate) fn staging(&self) -> Arc<Staging> {
        self.staging.clone()
    }

    pub(crate) fn is_reserved(&self) -> bool {
        self.reserved.is_some()
    }

    /// Only a full, immutable, exact native occurrence can leave the
    /// direct prelude. The caller establishes COMMON and unique use in
    /// its submission order before invoking this method.
    pub(crate) fn prepare_reserved_transfer(&mut self, list: &HostList) -> bool {
        if !ahead::RESERVED_COPY_QUEUE || !crate::descriptor::host::reserved_view_admission()
            || self.reserved_transfer.is_some() || self.reserved_mapping.is_none()
        {
            return false;
        }
        let (Some(recording), Some(coverage), Some(source)) =
            (&self.reserved, self.reserved_coverage, &self.reserved_source) else { return false };
        let source_ready = source.lock().unwrap_or_else(|e| e.into_inner()).as_ref().is_some_and(|source|
            source.matches(self.staging.bytes)
                && ahead::immutable_copy_source(&source.buffer, source.base, self.staging.bytes));
        let Some(tiled) = self.copy.tiled.as_ref() else { return false };
        let all = tiled.every_level();
        if !self.reserved_current(recording)
            || coverage.mapping(self.copy.serial, all) != Some(all)
            || !self.reserved_refresh.as_ref().is_some_and(|permit| permit.matches(tiled, all))
            || !source_ready
            || !reserved_transfer_shape(self.staging.layout.slices, tiled.layers(),
                self.staging.mips, self.staging.footprints.len())
            || !crate::resource::texture_memory(recording.resource as This)
                .and_then(|(_, desc)| crate::resource::texture_layout(&desc))
                .is_some_and(|layout| layout.planes.len() == 1)
            || self.copy.flags() & 0x7 != 0
            || self.copy.pooled
        {
            return false;
        }
        let Some(host) = host() else { return false };
        let Some(transfer) = ahead::ReservedTransfer::prepare(host, self) else { return false };
        let transfer = Arc::new(transfer);
        // This list also retains the exact immutable upload range through
        // its ordinary flight. The direct fence follows the COPY wait.
        list.keep_descriptor_pin(transfer.clone());
        transfer.register_source();
        self.reserved_transfer = Some(transfer);
        true
    }

    pub(crate) fn has_reserved_transfer(&self) -> bool {
        self.reserved_transfer.is_some()
    }

    /// Called once for each successfully signalled submission occurrence,
    /// while its exact private upload is still retained by the flight.
    pub(crate) fn note_reserved_submitted(&self, fence: &ID3D12Fence, after: u64) {
        if !self.is_reserved() { return; }
        let (Some(recording), Some(mapped), Some(coverage), Some(permit), Some(_)) =
            (&self.reserved, &self.reserved_mapped, self.reserved_coverage,
                &self.reserved_refresh, &self.reserved_source) else {
            crate::host::fail(format_args!("reserved upload lost its frozen publication owner"));
        };
        let Some(tiled) = self.copy.tiled.as_ref() else {
            crate::host::fail(format_args!("reserved upload lost its publication tile owner"));
        };
        // Zero is unissued, MAX is consumed. A second callback cannot
        // turn the same transfer into a different ordinary fence receipt.
        let mask = mapped.swap(u32::MAX, std::sync::atomic::Ordering::AcqRel);
        if !recording.on_demand.tiled().is_some_and(|owner| std::ptr::eq(owner, tiled.as_ref()))
            || mask == 0 || mask & !tiled.every_level() != 0
            || coverage.mapping(self.copy.serial, tiled.every_level()) != Some(coverage.held)
            || !permit.matches(tiled, coverage.held)
            || !host().is_some_and(|host| host.owns_submission_fence(fence)) {
            crate::host::fail(format_args!("reserved upload publication identity changed"));
        }
        let copy_completion = self.reserved_transfer.as_ref().map(|transfer| {
            let completion = transfer.publication(self, fence, after).unwrap_or_else(||
                crate::host::fail(format_args!("reserved texture transfer was not ordered before its consumer")));
            transfer.poll_source();
            completion
        });
        if !tiled.note_initialized(&self.copy.texture, permit, mask, coverage.held,
            coverage.digest, fence, after, copy_completion) {
            crate::host::fail(format_args!("reserved upload cannot publish its exact initialized coverage"));
        }
        if self.reserved_transfer.is_none() {
            // Only the fresh DIRECT prelude read this frozen source.
            // The accepted queue receipt can retire its payload while
            // the main recording retains the empty source slot.
            ahead::register_reserved_direct_source(
                self.reserved_source.as_ref().expect("published reserved source"), fence, after);
        }
        RESERVED_SUBMITTED_UPLOAD_BYTES.fetch_add(self.staging.bytes, std::sync::atomic::Ordering::Relaxed);
        self.staging.full_upload_traffic().publish(&RESERVED_LOGICAL_UPLOAD);
        // Remake views only after the upload's real submission has
        // completed. Its exact native fence is checked again there.
        crate::descriptor::host::levels_changed_after(self.staging.memory as u64);
    }

    pub(crate) fn ordinary_traffic(&self) -> UploadTraffic {
        if self.is_reserved() {
            UploadTraffic::default()
        } else {
            self.staging.full_upload_traffic()
        }
    }

    pub(crate) fn needs_fresh_prelude(&self) -> bool {
        self.is_reserved() || matches!(&self.strict_source, Some(StrictPreludeSource::Pooled(_)))
    }

    /// Called only after the prelude has closed, immediately before its
    /// segment is sent on the ordinary host queue. Nothing is mapped from
    /// a refused/abandoned refresh or from an earlier native generation.
    pub(crate) fn map_reserved(&self, queue: &ID3D12CommandQueue) {
        if !self.is_reserved() { return; }
        // The actual consumer queue is the queue that must order mapping,
        // alias activation, and the final COPY wait. Refuse a different
        // native queue before consuming the frozen mapping reservation.
        if !host().is_some_and(|host| host.queue().as_raw() == queue.as_raw()) {
            crate::host::fail(format_args!("reserved upload consumer queue changed before mapping"));
        }
        // This callback is followed by execution of an already-closed
        // copy list. Returning silently on a bad identity, permit or
        // unknown mapping would allow that list to write anyway.
        let (Some(recording), Some(coverage), Some(_), Some(permit), Some(published), Some(mapping)) =
            (&self.reserved, self.reserved_coverage, &self.reserved_source,
             &self.reserved_refresh, &self.reserved_mapped, &self.reserved_mapping) else {
            crate::host::fail(format_args!("reserved upload lacks immutable occurrence ownership"));
        };
        let Some(tiled) = self.copy.tiled.as_ref() else {
            crate::host::fail(format_args!("reserved upload lost its tile owner"));
        };
        let Some(held) = coverage.mapping(self.copy.serial, tiled.every_level()) else {
            crate::host::fail(format_args!("reserved upload coverage is invalid"));
        };
        if !permit.matches(tiled, held) || !permit.predecessors_valid() || !self.reserved_current(recording) {
            crate::host::fail(format_args!("reserved upload identity or refresh permit changed during submission"));
        }
        if self.reserved_transfer.as_ref().is_some_and(|transfer| !transfer.begin_mapping(queue, self)) {
            crate::host::fail(format_args!("reserved COPY occurrence changed or was already mapped"));
        }
        use crate::tiles::RequiredMapping;
        let mapping = mapping.lock().unwrap_or_else(|e| e.into_inner()).take()
            .unwrap_or_else(|| crate::host::fail(format_args!("reserved upload mapping occurrence reused")));
        let result = match mapping {
            FrozenMapping::New(reservation) => reservation.map_on(queue),
            FrozenMapping::Ordered => {
                // Earlier segment consumed the exclusive reservation.
                // This occurrence is forbidden from allocating new tiles.
                match tiled.mapped_mask_checked() {
                    Some(mapped) if mapped & held == held => RequiredMapping::Ready { mapped, changed: false },
                    Some(_) => RequiredMapping::Refused,
                    None => RequiredMapping::Uncertain,
                }
            }
        };
        let mapped = match result {
            RequiredMapping::Ready { mapped, changed } if mapped & held == held => {
                if changed {
                    crate::descriptor::host::levels_changed_after(self.staging.memory as u64);
                }
                mapped
            }
            RequiredMapping::Refused => {
                // No queue mutation, old contents retained. Do not execute
                // a closed list expecting a new mapping. Admission stays
                // closed until refusal is handled before list assembly.
                crate::host::fail(format_args!("reserved upload mapping allocation refused before execution"));
            }
            _ => crate::host::fail(format_args!("reserved texture mapping ownership is uncertain")),
        };
        tiled.invalidate_snapshot();
        if published.compare_exchange(0, mapped, std::sync::atomic::Ordering::Release,
            std::sync::atomic::Ordering::Relaxed).is_err() {
            crate::host::fail(format_args!("reserved upload mapping receipt was reused"));
        }
        if let Some(transfer) = &self.reserved_transfer {
            transfer.send(queue, self, mapped, tiled.every_level());
        }
    }

    fn reserved_current(&self, recording: &ReservedRecording) -> bool {
        let resource = recording.resource as This;
        crate::resource::existing_copy_for(resource, &self.copy).is_some()
            && crate::resource::texture_memory(resource).is_some_and(|(memory, _)| memory == self.staging.memory)
            && self.staging.reserved_shape(&self.copy, &recording.on_demand)
    }

    fn freeze_reserved(&mut self, list: &HostList, may_reuse: bool,
        prior: Option<ReservedCoverage>) -> Option<bool> {
        if self.reserved_source.is_some() || self.reserved_transfer.is_some() { return None; }
        let recording = self.reserved.as_ref()?;
        if !self.reserved_current(recording) {
            return None;
        }
        let host = host()?;
        let decision = self.staging.freeze_reserved(list, host, &self.copy, may_reuse, prior, recording.bake)?;
        if !self.reserved_current(recording) {
            return None;
        }
        if let ReservedFreeze::Copy { coverage, source, permit, mapping } = decision {
            let source = Arc::new(Mutex::new(Some(source)));
            // This occurrence alone owns the unissued source. If the host
            // rolls it back before prelude assembly, its source must be
            // returned along with its unissued mapping and refresh permit.
            // The DIRECT recording or accepted COPY transfer pins later.
            self.reserved_source = Some(source);
            self.reserved_coverage = Some(coverage);
            self.reserved_mapped = Some(Arc::new(std::sync::atomic::AtomicU32::new(0)));
            self.reserved_refresh = Some(Arc::new(permit));
            self.reserved_mapping = Some(Arc::new(Mutex::new(Some(mapping))));
            Some(true)
        } else {
            Some(false)
        }
    }

    /// On the submitting thread, once the check that refreshes the staging
    /// buffer has run for this submission: `Some(first upload)` if the
    /// list's prelude records the copy into the host texture, with what the
    /// list's own upload noted when it was recorded (a host copy grown, the
    /// levels on demand given memory, what the host copy holds).
    pub(crate) fn finish_refresh(&mut self, list: &HostList, snapshots: &mut SnapshotPlan,
        receipt:Option<crate::port::RingFillSource>,
        settled: Option<&crate::host::SettledPrivateSubmission<'_>>) -> PreludeRefresh {
        use std::sync::atomic::Ordering::Relaxed;
        if self.is_reserved() {
            // Reserved mapping callbacks cannot run with the original
            // ring issue leaf. Do not claim this unproved combination.
            if receipt.is_some() {return PreludeRefresh::Refused;}
            // A sparse snapshot has its own mapping and exact native
            // completion proof. Never reuse a committed B56 digest alone.
            match self.freeze_reserved(list, snapshots.reserved_may_reuse(self.copy.serial),
                snapshots.reserved_sources.get(&self.copy.serial).copied()) {
                Some(true) => {
                    // A prior completed digest cannot justify skipping a
                    // later upload after a changed copy in this batch.
                    snapshots.reserved_copied(self.reserved_coverage.expect("frozen reserved coverage"));
                }
                Some(false) => {
                    #[cfg(feature = "diagnostics")]
                    crate::copystat::add(crate::copystat::C::TexSkipped, 1);
                    return PreludeRefresh::Reuse;
                }
                None => {
                    crate::residency::note_staging_deferred();
                    crate::descriptor::host::levels_waiting(self.staging.memory as u64);
                    return PreludeRefresh::Refused;
                }
            }
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::TexUploads, 1);
            return PreludeRefresh::Upload(false);
        }
        let first_upload = if self.strict {
            // Replays must not use a retained native owner with a stale
            // guest backing, even when a digest or native write matches.
            if !self.fallback_replay_current() { return PreludeRefresh::Refused; }
            // A previously submitted native whole-texture write remains
            // authoritative until title-memory invalidation. A replayed
            // ordinary fallback must not overwrite it with older guest
            // bytes. Limit this shortcut to an exact live identity and
            // no earlier planned mutation in this submission batch.
            if !snapshots.planned.contains_key(&self.copy.serial)
                && self._identity.as_ref().is_some_and(|identity| {
                    let resource = identity.resource();
                    crate::resource::is_current_copy(resource, &self.copy)
                        && host_wrote_exact(resource as usize, &self.copy)
                }) {
                if !self.fallback_replay_current() { return PreludeRefresh::Refused; }
                ahead::recovery_recorded(list, &self.copy);
                return PreludeRefresh::Reuse;
            }
            let submitted = *self.copy.holds.lock().unwrap_or_else(|e| e.into_inner());
            let prior = snapshots.prior(self.copy.serial, submitted);
            // A required ordinary fallback already proves the full
            // snapshot geometry and current source on every replay.
            // Its mirror need not be rewritten and then copied again.
            let direct = self.staging.strict_snapshot
                && (self.required_fallback || self.staging.buffer.is_none());
            let (decision, direct_frozen) = if direct {
                let current = || self._identity.as_ref().is_some_and(|identity| {
                    let resource = identity.resource();
                    crate::resource::is_current_copy(resource, &self.copy)
                        && self.staging.initial_source_current(resource)
                        && ahead_snapshot_covers(resource, &self.copy, &self.staging, 0)
                });
                if !self.required_fallback && !current() { return PreludeRefresh::Refused; }
                // Only a sole-native ordinary recovery was admitted to
                // the settled staging allowance in prepare_sparse_fallback.
                // Paired and nonsettled ordinary consumers retain their
                // existing compatible allocation policy.
                let single_recovery = self.required_fallback && self.copy.single_native_recovery();
                let settled = if single_recovery { settled } else { None };
                let Some((decision, frozen)) = self.staging.freeze_strict_direct(list, prior, receipt,
                    self.required_fallback, settled) else {
                    return PreludeRefresh::Refused;
                };
                if !self.required_fallback && !current() { return PreludeRefresh::Refused; }
                (decision, frozen)
            } else {
                let Some(decision)=self.staging.refresh_ahead_for_list(prior,receipt) else {
                    return PreludeRefresh::Refused;
                };
                (decision, None)
            };
            if !self.fallback_replay_current() { return PreludeRefresh::Refused; }
            match decision {
                SnapshotDecision::Reuse(_) => {
                    // Full source coverage and a matching native proof from
                    // a real earlier signal or earlier list in this batch.
                    ahead::recovery_recorded(list, &self.copy);
                    #[cfg(feature = "diagnostics")]
                    crate::copystat::add(crate::copystat::C::TexSkipped, 1);
                    return PreludeRefresh::Reuse;
                }
                SnapshotDecision::Copy(held) => {
                    if !direct {
                        let host = host().unwrap_or_else(|| crate::host::fail(format_args!("no host for texture recovery")));
                        let (buffer, base, data) = list.copy_upload(host, self.staging.bytes)
                            .unwrap_or_else(|| crate::host::fail(format_args!("no immutable texture recovery upload")));
                        // SAFETY: the retained immutable allocation is distinct.
                        unsafe { std::ptr::copy_nonoverlapping(self.staging.data, data, self.staging.bytes as usize) };
                        self.strict_source = Some(StrictPreludeSource::Legacy(buffer, base));
                    }
                    if !self.fallback_replay_current() { return PreludeRefresh::Refused; }
                    if let Some(source) = direct_frozen {
                        // Publish the exact lease and accounting owner only
                        // after detile and final source-identity admission.
                        self.strict_source = Some(source.retain(list));
                    }
                    if self.strict_source.is_none() { return PreludeRefresh::Refused; }
                    snapshots.copied(self.copy.serial, held);
                    let copy = self.copy.clone();
                    list.defer_after_submit(move |submission| commit_snapshot(&copy, submission, held));
                    // Only after a full detile and retained copy source,
                    // never just because staging claims uploaded/clean.
                    ahead::recovery_recorded(list, &self.copy);
                    prior.is_none()
                }
            }
        } else if let Some(first) = claim_upload(&self.staging.uploaded, &self.staging.dirty) {
            first
        } else {
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::TexSkipped, 1);
            return PreludeRefresh::Reuse;
        };
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::TexUploads, 1);
        // A host copy that took the place of one with fewer levels: the slots
        // that show that one are made again once this upload has run.
        if self.staging.first == self.staging.level0 && self.copy.grown.swap(false, Relaxed) {
            crate::descriptor::host::levels_changed_after(self.staging.memory as u64);
        }
        // Levels on demand (`crate::tiles`): the held levels the staging
        // buffer holds as the title's are given the card's memory before the
        // prelude copies into them; else what the host copy now holds is
        // noted.
        if !self.strict {
            self.staging.note_held();
        }
        PreludeRefresh::Upload(first_upload)
    }

    /// Records the copy of the staging buffer into the host texture on
    /// `list` (the prelude), the host texture in the copy destination state.
    pub(crate) fn record(&self, owner: &HostList, list: &ID3D12GraphicsCommandList) {
        let texture = &self.copy.texture;
        // A later list can refresh the same cache object before the queue
        // runs this prelude. Retain a private copy of the detiled bytes for
        // each changed worker/recovery upload through the list's fence.
        if self.is_reserved() {
            assert!(!self.has_reserved_transfer(), "COPY-only source cannot enter the ordinary prelude");
            let source = self.reserved_source.as_ref().expect("reserved occurrence source");
            record_reserved_direct_source(source, |pin| owner.keep_descriptor_pin(pin), |source|
                self.staging.record_full(list, texture, &source.buffer, source.base))
                .expect("reserved source must be live when recorded");
            return;
        }
        let (buffer, base) = if self.strict {
            match self.strict_source.as_ref().expect("strict upload must retain its frozen source") {
                StrictPreludeSource::Legacy(buffer, base) => (buffer.clone(), *base),
                StrictPreludeSource::Pooled(source) => {
                    record_reserved_direct_source(source, |pin| owner.keep_descriptor_pin(pin), |source| {
                        source.mark_recorded();
                        self.staging.record_full(list, texture, &source.buffer, source.base);
                    }).expect("strict pooled occurrence must retain its frozen source");
                    return;
                }
            }
        } else {
            (self.staging.normal_buffer().clone(), self.staging.base)
        };
        self.staging.record_full(list, texture, &buffer, base);
    }
}

impl Staging {
    /// Copy the exact validated full footprint from a retained immutable
    /// upload allocation. Used by the private first-residency flight and
    /// the ordinary queue prelude, never with an unowned source.
    fn record_full(&self, list: &ID3D12GraphicsCommandList,
        texture: &ID3D12Resource, buffer: &ID3D12Resource, base: u64) {
        for (i, footprint) in self.footprints.iter().enumerate() {
            let to = D3D12_TEXTURE_COPY_LOCATION {
                // SAFETY: a borrowed pointer the location never releases.
                pResource: unsafe { std::mem::transmute_copy(texture) },
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    SubresourceIndex: self.first - self.level0 + i as u32,
                },
            };
            let from = D3D12_TEXTURE_COPY_LOCATION {
                // SAFETY: as above.
                pResource: unsafe { std::mem::transmute_copy(buffer) },
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                        Offset: base + footprint.Offset,
                        ..*footprint
                    },
                },
            };
            // SAFETY: an open list; both locations name live resources.
            unsafe { list.CopyTextureRegion(&to, 0, 0, 0, &from, None) };
        }
    }

    /// A compact upload allocation for a private, single-plane 2D mip
    /// candidate. The original staging geometry remains immutable for
    /// full-source digest checks; only selected subresources get bytes.
    fn private_mip_upload(&self, mask: u32) -> Option<PrivateMipUpload> {
        if self.first != 0 || self.level0 != 0 || !self.on_demand
            || reserved_subresource_count(&self.layout)? != self.footprints.len() {
            return None;
        }
        PrivateMipUpload::new(self.mips, self.layout.slices, mask,
            &self.footprints, &self.rows, &self.row_bytes)
    }

    /// A new sparse native identity may be initialized only from a
    /// complete, currently owned chain. Partial source coverage remains
    /// on the ordinary path; it is not evidence for arbitrary consumers.
    fn capture_initial<R>(&self, all: u32, accept: impl FnOnce(&[u8], Digest) -> Option<R>) -> Option<R> {
        self.capture_initial_policy(all, crate::residency::UploadGrowth::ExistingRequired, accept)
    }

    fn capture_initial_policy<R>(&self, all: u32, policy: crate::residency::UploadGrowth,
        accept: impl FnOnce(&[u8], Digest) -> Option<R>) -> Option<R> {
        let judgement = self.judgement();
        with_reserved_read_policy(self.read, policy, |read| {
            let held = self.private_capture(judgement, |source| {
                reserved_source_levels(&self.layout, judgement, read, |offset, slice| {
                    let start = (self.memory as usize).checked_add(offset)?;
                    source.read(start, slice).then_some(true)
                })
            })?;
            if held != all || all == 0 { return None; }
            accept(read, digest(read))
        })
    }

    /// Scratch growth and descriptor geometry queries must precede the
    /// mapping lease. Only callback-free private reads and pure geometry
    /// run under it. Check the same judgement and epoch after capture,
    /// before using the immutable scratch to build a native upload.
    fn private_capture<R>(&self, judgement: [u64; 2],
        capture: impl FnOnce(&crate::watch::PrivateSourceRead) -> Option<R>) -> Option<R> {
        let source = crate::watch::PrivateSourceRead::new(self.memory as usize, self.read)?;
        let epoch = source.epoch();
        let result = capture(&source)?;
        if !source.current() { return None; }
        drop(source);
        (self.judgement() == judgement && crate::watch::changes() == epoch).then_some(result)
    }

    /// Before a final static sparse digest, keep the independent
    /// producer receipt for this exact staging source. The group
    /// rechecks it under the actual native issue lease.
    pub(crate) fn producer_receipt(&self) -> Option<crate::inplace::PhysicalSourceReadReceipt> {
        Some(crate::watch::PrivateSourceRead::new(self.memory as usize, self.read)?.into_producer())
    }

    /// Only the actual requested canonical source blocks must be
    /// immutable, including the complete packed tail and every slice.
    /// Do not demand committed backing for omitted nonresident mips.
    pub(crate) fn readonly_source(&self, requested: u32) -> Option<crate::watch::ReadOnlySource> {
        let judgement = self.judgement();
        let mut ranges = Vec::new();
        ahead::visit_private_blocks(&self.layout, requested, judgement, |_, range| {
            if range.end > self.read { return None; }
            ranges.try_reserve(1).ok()?;
            ranges.push((self.memory as usize).checked_add(range.start)?
                ..(self.memory as usize).checked_add(range.end)?);
            Some(())
        })?;
        let proof = crate::watch::ReadOnlySource::new(ranges)?;
        (self.judgement() == judgement).then_some(proof)
    }

    /// A committed replacement uses the ordinary strict snapshot's raw
    /// digest as well as the sparse canonical digest. Both must be made
    /// from the *same* full read, not two independent reads of guest data.
    /// Use a fallible bounded raw scratch and canonicalize the exact bytes
    /// with the same packed/slice source eligibility as sparse uploads.
    fn capture_replacement<R>(&self, all: u32, ordinary: bool, policy: crate::residency::UploadGrowth,
        accept: impl FnOnce(&[u8], Digest, Option<Digest>) -> Option<R>) -> Option<R> {
        if !ordinary {
            return self.capture_initial_policy(all, policy, |read, hash| accept(read, hash, None));
        }
        let judgement = self.judgement();
        with_reserved_read_policy(self.read, policy, |source| {
            let (canonical_digest, raw_digest, epoch) = {
                // The full ordinary snapshot may use soft views. A
                // nonblocking mapping lease avoids waiting behind a
                // remapper while the caller owns the made lock.
                let _mapped = crate::watch::title_memory_reading_now()?;
                let epoch = crate::watch::changes();
                let physical = crate::inplace::physical_source_read_receipt(self.memory as usize, self.read)?;
                if !crate::watch::read_existing_capture(&_mapped, self.memory as usize, source) {
                    return None;
                }
                let (canonical, raw) = canonicalize_full_replacement(&self.layout, judgement, all, source)?;
                if !physical.current() { return None; }
                (canonical, raw, epoch)
            };
            if self.judgement() != judgement || crate::watch::changes() != epoch { return None; }
            accept(source, canonical_digest, Some(raw_digest))
        })
    }

    fn initial_source_current(&self, resource: This) -> bool {
        let Some((memory, desc)) = crate::resource::texture_memory(resource) else { return false; };
        memory == self.memory && crate::resource::texture_layout(&desc)
            .is_some_and(|layout| layout.planes.len() == 1 && layout.planes[0].layout == self.layout)
            && !crate::resource::has_alias_target(resource)
    }
}

struct PrivateMipUpload {
    entries: Vec<(u32, D3D12_PLACED_SUBRESOURCE_FOOTPRINT, u32, u64)>,
    bytes: u64,
}

impl PrivateMipUpload {
    fn new(mips: u32, slices: u32, mask: u32,
        footprints: &[D3D12_PLACED_SUBRESOURCE_FOOTPRINT], rows: &[u32], row_bytes: &[u64],
    ) -> Option<Self> {
        if !(1..=16).contains(&mips) || !(1..=64).contains(&slices)
            || mask == 0 || mask & !mip_mask(mips as usize)? != 0
            || footprints.len() != mips.checked_mul(slices)? as usize
            || rows.len() != footprints.len() || row_bytes.len() != footprints.len() {
            return None;
        }
        let mut entries = Vec::new();
        let mut bytes = 0u64;
        for (i, ((footprint, &rows), &row_bytes)) in footprints.iter().zip(rows).zip(row_bytes).enumerate() {
            if mask & (1 << (i as u32 % mips)) == 0 { continue; }
            let pitch = u64::from(footprint.Footprint.RowPitch);
            if footprint.Footprint.Depth != 1 || rows == 0 || row_bytes == 0
                || pitch < row_bytes || pitch % 256 != 0 { return None; }
            let offset = bytes.checked_add(511)? & !511;
            bytes = offset.checked_add(pitch.checked_mul(u64::from(rows))?)?;
            entries.push((i as u32, D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                Offset: offset, ..*footprint
            }, rows, row_bytes));
        }
        (bytes != 0 && bytes <= isize::MAX as u64).then_some(Self { entries, bytes })
    }

    fn detile(&self, layout: &victory_formats::texture::Layout, source: &[u8],
        dest: &mut [u8]) -> Option<()> {
        if source.len() as u64 != layout.size { return None; }
        self.detile_inner(layout, dest, |mip, slice, out, pitch, len|
            layout.detile(source, mip, slice, out, pitch, len).ok())
    }

    fn detile_selected<'a>(&self, layout: &victory_formats::texture::Layout,
        dest: &mut [u8], mut source: impl FnMut(u32, u32) -> Option<&'a [u8]>) -> Option<()> {
        self.detile_inner(layout, dest, |mip, slice, out, pitch, len|
            layout.detile_source_block(source(mip, slice)?, mip, slice, out, pitch, len).ok())
    }

    fn detile_inner(&self, layout: &victory_formats::texture::Layout, dest: &mut [u8],
        mut detile: impl FnMut(u32, u32, &mut [u8], usize, usize) -> Option<()>) -> Option<()> {
        if dest.len() as u64 != self.bytes || !layout.addressable() { return None; }
        dest.fill(0);
        for &(subresource, footprint, rows, row_bytes) in &self.entries {
            let mips = u32::try_from(layout.mips.len()).ok()?;
            let mip = subresource.checked_rem(mips)?;
            let slice = subresource.checked_div(mips)?;
            let shape = layout.mips.get(mip as usize)?;
            if slice >= layout.slices || shape.height != rows || shape.depth != 1
                || u64::from(shape.width).checked_mul(u64::from(layout.desc.element_bytes))? != row_bytes {
                return None;
            }
            let pitch = footprint.Footprint.RowPitch as usize;
            let len = pitch.checked_mul(rows as usize)?;
            let start = usize::try_from(footprint.Offset).ok()?;
            detile(mip, slice, dest.get_mut(start..start.checked_add(len)?)?, pitch, len)?;
        }
        Some(())
    }

    fn record(&self, list: &ID3D12GraphicsCommandList, texture: &ID3D12Resource, buffer: &ID3D12Resource) {
        self.record_at(list, texture, buffer, 0);
    }

    /// The compact plan is relative to its own CPU-visible slice. A
    /// reused staging block can place it at a nonzero resource offset.
    fn source_base_valid(&self, base: u64, width: u64) -> bool {
        base % 512 == 0 && base.checked_add(self.bytes).is_some_and(|end| end <= width)
    }

    fn record_at(&self, list: &ID3D12GraphicsCommandList, texture: &ID3D12Resource, buffer: &ID3D12Resource, base: u64) {
        for &(subresource, footprint, _, _) in &self.entries {
            let to = D3D12_TEXTURE_COPY_LOCATION {
                pResource: unsafe { std::mem::transmute_copy(texture) },
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: subresource },
            };
            let from = D3D12_TEXTURE_COPY_LOCATION {
                pResource: unsafe { std::mem::transmute_copy(buffer) },
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                    Offset: base + footprint.Offset, ..footprint
                } },
            };
            // SAFETY: caller owns the compact initialized source and the
            // private native texture, and maps every selected group first.
            unsafe { list.CopyTextureRegion(&to, 0, 0, 0, &from, None) };
        }
    }

    fn traffic(&self) -> UploadTraffic {
        let mut traffic = UploadTraffic::default();
        for &(_, footprint, rows, row_bytes) in &self.entries {
            let f = footprint.Footprint;
            traffic.add_copy(copy_payload(f, rows, row_bytes, UploadBox {
                left: 0, top: 0, front: 0, right: f.Width, bottom: f.Height, back: 1,
            }));
        }
        traffic
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct UploadBox {
    left: u32,
    top: u32,
    front: u32,
    right: u32,
    bottom: u32,
    back: u32,
}

fn copy_payload(
    f: D3D12_SUBRESOURCE_FOOTPRINT, rows: u32, row_bytes: u64, region: UploadBox,
) -> Option<u64> {
    if rows == 0 || row_bytes == 0 || row_bytes > u64::from(f.RowPitch)
        || region.left >= region.right || region.top >= region.bottom || region.front >= region.back
        || region.right > f.Width || region.bottom > f.Height || region.back > f.Depth {
        return None;
    }
    if region == (UploadBox { left: 0, top: 0, front: 0, right: f.Width, bottom: f.Height, back: f.Depth }) {
        // Exact device-reported row size, including formats that cannot
        // be described by a single generic bytes-per-element value.
        return row_bytes.checked_mul(u64::from(rows))?.checked_mul(u64::from(f.Depth));
    }
    let format = f.Format.0 as u32;
    // Packed YUV and multi-plane formats are not ordinary square blocks.
    // Do not infer a partial box's payload from an average element size.
    if matches!(format, 68 | 69 | 118..=120) {
        return None;
    }
    let (element, block) = crate::resource::element(format)?;
    let block = u32::try_from(block).ok().filter(|&b| b != 0)?;
    // Confirm the format interpretation against D3D's actual footprint.
    if u64::from(f.Width.div_ceil(block)).checked_mul(element)? != row_bytes
        || f.Height.div_ceil(block) != rows
        || region.left % block != 0 || region.top % block != 0
        || (region.right != f.Width && region.right % block != 0)
        || (region.bottom != f.Height && region.bottom % block != 0) {
        return None;
    }
    u64::from((region.right - region.left).div_ceil(block))
        .checked_mul(element)?
        .checked_mul(u64::from((region.bottom - region.top).div_ceil(block)))?
        .checked_mul(u64::from(region.back - region.front))
}

fn subtract_upload_box(source: UploadBox, written: UploadBox) -> Vec<UploadBox> {
    let left = source.left.max(written.left);
    let top = source.top.max(written.top);
    let front = source.front.max(written.front);
    let right = source.right.min(written.right);
    let bottom = source.bottom.min(written.bottom);
    let back = source.back.min(written.back);
    if left >= right || top >= bottom || front >= back {
        return vec![source];
    }
    let mut rest = Vec::with_capacity(6);
    if source.front < front {
        rest.push(UploadBox { back: front, ..source });
    }
    if back < source.back {
        rest.push(UploadBox { front: back, ..source });
    }
    if source.top < top {
        rest.push(UploadBox { top: source.top, bottom: top, front, back, ..source });
    }
    if bottom < source.bottom {
        rest.push(UploadBox { top: bottom, bottom: source.bottom, front, back, ..source });
    }
    if source.left < left {
        rest.push(UploadBox { left: source.left, right: left, top, bottom, front, back });
    }
    if right < source.right {
        rest.push(UploadBox { left: right, right: source.right, top, bottom, front, back });
    }
    rest
}

/// The portions of a staging subresource that remain safe to upload after
/// the list has written one or more exact boxes into that subresource.
fn upload_boxes(
    width: u32,
    height: u32,
    depth: u32,
    written: &[TextureWriteRegion],
    block: u32,
) -> Vec<UploadBox> {
    let whole = UploadBox { left: 0, top: 0, front: 0, right: width, bottom: height, back: depth };
    if written.is_empty() {
        return vec![whole];
    }
    if written.len() > 32 || block == 0 || written.iter().any(|region| {
        region.left > region.right || region.top > region.bottom || region.front > region.back
            || region.right > width || region.bottom > height || region.back > depth
            || region.left % block != 0
            || region.top % block != 0
            || (region.right != width && region.right % block != 0)
            || (region.bottom != height && region.bottom % block != 0)
    }) {
        // An unrepresentable union must not overwrite any bytes the GPU wrote.
        return Vec::new();
    }
    let mut remaining = vec![whole];
    for region in written {
        let cut = UploadBox {
            left: region.left,
            top: region.top,
            front: region.front,
            right: region.right,
            bottom: region.bottom,
            back: region.back,
        };
        remaining = remaining.into_iter().flat_map(|piece| subtract_upload_box(piece, cut)).collect();
        if remaining.is_empty() {
            break;
        }
        if remaining.len() > 128 {
            return Vec::new();
        }
    }
    remaining
}

fn record_upload(
    list: &HostList,
    _resource: This,
    copy: &std::sync::Arc<crate::resource::HostTexture>,
    staging: &Staging,
    source: &ID3D12Resource,
    base: u64,
) {
    const COPY_DEST: u32 = 0x400;
    let texture = &copy.texture;
    crate::list::ensure_state_copy(list, copy.clone(), COPY_DEST);
    // The staging/plane upload buffer lives until the list is reset.
    let mut traffic = UploadTraffic::default();
    for (i, footprint) in staging.footprints.iter().enumerate() {
        let subresource = staging.first - staging.level0 + i as u32;
        if list.texture_subresource_written(copy.serial, subresource) {
            continue;
        }
        let f = footprint.Footprint;
        let written = list.texture_write_regions(copy.serial, subresource);
        let boxes = if written.is_empty() {
            upload_boxes(f.Width, f.Height, f.Depth, &[], 1)
        } else {
            crate::resource::element(f.Format.0 as u32).map_or_else(
                Vec::new,
                |(_, block)| upload_boxes(f.Width, f.Height, f.Depth, &written, block as u32),
            )
        };
        if boxes.is_empty() {
            continue;
        }
        #[cfg(feature = "diagnostics")]
        {
            // SAFETY: live resources.
            let (gpu, d) = unsafe { (source.GetGPUVirtualAddress(), texture.GetDesc()) };
            let len = u64::from(f.RowPitch) * u64::from(staging.rows[i]) * u64::from(f.Depth);
            list.note_read(
                || {
                    format!(
                        "texture upload {_resource:?} ({}x{}x{} f{} mips {}) sub {i} of {} from staging {gpu:#x}+{:#x}: offset {:#x} {}x{}x{} pitch {}",
                        d.Width,
                        d.Height,
                        d.DepthOrArraySize,
                        d.Format.0,
                        d.MipLevels,
                        staging.footprints.len(),
                        staging.size,
                        base + footprint.Offset,
                        f.Width,
                        f.Height,
                        f.Depth,
                        f.RowPitch
                    )
                },
                (gpu + base + footprint.Offset, len),
            );
        }
        let to = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: a borrowed pointer the location never releases.
            pResource: unsafe { std::mem::transmute_copy(texture) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                SubresourceIndex: subresource,
            },
        };
        let from = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: as above.
            pResource: unsafe { std::mem::transmute_copy(source) },
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                    Offset: base + footprint.Offset,
                    ..*footprint
                },
            },
        };
        for region in boxes {
            if region == (UploadBox { left: 0, top: 0, front: 0, right: f.Width, bottom: f.Height, back: f.Depth }) {
                // SAFETY: an open list; both locations name live resources.
                unsafe { list.list.CopyTextureRegion(&to, 0, 0, 0, &from, None) };
            } else {
                let source_box = D3D12_BOX {
                    left: region.left,
                    top: region.top,
                    front: region.front,
                    right: region.right,
                    bottom: region.bottom,
                    back: region.back,
                };
                // SAFETY: the box lies within the staging footprint and the
                // matching destination subresource; written regions are excluded.
                unsafe {
                    list.list.CopyTextureRegion(
                        &to,
                        region.left,
                        region.top,
                        region.front,
                        &from,
                        Some(&raw const source_box),
                    )
                };
            }
            traffic.add_copy(copy_payload(f, staging.rows[i], staging.row_bytes[i], region));
        }
    }
    list.note_direct_texture_upload(traffic);
}

fn fill_plane(
    layout: &victory_formats::texture::Layout,
    at: usize,
    len: usize,
    dst: usize,
    bytes: usize,
    pitch: usize,
    receipt:Option<crate::port::RingFillSource>,
) {
    // SAFETY: the list owns this full upload allocation until its GPU work completes.
    let out = unsafe { std::slice::from_raw_parts_mut(dst as *mut u8, bytes) };
    if let Some(source)=receipt {
        if !fill_plane_checked(layout,len,out,pitch,source) {
            crate::host::fail(format_args!("movie plane lost its recorded ring source {at:#x}+{len:#x}"));
        }
        return;
    }
    let _pin = crate::watch::title_memory_reading();
    if plane_direct(layout,len,bytes,pitch) && crate::host::read_into(at as *const _, out) {
        return;
    }
    with_read(len, |read| {
        crate::host::copy_mapped(read.as_mut_ptr(), at as *const u8, len, false);
        if let Err(error) = layout.detile(read, 0, 0, out, pitch, bytes) {
            out.fill(0);
            once!("could not copy the linear plane into the list's upload buffer: {error:?}");
        }
    });
}

/// A linear plane reads into the exclusive upload without another
/// payload. Detiling uses the existing thread-local capture allocation.
fn plane_direct(layout:&victory_formats::texture::Layout,len:usize,bytes:usize,pitch:usize)->bool {
    let mip=&layout.mips[0];
    mip.offset==0 && mip.pitch as usize * layout.desc.element_bytes as usize==pitch && bytes<=len
}

pub(crate) fn fill_plane_checked(layout:&victory_formats::texture::Layout,len:usize,out:&mut [u8],pitch:usize,
    source:crate::port::RingFillSource)->bool {
    if plane_direct(layout,len,out.len(),pitch) {return source.with_host_scratch(out,|_|()).is_some();}
    let bytes=out.len();
    with_read(len,|read|source.with_host_scratch(read,|read|
        layout.detile(read,0,0,out,pitch,bytes).is_ok())).unwrap_or(false)
}

/// A recorded write owns the exact native destination. No recording-time
/// claim, mapping, zero fill or completion publication is made.
#[derive(Clone)]
pub(crate) struct ReservedWriteIntent {
    pub(crate) copy: Arc<crate::resource::HostTexture>,
    pub(crate) levels: u32,
}

/// Submission-local predecessors, in actual list order, not record order.
#[derive(Default)]
pub(crate) struct ReservedWritePlan(HashMap<u64, u32>);

impl ReservedWritePlan {
    fn prepare(&mut self, serial: u64, initialized: u32, mapped: u32, required: u32) -> (u32, u32) {
        let known = self.0.entry(serial).or_insert(initialized & mapped);
        let zero = required & !*known;
        let mapping = zero & !mapped;
        *known |= required;
        (zero, mapping)
    }
}

struct ReservedZero {
    buffer: ID3D12Resource,
    footprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
    subresource: u32,
}

pub(crate) struct PreparedReservedWrite {
    pub(crate) copy: Arc<crate::resource::HostTexture>,
    levels: u32,
    pub(crate) new_mapping: bool,
    zeroes: Vec<ReservedZero>,
}

impl PreparedReservedWrite {
    pub(crate) fn prepare(intent: ReservedWriteIntent, list: &HostList, host: &crate::host::Host,
        fence: &ID3D12Fence, plan: &mut ReservedWritePlan) -> Option<Self> {
        let tiled = intent.copy.tiled.as_ref()?;
        let mapped = tiled.mapped_mask();
        let (zero, mapping) = plan.prepare(intent.copy.serial,
            tiled.ordered_initialized_mask(fence), mapped, intent.levels);
        let desc = unsafe { intent.copy.texture.GetDesc() };
        let mips = u32::from(desc.MipLevels);
        if mips == 0 || mips > 16 || u32::from(desc.DepthOrArraySize) != tiled.layers()
            || desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D { return None; }
        let mut zeroes = Vec::new();
        for subresource in 0..mips.checked_mul(tiled.layers())? {
            if zero & (1 << (subresource % mips)) == 0 { continue; }
            let mut footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
            let mut bytes = 0;
            // SAFETY: live texture description and writable outputs.
            unsafe { host.device.GetCopyableFootprints(&desc, subresource, 1, 0,
                Some(&mut footprint), None, None, Some(&mut bytes)); }
            let len = usize::try_from(bytes).ok()?;
            if len == 0 || len > isize::MAX as usize { return None; }
            let (buffer, base, data) = list.copy_upload(host, bytes)?;
            if data.is_null() || !ahead::private_source_bounds(base, bytes,
                unsafe { buffer.GetDesc() }.Width) { return None; }
            footprint.Offset = footprint.Offset.checked_add(base)?;
            // SAFETY: private list-owned upload range.
            unsafe { std::ptr::write_bytes(data, 0, len); }
            zeroes.push(ReservedZero { buffer, footprint, subresource });
        }
        Some(Self { copy: intent.copy, levels: intent.levels, new_mapping: mapping != 0, zeroes })
    }

    pub(crate) fn needs_zeroes(&self) -> bool { !self.zeroes.is_empty() }

    pub(crate) fn record(&self, list: &ID3D12GraphicsCommandList) {
        for zero in &self.zeroes {
            let to = D3D12_TEXTURE_COPY_LOCATION {
                pResource: unsafe { std::mem::transmute_copy(&self.copy.texture) },
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: zero.subresource },
            };
            let from = D3D12_TEXTURE_COPY_LOCATION {
                pResource: unsafe { std::mem::transmute_copy(&zero.buffer) },
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: zero.footprint },
            };
            // SAFETY: closed over exact retained resources and private
            // source footprint; prelude transitions to COPY_DEST.
            unsafe { list.CopyTextureRegion(&to, 0, 0, 0, &from, None); }
        }
    }

    pub(crate) fn map(&self) {
        let tiled = self.copy.tiled.as_ref().expect("reserved write owner");
        if !matches!(tiled.card_wrote_checked(&self.copy.texture, self.levels),
            crate::tiles::RequiredMapping::Ready { mapped, .. } if mapped & self.levels == self.levels) {
            // Admission remains closed until allocation refusal can
            // recover before any native identity is recorded.
            crate::host::fail(format_args!("reserved write could not map all required mip groups"));
        }
    }

    pub(crate) fn submitted(&self, fence: &ID3D12Fence, after: u64) {
        let tiled = self.copy.tiled.as_ref().expect("reserved write owner");
        if !tiled.note_written_initialized(self.levels, fence, after) {
            crate::host::fail(format_args!("reserved write lost its exact initialization proof"));
        }
    }
}

/// Records copies of zeros into every subresource of `texture`, which is in
/// the copy destination state.
pub(crate) fn zeros(
    list: &HostList,
    host: &crate::host::Host,
    resource: This,
    copy: &std::sync::Arc<crate::resource::HostTexture>,
) {
    let Some(count) = zeros_native(list, host, &copy.texture) else { return };
    card_writes(list, copy, None);
    if crate::resource::texture_subresources(resource) == Some(count) {
        full_host_write(list, resource, copy);
    } else {
        for subresource in 0..count {
            list.note_texture_written(copy.serial, TextureWrite::Subresource(subresource));
        }
        list.note_snapshot_write(copy);
    }
}

/// Record the actual zero copies; return coverage only if recording succeeds.
pub(crate) fn zeros_native(
    list: &HostList,
    host: &crate::host::Host,
    texture: &ID3D12Resource,
) -> Option<u32> {
    // SAFETY: a live resource.
    let d = unsafe { texture.GetDesc() };
    let layers = if d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D { 1 } else { u32::from(d.DepthOrArraySize) };
    let count = u32::from(d.MipLevels) * layers;
    let mut footprints = vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); count as usize];
    let mut bytes = 0u64;
    // SAFETY: outputs for `count` subresources.
    unsafe {
        host.device
            .GetCopyableFootprints(&d, 0, count, 0, Some(footprints.as_mut_ptr()), None, None, Some(&mut bytes));
    }
    if bytes == 0 || bytes == u64::MAX {
        return None;
    }
    let (buffer, base, data) = list.copy_upload(host, bytes)?;
    // SAFETY: a mapped buffer of `bytes` bytes, just made.
    unsafe { std::ptr::write_bytes(data, 0, bytes as usize) };
    for (i, footprint) in footprints.iter().enumerate() {
        let mut footprint = *footprint;
        footprint.Offset += base;
        let to = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: a borrowed pointer the location never releases.
            pResource: unsafe { std::mem::transmute_copy(texture) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: i as u32 },
        };
        let from = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: as above; the list holds the buffer until it is reset.
            pResource: unsafe { std::mem::transmute_copy(&buffer) },
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: footprint },
        };
        // SAFETY: an open list; both locations name live resources.
        unsafe { list.list.CopyTextureRegion(&to, 0, 0, 0, &from, None) };
    }
    Some(count)
}

/// Capture the actual native destination of a recorded GPU write. The
/// submission prelude maps and initializes its group in actual send order,
/// rather than letting an earlier-recorded list claim initialization.
pub(crate) fn card_writes(list: &HostList, copy: &Arc<crate::resource::HostTexture>, subresource: Option<u32>) {
    let Some(tiled) = &copy.tiled else { return; };
    let levels = tiled.write_group(subresource).filter(|&mask| mask != 0)
        .unwrap_or_else(|| crate::host::fail(format_args!("invalid reserved write subresource")));
    tiled.note_gpu_written();
    list.defer_reserved_write(ReservedWriteIntent { copy: copy.clone(), levels });
}

impl Staging {
    fn full_upload_traffic(&self) -> UploadTraffic {
        let mut traffic = UploadTraffic::default();
        for (i, footprint) in self.footprints.iter().enumerate() {
            let f = footprint.Footprint;
            traffic.add_copy(copy_payload(f, self.rows[i], self.row_bytes[i], UploadBox {
                left: 0, top: 0, front: 0, right: f.Width, bottom: f.Height, back: f.Depth,
            }));
        }
        traffic
    }

    fn normal_buffer(&self) -> &ID3D12Resource {
        self.buffer.as_ref().expect("ordinary upload requires staging storage")
    }

    fn reserved_shape(&self, copy: &crate::resource::HostTexture, on_demand: &crate::resource::OnDemand) -> bool {
        self.on_demand && !self.strict_snapshot && self.buffer.is_none()
            && self.serial == copy.serial && copy.serial != 0
            && self.first == 0 && self.level0 == 0 && copy.base == 0
            && self.read as u64 == self.layout.size && self.layout.addressable()
            && reserved_subresource_count(&self.layout) == Some(self.footprints.len())
            && self.rows.len() == self.footprints.len()
            && mip_mask(self.mips as usize).is_some_and(|mask|
                on_demand.tiled().is_some_and(|tiled| tiled.every_level() == mask
                    && tiled.layers() == self.layout.slices))
            && on_demand.matches_resource(&copy.texture)
    }

    /// Capture source once. A completed identical snapshot needs neither
    /// staging growth nor an upload-ring reservation. Changed bytes are
    /// detiled from the same captured source into a private upload range.
    fn freeze_reserved(&self, list: &HostList, host: &crate::host::Host,
        copy: &Arc<crate::resource::HostTexture>, may_reuse: bool,
        prior: Option<ReservedCoverage>, bake: bool) -> Option<ReservedFreeze> {
        let tiled = copy.tiled.as_ref()?;
        let bytes = usize::try_from(self.bytes).ok()?;
        if bytes == 0 || bytes > isize::MAX as usize {
            return None;
        }
        with_reserved_read(self.read, |read| {
            let held = {
                // Hold the mapping lock only for the source judgement and
                // exact capture. No D3D allocation or detile under it.
                let _mapped = crate::watch::title_memory_reading();
                let judgement = self.judgement();
                reserved_source_levels(&self.layout, judgement, read, |offset, slice| {
                    let start = (self.memory as usize).checked_add(offset)?;
                    start.checked_add(slice.len())?;
                    let address = start as *const u8;
                    if !committed(address, slice.len()) {
                        return Some(false);
                    }
                    // A failed read of memory we judged present invalidates
                    // the entire candidate, not just its claimed mip mask.
                    crate::host::read_into(address, slice).then_some(true)
                })?
            };
            let hash = digest(read);
            let decision = reserved_source_decision(prior, may_reuse, copy.serial, held, hash);
            if decision == ReservedSourceDecision::Refuse { return None; }
            if decision == ReservedSourceDecision::First && tiled.unchanged(held, hash) {
                return Some(ReservedFreeze::Reuse);
            }
            // A packed sibling can be zero-filled only when no published
            // descriptor requires its contents. Retain the permit for
            // the actual frozen submission, including failed assembly.
            let permit = tiled.begin_refresh(held)?;
            if decision == ReservedSourceDecision::ReuseOrdered {
                // The earlier immutable occurrence holds its own permit
                // and reservation. Do not allocate or remap for equal data.
                return Some(ReservedFreeze::Reuse);
            }
            if !crate::residency::allow_staging_growth(bake) {
                return None;
            }
            // Reserve before a command list is closed. Failure leaves the
            // prior native contents and maps unchanged. If a later staging
            // allocation fails, Drop releases the unissued tile leases.
            let mapping = if decision == ReservedSourceDecision::CopyOrdered {
                FrozenMapping::Ordered
            } else { match tiled.reserve_upload(&copy.texture, held,
                crate::resource::room(crate::pool::sample_texture_budget(|| host.video_memory()))) {
                Ok(mapping) => FrozenMapping::New(mapping),
                Err(crate::tiles::RequiredMapping::Refused) => {
                    crate::tiles::STATS[9].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    return None;
                }
                Err(_) => crate::host::fail(format_args!("reserved upload mapping ownership is uncertain")),
            }};
            let (source, data) = list.copy_upload_frozen(host, self.bytes)?;
            if data.is_null() || !ahead::private_source_bounds(source.base, self.bytes,
                unsafe { source.buffer.GetDesc() }.Width)
                || !source.matches(self.bytes) { return None; }
            // SAFETY: this submission retains an exclusive mapped range.
            let dest = unsafe { std::slice::from_raw_parts_mut(data, bytes) };
            let initialized = detile_reserved(&self.layout, read, held, &self.footprints, &self.rows, dest)?;
            Some(ReservedFreeze::Copy { coverage: ReservedCoverage { serial: self.serial, initialized, held, digest: hash }, source, permit, mapping })
        })
    }

    /// Levels on demand: what says, beside the mapping, which levels of
    /// the texture are the title's now. First the lowest level a live view
    /// of the texture shows (0 without a view that says): the title's own
    /// word, a texture it holds from level 3 on is viewed from level 3.
    /// Then where the next texture placed in this one's span starts, in
    /// bytes from this one's start (`u64::MAX`: none does): for a texture
    /// viewed from level 0 although a neighbour sits where its large
    /// levels would be.
    fn judgement(&self) -> [u64; 2] {
        let start = self.memory as u64;
        let first = crate::descriptor::host::first_viewed(start).map_or(0, u64::from);
        let limit = crate::descriptor::host::next_start(start, start.saturating_add(self.layout.size))
            .map_or(u64::MAX, |at| at - start);
        [first, limit]
    }

    /// The title memory the texture is read from: address and bytes.
    pub(crate) fn memory(&self) -> (usize, usize) {
        (self.memory as usize, self.read)
    }

    pub(crate) fn staging_serial(&self)->u64 {self.serial}
    pub(crate) fn late_source_capture(&self)->bool {self.strict_snapshot || self.on_demand}

    /// The tracked texture occurrence is prepared exactly at its Step,
    /// not by the cache-wide speculative refresh or write-watch skip.
    /// Keep the existing staging payload and existing capture scratch.
    pub(crate) fn refresh_ring(&self,source:crate::port::RingFillSource) {
        if self.strict_snapshot || self.on_demand {return;}
        let started=std::time::Instant::now();
        let mut last=self.last.lock().unwrap_or_else(|e|e.into_inner());
        let hash=with_ring_texture_bytes(self.read,source,|read|
            self.detile_snapshot(read).then(||digest(read)))
            .unwrap_or_else(||crate::host::fail(format_args!("tracked texture lost its recorded source or detile")));
        last.hash=Some(hash);
        last.asked=0;
        last.partial=None;
        self.exact.store(false,std::sync::atomic::Ordering::Relaxed);
        crate::host::PREPARING[2].fetch_add(started.elapsed().as_micros() as u64,std::sync::atomic::Ordering::Relaxed);
        crate::host::PREPARING[3].fetch_add(self.read as u64,std::sync::atomic::Ordering::Relaxed);
    }

    /// The host copy holds what the staging buffer was filled from
    /// ([`unchanged`]).
    fn note_held(&self) {
        let hash = self.last.lock().unwrap_or_else(|e| e.into_inner()).hash;
        *self.holds.lock().unwrap_or_else(|e| e.into_inner()) = hash.map(|hash| (self.first, hash));
    }

    /// Detiles the texture memory into the staging buffer if it changed
    /// since the last time (and is mapped at all).
    pub(crate) fn refresh(&self) {
        // Strict handoffs are read after the list's deferred CPU steps, not
        // by an earlier speculative/wide refresh. Step::Texture still names
        // the source range for ordering against previous GPU writes.
        if self.strict_snapshot || self.on_demand {
            return;
        }
        use std::sync::atomic::Ordering::Relaxed;
        let started = std::time::Instant::now();
        let _texture = crate::timeline::span("a texture's refresh");
        let read = self.refresh_now();
        let preparing = &crate::host::PREPARING;
        preparing[2].fetch_add(started.elapsed().as_micros() as u64, Relaxed);
        preparing[3].fetch_add(read as u64, Relaxed);
    }

    /// Ahead work has no list to retry an incomplete snapshot. Only submit
    /// a fully read, successfully detiled private staging allocation.
    fn refresh_ahead(&self) -> bool {
        with_speculative_read(self.read, |read| {
            if stable_source_range(self.memory as usize, read.len(), || crate::host::read_there(self.memory, read)) != Some(read.len()) {
                return None;
            }
            if !self.detile_snapshot(read) {
                return None;
            }
            self.last.lock().unwrap_or_else(|e| e.into_inner()).hash = Some(digest(read));
            Some(())
        }).is_some()
    }

    // The fence proves what arrived on the GPU, not that the title still
    // requests those bytes. Refuse publication if the full source changed.
    fn worker_snapshot_current(&self) -> bool {
        let Some(held) = self.last.lock().unwrap_or_else(|e| e.into_inner()).hash else {
            return false;
        };
        with_speculative_read(self.read, |read| {
            let got = stable_source_range(self.memory as usize, read.len(), || crate::host::read_there(self.memory, read));
            got.filter(|&got| ahead_snapshot_matches(read, got, held, self.read, self.read))
        }).is_some()
    }

    /// The ordinary queue owns the copy now. Read the full footprint under
    /// the mapping lock, zeroing absent pages as the ordinary sparse path
    /// does. Only a full, byte-equal snapshot may avoid a second GPU copy.
    fn refresh_ahead_for_list(&self, prior: SnapshotProof,receipt:Option<crate::port::RingFillSource>) -> Option<SnapshotDecision> {
        let _mapped = receipt.is_none().then(crate::watch::title_memory_reading);
        let mut last = self.last.lock().unwrap_or_else(|e| e.into_inner());
        with_read(self.read, |read| {
            let mut finish=|read:&[u8],got:usize| {
            let hash = digest(read);
            let current = (got == read.len()).then_some((self.first, hash));
            let decision = snapshot_decision(prior, current);
            if matches!(decision, SnapshotDecision::Copy(_)) {
                // Do not expose an uninitialized or partially detiled buffer
                // to a command list whose descriptor was already recorded.
                if !self.detile_snapshot(read) {
                    crate::host::fail(format_args!("texture recovery detile failed"));
                }
                last.hash = Some(hash);
            }
            last.asked = 0;
            last.partial = (got != read.len()).then(crate::frame::current);
            // A sparse fallback is fully initialized but is not evidence
            // of unchanged title content; leave it eligible for a retry.
            decision
            };
            if let Some(source)=receipt {
                source.with_host_scratch(read,|read|finish(read,read.len()))
            } else {
                let got=crate::host::read_there(self.memory,read);
                Some(finish(read,got))
            }
        })
    }

    /// Capture once, compare against the exact native proof, and detile
    /// straight into the immutable list-owned upload only if required.
    /// Partial reads keep the existing zero-fill policy but never prove
    /// digest reuse. No source mapping lock spans GPU allocation.
    /// For a required fallback, leave any retained mirror and its Last
    /// metadata untouched; strict replays use native proof and fresh reads.
    fn freeze_strict_direct(&self, list: &HostList, prior: SnapshotProof, receipt:Option<crate::port::RingFillSource>,
        required: bool, settled: Option<&crate::host::SettledPrivateSubmission<'_>>)
        -> Option<(SnapshotDecision, Option<StrictCopySource>)> {
        if !self.strict_snapshot || self.on_demand || (self.required_geometry && !required) { return None; }
        // A fresh settled recovery's geometry belongs only to its
        // recorded required intent. A later nonsettled replay may still
        // use the legacy required allocation; an optional mirrorless
        // cache entry always keeps its B199 reserve policy.
        let bounded = strict_frozen_bounded(self.buffer.is_some(), self.required_geometry);
        let bytes = usize::try_from(self.bytes).ok()?;
        let capture = |read: &mut [u8]| {
            let finish=|read:&[u8],got:usize| freeze_snapshot_payload(prior, self.first, read, got, |read| {
                let (source, data) = list.copy_upload_strict(host()?, self.bytes, bounded, required, settled)?;
                if data.is_null() || !source.matches(self.bytes, bounded || settled.is_some()) { return None; }
                // SAFETY: the frozen owner retains an exclusive mapped range.
                let dest = unsafe { std::slice::from_raw_parts_mut(data, bytes) };
                dest.fill(0);
                if !self.detile_into(read, dest) { return None; }
                if self.buffer.is_none() {
                    MIRRORLESS[2].fetch_add(self.bytes, std::sync::atomic::Ordering::Relaxed);
                }
                Some(source)
            });
            if let Some(source)=receipt {
                source.with_host_scratch(read,|read|finish(read,read.len()))?
            } else {
                let got={
                    let _mapped=crate::watch::title_memory_reading();
                    // read_there initializes the whole capture, including
                    // absent pages and failed partial kernel reads.
                    crate::host::read_there(self.memory,read)
                };
                finish(read,got)
            }
        };
        // Keep the buffered fallback's existing capture allocation
        // semantics (including sizes beyond the mirrorless limit).
        if bounded { with_reserved_read(self.read, capture) }
        else { with_read(self.read, capture) }
    }

    fn movie_plane(&self) -> bool {
        use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8_UNORM;
        let desc = &self.layout.desc;
        !self.on_demand
            && desc.dimension == victory_formats::texture::Dimension::Tex2d
            && desc.swizzle.0 == 0
            && desc.depth == 1
            && desc.mips == 1
            && desc.samples == 1
            && self.footprints.len() == 1
            && self.footprints[0].Offset == 0
            && self.footprints[0].Footprint.Format == DXGI_FORMAT_R8_UNORM
    }

    /// Returns the bytes of title memory read.
    fn refresh_now(&self) -> usize {
        let whole = std::time::Instant::now();
        let read = self.refresh_timed();
        REFRESH_WAITS[3].fetch_add(whole.elapsed().as_micros() as u64, std::sync::atomic::Ordering::Relaxed);
        read
    }

    fn refresh_timed(&self) -> usize {
        let size = self.read;
        let start = self.memory as usize;
        let mut last = waited(0, || self.last.lock().unwrap_or_else(|e| e.into_inner()));
        let last = &mut *last;
        let exact = self.exact.swap(false, std::sync::atomic::Ordering::Relaxed);
        let alone = self.once.load(std::sync::atomic::Ordering::Relaxed);
        if alone && !exact && last.hash.is_some() {
            return 0;
        }
        if !alone && let Some((now, written)) = waited(1, || crate::watch::writes(start, start + size, false)) {
            if !exact && last.asked != 0 && written.iter().all(|&(_, w)| w <= last.asked) {
                return 0;
            }
            // Read through the copy, which stands unmapped pages: memory of
            // big pools is too slow to ask page by page.
            let accepted = with_read(size, |read| {
                if stable_source(|| {
                    crate::host::copy_mapped(read.as_mut_ptr(), self.memory, size, false);
                }).is_none() { return false; }
                self.detile_snapshot(read);
                true
            });
            if accepted {
                last.asked = now;
                #[cfg(feature = "diagnostics")]
                crate::copystat::add(crate::copystat::C::TexWatched, size as u64);
                return size;
            }
            last.asked = 0;
            last.partial = None;
            // Exact bakes retain the existing blocking fallback below.
            // Ordinary checks can retry at the next refresh.
            if !exact {
                crate::descriptor::host::read_short(start as u64);
                return 0;
            }
        }
        // View memory has no write-watch, and a texture there was hashed
        // whole at every check: 229 MB and 51 ms a frame in a gameplay view
        // where two textures change (run 58). It is guarded now, as buffers
        // in view memory are: a write of the title's to it faults once and
        // is noted, a mapping is announced by the runtime. While neither
        // happened the texture is as it was. What the guard cannot see (a
        // write to the same pages through another view) is still found by
        // the hash, which is taken every eighth frame only, by the
        // texture's address, so the textures take turns.
        // `VICTORY_TEXTURE_GUARD=0` hashes at every check, as before.
        static GUARD: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        // The guard saw no write: a change the hash finds came another way.
        let mut blind = false;
        if !alone
            && *GUARD.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_GUARD").is_none_or(|v| v != "0"))
            && let Some((now, written)) = waited(1, || crate::watch::writes(start, start + size, true))
        {
            const HASH_EVERY: u64 = 8;
            let unwritten = last.asked != 0 && written.iter().all(|&(_, w)| w <= last.asked);
            last.asked = now;
            let frame = crate::frame::current();
            let turn = frame
                .wrapping_add((start >> 16) as u64)
                .is_multiple_of(HASH_EVERY);
            // A texture starts hot: one written that way from its first
            // frames on changes before the hash has ever caught it.
            if last.hot_until == 0 {
                last.hot_until = frame + HOT_FRAMES;
            }
            let hot = hot_textures() && frame < last.hot_until;
            if !exact && unwritten && !turn && !hot {
                return 0;
            }
            blind = unwritten;
        }
        // A change the guard did not see: hashed at every check for a while.
        let found_blind = |last: &mut Last| {
            if blind && hot_textures() {
                last.hot_until = crate::frame::current() + HOT_FRAMES;
                #[cfg(feature = "diagnostics")]
                crate::copystat::add(crate::copystat::C::TexHot, 1);
            }
        };
        // From here on the texture's memory may be read in place. Held until
        // that read is done: the runtime changes what title memory shows
        // only with this taken alone, so what `committed` finds mapped
        // stays mapped (see `crate::watch::title_memory_reading`; without
        // it a page went between the asking and the read in runs 71 and
        // 74).
        let _mapped = if no_wait() && !exact {
            // Not waited for: while the runtime remaps title memory the
            // texture is read through the kernel instead, whole or not at
            // all (`no_wait`).
            let Some(mapped) = crate::watch::title_memory_reading_now() else {
                return self.refresh_unlocked(last, size);
            };
            mapped
        } else if exact && exact_unlocked() {
            match crate::watch::title_memory_reading_now() {
                Some(mapped) => mapped,
                None => match self.refresh_exact_unlocked(last, size) {
                    Some(read) => {
                        if read {
                            found_blind(last);
                        }
                        return size;
                    }
                    None => waited(2, crate::watch::title_memory_reading),
                },
            }
        } else {
            waited(2, crate::watch::title_memory_reading)
        };
        if !committed(self.memory, size) {
            // Partly mapped: a streamed texture with only some mips' pages
            // there, the usual state while it streams in. Read through the
            // copy, which stands unmapped pages (zeros), and upload what
            // is there; nothing at all mapped changes nothing.
            // shortcut: read again at most every 30 frames (reading around
            // unmapped pages is slow, and nothing tells us when pages
            // arrive): a mip that streams in shows up to 30 frames late.
            let frame = crate::frame::current();
            if !exact && last.partial.is_some_and(|at| frame < at + 30) {
                return 0;
            }
            last.partial = Some(frame);
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::TexHashed, size as u64);
            let changed = with_read(size, |read| {
                crate::host::copy_mapped(read.as_mut_ptr(), self.memory, size, false);
                let hash = digest(read);
                if last.hash == Some(hash) {
                    return false;
                }
                last.hash = Some(hash);
                if read.iter().all(|&b| b == 0) {
                    return false;
                }
                self.detile(read);
                true
            });
            #[cfg(feature = "diagnostics")]
            if changed {
                crate::copystat::add(crate::copystat::C::TexChanged, size as u64);
            }
            if changed {
                found_blind(last);
            }
            return size;
        }
        // (A texture with pages in views the runtime keeps in its books
        // alone, `VICTORY_SOFT_VIEWS`, has no memory to read in place: its
        // bytes come from the pages, through the copy. `_mapped` is held: no
        // view becomes one of those before the read in place below is done.)
        if through_copy() || !crate::watch::soft_runs(start, size).is_empty() {
            return with_title(self.memory, size, |tiled| {
                let hash = digest(tiled);
                #[cfg(feature = "diagnostics")]
                crate::copystat::add(crate::copystat::C::TexHashed, size as u64);
                if last.hash == Some(hash) {
                    return size;
                }
                last.hash = Some(hash);
                found_blind(last);
                self.detile(tiled);
                #[cfg(feature = "diagnostics")]
                crate::copystat::add(crate::copystat::C::TexChanged, size as u64);
                size
            });
        }
        // SAFETY: committed memory of the texture's layout size, and it
        // stays committed while `_mapped` is held.
        let tiled = unsafe { std::slice::from_raw_parts(self.memory, size) };
        let hash = digest(tiled);
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::TexHashed, size as u64);
        if last.hash == Some(hash) {
            return size;
        }
        last.hash = Some(hash);
        found_blind(last);
        self.detile(tiled);
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::TexChanged, size as u64);
        size
    }

    /// A refresh while the runtime is remapping title memory ([`no_wait`]):
    /// the texture is read through the kernel, which is rejected if a page
    /// is absent or a mapping changed. Then a staging buffer that was filled
    /// before keeps what it holds and the texture is looked at again at its
    /// next refresh (what was learnt about writes to it is forgotten, so
    /// that it is not passed over as unwritten); one never filled takes the
    /// pages that are there ([`Staging::fill`]). Returns the bytes read.
    fn refresh_unlocked(&self, last: &mut Last, size: usize) -> usize {
        use std::sync::atomic::Ordering::Relaxed;
        let read = self.read_whole_unlocked(last, size).is_some();
        if read {
            UNLOCKED[0].fetch_add(1, Relaxed);
            size
        } else if last.hash.is_none() && fill_unlocked() {
            self.fill(last, size)
        } else {
            UNLOCKED[1].fetch_add(1, Relaxed);
            last.asked = 0;
            last.partial = None;
            crate::descriptor::host::read_short(self.memory as u64);
            0
        }
    }

    /// An exact refresh (for a bake) that finds the runtime remapping
    /// title memory ([`exact_unlocked`]): the texture is read whole through
    /// the kernel, which needs no lock and fails if a page of it is not
    /// there or a mapping changes. `Some(changed)` if a stable snapshot
    /// was read (and detiled if it changed),
    /// `None` otherwise: then the refresh waits for the lock
    /// as before.
    fn refresh_exact_unlocked(&self, last: &mut Last, size: usize) -> Option<bool> {
        use std::sync::atomic::Ordering::Relaxed;
        let read = self.read_whole_unlocked(last, size);
        EXACT_UNLOCKED[usize::from(read.is_none())].fetch_add(1, Relaxed);
        read
    }

    fn read_whole_unlocked(&self, last: &mut Last, size: usize) -> Option<bool> {
        with_read(size, |read| {
            let hash = stable_source_range(self.memory as usize, read.len(), || {
                if !crate::host::read_into(self.memory, read) {
                    return None;
                }
                let hash = digest(read);
                Some(hash)
            })??;
            let changed = last.hash != Some(hash);
            if changed {
                last.hash = Some(hash);
                self.detile_snapshot(read);
            }
            Some(changed)
        })
    }

    /// The first filling of the staging buffer while the runtime is
    /// remapping title memory, of a texture not all of which can be read:
    /// with the pages that are there, zeros for the others, as a partly
    /// mapped texture is filled under the lock. Pages that are away only
    /// for the moment of a change (the runtime unmaps the rest of a view to
    /// change one page of it) are read when that change is over. If less
    /// was read than was mapped when the upload was recorded, or is mapped
    /// now, the texture's slots are looked at again.
    fn fill(&self, last: &mut Last, size: usize) -> usize {
        use std::sync::atomic::Ordering::Relaxed;
        let start = self.memory as u64;
        let sample = with_read(size, |read| {
            let (got, there) = stable_partial(
                || {
                    let got = crate::host::read_there(self.memory, read) as u64;
                    let there = mapped_bytes(self.memory, size);
                    (got, there)
                },
                |&(got, there)| got >= there.max(self.expected.load(Relaxed)),
            )?;
            if got != 0 {
                last.hash = Some(digest(read));
                self.detile_snapshot(read);
            }
            Some((got, there))
        });
        UNLOCKED[2].fetch_add(1, Relaxed);
        let Some((got, there)) = sample else {
            UNLOCKED[3].fetch_add(1, Relaxed);
            last.asked = 0;
            last.partial = None;
            crate::descriptor::host::read_short(start);
            return 0;
        };
        last.partial = Some(crate::frame::current());
        if got < there.max(self.expected.load(Relaxed)) {
            UNLOCKED[3].fetch_add(1, Relaxed);
            last.asked = 0;
            crate::descriptor::host::read_short(start);
        } else {
            crate::descriptor::host::read_all(start);
        }
        size
    }

    /// Detiles `tiled` (the texture's memory) into the staging buffer.
    fn detile(&self, tiled: &[u8]) {
        self.detile_snapshot(tiled);
    }

    fn detile_snapshot(&self, tiled: &[u8]) -> bool {
        if self.on_demand || self.buffer.is_none() {
            return false;
        }
        self.dirty.store(true, std::sync::atomic::Ordering::Relaxed);
        // SAFETY: the staging owner retains the entire mapped range.
        let dest = unsafe { std::slice::from_raw_parts_mut(self.data, self.bytes as usize) };
        self.detile_into(tiled, dest)
    }

    fn detile_into(&self, tiled: &[u8], dest: &mut [u8]) -> bool {
        #[cfg(feature = "diagnostics")]
        if tiled.iter().all(|&b| b == 0) {
            tracing::debug!(
                memory = ?self.memory,
                desc = ?self.layout.desc,
                "a sampled texture's memory is all zero (not streamed yet, or a failed BCPack read)"
            );
        }
        detile_into_footprints(&self.layout, self.first, self.mips, &self.footprints, &self.rows, tiled, dest)
    }
}

fn detile_into_footprints(layout: &victory_formats::texture::Layout, first: u32, mips: u32,
    footprints: &[D3D12_PLACED_SUBRESOURCE_FOOTPRINT], rows: &[u32], tiled: &[u8], dest: &mut [u8]) -> bool {
        let Some(levels) = mips.checked_sub(first).filter(|&n| n != 0) else { return false; };
        if footprints.is_empty() || footprints.len() != rows.len() { return false; }
        for (i, (footprint, &rows)) in footprints.iter().zip(rows).enumerate() {
            let (mip, slice) = (first + i as u32 % levels, i as u32 / levels);
            let f = footprint.Footprint;
            let pitch = f.RowPitch as usize;
            // The last row of the last subresource is not padded to its pitch
            // (VIctory 4fc9d70): to the end of the buffer at most, where a
            // block of the pool goes on with another texture's.
            let Some(slice_pitch) = pitch.checked_mul(rows as usize) else { return false; };
            let Some(span) = slice_pitch.checked_mul(f.Depth as usize) else { return false; };
            let Ok(offset) = usize::try_from(footprint.Offset) else { return false; };
            let Some(tail) = dest.get_mut(offset..) else { return false; };
            let len = span.min(tail.len());
            let linear = &mut tail[..len];
            if let Err(e) =
                layout
                    .detile(tiled, mip, slice, linear, pitch, slice_pitch)
            {
                tracing::warn!(?e, mip, slice, "texture not detiled");
                return false;
            }
        }
        true
}

/// Lets go of a title texture's staging buffer (lists that recorded an
/// upload from it hold it until they have run); the next upload makes one
/// anew.
pub(crate) fn unstage(resource: This) {
    let mut map = STAGING.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(map) = map.as_mut() {
        map.remove(&(resource as usize));
    }
}

/// Where a staged title texture's memory is: address and bytes.
pub(crate) fn staged_memory(resource: This) -> Option<(u64, u64)> {
    let map = STAGING.lock().unwrap_or_else(|e| e.into_inner());
    let (at, len) = map.as_ref()?.get(&(resource as usize))?.memory();
    Some((at as u64, len as u64))
}

/// A fingerprint of the title memory `[at, at + len)`, never 0: of all of
/// it up to 48 KiB, else of 16 KiB at its start, its middle and its end
/// (a texture streams in whole mips; the small ones lie first). Read
/// through the kernel, so pages not there count as zeros.
pub(crate) fn fingerprint(at: u64, len: u64) -> u64 {
    thread_local! {
        static READ: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
    }
    READ.with(|read| {
        let mut read = read.borrow_mut();
        read.resize(3 * FINGERPRINT_WINDOW, 0);
        sampled_fingerprint(len as usize, |from, bytes| {
            read[..bytes].fill(0);
            crate::host::copy_mapped(read.as_mut_ptr(), (at as usize + from) as *const u8, bytes, false);
            digest(&read[..bytes])
        })
    })
}

const FINGERPRINT_WINDOW: usize = 16 << 10;

fn finish_fingerprint(print: u128) -> u64 {
    (print as u64 ^ (print >> 64) as u64) | 1
}

fn sampled_fingerprint(len: usize, mut take: impl FnMut(usize, usize) -> Digest) -> u64 {
    let w = FINGERPRINT_WINDOW;
    if len <= 3 * w {
        return finish_fingerprint(take(0, len).0);
    }
    let mut print = 0u128;
    for from in [0, (len / 2) & !0xfff, len - w] {
        print = print.rotate_left(37) ^ take(from, w).0;
    }
    finish_fingerprint(print)
}

/// Whether a title texture has a staging buffer: a list recorded its
/// upload, and the lists that sample it check it at submission.
/// For the frame listing: whether a list has uploaded `resource`'s staging
/// buffer, and whether it was detiled since. None: it has none.
#[cfg(feature = "diagnostics")]
pub(crate) fn staged_state(resource: This) -> Option<(bool, bool)> {
    use std::sync::atomic::Ordering::Relaxed;
    let map = STAGING.lock().unwrap_or_else(|e| e.into_inner());
    let staging = map.as_ref()?.get(&(resource as usize))?;
    Some((staging.uploaded.load(Relaxed), staging.dirty.load(Relaxed)))
}

/// Whether the levels from `first` on of `resource`'s host copy were filled
/// from the bytes title memory holds now: an upload would bring nothing new.
/// (Of 787 repeated uploads of a frame that streams 398 were equal in every
/// byte, and a texture uploaded again costs a staging buffer, a detiling and
/// a copy more than this look.) `VICTORY_TEXTURE_SAME=0`: not asked.
pub(crate) fn unchanged(resource: This, first: u32) -> bool {
    unchanged_recheck(resource, first, false).is_some()
}

/// A successful unchanged check and, when requested and fully covered, the
/// recheck fingerprint from the same bytes. None inside Some requests the
/// original separate fingerprint read.
pub(crate) fn unchanged_recheck(resource: This, first: u32, recheck: bool) -> Option<Option<(u64, u64, u64)>> {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_SAME").is_none_or(|v| v != "0")) {
        return None;
    }
    let copy = crate::resource::made_copy(resource)?;
    // Every worker-derived ordinary upload must compare after deferred CPU
    // steps, including after staging eviction and ordinary recovery.
    if copy.tiled.is_some() || ahead::snapshot_owned(copy.ahead.load(std::sync::atomic::Ordering::Acquire)) {
        return None;
    }
    let (from, held) = (*copy.holds.lock().unwrap_or_else(|e| e.into_inner()))?;
    let (memory, desc) = crate::resource::texture_memory(resource)?;
    let layout = crate::resource::texture_layout(&desc)?;
    let layout = &layout.planes[0].layout;
    let requested = crate::resource::read_from(layout, first);
    if from > requested.max(copy.base) {
        return None;
    }
    let size = layout.bytes_from(from) as usize;
    let span = (recheck && recheck_snapshot_on()).then(|| (memory as u64, layout.bytes_from(requested)));
    with_read(size, |read| {
        unchanged_from_read(read, held, span, |read| crate::host::read_there(memory, read))
    })
}

fn unchanged_from_read(
    read: &mut [u8], held: Digest, span: Option<(u64, u64)>,
    read_source: impl FnOnce(&mut [u8]) -> usize,
) -> Option<Option<(u64, u64, u64)>> {
    let got = stable_source(|| read_source(read))?;
    unchanged_snapshot(read, got, held, span)
}

fn recheck_snapshot_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    #[cfg(feature = "diagnostics")]
    if crate::copystat::mode() != 0 {
        return false;
    }
    *ON.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_RECHECK_SNAPSHOT").is_some_and(|v| v == "1"))
}

fn unchanged_snapshot(read: &[u8], got: usize, held: Digest, span: Option<(u64, u64)>) -> Option<Option<(u64, u64, u64)>> {
    if got == 0 || digest(read) != held {
        return None;
    }
    // The existing same-content decision tolerates missing pages (zeros).
    // Preserve that decision, but only reuse a fully read, covered span
    // for the separate recheck. In particular a view whose host copy
    // starts at a smaller mip may request a larger fingerprint span.
    Some(span.and_then(|(at, len)| {
        let n = usize::try_from(len).ok()?;
        if got != read.len() || n == 0 || n > got {
            return None;
        }
        let print = if n == read.len() && n <= 3 * FINGERPRINT_WINDOW {
            // The full hash already computed for the equality test.
            finish_fingerprint(held.0)
        } else {
            sampled_fingerprint(n, |from, bytes| digest(&read[from..from + bytes]))
        };
        Some((at, len, print))
    }))
}

#[cfg(test)]
mod recheck_snapshot_tests {
    use super::*;

    #[test]
    fn cpu_b155_exact_snapshot_survives_only_proven_disjoint_private_free() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_DECOMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE,
            VirtualAlloc, VirtualFree,
        };
        const PAGE: usize = 4096;
        let raw = unsafe { VirtualAlloc(std::ptr::null(), 3 * PAGE,
            MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) }.cast::<u8>();
        assert!(!raw.is_null());
        unsafe { std::ptr::write_bytes(raw, 0x5a, 3 * PAGE) };
        let at = raw as usize;
        let free = |offset: usize, certify: bool| {
            let mut permit = crate::watch::title_memory_preparing_free(at + offset, PAGE, MEM_DECOMMIT);
            assert_eq!(permit.span(), Some((at + offset, PAGE)));
            assert_ne!(unsafe { VirtualFree(raw.wrapping_add(offset).cast(), PAGE, MEM_DECOMMIT) }, 0);
            if certify { permit.certify_private_free(); }
        };
        let mut bytes = [0; PAGE];
        let value = stable_source_range(at, PAGE, || {
            assert!(crate::host::read_into(raw, &mut bytes));
            free(2 * PAGE, true);
            digest(&bytes)
        });
        assert_eq!(value, Some(digest(&[0x5a; PAGE])));
        // Unknown pointer-based/free mutation remains global.
        assert_eq!(stable_source_range(at, PAGE, || {
            assert!(crate::host::read_into(raw, &mut bytes));
            free(PAGE, false);
            1
        }), None);
        // An overlapping certified change cannot authorize old bytes.
        assert_eq!(stable_source_range(at, PAGE, || {
            assert!(crate::host::read_into(raw, &mut bytes));
            free(0, true);
            1
        }), None);
        let permit = crate::watch::title_memory_preparing_free(at, 0, MEM_RELEASE);
        assert_eq!(stable_source_range(at, PAGE, || panic!("active mutation")), None::<()>);
        assert_ne!(unsafe { VirtualFree(raw.cast(), 0, MEM_RELEASE) }, 0);
        drop(permit);
    }

    #[test]
    fn texture_source21_remap_interleaving() {
        const CHILD: &str = "VICTORY_TEST_TEXTURE_SOURCE21_CHILD";
        if std::env::var_os(CHILD).is_none() {
            let output = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", "texture::recheck_snapshot_tests::texture_source21_remap_interleaving", "--nocapture"])
                .env(CHILD, "1").output().unwrap();
            assert!(output.status.success(), "{}\n{}", String::from_utf8_lossy(&output.stdout), String::from_utf8_lossy(&output.stderr));
            return;
        }
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_DECOMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE,
            VirtualAlloc, VirtualFree,
        };
        const PAGE: usize = 4096;
        let at = unsafe { VirtualAlloc(std::ptr::null(), 2 * PAGE, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE) }.cast::<u8>();
        assert!(!at.is_null());
        unsafe { std::ptr::write_bytes(at, 0x41, 2 * PAGE); }
        let address = at as usize;
        let change = |value: u8| {
            let _remapping = crate::watch::title_memory_remapping();
            let page = (address + PAGE) as *mut u8;
            assert_ne!(unsafe { VirtualFree(page.cast(), PAGE, MEM_DECOMMIT) }, 0);
            assert_eq!(unsafe { VirtualAlloc(page.cast(), PAGE, MEM_COMMIT, PAGE_READWRITE) }, page.cast());
            unsafe { std::ptr::write_bytes(page, value, PAGE); }
        };
        let mut read = vec![0; 2 * PAGE];
        let original = digest(&vec![0x41; 2 * PAGE]);
        let span = Some((address as u64, (2 * PAGE) as u64));
        assert_eq!(
            unchanged_from_read(&mut read, original, span, |out| crate::host::read_there(at, out)),
            Some(Some((address as u64, (2 * PAGE) as u64, finish_fingerprint(original.0))))
        );

        // Two individually successful reads from different generations.
        // The mixed bytes can even match a previously held hash. They must
        // not suppress an upload or yield a recheck fingerprint.
        let mut mixed = vec![0x41; 2 * PAGE];
        mixed[PAGE..].fill(0x42);
        let held = digest(&mixed);
        assert_eq!(unchanged_from_read(&mut read, held, span, |out| {
            assert!(crate::host::read_into(at, &mut out[..PAGE]));
            change(0x42);
            assert!(crate::host::read_into(at.wrapping_add(PAGE), &mut out[PAGE..]));
            2 * PAGE
        }), None);
        assert_eq!(read, mixed);
        assert!(unchanged_snapshot(&read, 2 * PAGE, held, span).is_some(),
            "the previous unchecked equality test would accept these bytes");
        assert!(unchanged_from_read(&mut read, held, span, |out| crate::host::read_there(at, out)).is_some());

        // A read beginning in an odd generation is not attempted.
        {
            let _remapping = crate::watch::title_memory_remapping();
            assert_eq!(stable_source(|| panic!("must not read during remap")), None::<()>);
        }

        // A genuinely absent page is still a valid partial snapshot;
        // preserve zero-fill and the old same-content policy.
        {
            let _remapping = crate::watch::title_memory_remapping();
            assert_ne!(unsafe { VirtualFree(at.wrapping_add(PAGE).cast(), PAGE, MEM_DECOMMIT) }, 0);
        }
        let got = stable_partial(|| crate::host::read_there(at, &mut read), |&got| got >= PAGE);
        assert_eq!(got, Some(PAGE));
        assert_eq!(&read[..PAGE], &[0x41; PAGE]);
        assert_eq!(&read[PAGE..], &[0; PAGE]);
        let partial = digest(&read);
        assert_eq!(unchanged_from_read(&mut read, partial, span, |out| crate::host::read_there(at, out)), Some(None));
        assert_eq!(stable_source(|| crate::host::read_into(at, &mut read)), Some(false));

        // A later unstable attempt overwrites the scratch buffer; never
        // report the earlier stable attempt's metadata for those bytes.
        let mut attempts = 0;
        let got = stable_partial(|| {
            attempts += 1;
            let got = crate::host::read_there(at, &mut read);
            if attempts > 1 {
                change(attempts);
            }
            got
        }, |_| false);
        assert_eq!(attempts, 4);
        assert_eq!(got, None);
        let got = stable_partial(|| crate::host::read_there(at, &mut read), |&got| got == 2 * PAGE);
        assert_eq!(got, Some(2 * PAGE));
        assert_eq!(&read[PAGE..], &[4; PAGE]);
        assert_ne!(unsafe { VirtualFree(at.cast(), 0, MEM_RELEASE) }, 0);
    }

    #[test]
    fn same_content_recheck_reuses_complete_comparison_bytes() {
        for len in [1, 4096, 49152, 49153, 65537, 262144] {
            let bytes: Vec<u8> = (0..len).map(|i| (i * 13 + i / 509) as u8).collect();
            let at = bytes.as_ptr() as u64;
            let held = digest(&bytes);
            for span in [len, len / 2 + 1] {
                let result = unchanged_snapshot(&bytes, len, held, Some((at, span as u64)));
                assert_eq!(result, Some(Some((at, span as u64, fingerprint(at, span as u64)))), "complete snapshot for {len}/{span}");
            }
            assert_eq!(unchanged_snapshot(&bytes, len, held, None), Some(None));
            assert_eq!(unchanged_snapshot(&bytes, len, held, Some((at, len as u64 + 1))), Some(None));
            assert_eq!(unchanged_snapshot(&bytes, len - 1, held, Some((at, len as u64))), if len == 1 { None } else { Some(None) });
            assert_eq!(unchanged_snapshot(&bytes, 0, held, Some((at, len as u64))), None);
            let mut changed = bytes.clone();
            changed[0] ^= 1;
            assert_eq!(unchanged_snapshot(&changed, len, held, Some((at, len as u64))), None);
        }
    }

    #[test]
    fn recheck_does_not_mask_a_write_after_the_same_content_decision() {
        let mut title = vec![0x41u8; 128 << 10];
        let snapshot = title.clone();
        let at = title.as_ptr() as u64;
        let held = digest(&snapshot);
        let before = fingerprint(at, title.len() as u64);
        // This title write lands after the comparison's read, before the
        // descriptor is told its host copy is already up to date.
        title[0] = 0x42;
        let captured = unchanged_snapshot(&snapshot, snapshot.len(), held, Some((at, title.len() as u64)));
        assert_eq!(captured, Some(Some((at, title.len() as u64, before))));
        assert_ne!(fingerprint(at, title.len() as u64), before);
        assert_eq!(unchanged_snapshot(&title, title.len(), held, Some((at, title.len() as u64))), None);
    }

    #[test]
    #[ignore = "physical title texture upload/readback and recheck; run alone"]
    fn same_content_recheck_after_actual_prelude_upload() {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
        let expected = std::env::var_os("VICTORY_EXPECT_RECHECK_SNAPSHOT").is_some_and(|v| v == "1");
        assert!(prelude_uploads());
        let host = host().expect("native host");
        let _ = host.log_messages();
        // One regular RGBA8 texture, not the movie-plane path. The placed
        // texture table keeps its title address for this standalone process.
        let desc = [3u32, 0, 0, 0, 64, 0, 64, 0x10001, 28, 1, 0, 1, 0, 0];
        let size = crate::resource::placed_bytes(&desc).expect("title layout") as usize;
        let memory = unsafe { VirtualAlloc(std::ptr::null(), size, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) }.cast::<u8>();
        assert!(!memory.is_null());
        let resource = crate::resource::texture_at(memory as u64, &desc).expect("title texture");
        let copy = crate::resource::host_copy(resource).expect("host copy");
        assert!(copy.tiled.is_none());
        let d = unsafe { copy.texture.GetDesc() };
        let mut footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
        let mut rows = 0;
        let mut total = 0;
        unsafe {
            host.device.GetCopyableFootprints(&d, 0, 1, 0, Some(&mut footprint), Some(&mut rows), None, Some(&mut total));
        }
        assert_eq!((rows, footprint.Footprint.Width, footprint.Footprint.Height), (64, 64, 64));
        let readback = host.read_back_buffer(total).expect("readback");
        let upload = |value: u8| {
            unsafe { memory.write_bytes(value, size) };
            let list = host.new_list().expect("list");
            PICKING.set(Some(u64::MAX));
            upload_from(&list, resource, 0);
            PICKING.set(None);
            assert!(is_staged(resource));
            let _ = list.transition(resource, D3D12_RESOURCE_STATE_COPY_SOURCE.0 as u32);
            let to = D3D12_TEXTURE_COPY_LOCATION {
                pResource: unsafe { std::mem::transmute_copy(&readback) },
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: footprint },
            };
            let from = D3D12_TEXTURE_COPY_LOCATION {
                pResource: unsafe { std::mem::transmute_copy(&copy.texture) },
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
            };
            unsafe { list.list.CopyTextureRegion(&to, 0, 0, 0, &from, None) };
            list.close();
            host.execute_sync_internal(&list);
            let mut data = std::ptr::null_mut();
            unsafe {
                readback.Map(0, None, Some(&mut data)).expect("readback map");
                for row in 0..rows as usize {
                    let at = data.cast::<u8>().add(footprint.Offset as usize + row * footprint.Footprint.RowPitch as usize);
                    assert!(std::slice::from_raw_parts(at, 64 * 4).iter().all(|&b| b == value));
                }
                readback.Unmap(0, None);
            }
            drop(list);
            unstage(resource);
            assert!(!is_staged(resource));
        };
        upload(0x35);
        let (at, len) = title_span(resource, 0).expect("title span");
        let print = fingerprint(at, len);
        assert_eq!(unchanged_recheck(resource, 0, true), Some(expected.then_some((at, len, print))));
        assert!(unchanged(resource, 0));
        unsafe { memory.write_bytes(0xA8, size) };
        assert_ne!(fingerprint(at, len), print);
        assert_eq!(unchanged_recheck(resource, 0, true), None);
        upload(0xA8);
        assert_eq!(unchanged_recheck(resource, 0, true), Some(expected.then_some((at, len, fingerprint(at, len)))));
        assert!(unsafe { host.device.GetDeviceRemovedReason() }.is_ok());
        assert_eq!(host.log_messages(), None);
        eprintln!("actual prelude upload/readback and same/changed recheck passed (snapshot expected {expected})");
    }
}

/// Where the levels from `first` on of a title texture are: address and
/// bytes.
pub(crate) fn title_span(resource: This, first: u32) -> Option<(u64, u64)> {
    let (memory, desc) = crate::resource::texture_memory(resource)?;
    let layout = crate::resource::texture_layout(&desc)?;
    let layout = &layout.planes[0].layout;
    Some((memory as u64, layout.bytes_from(crate::resource::read_from(layout, first))))
}

pub(crate) fn is_staged(resource: This) -> bool {
    let map = STAGING.lock().unwrap_or_else(|e| e.into_inner());
    map.as_ref().is_some_and(|map| map.contains_key(&(resource as usize)))
}

/// The bytes of a title texture's memory, and whether all of it is mapped,
/// if the texture has been staged for upload.
/// (Whether it is mapped is asked only if `ask`; else it counts as mapped.)
/// Only of a texture at an address the title mapped
/// ([`crate::resource::at_title_address`]): the memory of any other is all
/// there while it lives. The pass over textures picked by index asked it of
/// every texture object it took, 20,000-57,000 every 5 seconds, most of them
/// read through tables (a question per 256 pages: 18-111 us for 1-16 MB,
/// milliseconds when the pages had left the working set, and each such page
/// read back into it), for 66 found not all there in a whole run
/// (coolfox-20261126-223059); the pass's unattributed time went with their
/// count, 13 us each. Of one at a title address, the runtime's views of
/// physical pages answer where they cover the memory ([`all_there`]: one
/// look, under a microsecond), as they do for placed textures
/// ([`mapped_bytes`]). `VICTORY_STAGED_ASK_ALL=1`: Windows is asked of every
/// texture, as before.
pub(crate) fn staged(resource: This, ask: bool) -> Option<(u64, bool)> {
    static ALL: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let s = {
        let map = STAGING.lock().unwrap_or_else(|e| e.into_inner());
        map.as_ref()?.get(&(resource as usize))?.clone()
    };
    let whole = !ask
        || if *ALL.get_or_init(|| std::env::var_os("VICTORY_STAGED_ASK_ALL").is_some_and(|v| v == "1")) {
            committed(s.memory, s.read)
        } else {
            !crate::resource::at_title_address(resource) || all_there(s.memory, s.read)
        };
    Some((s.read as u64, whole))
}

/// Whether all of `[at, at + len)` is mapped: by the runtime's views of
/// physical pages where any lies there (as [`mapped_bytes`] asks), else by
/// asking Windows ([`committed`]).
fn all_there(at: *const u8, len: usize) -> bool {
    match by_views().then(|| crate::inplace::shown_bytes(at as usize, len)).flatten() {
        Some(there) => there >= len as u64,
        None => committed(at, len),
    }
}

/// Whether how much of title memory is mapped is asked of the runtime's
/// views of physical pages first (`VICTORY_MAPPED_BY_VIEWS=0`: of Windows).
fn by_views() -> bool {
    static BY_VIEWS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *BY_VIEWS.get_or_init(|| std::env::var_os("VICTORY_MAPPED_BY_VIEWS").is_none_or(|v| v != "0"))
}

/// Whether `[at, at + len)` is committed memory (streamed textures may be
/// unmapped until their pages arrive).
pub(crate) fn committed(at: *const u8, len: usize) -> bool {
    if crate::watch::soft().is_some() {
        // Views the runtime keeps in its books alone (`VICTORY_SOFT_VIEWS`)
        // are committed as far as the title goes, and stay as they are;
        // Windows is asked about what lies between them.
        let runs = crate::watch::soft_runs(at as usize, len);
        if runs.is_empty() {
            return committed_there(at, len);
        }
        let (mut from, end) = (at as usize, at as usize + len);
        for (run, bytes) in runs {
            if run > from && !committed_there(from as *const u8, run - from) {
                return false;
            }
            from = run + bytes;
        }
        return from >= end || committed_there(from as *const u8, end - from);
    }
    // Memory the runtime mapped lazily is committed as far as the title
    // goes: made real before Windows is asked.
    crate::watch::materialize(at as usize, len);
    committed_there(at, len)
}

/// [`committed`], of memory the host has mapped or has not.
fn committed_there(at: *const u8, len: usize) -> bool {
    if by_query() {
        return committed_by_query(at, len);
    }
    if len == 0 {
        return true;
    }
    let (there, of) = readable(at as usize, len, true);
    there == of
}

/// Whether the two questions above and below are put to `VirtualQuery`, as
/// they were (`VICTORY_COMMITTED_QUERY=1`). `VirtualQuery` answers with the
/// length of the run of pages in the same state, which it finds by walking
/// the page tables to the run's end: 8.8 ms for one question in the title's
/// 1.1 GB block (round 6). The pass over the heap's views asks three or
/// more of them for every texture slot that is due, 3,000 slots a frame
/// when the card has no room (run 75): that pass then ran 208-264 ms, and
/// while it ran the submitting thread's write-watch askings waited behind
/// the walks (run 76: 8-22 askings a frame of 6-21 ms each, 46-172 ms).
fn by_query() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_COMMITTED_QUERY").is_some_and(|v| v == "1"))
}

/// Of the kernel's pages that hold `[at, at + len)` (`len > 0`): how many
/// can be read, and how many there are; with `all`, it stops at the first
/// that cannot. One question to the kernel for up to 256 pages at once
/// (`QueryWorkingSetEx`: the state of each page asked about, no walk); a
/// page not in the working set may still be there (never touched, or
/// trimmed), and a one-byte read through the kernel says.
/// A page that is committed and may not be read counts as not there, which
/// is what the callers ask for: they read or write the memory next.
fn readable(at: usize, len: usize, all: bool) -> (usize, usize) {
    use windows_sys::Win32::System::ProcessStatus::{K32QueryWorkingSetEx, PSAPI_WORKING_SET_EX_INFORMATION};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    const KERNEL_PAGE: usize = 4096;
    let (first, last) = (at / KERNEL_PAGE, at.saturating_add(len - 1) / KERNEL_PAGE);
    let of = last - first + 1;
    let mut there = 0;
    // SAFETY: plain data.
    let mut info: [PSAPI_WORKING_SET_EX_INFORMATION; 256] = unsafe { std::mem::zeroed() };
    let mut page = first;
    while page <= last {
        let n = (last - page + 1).min(info.len());
        for (i, entry) in info[..n].iter_mut().enumerate() {
            entry.VirtualAddress = ((page + i) * KERNEL_PAGE) as *mut _;
        }
        // SAFETY: `n` entries of the size given; our own process.
        let asked = unsafe {
            K32QueryWorkingSetEx(
                GetCurrentProcess(),
                info.as_mut_ptr().cast(),
                (n * size_of::<PSAPI_WORKING_SET_EX_INFORMATION>()) as u32,
            )
        } != 0;
        for (i, entry) in info[..n].iter().enumerate() {
            // Bit 0 of the answer: the page is in the working set.
            // SAFETY: plain data the query filled in.
            let valid = asked && unsafe { entry.VirtualAttributes.Flags } & 1 != 0;
            let mut byte = [0u8];
            if valid || crate::host::read_into(((page + i) * KERNEL_PAGE) as *const u8, &mut byte) {
                there += 1;
            } else if all {
                return (there, of);
            }
        }
        page += n;
    }
    (there, of)
}

fn committed_by_query(at: *const u8, len: usize) -> bool {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEMORY_BASIC_INFORMATION, VirtualQuery};
    let mut p = at as usize;
    let end = p + len;
    while p < end {
        // SAFETY: plain data filled in by the query.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer of the right size.
        let n = unsafe { VirtualQuery(p as *const _, &mut info, size_of_val(&info)) };
        if n == 0 || info.State != MEM_COMMIT {
            return false;
        }
        p = info.BaseAddress as usize + info.RegionSize;
    }
    true
}

/// How many bytes of `[at, at + len)` are committed memory: all of a
/// texture that is there, some of one streaming in (its smaller mips lie
/// at the start of its memory, and their pages are mapped first), none of
/// one not there. With neither the first nor the last page committed the
/// answer is none without a look at the pages between (two queries for the
/// slots whose texture is away, which are asked again and again).
pub(crate) fn mapped_bytes(at: *const u8, len: usize) -> u64 {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEMORY_BASIC_INFORMATION, VirtualQuery};
    if len == 0 {
        return 0;
    }
    let start = at as usize;
    let end = start.saturating_add(len);
    // Streamed textures lie in views of physical pages, of which the runtime
    // knows which are there: one look, where the host was asked for every
    // 64 KiB of the texture (and once more for each that is not there).
    // `VICTORY_MAPPED_BY_VIEWS=0`: the host is asked, as before.
    if by_views()
        && let Some(there) = crate::inplace::shown_bytes(start, len)
    {
        return there;
    }
    if !committed(at, 1) && !committed((end - 1) as *const u8, 1) {
        return 0;
    }
    if !by_query() {
        static BY_PAGE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *BY_PAGE.get_or_init(|| std::env::var_os("VICTORY_MAPPED_BY_PAGE").is_some_and(|v| v == "1")) {
            // By page, without the walk: whole pages, cut to the range.
            let (there, _) = readable(start, len, false);
            return (there as u64 * 4096).min(len as u64);
        }
        // By 64 KiB block, one page asked of each: the title's memory is
        // mapped in blocks of that size (the console's page), and the
        // answer is a measure of how much of a texture has arrived, not a
        // promise that every byte can be read (the upload reads through the
        // kernel). By page, a texture half there cost a failed kernel read
        // for each of its missing pages, every frame it stayed due: 1,663
        // textures "uploaded in part" kept the pass over the heap's views at
        // 90-160 ms a frame (run 81). `VICTORY_MAPPED_BY_PAGE=1`: by page.
        const BLOCK: usize = 64 << 10;
        let mut there = 0u64;
        let mut block = start & !(BLOCK - 1);
        while block < end {
            let (lo, hi) = (block.max(start), block.saturating_add(BLOCK).min(end));
            if readable(lo, 1, true).0 == 1 {
                there += (hi - lo) as u64;
            }
            block = block.saturating_add(BLOCK);
        }
        return there;
    }
    let (mut p, mut there) = (start, 0u64);
    while p < end {
        // SAFETY: plain data filled in by the query.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer of the right size.
        let n = unsafe { VirtualQuery(p as *const _, &mut info, size_of_val(&info)) };
        let next = (info.BaseAddress as usize).saturating_add(info.RegionSize).min(end);
        if n == 0 || next <= p {
            break;
        }
        if info.State == MEM_COMMIT {
            there += (next - p) as u64;
        }
        p = next;
    }
    there
}

/// The staging state of a title texture, made on first use.
fn staging(resource: This, copy: &crate::resource::HostTexture, first: u32) -> Option<Arc<Staging>> {
    staging_for_recovery(resource, copy, first, None)
}

fn staging_for_recovery(resource: This, copy: &crate::resource::HostTexture, first: u32,
    settled: Option<&crate::host::SettledPrivateSubmission<'_>>) -> Option<Arc<Staging>> {
    // Derive sparse staging from the exact copy, not a second lookup.
    let on_demand = copy.tiled.is_some();
    let mut map = STAGING.lock().unwrap_or_else(|e| e.into_inner());
    let map = map.get_or_insert_with(HashMap::new);
    if let Some(s) = map.get(&(resource as usize))
        && s.first <= first.max(copy.base)
        && s.serial == copy.serial
    {
        return Some(s.clone());
    }
    let s = if let Some(proof) = settled {
        if on_demand || first != 0 { return None; }
        make_staging_bounded_inner(resource, copy, first, false, 64 << 20, Some(proof), |_| Some(()))?.0
    } else { make_staging(resource, copy, first, on_demand)? };
    // A fresh settled required intent uses only geometry: do not expose
    // its allocation policy through the ordinary staging cache. Replays
    // retain this Arc on their own recording.
    if s.required_geometry { return Some(s); }
    map.insert(resource as usize, s.clone());
    Some(s)
}

/// A pressure eviction may discard only source-backed contents that can
/// be reproduced. Do not infer recoverability from committed pages or
/// mapping ownership alone. This conservative path verifies the entire
/// existing completed snapshot; a changed/partial source refuses.
pub(crate) fn recoverable_sparse_mask(resource: This, copy: &crate::resource::HostTexture) -> u32 {
    let Some(tiled) = &copy.tiled else { return 0; };
    let all = tiled.every_level();
    // Publication changes ahead to DONE, which deliberately prohibits
    // ordinary staging construction for an on-demand resource. Reuse the
    // immutable geometry from the completed private flight instead. This
    // also prevents the sparse check displacing the ordinary cache entry.
    let Some(staging) = &copy.sparse_source else { return 0; };
    let Some(alias_receipt) = crate::resource::private_span_receipt(resource) else { return 0; };
    if staging.serial != copy.serial || !staging.on_demand
        || staging.buffer.is_some() || !staging.initial_source_current(resource) { return 0; }
    staging.capture_initial(all, |_, hash| {
        (staging.initial_source_current(resource)
            && crate::resource::private_span_current(resource, alias_receipt))
            .then(|| tiled.source_sampleable_mask(hash))
    }).unwrap_or(0)
}

/// Capture the exact completed resident source groups when per-level
/// lineage exists. Otherwise retain the whole-chain proof. Compare
/// only under the exact native owner's retirement lock; selected
/// bytes never establish a whole-source digest or new lineage.
pub(crate) fn capture_eviction_source(resource: This, copy: &crate::resource::HostTexture)
    -> Option<crate::tiles::EvictionSource> {
    use crate::tiles::EvictionCaptureScope;
    let tiled = copy.tiled.as_ref()?;
    let staging = copy.sparse_source.as_ref()?;
    let alias_receipt = crate::resource::private_span_receipt(resource)?;
    if staging.serial != copy.serial || !staging.on_demand
        || staging.buffer.is_some() || !staging.initial_source_current(resource) {
        return None;
    }
    let scope = tiled.eviction_capture_scope()?;
    let proof = scope.capture(|coverage| {
        if staging.first != 0 || staging.level0 != 0
            || mip_mask(staging.layout.mips.len()) != Some(tiled.every_level())
            || staging.layout.slices != tiled.layers()
            || staging.layout.size != staging.read as u64 {
            return None;
        }
        ahead::capture_private_range(staging, coverage)
    }, || staging.capture_initial(tiled.every_level(), |read, digest|
        Some((digest, ahead::private_source_levels(&staging.layout, read)))))?;
    if !staging.initial_source_current(resource)
        || !crate::resource::private_span_current(resource, alias_receipt) { return None; }
    // A selected read cannot silently become a full proof if the
    // resident union or its historical level evidence changed.
    if matches!(scope, EvictionCaptureScope::Selected(_))
        && tiled.eviction_capture_scope()? != scope { return None; }
    Some(tiled.eviction_source(proof))
}

/// Build staging without putting it in the ordinary upload cache. A
/// speculative copy can be abandoned while an ordinary list takes another
/// host-copy identity; the two must never share a staging allocation.
fn make_staging(resource: This, copy: &crate::resource::HostTexture, first: u32, on_demand: bool) -> Option<Arc<Staging>> {
    make_staging_bounded(resource, copy, first, on_demand, u64::MAX)
}

fn make_staging_bounded(resource: This, copy: &crate::resource::HostTexture, first: u32, on_demand: bool, max_staging: u64) -> Option<Arc<Staging>> {
    make_staging_bounded_inner(resource, copy, first, on_demand, max_staging, None, |_| Some(())).map(|(staging, ())| staging)
}

fn make_staging_bounded_inner<C>(resource: This, copy: &crate::resource::HostTexture, first: u32,
    on_demand: bool, max_staging: u64, settled: Option<&crate::host::SettledPrivateSubmission<'_>>,
    admit: impl FnOnce(u64) -> Option<C>) -> Option<(Arc<Staging>, C)> {
    let texture = &copy.texture;
    let (memory, desc) = crate::resource::texture_memory(resource)?;
    let strict = ahead::snapshot_owned(copy.ahead.load(std::sync::atomic::Ordering::Acquire));
    if strict && on_demand {
        return None;
    }
    let Some(layout) = crate::resource::texture_layout(&desc)
        .filter(|t| !(strict || on_demand) || t.planes.len() == 1)
        .and_then(|t| t.planes.first().map(|p| p.layout.clone()))
    else {
        once!(
            ?desc,
            "texture contents without a console layout not uploaded"
        );
        return None;
    };
    if layout.desc.swizzle.xor() || (on_demand && !layout.addressable()) {
        once!(?desc, "texture contents in an XOR mode not uploaded");
        return None;
    }
    let host = host()?;
    // SAFETY: a live resource.
    let d = unsafe { texture.GetDesc() };
    let level0 = copy.base;
    let mips = level0 + u32::from(d.MipLevels);
    if mips == 0 {
        return None;
    }
    // A packed group can be mapped when any constituent mip is held.
    // Its initialization must include every mip, including zero-filled
    // missing source levels. Sparse copies retain their full chain.
    let first = if on_demand { level0 } else { crate::resource::read_from(&layout, first).max(level0).min(mips - 1) };
    let read = layout.bytes_from(first) as usize;
    // Predictive work is optional. Bound its raw source capture as well
    // as its native footprint: alignment/tiled padding may be larger
    // than the upload allocation. Required ordinary staging is unchanged.
    if strict && read as u64 > max_staging {
        return None;
    }
    let count = if d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D {
        mips - first
    } else {
        (mips - first) * u32::from(d.DepthOrArraySize)
    };
    let mut footprints = vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); count as usize];
    let mut rows = vec![0u32; count as usize];
    let mut row_bytes = vec![0u64; count as usize];
    let mut total = 0;
    // SAFETY: outputs for `count` subresources.
    unsafe {
        host.device.GetCopyableFootprints(
            &d,
            first - level0,
            count,
            0,
            Some(footprints.as_mut_ptr()),
            Some(rows.as_mut_ptr()),
            Some(row_bytes.as_mut_ptr()),
            Some(&mut total),
        );
    }
    // GetCopyableFootprints returns a sentinel for invalid descriptions.
    // Reject before the pool's alignment arithmetic or allocation. For
    // strict snapshots also prove every destination byte row is actually
    // written by the source layout, not merely that the vectors agree.
    if total == 0 || total.checked_add(511).is_none() || read == 0
        || total > isize::MAX as u64 || read > isize::MAX as usize
        || total.next_multiple_of(512) > max_staging {
        return None;
    }
    if strict || on_demand {
        if level0 != 0 || first != 0
            || !full_snapshot_geometry(&layout, &d, read, count as usize)
            || (on_demand && mip_mask(mips as usize).is_none())
            || !strict_footprints_cover(
                total,
                layout.mips.iter().cycle().zip(footprints.iter().zip(rows.iter().zip(row_bytes.iter())))
                    .map(|(mip, (footprint, (&rows, &row_bytes)))| StrictFootprint {
                        offset: footprint.Offset,
                        pitch: u64::from(footprint.Footprint.RowPitch),
                        rows,
                        depth: footprint.Footprint.Depth,
                        row_bytes,
                        source_rows: mip.height,
                        source_depth: mip.depth,
                        source_row_bytes: u64::from(mip.width) * u64::from(layout.desc.element_bytes),
                    }),
                count as usize,
            )
        {
            return None;
        }
    }
    let mirrorless = strict_mirrorless_eligible(strict_mirrorless_on(), strict, on_demand,
        copy.single_native_recovery(), copy.ahead.load(std::sync::atomic::Ordering::Acquire))
        && total <= 64 << 20 && read as u64 <= 64 << 20;
    // The settled caller is exclusively a mandatory sole-native ordinary
    // fallback. B200 freezes its source directly, so a newly allocated
    // persistent mirror would consume the same 64 MiB allowance twice.
    let required_geometry = settled.is_some() && strict && !on_demand && copy.single_native_recovery();
    // The ahead worker reserves its exact footprint before taking a
    // pooled slice or committing an upload buffer. Other callers keep
    // their existing allocation contracts. A failed allocation drops
    // the reservation locally, before a job could become visible.
    let admission = admit(total)?;
    let (piece, buffer, base, data) = if on_demand || mirrorless || required_geometry {
        // Cache geometry, not a second full upload allocation.
        (None, None, 0, std::ptr::null_mut())
    } else { match if settled.is_some() { crate::pool::staging_reuse_only(host, total) }
        else { crate::pool::staging(host, total) } {
        Some((piece, buffer, base, data)) => (Some(piece), Some(buffer), base, data),
        None => {
            let speculative = PICKING.get().is_some() && !BAKING.get();
            let (buffer, data) = if let Some(proof) = settled {
                // A recovered committed texture needs its source upload
                // even if the previous GPU allocation set global backoff.
                // Reuse comes first; any new exact committed upload must
                // leave real OS commit reserve and spend bounded capacity.
                let Some(upload) = proof.allocate_required_upload(host, total) else {
                    crate::residency::note_staging_deferred();
                    return None;
                };
                upload
            } else {
                if crate::residency::upload_refused()
                    || (speculative && (crate::tiles::optional_allocation_paused()
                        || !crate::residency::allow_staging_growth(false)))
                {
                    crate::residency::note_staging_deferred();
                    return None;
                }
                host.upload_buffer(total)?
            };
            crate::host::name(&buffer, || {
                format!(
                    "staging of {resource:?} {}x{}x{} f{}",
                    d.Width, d.Height, d.DepthOrArraySize, d.Format.0
                )
            });
            (None, Some(buffer), 0, data)
        }
    }};
    tracing::debug!(?desc, total, "texture contents uploaded from title memory");
    if buffer.is_some() {
        STAGED[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        STAGED[1].fetch_add(total, std::sync::atomic::Ordering::Relaxed);
    } else if mirrorless || required_geometry {
        MIRRORLESS[0].fetch_add(total, std::sync::atomic::Ordering::Relaxed);
        MIRRORLESS[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    let s = Arc::new(Staging {
        buffer,
        base,
        _piece: piece,
        #[cfg(feature = "diagnostics")]
        size: total,
        data,
        footprints,
        rows,
        row_bytes,
        layout,
        mips,
        first,
        level0,
        read,
        serial: copy.serial,
        holds: copy.holds.clone(),
        once: std::sync::atomic::AtomicBool::new(once() && !on_demand && PICKING.get().is_some()),
        bytes: total,
        memory,
        _heap_backing: crate::resource::texture_heap_backing(resource),
        last: Mutex::default(),
        dirty: std::sync::atomic::AtomicBool::new(true),
        uploaded: std::sync::atomic::AtomicBool::new(false),
        strict_snapshot: strict,
        required_geometry,
        used: std::sync::atomic::AtomicU64::new(crate::host::moment()),
        expected: std::sync::atomic::AtomicU64::new(0),
        on_demand,
        exact: std::sync::atomic::AtomicBool::new(BAKING.get()),
    });
    Some((s, admission))
}

/// Native footprint geometry and the exact element rows the detiler writes.
/// A last row need not be pitch-padded; its actual byte count must fit.
struct StrictFootprint {
    offset: u64,
    pitch: u64,
    rows: u32,
    depth: u32,
    row_bytes: u64,
    source_rows: u32,
    source_depth: u32,
    source_row_bytes: u64,
}

fn strict_footprints_cover(total: u64, footprints: impl IntoIterator<Item = StrictFootprint>, count: usize) -> bool {
    let mut previous_end = 0;
    let mut seen = 0;
    for f in footprints {
        if f.rows == 0 || f.depth != 1 || f.source_depth != 1
            || f.rows != f.source_rows || f.row_bytes == 0
            || f.row_bytes != f.source_row_bytes || f.pitch < f.row_bytes
            || f.pitch % 256 != 0 || f.offset % 512 != 0
            || f.offset < previous_end
        {
            return false;
        }
        let Some(end) = u64::from(f.rows - 1).checked_mul(f.pitch)
            .and_then(|n| f.offset.checked_add(n))
            .and_then(|n| n.checked_add(f.row_bytes))
        else { return false; };
        if end > total {
            return false;
        }
        previous_end = end;
        seen += 1;
    }
    count != 0 && seen == count
}

fn mip_mask(count: usize) -> Option<u32> {
    match count {
        1..=31 => Some((1u32 << count) - 1),
        32 => Some(u32::MAX),
        _ => None,
    }
}

/// Whole mip groups are shared across slices by the tile owner. Limit
/// coverage to the same 2D single-plane shape accepted by that owner.
fn reserved_subresource_count(layout: &victory_formats::texture::Layout) -> Option<usize> {
    use victory_formats::texture::Dimension;
    if layout.desc.dimension != Dimension::Tex2d || layout.thick || layout.desc.samples != 1
        || layout.desc.depth != layout.slices || layout.desc.mips as usize != layout.mips.len()
        || !(1..=64).contains(&layout.slices)
        || !(1..=16).contains(&layout.mips.len())
        || layout.slice_size == 0
        || layout.slice_size.checked_mul(u64::from(layout.slices))? != layout.size
        || layout.first_tail_mip as usize > layout.mips.len()
    {
        return None;
    }
    layout.mips.len().checked_mul(layout.slices as usize)
}

/// Both private replacement and later ordinary strict uploads must
/// describe the same complete slice-major chain. A count of just one
/// slice's mips cannot authorize a multi-slice native resource.
fn full_snapshot_geometry(layout: &victory_formats::texture::Layout,
    native: &D3D12_RESOURCE_DESC, read: usize, count: usize) -> bool {
    native.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D
        && native.SampleDesc.Count == 1
        && native.Width == u64::from(layout.desc.width)
        && native.Height == layout.desc.height
        && u32::from(native.DepthOrArraySize) == layout.slices
        && usize::from(native.MipLevels) == layout.mips.len()
        && layout.addressable()
        && layout.size == read as u64
        && reserved_subresource_count(layout) == Some(count)
}

/// Hash both the complete raw ordinary source and its canonical sparse
/// representation from the same owned bytes, including every slice.
#[cfg(test)]
fn full_replacement_source(layout: &victory_formats::texture::Layout, judgement: [u64; 2],
    all: u32, raw: &[u8], canonical: &mut [u8]) -> Option<(Digest, Digest)> {
    if mip_mask(layout.mips.len()) != Some(all) || layout.size != raw.len() as u64 {
        return None;
    }
    let held = reserved_source_levels(layout, judgement, canonical, |offset, piece| {
        let end = offset.checked_add(piece.len())?;
        piece.copy_from_slice(raw.get(offset..end)?);
        Some(true)
    })?;
    (held == all).then(|| (digest(canonical), digest(raw)))
}

/// The standard mip blocks are contiguous in reverse mip order; the
/// console packed tail is a separate prefix. Full coverage therefore
/// leaves at most one uncovered interval per slice. Prove the exact
/// same geometry and judgement as reserved_source_levels before
/// changing anything, hash the raw bytes, then zero only those gaps.
/// No second full-size snapshot or allocation is necessary.
fn canonicalize_full_replacement(layout: &victory_formats::texture::Layout, judgement: [u64; 2],
    all: u32, source: &mut [u8]) -> Option<(Digest, Digest)> {
    if mip_mask(layout.mips.len()) != Some(all) || layout.size != source.len() as u64
        || judgement[0] != 0 { return None; }
    reserved_subresource_count(layout)?;
    let tail = layout.first_tail_mip as usize;
    let mut standard = layout.slice_size;
    for mip in &layout.mips[..tail] {
        if mip.offset >= standard { return None; }
        standard = mip.offset;
    }
    let tail_end = if tail < layout.mips.len() {
        layout.alignment.min(layout.slice_size)
    } else { 0 };
    if (tail < layout.mips.len() && tail_end == 0) || tail_end > standard { return None; }
    let covered_end = if tail != 0 { layout.slice_size } else { tail_end };
    let last_end = u64::from(layout.slices - 1).checked_mul(layout.slice_size)?
        .checked_add(covered_end)?;
    if last_end > judgement[1] { return None; }
    let stride = usize::try_from(layout.slice_size).ok()?;
    let gap_start = usize::try_from(tail_end).ok()?;
    let gap_end = usize::try_from(standard).ok()?;
    let raw = digest(source);
    if gap_start != gap_end {
        for slice in source.chunks_exact_mut(stride) {
            slice[gap_start..gap_end].fill(0);
        }
        Some((digest(source), raw))
    } else {
        // Identical raw and canonical bytes: also avoid a second hash.
        Some((raw, raw))
    }
}

/// Read individual console mip ranges rather than interpreting an aggregate
/// count of readable bytes as proof that particular levels were read.
/// The console tail shares one source block; host packing is independent.
/// A failed read of a supposedly present range refuses the snapshot.
fn reserved_source_levels(
    layout: &victory_formats::texture::Layout,
    [first, limit]: [u64; 2],
    source: &mut [u8],
    mut read: impl FnMut(usize, &mut [u8]) -> Option<bool>,
) -> Option<u32> {
    let mips = &layout.mips;
    let all = mip_mask(mips.len())?;
    reserved_subresource_count(layout)?;
    if layout.size != source.len() as u64 {
        return None;
    }
    source.fill(0);
    let tail = layout.first_tail_mip as usize;
    let mut held = all;
    let mut sample = |base: u64, from: u64, to: u64, eligible: bool| -> Option<bool> {
        if to <= from || to > layout.slice_size {
            return None;
        }
        let from = base.checked_add(from)?;
        let to = base.checked_add(to)?;
        if !eligible || to > limit {
            return Some(false);
        }
        let from = usize::try_from(from).ok()?;
        let to = usize::try_from(to).ok()?;
        let piece = source.get_mut(from..to)?;
        if read(from, piece)? {
            Some(true)
        } else {
            // Even a failed partial write into the read scratch is never
            // consumed as title data.
            piece.fill(0);
            Some(false)
        }
    };
    for slice in 0..layout.slices {
        let base = u64::from(slice).checked_mul(layout.slice_size)?;
        let mut slice_held = 0u32;
        for (level, m) in mips.iter().enumerate().take(tail) {
            let end = if level == 0 { layout.slice_size } else { mips[level - 1].offset };
            if sample(base, m.offset, end, level as u64 >= first)? {
                slice_held |= 1 << level;
            }
        }
        if tail < mips.len() {
            let end = layout.alignment.min(layout.slice_size);
            // The source tail must not overlap the first standard mip.
            if tail != 0 && mips[tail - 1].offset < end {
                return None;
            }
            let requested = all & !((1u64 << tail.max(first.min(mips.len() as u64) as usize)) - 1) as u32;
            if sample(base, 0, end, requested != 0)? {
                slice_held |= requested;
            }
        }
        // A bit authorizes a whole mip across every slice, never just
        // one readable face of an array.
        held &= slice_held;
    }
    Some(held)
}

/// Initializes every native footprint (also the zero siblings of a packed
/// group). No mapping token is returned after a failed or partial detile.
fn detile_reserved(
    layout: &victory_formats::texture::Layout,
    source: &[u8],
    held: u32,
    footprints: &[D3D12_PLACED_SUBRESOURCE_FOOTPRINT],
    rows: &[u32],
    dest: &mut [u8],
) -> Option<u32> {
    let all = mip_mask(layout.mips.len())?;
    let count = reserved_subresource_count(layout)?;
    if source.len() as u64 != layout.size || !layout.addressable()
        || held & !all != 0 || footprints.len() != count || rows.len() != footprints.len()
        || !strict_footprints_cover(dest.len() as u64,
            layout.mips.iter().cycle().zip(footprints.iter().zip(rows)).map(|(mip, (footprint, &rows))| {
                let row_bytes = u64::from(mip.width) * u64::from(layout.desc.element_bytes);
                StrictFootprint {
                    offset: footprint.Offset, pitch: u64::from(footprint.Footprint.RowPitch),
                    rows, depth: footprint.Footprint.Depth, row_bytes,
                    source_rows: mip.height, source_depth: mip.depth, source_row_bytes: row_bytes,
                }
            }), count) {
        return None;
    }
    dest.fill(0);
    for (i, (footprint, &rows)) in footprints.iter().zip(rows).enumerate() {
        let mip = i % layout.mips.len();
        let slice = i / layout.mips.len();
        if held & (1 << mip) == 0 {
            continue;
        }
        let offset = usize::try_from(footprint.Offset).ok()?;
        let pitch = footprint.Footprint.RowPitch as usize;
        let depth_pitch = pitch.checked_mul(rows as usize)?;
        let len = depth_pitch.min(dest.len().checked_sub(offset)?);
        layout.detile(source, mip as u32, slice as u32, dest.get_mut(offset..offset.checked_add(len)?)?, pitch, depth_pitch).ok()?;
    }
    Some(all)
}

/// Whether the worker's full staging range is still the current title
/// memory. A partial read cannot prove reuse.
fn ahead_snapshot_matches(read: &[u8], got: usize, held: Digest, covered: usize, requested: usize) -> bool {
    covered == read.len()
        && got == read.len()
        && requested > 0
        && requested <= covered
        && digest(read) == held
}

fn ahead_snapshot_covers(
    resource: This,
    copy: &crate::resource::HostTexture,
    staging: &Staging,
    first: u32,
) -> bool {
    if staging.serial != copy.serial
        || staging.first != staging.level0
        || staging.level0 != copy.base
        || staging.on_demand
        || !ahead::snapshot_owned(copy.ahead.load(std::sync::atomic::Ordering::Acquire))
        || !ahead::ordinary_upload_allowed(&copy.ahead)
        || copy.base != 0
    {
        return false;
    }
    let Some((memory, desc)) = crate::resource::texture_memory(resource) else { return false };
    if memory != staging.memory {
        return false;
    }
    let Some(layout) = crate::resource::texture_layout(&desc).filter(|layout| layout.planes.len() == 1)
        .map(|layout| layout.planes[0].layout.clone())
    else { return false };
    let requested = crate::resource::read_from(&layout, first).max(copy.base);
    let requested_bytes = layout.bytes_from(requested) as usize;
    let covered = layout.bytes_from(staging.first) as usize;
    // SAFETY: the admitted Arc owns the native texture.
    let desc = unsafe { copy.texture.GetDesc() };
    if layout != staging.layout
        || !full_snapshot_geometry(&layout, &desc, staging.read, staging.footprints.len())
        || staging.mips != u32::from(desc.MipLevels)
        || staging.read != covered
        || staging.rows.len() != staging.footprints.len()
        || staging.row_bytes.len() != staging.footprints.len()
        || requested < staging.first
        || requested_bytes == 0
        || requested_bytes > staging.read
    {
        return false;
    }
    true
}

/// An initial worker publication must still name the bytes that the
/// completed copy owns. Use its held digest, not a mutable staging digest
/// that a later ordinary submission may already be preparing.
pub(crate) fn worker_publication_current(resource: This, copy: &crate::resource::HostTexture) -> bool {
    use std::sync::atomic::Ordering::Acquire;
    if copy.ahead.load(Acquire) != ahead::DONE {
        return true;
    }
    let ((first, held), after) = {
        let proof = copy.holds.lock().unwrap_or_else(|e| e.into_inner());
        let after = copy.snapshot_after.load(Acquire);
        if after > crate::host::submissions().1 {
            return false;
        }
        let Some(proof) = *proof else { return false };
        (proof, after)
    };
    let Some((memory, desc)) = crate::resource::texture_memory(resource) else { return false };
    let Some(layout) = crate::resource::texture_layout(&desc).filter(|layout| layout.planes.len() == 1) else { return false };
    let layout = &layout.planes[0].layout;
    let size = layout.bytes_from(first) as usize;
    // A completed digest is meaningful only for the original full native
    // geometry, never a different shape with an identical byte count.
    let native = unsafe { copy.texture.GetDesc() };
    if first != 0 || copy.base != 0 || crate::resource::has_alias_target(resource)
        || !full_snapshot_geometry(layout, &native, size,
            usize::from(native.MipLevels) * usize::from(native.DepthOrArraySize))
    {
        return false;
    }
    let current = with_reserved_read(size, |read| {
        stable_source_range(memory as usize, read.len(), || crate::host::read_there(memory, read))
            .filter(|&got| ahead_snapshot_matches(read, got, held, size, size))
    }).is_some();
    if crate::resource::has_alias_target(resource) { return false; }
    let proof = copy.holds.lock().unwrap_or_else(|e| e.into_inner());
    current && *proof == Some((first, held)) && copy.snapshot_after.load(Acquire) == after
}

/// Installs the exact worker staging object in the ordinary cache before
/// the ownership state changes from PENDING to DONE.
pub(crate) fn cache_ahead_staging(resource: usize, serial: u64, staging: Arc<Staging>) -> bool {
    use std::sync::atomic::Ordering::{Acquire, Release};
    if !ahead_staging_cacheable(
        serial,
        staging.serial,
        staging.first,
        staging.level0,
        staging.uploaded.load(Acquire),
        staging.dirty.load(Acquire),
    ) {
        return false;
    }
    if !staging.strict_snapshot {
        return false;
    }
    staging.used.store(crate::host::moment(), Release);
    // The worker's exact fence and source have already been validated by
    // the publisher. Its job still owns the original until it finishes.
    // Publish geometry instead of extending the lifetime of its upload.
    let staging = if strict_mirrorless_on() && !staging.on_demand
        && staging.buffer.is_some() && staging.bytes <= 64 << 20
        && staging.read as u64 <= 64 << 20 {
        staging.mirrorless_geometry()
    } else { staging };
    STAGING.lock().unwrap_or_else(|e| e.into_inner())
        .get_or_insert_with(HashMap::new)
        .insert(resource, staging);
    true
}

impl Staging {
    fn mirrorless_geometry(&self) -> Arc<Self> {
        use std::sync::atomic::Ordering::Relaxed;
        debug_assert!(self.strict_snapshot && !self.on_demand && self.buffer.is_some());
        MIRRORLESS[0].fetch_add(self.bytes, Relaxed);
        MIRRORLESS[1].fetch_add(1, Relaxed);
        Arc::new(Self {
            buffer: None, base: 0, _piece: None,
            #[cfg(feature = "diagnostics")]
            size: self.bytes,
            data: std::ptr::null_mut(),
            footprints: self.footprints.clone(), rows: self.rows.clone(), row_bytes: self.row_bytes.clone(),
            layout: self.layout.clone(), mips: self.mips, first: self.first, level0: self.level0,
            read: self.read, serial: self.serial, holds: self.holds.clone(),
            once: std::sync::atomic::AtomicBool::new(false),
            bytes: self.bytes, memory: self.memory, _heap_backing: self._heap_backing.clone(),
            last: Mutex::default(), dirty: std::sync::atomic::AtomicBool::new(false),
            uploaded: std::sync::atomic::AtomicBool::new(true), strict_snapshot: true, required_geometry: false,
            used: std::sync::atomic::AtomicU64::new(self.used.load(Relaxed)),
            expected: std::sync::atomic::AtomicU64::new(0), on_demand: false,
            exact: std::sync::atomic::AtomicBool::new(false),
        })
    }
}

fn ahead_staging_cacheable(
    expected: u64,
    actual: u64,
    first: u32,
    level0: u32,
    uploaded: bool,
    dirty: bool,
) -> bool {
    expected == actual && first == level0 && uploaded && !dirty
}

#[cfg(test)]
mod ahead_staging_reuse_tests {
    use super::{
        UploadBox, HostWrittenInfo, ahead_snapshot_matches, ahead_staging_cacheable,
        SnapshotDecision, SnapshotPlan, snapshot_decision, digest, host_write_ready,
        host_write_watch_valid, host_written_range_overlaps, invalidate_host_written_state,
        invalidate_host_written_list, pending_host_write_matches, upload_boxes,
    };
    use std::sync::{Arc, Weak};
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::{Acquire, AcqRel, Relaxed}};

    #[test]
    fn cpu_upload19_logical_payload_counts_only_copied_boxes() {
        use super::{copy_payload, upload_boxes, D3D12_SUBRESOURCE_FOOTPRINT, UploadTraffic};
        use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;
        let f = D3D12_SUBRESOURCE_FOOTPRINT {
            Format: DXGI_FORMAT(28), Width: 8, Height: 4, Depth: 2, RowPitch: 256,
        };
        let whole = UploadBox { left: 0, top: 0, front: 0, right: 8, bottom: 4, back: 2 };
        assert_eq!(copy_payload(f, 4, 32, whole), Some(256));
        let boxes = upload_boxes(8, 4, 2, &[super::TextureWriteRegion {
            subresource: 0, left: 2, top: 1, front: 0, right: 6, bottom: 3, back: 1,
        }], 1);
        let mut traffic = UploadTraffic::default();
        for region in boxes {
            traffic.add_copy(copy_payload(f, 4, 32, region));
        }
        assert_eq!(traffic, UploadTraffic { bytes: 224, unmeasured: 0 });
        // Full earlier write leaves no upload commands.
        assert!(upload_boxes(8, 4, 2, &[super::TextureWriteRegion {
            subresource: 0, left: 0, top: 0, front: 0, right: 8, bottom: 4, back: 2,
        }], 1).is_empty());
    }

    #[test]
    fn cpu_upload19_block_edges_and_unknown_partial_geometry() {
        use super::{copy_payload, D3D12_SUBRESOURCE_FOOTPRINT};
        use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;
        let f = D3D12_SUBRESOURCE_FOOTPRINT {
            Format: DXGI_FORMAT(71), Width: 10, Height: 7, Depth: 1, RowPitch: 256,
        };
        let whole = UploadBox { left: 0, top: 0, front: 0, right: 10, bottom: 7, back: 1 };
        let edge = UploadBox { left: 8, top: 4, ..whole };
        assert_eq!(copy_payload(f, 2, 24, whole), Some(48));
        assert_eq!(copy_payload(f, 2, 24, edge), Some(8));
        assert_eq!(copy_payload(f, 2, 24, UploadBox { left: 7, ..edge }), None);
        assert_eq!(copy_payload(f, 2, 16, edge), None);
        assert_eq!(copy_payload(f, 2, 257, whole), None);
        let unknown = D3D12_SUBRESOURCE_FOOTPRINT { Format: DXGI_FORMAT(999), ..f };
        assert_eq!(copy_payload(unknown, 2, 24, whole), Some(48));
        assert_eq!(copy_payload(unknown, 2, 24, edge), None);
    }

    #[test]
    fn cpu_upload19_traffic_only_publishes_when_explicitly_submitted() {
        use super::{read_upload_traffic, UploadTraffic};
        let counters = [AtomicU64::new(0), AtomicU64::new(0)];
        let mut recording = UploadTraffic::default();
        recording.add_copy(Some(128));
        recording.add_copy(None);
        assert_eq!(read_upload_traffic(&counters), [0, 0]);
        // An abandoned record never publishes; a skipped prelude adds zero.
        let abandoned = UploadTraffic { bytes: 900, unmeasured: 4 };
        let _ = abandoned;
        let mut occurrence = recording;
        occurrence.add(UploadTraffic::default());
        occurrence.publish(&counters);
        assert_eq!(read_upload_traffic(&counters), [128, 1]);
        // A recording submitted twice sends its original copies twice.
        occurrence.publish(&counters);
        assert_eq!(read_upload_traffic(&counters), [256, 2]);
    }

    /// Synthetic independent source bytes with real console layout and
    /// synthetic D3D12 footprints. No D3D device or host is initialized.
    fn reserved_fixture() -> (victory_formats::texture::Layout, Vec<u8>,
        Vec<super::D3D12_PLACED_SUBRESOURCE_FOOTPRINT>, Vec<u32>, usize) {
        reserved_array_fixture(1, 1, 4)
    }

    #[test]
    fn cpu_b98_direct_mirrorless_detile_preserves_every_bc_array_mip() {
        use super::{detile_into_footprints, detile_reserved, mip_mask, digest, snapshot_decision, SnapshotDecision};
        for element_bytes in [8, 16] {
            let (layout, mut source, footprints, rows, total) = reserved_array_fixture(4, 4, element_bytes);
            let mut old = vec![0; total];
            let mut direct = vec![0; total];
            let all = mip_mask(layout.mips.len()).unwrap();
            assert_eq!(detile_reserved(&layout, &source, all, &footprints, &rows, &mut old), Some(all));
            assert!(detile_into_footprints(&layout, 0, 10, &footprints, &rows, &source, &mut direct));
            assert_eq!(old, direct);
            let previous = Some((0, digest(&source)));
            assert_eq!(snapshot_decision(previous, previous), SnapshotDecision::Reuse(previous.unwrap()));
            source.fill(0);
            let mut changed = vec![0; total];
            assert!(detile_into_footprints(&layout, 0, 10, &footprints, &rows, &source, &mut changed));
            assert!(changed.iter().all(|&b| b == 0));
            assert_ne!(old, changed);
            assert_eq!(old, direct); // later captures never modify prior frozen bytes
            assert!(!detile_into_footprints(&layout, 0, 10, &footprints, &rows[..rows.len()-1], &source, &mut changed));
            assert!(!detile_into_footprints(&layout, 0, 10, &footprints, &rows, &source, &mut changed[..total-1]));
        }
    }

    #[test]
    fn cpu_b200_required_freeze_retains_distinct_payloads_and_refuses_failed_capture() {
        use super::{detile_into_footprints, digest, freeze_snapshot_payload, SnapshotDecision};
        let (layout, mut source, footprints, rows, total) = reserved_array_fixture(4, 4, 16);
        let mut mirror = vec![0; total];
        assert!(detile_into_footprints(&layout, 0, 10, &footprints, &rows, &source, &mut mirror));
        let original = mirror.clone();
        let original_source = source.clone();
        let prior = Some((0, digest(&source)));
        assert_eq!(freeze_snapshot_payload(prior, 0, &source, source.len(),
            |_| panic!("equal complete proof must not allocate")), Some((SnapshotDecision::Reuse(prior.unwrap()), None::<Vec<u8>>)));
        source.fill(0);
        let freeze = |read: &[u8]| {
            let mut dest = vec![0; total];
            detile_into_footprints(&layout, 0, 10, &footprints, &rows, read, &mut dest).then_some(dest)
        };
        let (decision, frozen) = freeze_snapshot_payload(prior, 0, &source, source.len(), freeze).unwrap();
        assert_eq!(decision, SnapshotDecision::Copy(Some((0, digest(&source)))));
        let frozen = frozen.unwrap();
        assert!(frozen.iter().all(|&b| b == 0));
        source.copy_from_slice(&original_source);
        let (partial, second) = freeze_snapshot_payload(prior, 0, &source, source.len()-1, freeze).unwrap();
        assert_eq!(partial, SnapshotDecision::Copy(None));
        assert_eq!(second.unwrap(), original);
        assert!(frozen.iter().all(|&b| b == 0));
        assert_eq!(mirror, original);
        assert_ne!(mirror, frozen);
        assert!(freeze_snapshot_payload(prior, 0, &source, source.len()-1, |_| None::<Vec<u8>>).is_none());
    }

    fn reserved_array_fixture(layers: u32, block: u32, element_bytes: u32)
        -> (victory_formats::texture::Layout, Vec<u8>,
        Vec<super::D3D12_PLACED_SUBRESOURCE_FOOTPRINT>, Vec<u32>, usize) {
        use victory_formats::texture::{Desc, Dimension, Layout, Swizzle};
        let layout = Layout::new(&Desc {
            dimension: Dimension::Tex2d, width: 512, height: 512, depth: layers,
            mips: 10, element_bytes, block, samples: 1, swizzle: Swizzle::SW_64KB_S,
        }).unwrap();
        assert!(layout.first_tail_mip > 0 && layout.first_tail_mip + 1 < layout.desc.mips);
        let mut source = vec![0u8; layout.size as usize];
        let mut footprints = Vec::new();
        let mut rows = Vec::new();
        let mut total = 0usize;
        for (subresource, mip) in layout.mips.iter().cycle().take(layout.mips.len() * layers as usize).enumerate() {
            let i = subresource % layout.mips.len();
            let slice = subresource / layout.mips.len();
            let row = mip.width as usize * layout.desc.element_bytes as usize;
            let pitch = row.next_multiple_of(256);
            let linear = vec![subresource as u8 + 1; row * mip.height as usize];
            layout.tile(&mut source, i as u32, slice as u32, &linear, row, linear.len()).unwrap();
            let offset = total.next_multiple_of(512);
            footprints.push(super::D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                Offset: offset as u64,
                Footprint: super::D3D12_SUBRESOURCE_FOOTPRINT {
                    Width: (layout.desc.width >> i).max(1),
                    Height: (layout.desc.height >> i).max(1), Depth: 1, RowPitch: pitch as u32,
                    ..Default::default()
                },
            });
            rows.push(mip.height);
            total = offset + pitch * (mip.height as usize - 1) + row;
        }
        (layout, source, footprints, rows, total)
    }

    #[test]
    fn cpu_b81_compact_mip_upload_preserves_exact_bc_array_subresources() {
        for element_bytes in [8, 16] {
            let (layout, source, footprints, rows, total) = reserved_array_fixture(4, 4, element_bytes);
            let row_bytes: Vec<_> = layout.mips.iter().cycle().take(footprints.len())
                .map(|mip| u64::from(mip.width) * u64::from(element_bytes)).collect();
            let mask = (1 << 1) | (1 << 8) | (1 << 9);
            let plan = super::PrivateMipUpload::new(10, 4, mask, &footprints, &rows, &row_bytes).unwrap();
            assert_eq!(plan.entries.len(), 12);
            assert!(plan.bytes < total as u64);
            assert!(plan.source_base_valid(512, 512 + plan.bytes));
            assert!(!plan.source_base_valid(512, 511 + plan.bytes));
            assert!(!plan.source_base_valid(1, u64::MAX));
            assert!(!plan.source_base_valid(u64::MAX & !511, u64::MAX));
            let mut compact = vec![0x77; plan.bytes as usize];
            plan.detile(&layout, &source, &mut compact).unwrap();
            let mut expected_bytes = 0;
            for &(sub, footprint, nrows, row) in &plan.entries {
                assert_ne!(mask & (1 << (sub % 10)), 0);
                assert_eq!(footprint.Offset % 512, 0);
                expected_bytes += row * u64::from(nrows);
                for y in 0..nrows as usize {
                    let at = footprint.Offset as usize + y * footprint.Footprint.RowPitch as usize;
                    assert!(compact[at..at + row as usize].iter().all(|&b| b == sub as u8 + 1));
                }
            }
            assert_eq!(plan.traffic().bytes, expected_bytes);
            assert_eq!(plan.traffic().unmeasured, 0);
            assert!(super::PrivateMipUpload::new(10, 4, mask, &footprints[..39], &rows[..39], &row_bytes[..39]).is_none());
            assert!(super::PrivateMipUpload::new(10, 4, 1 << 10, &footprints, &rows, &row_bytes).is_none());
            assert!(plan.detile(&layout, &source[..source.len() - 1], &mut compact).is_none());
        }
    }

    #[test]
    fn cpu_b182_full_replacement_canonicalizes_one_snapshot_exactly() {
        use victory_formats::texture::{Desc, Dimension, Layout, Swizzle};
        use super::{canonicalize_full_replacement, full_replacement_source, mip_mask};
        for swizzle in [Swizzle::LINEAR, Swizzle::SW_256B_S, Swizzle::SW_4KB_S, Swizzle::SW_64KB_S] {
            for (width, height, mips, slices, element, block) in [
                (32, 16, 1, 1, 4, 1), (32, 16, 5, 2, 4, 1),
                (257, 129, 8, 3, 4, 1), (512, 256, 9, 4, 8, 4),
                (1024, 512, 10, 4, 16, 4),
            ] {
                let Ok(layout) = Layout::new(&Desc { dimension: Dimension::Tex2d,
                    width, height, depth: slices, mips, element_bytes: element,
                    block, samples: 1, swizzle }) else { continue; };
                let all = mip_mask(layout.mips.len()).unwrap();
                let raw: Vec<u8> = (0..layout.size as usize).map(|i| (i ^ (i >> 11)) as u8).collect();
                let mut canonical = vec![0x91; raw.len()];
                for judgement in [[0,u64::MAX], [0,layout.slice_size], [0,layout.size-1], [1,u64::MAX]] {
                    let expected = full_replacement_source(&layout, judgement, all, &raw, &mut canonical);
                    let mut actual = raw.clone();
                    let ptr = actual.as_ptr();
                    assert_eq!(canonicalize_full_replacement(&layout, judgement, all, &mut actual), expected);
                    assert_eq!(actual.as_ptr(), ptr);
                    if expected.is_some() { assert_eq!(actual, canonical); }
                    else { assert_eq!(actual, raw); }
                }
                let mut invalid = layout.clone();
                if invalid.first_tail_mip > 0 {
                    invalid.mips[0].offset = invalid.slice_size;
                    let mut actual = raw.clone();
                    assert!(canonicalize_full_replacement(&invalid, [0,u64::MAX], all, &mut actual).is_none());
                    assert_eq!(actual, raw);
                }
            }
        }
    }

    #[test]
    fn cpu_b76_committed_array_replacement_requires_full_geometry_and_source() {
        use super::{full_snapshot_geometry, full_replacement_source, mip_mask, detile_reserved, digest, ahead_snapshot_matches};
        let (layout, mut source, footprints, rows, total) = reserved_array_fixture(4, 4, 16);
        let mut native = super::D3D12_RESOURCE_DESC {
            Dimension: super::D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: u64::from(layout.desc.width),
            Height: layout.desc.height,
            DepthOrArraySize: 4,
            MipLevels: 10,
            ..Default::default()
        };
        native.SampleDesc.Count = 1;
        assert!(full_snapshot_geometry(&layout, &native, source.len(), 40));
        assert!(!full_snapshot_geometry(&layout, &native, source.len(), 10));
        assert!(!full_snapshot_geometry(&layout, &native, source.len() - 1, 40));
        native.DepthOrArraySize = 3;
        assert!(!full_snapshot_geometry(&layout, &native, source.len(), 40));
        native.DepthOrArraySize = 4;
        native.Width /= 2;
        assert!(!full_snapshot_geometry(&layout, &native, source.len(), 40));
        let all = mip_mask(layout.mips.len()).unwrap();
        let mut canonical = vec![0; source.len()];
        let (old_canonical, old_raw) = full_replacement_source(&layout, [0, u64::MAX], all, &source, &mut canonical).unwrap();
        assert_eq!(old_raw, digest(&source));
        assert!(ahead_snapshot_matches(&source, source.len(), old_raw, source.len(), source.len()));
        assert!(full_replacement_source(&layout, [0, layout.slice_size], all, &source, &mut canonical).is_none());
        assert!(full_replacement_source(&layout, [0, u64::MAX], all, &source[..source.len()-1], &mut canonical).is_none());
        // A change exclusively in the final array slice's packed mip
        // must invalidate both source proofs and appear in its native
        // subresource, not another slice or mip.
        let last = layout.mips.len() - 1;
        let mip = &layout.mips[last];
        let row = mip.width as usize * layout.desc.element_bytes as usize;
        let linear = vec![0xD3; row * mip.height as usize];
        layout.tile(&mut source, last as u32, 3, &linear, row, linear.len()).unwrap();
        let (new_canonical, new_raw) = full_replacement_source(&layout, [0, u64::MAX], all, &source, &mut canonical).unwrap();
        assert_ne!(old_canonical, new_canonical);
        assert_ne!(old_raw, new_raw);
        assert!(!ahead_snapshot_matches(&source, source.len(), old_raw, source.len(), source.len()));
        let mut upload = vec![0; total];
        assert_eq!(detile_reserved(&layout, &canonical, all, &footprints, &rows, &mut upload), Some(all));
        assert_eq!(&upload[footprints[39].Offset as usize..footprints[39].Offset as usize + row], &linear[..row]);
        assert_eq!(upload[footprints[29].Offset as usize], 30);
    }

    #[test]
    fn cpu_reserved_array_compressed_every_slice_and_packed_mip() {
        use super::{detile_reserved, mip_mask, reserved_source_levels, reserved_subresource_count};
        // Four slices x ten mips: more than 32 native subresources. The
        // residency mask still names ten complete cross-slice mip groups.
        for element_bytes in [8, 16] {
            let (layout, source, footprints, rows, total) = reserved_array_fixture(4, 4, element_bytes);
            assert_eq!(reserved_subresource_count(&layout), Some(40));
            let all = mip_mask(layout.mips.len()).unwrap();
            let mut scratch = vec![0x55; source.len()];
            let held = reserved_source_levels(&layout, [0, u64::MAX], &mut scratch, |at, out| {
                out.copy_from_slice(&source[at..at + out.len()]);
                Some(true)
            }).unwrap();
            assert_eq!(held, all);
            let mut frozen = vec![0x77; total];
            assert_eq!(detile_reserved(&layout, &scratch, held, &footprints, &rows, &mut frozen), Some(all));
            for (i, footprint) in footprints.iter().enumerate() {
                let mip = &layout.mips[i % layout.mips.len()];
                let row = mip.width as usize * element_bytes as usize;
                for y in 0..mip.height as usize {
                    let at = footprint.Offset as usize + y * footprint.Footprint.RowPitch as usize;
                    assert!(frozen[at..at + row].iter().all(|&b| b == i as u8 + 1));
                }
            }
            assert!(detile_reserved(&layout, &scratch, held, &footprints[..39], &rows[..39], &mut frozen).is_none());
        }
    }

    #[test]
    fn cpu_reserved_array_missing_slice_never_proves_whole_mip() {
        use super::{detile_reserved, mip_mask, reserved_source_levels};
        let (layout, source, footprints, rows, total) = reserved_array_fixture(2, 4, 8);
        let all = mip_mask(layout.mips.len()).unwrap();
        let mut scratch = vec![0x55; source.len()];
        let missing = layout.slice_size as usize + layout.mips[0].offset as usize;
        let held = reserved_source_levels(&layout, [0, u64::MAX], &mut scratch, |at, out| {
            if at == missing { return Some(false); }
            out.copy_from_slice(&source[at..at + out.len()]);
            Some(true)
        }).unwrap();
        assert_eq!(held, all & !1);
        let mut frozen = vec![0x77; total];
        assert_eq!(detile_reserved(&layout, &scratch, held, &footprints, &rows, &mut frozen), Some(all));
        for slice in 0..2 {
            let at = footprints[slice * layout.mips.len()].Offset as usize;
            assert_eq!(frozen[at], 0);
            assert_eq!(frozen[footprints[slice * layout.mips.len() + 1].Offset as usize],
                (slice * layout.mips.len() + 2) as u8);
        }
        let held = reserved_source_levels(&layout, [0, layout.slice_size], &mut scratch, |at, out| {
            out.copy_from_slice(&source[at..at + out.len()]);
            Some(true)
        }).unwrap();
        assert_eq!(held, 0);
        assert!(reserved_source_levels(&layout, [0, u64::MAX], &mut scratch, |at, out| {
            if at == missing { return None; }
            out.copy_from_slice(&source[at..at + out.len()]);
            Some(true)
        }).is_none());
    }

    #[test]
    fn cpu_reserved19_full_chain_zeroes_unheld_packed_siblings() {
        use super::{ReservedCoverage, detile_reserved, mip_mask, reserved_source_levels};
        let (layout, source, footprints, rows, total) = reserved_fixture();
        let first = layout.first_tail_mip + 1;
        let all = mip_mask(layout.mips.len()).unwrap();
        let mut scratch = vec![0x55; source.len()];
        let mut sampled = Vec::new();
        let held = reserved_source_levels(&layout, [first as u64, u64::MAX], &mut scratch,
            |at, out| {
                sampled.push((at, out.len()));
                out.copy_from_slice(&source[at..at + out.len()]);
                Some(true)
            }).unwrap();
        assert_eq!(sampled, [(0, layout.alignment as usize)]);
        assert_eq!(held, all & !((1 << first) - 1));
        let mut frozen = vec![0x77; total];
        let initialized = detile_reserved(&layout, &scratch, held, &footprints, &rows, &mut frozen).unwrap();
        assert_eq!(initialized, all);
        for (i, (mip, footprint)) in layout.mips.iter().zip(&footprints).enumerate() {
            let row = mip.width as usize * layout.desc.element_bytes as usize;
            for y in 0..mip.height as usize {
                let at = footprint.Offset as usize + y * footprint.Footprint.RowPitch as usize;
                let expected = if i < first as usize { 0 } else { i as u8 + 1 };
                assert!(frozen[at..at + row].iter().all(|&b| b == expected), "mip {i} row {y}");
            }
        }
        let proof = ReservedCoverage { serial: 19, initialized, held, digest: super::digest(&scratch) };
        assert_eq!(proof.mapping(19, all), Some(held));
        assert_eq!(proof.mapping(20, all), None);
        assert_eq!(ReservedCoverage { initialized: held, ..proof }.mapping(19, all), None);
    }

    #[test]
    fn cpu_reserved19_failed_read_or_partial_footprint_has_no_mapping_proof() {
        use super::{detile_reserved, mip_mask, reserved_source_levels};
        let (layout, source, footprints, rows, total) = reserved_fixture();
        let all = mip_mask(layout.mips.len()).unwrap();
        let mut scratch = vec![0x88; source.len()];
        assert_eq!(reserved_source_levels(&layout, [0, u64::MAX], &mut scratch, |_, out| {
            out.fill(0xAB); None // failed read may have modified scratch
        }), None);
        let held = reserved_source_levels(&layout, [0, u64::MAX], &mut scratch, |_, _| Some(false)).unwrap();
        assert_eq!(held, 0);
        let mut frozen = vec![0x88; total];
        assert_eq!(detile_reserved(&layout, &scratch, held, &footprints, &rows, &mut frozen), Some(all));
        assert!(frozen.iter().all(|&byte| byte == 0));
        assert_eq!(detile_reserved(&layout, &source, all, &footprints[..footprints.len()-1], &rows[..rows.len()-1], &mut frozen), None);
        let mut bad_rows = rows.clone();
        bad_rows[0] -= 1;
        assert_eq!(detile_reserved(&layout, &source, all, &footprints, &bad_rows, &mut frozen), None);
        assert_eq!(detile_reserved(&layout, &source, all, &footprints, &rows, &mut frozen[..total-1]), None);
    }

    #[test]
    fn cpu_reserved19_submissions_freeze_independent_bytes_and_never_reuse_hash() {
        use super::{detile_reserved, reserved_source_levels};
        let (layout, mut source, footprints, rows, total) = reserved_fixture();
        let mut scratch = vec![0; source.len()];
        let capture = |source: &[u8], scratch: &mut [u8]| {
            let held = reserved_source_levels(&layout, [0, u64::MAX], scratch, |at, out| {
                out.copy_from_slice(&source[at..at+out.len()]); Some(true)
            }).unwrap();
            let mut frozen = vec![0; total];
            assert!(detile_reserved(&layout, scratch, held, &footprints, &rows, &mut frozen).is_some());
            frozen
        };
        let a = capture(&source, &mut scratch);
        assert_eq!(a[0], 1);
        // Same bytes still require a fresh initialized copy, not B56's
        // digest-based skip; mapped physical tile ownership can change.
        let equal = capture(&source, &mut scratch);
        assert_eq!(a, equal);
        assert_ne!(a.as_ptr(), equal.as_ptr());
        source.fill(0x42);
        let b = capture(&source, &mut scratch);
        assert_eq!(b[0], 0x42);
        assert_eq!(a[0], 1);
        assert_eq!(equal[0], 1);
    }

    #[test]
    fn cpu_reserved_batch_reuse_refuses_earlier_changed_copy() {
        let mut plan = super::SnapshotPlan::default();
        assert!(plan.reserved_may_reuse(7));
        // A completed A snapshot followed by B then A in one batch must
        // record both changes; A cannot reuse the earlier completed A.
        let a = super::digest(b"first authored source");
        let b = super::digest(b"second authored source");
        let proof = super::ReservedCoverage { serial: 7, initialized: 0b111, held: 0b110, digest: b };
        plan.reserved_copied(proof);
        assert!(!plan.reserved_may_reuse(7));
        let prior = plan.reserved_sources.get(&7).copied();
        use super::ReservedSourceDecision::*;
        assert_eq!(super::reserved_source_decision(prior, false, 7, 0b110, a), CopyOrdered);
        assert_eq!(super::reserved_source_decision(prior, false, 7, 0b110, b), ReuseOrdered);
        assert_eq!(super::reserved_source_decision(prior, false, 7, 0b111, b), Refuse);
        assert_eq!(super::reserved_source_decision(prior, false, 8, 0b110, b), Refuse);
        plan.written(7);
        assert!(plan.reserved_sources.get(&7).is_none());
        assert_eq!(super::reserved_source_decision(None, false, 7, 0b110, a), Refuse);
        assert_eq!(super::reserved_source_decision(None, true, 7, 0b110, a), First);
        assert!(plan.reserved_may_reuse(8));
        plan.written(8);
        assert!(!plan.reserved_may_reuse(8));
        assert!(super::SnapshotPlan::default().reserved_may_reuse(7));
    }

    #[test]
    fn cpu_reserved_write_plan_follows_submission_not_recording_order() {
        let mut plan = super::ReservedWritePlan::default();
        // Two lists recorded against the same unmapped packed group can
        // arrive in either order. Only the first sent initializes it.
        assert_eq!(plan.prepare(7, 0, 0, 0b11100), (0b11100, 0b11100));
        assert_eq!(plan.prepare(7, 0, 0, 0b11100), (0, 0));
        // The next list adds a new standard mip; it never zeroes the
        // already ordered tail or an unrelated native serial.
        assert_eq!(plan.prepare(7, 0, 0, 0b11110), (0b10, 0b10));
        assert_eq!(plan.prepare(8, 0, 0, 0b11100), (0b11100, 0b11100));
        // Abandonment of the entire assembly cannot persist its plan.
        let mut next = super::ReservedWritePlan::default();
        assert_eq!(next.prepare(7, 0, 0, 0b11100), (0b11100, 0b11100));
    }

    #[test]
    fn cpu_reserved_write_plan_preserves_ordered_initialized_groups() {
        let mut plan = super::ReservedWritePlan::default();
        // Only actual ordered initialization, not mapping alone, prevents
        // zero-fill. A mapped uninitialized level needs a copy but no
        // additional mapping or alias barrier.
        assert_eq!(plan.prepare(9, 0b0100, 0b1100, 0b1110), (0b1010, 0b0010));
        assert_eq!(plan.prepare(9, 0, 0b1100, 0b1110), (0, 0));
        // Initialization proof of an evicted mip must not be reused.
        assert_eq!(plan.prepare(10, 0b0100, 0, 0b0100), (0b0100, 0b0100));
    }

    #[test]
    fn cpu_review55_strict_footprints_require_every_native_row() {
        use super::{StrictFootprint, strict_footprints_cover};
        let row = || StrictFootprint {
            offset: 0, pitch: 256, rows: 2, depth: 1, row_bytes: 16,
            source_rows: 2, source_depth: 1, source_row_bytes: 16,
        };
        // D3D12's final row need not have padding up to RowPitch.
        assert!(strict_footprints_cover(272, [row()], 1));
        assert!(!strict_footprints_cover(271, [row()], 1));
        assert!(!strict_footprints_cover(272, [row()], 2));
        assert!(!strict_footprints_cover(272, [StrictFootprint { source_rows: 1, ..row() }], 1));
        assert!(!strict_footprints_cover(272, [StrictFootprint { source_row_bytes: 8, ..row() }], 1));
        assert!(!strict_footprints_cover(272, [StrictFootprint { source_depth: 2, ..row() }], 1));
        assert!(!strict_footprints_cover(272, [StrictFootprint { pitch: 8, ..row() }], 1));
        assert!(!strict_footprints_cover(1024, [row(), row()], 2));
        assert!(strict_footprints_cover(784, [row(), StrictFootprint { offset: 512, ..row() }], 2));
        assert!(!strict_footprints_cover(u64::MAX, [StrictFootprint {
            offset: u64::MAX - 511, pitch: 512, ..row()
        }], 1));
    }

    #[test]
    fn unchanged_full_snapshot_is_reused_but_changed_or_partial_is_uploaded() {
        let source = b"the exact complete texture snapshot";
        let held = digest(source);
        assert!(ahead_snapshot_matches(source, source.len(), held, source.len(), 8));

        let mut changed = source.to_vec();
        changed[5] ^= 0x80;
        assert!(!ahead_snapshot_matches(&changed, changed.len(), held, changed.len(), 8));
        assert!(!ahead_snapshot_matches(source, source.len() - 1, held, source.len(), 8));
        assert!(!ahead_snapshot_matches(source, source.len(), held, source.len() - 1, 8));
        assert!(!ahead_snapshot_matches(source, source.len(), held, source.len(), source.len() + 1));
    }

    #[test]
    fn ahead_snapshot_prelude_skips_duplicate_and_copies_changed_content() {
        let a = (0, digest(b"worker snapshot"));
        let b = (0, digest(b"changed ordinary snapshot"));
        assert_eq!(snapshot_decision(Some(a), Some(a)), SnapshotDecision::Reuse(a));
        assert_eq!(snapshot_decision(Some(a), Some(b)), SnapshotDecision::Copy(Some(b)));
        assert_eq!(snapshot_decision(Some(b), Some(b)), SnapshotDecision::Reuse(b));
        assert_eq!(snapshot_decision(Some(b), Some(a)), SnapshotDecision::Copy(Some(a)));
    }

    #[test]
    fn promotion_requires_exact_serial_full_base_and_successful_clean_upload() {
        assert!(ahead_staging_cacheable(9, 9, 0, 0, true, false));
        assert!(!ahead_staging_cacheable(9, 10, 0, 0, true, false));
        assert!(!ahead_staging_cacheable(9, 9, 1, 0, true, false));
        assert!(!ahead_staging_cacheable(9, 9, 0, 0, false, false));
        assert!(!ahead_staging_cacheable(9, 9, 0, 0, true, true));
    }

    #[test]
    fn cpu_b86_reserved_rollback_restores_exact_predecessor_not_other_serials() {
        let mut plan = super::SnapshotPlan::default();
        let old = super::ReservedCoverage { serial: 7, initialized: 0b111, held: 0b110, digest: super::digest(b"old") };
        let changed = super::ReservedCoverage { digest: super::digest(b"changed"), ..old };
        let new = super::ReservedCoverage { serial: 11, ..changed };
        plan.reserved_copied(old);
        let checkpoint = plan.checkpoint_reserved(7);
        plan.reserved_copied(changed);
        let untouched = (0b111, super::digest(b"ordinary"));
        plan.copied(19, Some(untouched));
        let new_checkpoint = plan.checkpoint_reserved(11);
        plan.reserved_copied(new);
        plan.rollback_reserved(checkpoint);
        assert_eq!(plan.reserved_sources.get(&7), Some(&old));
        assert_eq!(plan.planned.get(&7), Some(&None));
        assert_eq!(plan.reserved_sources.get(&11), Some(&new));
        assert_eq!(plan.prior(19, None), Some(untouched));
        plan.rollback_reserved(new_checkpoint);
        assert!(plan.reserved_may_reuse(11));
        assert!(!plan.reserved_sources.contains_key(&11));
        assert_eq!(plan.reserved_sources.get(&7), Some(&old));
        // An explicit earlier write is not equivalent to an absent entry.
        plan.written(23);
        let earlier_write = plan.checkpoint_reserved(23);
        plan.reserved_copied(super::ReservedCoverage { serial: 23, ..new });
        plan.rollback_reserved(earlier_write);
        assert!(!plan.reserved_may_reuse(23));
        assert_eq!(plan.planned.get(&23), Some(&None));
        assert!(!plan.reserved_sources.contains_key(&23));
    }

    #[test]
    fn cpu_b202_reserved_source_is_pinned_only_for_accepted_recording() {
        use std::sync::{Arc, Mutex};
        struct Owner(Arc<std::sync::atomic::AtomicUsize>);
        impl Drop for Owner {
            fn drop(&mut self) { self.0.fetch_add(1, std::sync::atomic::Ordering::Relaxed); }
        }
        let dropped = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let count = || dropped.load(std::sync::atomic::Ordering::Relaxed);
        let prepare = || Arc::new(Mutex::new(Some(Owner(dropped.clone()))));
        let abandoned = prepare();
        let ready = vec![abandoned];
        // As in rollback_reserved_occurrence, the unrecorded occurrence
        // owns the only source. Its removal immediately returns capacity.
        drop(ready);
        assert_eq!(count(), 1);

        let accepted = prepare();
        let mut retained = None;
        super::record_reserved_direct_source(&accepted, |pin| retained = Some(pin), |_| {
            assert_eq!(count(), 1);
            assert_eq!(Arc::strong_count(&accepted), 2);
        }).unwrap();
        drop(accepted);
        assert_eq!(count(), 1);
        // The list pin survives the prepared occurrence's destruction.
        drop(retained);
        assert_eq!(count(), 2);
    }

    #[test]
    fn cpu_snapshot54_exact_proof_survives_cache_eviction_and_batch_order() {
        let a = (0, digest(b"initial"));
        let b = (0, digest(b"next"));
        let serial = 9;
        let mut plan = SnapshotPlan::default();
        // First consumer reuses the completed native copy, irrespective of
        // the cache object's uploaded/dirty flags. A replacement cache
        // has no independent authority to skip or force a copy.
        assert_eq!(snapshot_decision(plan.prior(serial, Some(a)), Some(a)), SnapshotDecision::Reuse(a));
        assert_eq!(snapshot_decision(plan.prior(serial, Some(a)), Some(b)), SnapshotDecision::Copy(Some(b)));
        plan.copied(serial, Some(b));
        assert_eq!(snapshot_decision(plan.prior(serial, Some(a)), Some(b)), SnapshotDecision::Reuse(b));
        assert_eq!(snapshot_decision(plan.prior(serial, Some(a)), Some(a)), SnapshotDecision::Copy(Some(a)));
        // Another native identity cannot inherit that planned proof.
        assert_eq!(snapshot_decision(plan.prior(10, None), Some(b)), SnapshotDecision::Copy(Some(b)));
        // A native write after a prelude invalidates its title-byte proof.
        plan.written(serial);
        assert_eq!(snapshot_decision(plan.prior(serial, Some(a)), Some(b)), SnapshotDecision::Copy(Some(b)));
        // Discarding a plan cannot mutate submitted evidence.
        assert_eq!(SnapshotPlan::default().prior(serial, Some(a)), Some(a));
    }

    #[test]
    fn cpu_snapshot54_refusal_and_sparse_refresh_cannot_skip_initialization() {
        let a = (0, digest(b"complete source"));
        let partial = (1, a.1);
        assert_eq!(snapshot_decision(None, Some(a)), SnapshotDecision::Copy(Some(a)));
        assert_eq!(snapshot_decision(None, None), SnapshotDecision::Copy(None));
        assert_eq!(snapshot_decision(Some(a), None), SnapshotDecision::Copy(None));
        assert_eq!(snapshot_decision(Some(partial), Some(a)), SnapshotDecision::Copy(Some(a)));
        let mut plan = SnapshotPlan::default();
        plan.copied(9, None);
        assert_eq!(snapshot_decision(plan.prior(9, Some(a)), Some(a)), SnapshotDecision::Copy(Some(a)));
    }

    #[test]
    fn host_write_skip_requires_same_list_or_submitted_native_serial() {
        assert!(host_write_ready(true, false));
        assert!(host_write_ready(false, true));
        assert!(!host_write_ready(false, false));
    }

    #[test]
    fn title_writes_and_remaps_invalidate_only_overlapping_host_written_ranges() {
        let written = HostWrittenInfo {
            at: 0x10_000,
            bytes: 0x2000,
            width: 256,
            height: 256,
            layers_levels: 0x10001,
            format: 28,
            resource: 1,
        };
        assert!(host_written_range_overlaps(written, 0x11_000, 0x100));
        assert!(host_written_range_overlaps(written, 0x11_fff, 1)); // remap at the final byte
        assert!(!host_written_range_overlaps(written, 0x12_000, 0x100)); // unrelated range

        let flag = AtomicBool::new(true);
        let generation = AtomicU64::new(5);
        if host_written_range_overlaps(written, 0x11_000, 0x100) {
            invalidate_host_written_state(&flag, &generation);
        }
        assert!(!flag.load(Acquire));
        assert_eq!(generation.load(Relaxed), 6);

        // A page changed after the committed baseline invalidates the result;
        // an unchanged range remains reusable. An unavailable watch is unsafe.
        assert!(host_write_watch_valid(7, Some(&[(0x10, 7), (0x11, 4)])));
        assert!(!host_write_watch_valid(7, Some(&[(0x10, 8)])));
        assert!(!host_write_watch_valid(7, None));

        // A range outside the committed texture leaves its flag and generation intact.
        flag.store(true, Relaxed);
        if host_written_range_overlaps(written, 0x12_000, 0x100) {
            invalidate_host_written_state(&flag, &generation);
        }
        assert!(flag.load(Acquire));
        assert_eq!(generation.load(Relaxed), 6);
    }

    #[test]
    fn host_write_visibility_requires_nonzero_submission_and_completion() {
        use super::{host_write_visibility_at, HostWriteVisibility::*};
        assert_eq!(host_write_visibility_at(0, 99), Missing);
        assert_eq!(host_write_visibility_at(8, 7), Ordered(8));
        assert_eq!(host_write_visibility_at(8, 8), GpuComplete(8));
        assert_eq!(host_write_visibility_at(8, 9), GpuComplete(8));
    }

    #[test]
    fn abandoned_replacement_preserves_committed_output_and_submission_order() {
        let info = HostWrittenInfo {
            at: 0x10000, bytes: 0x2000, width: 64, height: 64,
            layers_levels: 0x10001, format: 28, resource: 1,
        };
        let epoch = Arc::new(AtomicU64::new(1));
        let make = |token, info, committed| super::HostWrittenRecord {
            info, token, generation: 1, baseline: 0, submission: if committed { 1 } else { 0 },
            list_epoch: epoch.clone(), list_generation: 1, copy: Weak::new(),
        };
        let mut map = std::collections::BTreeMap::new();
        let a = (info.at, 1);
        let b = (info.at, 2);
        let c = (info.at, 3);
        let d = (info.at, 4);
        let adjacent = (info.at + info.bytes, 5);
        map.insert(a, make(1, info, true));
        map.insert(b, make(2, info, false));
        map.insert(c, make(3, info, false));
        map.insert(d, make(4, info, false));
        map.insert(adjacent, make(5, HostWrittenInfo { at: adjacent.0, ..info }, true));
        super::cancel_pending_host_write(&mut map, b);
        assert_ne!(map[&a].submission, 0);
        assert!(!map.contains_key(&b));
        assert!(!super::commit_pending_host_write(&mut map, d, 0)); assert!(super::commit_pending_host_write(&mut map, d, 3));
        assert!(!map.contains_key(&a));
        assert_eq!(map[&c].submission, 0);
        assert_ne!(map[&d].submission, 0);
        assert!(!super::commit_pending_host_write(&mut map, c, 2)); assert_eq!(map[&d].submission, 3); assert_eq!(map[&c].submission, 0); assert!(super::commit_pending_host_write(&mut map, c, 4));
        assert!(!map.contains_key(&d));
        assert_ne!(map[&c].submission, 0);
        assert_ne!(map[&adjacent].submission, 0);
        super::cancel_pending_host_write(&mut map, c);
        assert_ne!(map[&c].submission, 0);
        assert!(!super::commit_pending_host_write(&mut map, b, 5));
        assert!(!super::commit_pending_host_write(&mut map, c, 4));
    }

    #[test]
    fn cpu_b82_native_write_occurrence_reuses_exact_epoch_and_refreshes_token() {
        use super::{next_host_write_occurrence, HostWrittenRecord};
        use crate::host::TextureWriteEpoch;
        let info = HostWrittenInfo {
            at: 0xf000_0000_0000_0000, bytes: 0x2000,
            width: 64, height: 64, layers_levels: 0x10001, format: 28,
            resource: 0x1234,
        };
        let recorded = TextureWriteEpoch { epoch: Arc::new(AtomicU64::new(3)), generation: 3 };
        let current = AtomicU64::new(9);
        let token = AtomicU64::new(41);
        let make = || HostWrittenRecord {
            info, token: token.fetch_add(1, AcqRel), generation: current.load(Acquire),
            baseline: 7, submission: 0, list_epoch: recorded.epoch.clone(),
            list_generation: recorded.generation, copy: Weak::new(),
        };
        let first = super::Mutex::new(Some(make()));
        let original = next_host_write_occurrence(&first, &recorded,
            || panic!("first occurrence must use recording token")).unwrap();
        assert_eq!(original.token, 41);
        let mut map = std::collections::BTreeMap::new();
        let key = (info.at, original.token);
        map.insert(key, original);
        assert!(super::commit_pending_host_write(&mut map, key, 10));
        // Source invalidation removed the old proof. Replaying the same
        // closed write must prepare against the new native generation.
        map.remove(&key);
        current.fetch_add(1, AcqRel);
        let replay = next_host_write_occurrence(&first, &recorded, || Some(make())).unwrap();
        let replay_key = (info.at, replay.token);
        assert_eq!(replay.token, 42);
        assert_eq!(replay.generation, 10);
        assert!(Arc::ptr_eq(&replay.list_epoch, &recorded.epoch));
        assert_eq!(replay.info, info);
        assert!(!pending_host_write_matches(Some(&replay), 41, 9, &recorded.epoch, 3, 10));
        assert!(pending_host_write_matches(Some(&replay), 42, 10, &recorded.epoch, 3, 10));
        map.insert(replay_key, replay);
        assert!(super::commit_pending_host_write(&mut map, replay_key, 11));
        // Identity refusal leaves the last submitted proof untouched.
        assert!(next_host_write_occurrence(&first, &recorded, || None).is_none());
        assert_eq!(map[&replay_key].submission, 11);
        // A later recorded title write invalidates the original epoch:
        // neither its original token nor any replay may revive it.
        recorded.epoch.fetch_add(1, AcqRel);
        assert!(next_host_write_occurrence(&first, &recorded,
            || panic!("invalidated recording must not create a new token")).is_none());
        let stale_first = super::Mutex::new(Some(make()));
        assert!(next_host_write_occurrence(&stale_first, &recorded,
            || panic!("invalidated first occurrence must not prepare")).is_none());
        assert!(stale_first.lock().unwrap().is_none());
    }

    #[test]
    fn later_title_step_cancels_pending_but_preserves_committed_until_submission() {
        let info = HostWrittenInfo {
            at: 0xf000_0000_0000_0000,
            bytes: 0x2000,
            width: 64,
            height: 64,
            layers_levels: 0x10001,
            format: 28,
            resource: 0x1234,
        };
        let epoch = Arc::new(AtomicU64::new(3));
        let pending = super::HostWrittenRecord {
            info,
            token: 41,
            generation: 9,
            baseline: 7,
            submission: 0,
            list_epoch: epoch.clone(),
            list_generation: 3,
            copy: Weak::new(),
        };
        assert!(pending_host_write_matches(Some(&pending), 41, 9, &epoch, 3, 9));
        epoch.fetch_add(1, AcqRel);
        let later_generation = epoch.load(Relaxed);
        assert!(!pending_host_write_matches(Some(&pending), 41, 9, &epoch, 3, 9));

        let committed = super::HostWrittenRecord {
            submission: 1,
            ..pending
        };
        let other_epoch = Arc::new(AtomicU64::new(1));
        let other = super::HostWrittenRecord {
            info: HostWrittenInfo { at: info.at + 0x4000, resource: 0x5678, ..info },
            token: 42,
            generation: 10,
            baseline: 8,
            submission: 1,
            list_epoch: other_epoch.clone(),
            list_generation: 1,
            copy: Weak::new(),
        };
        let unrelated = super::HostWrittenRecord {
            info: HostWrittenInfo { at: info.at + 0x8000, resource: 0x9abc, ..info },
            token: 43,
            generation: 11,
            baseline: 9,
            submission: 1,
            list_epoch: other_epoch.clone(),
            list_generation: 1,
            copy: Weak::new(),
        };
        let pending_other = super::HostWrittenRecord {
            info: HostWrittenInfo { at: info.at + 0x5000, resource: 0xdef0, ..info },
            token: 45,
            generation: 13,
            baseline: 11,
            submission: 0,
            list_epoch: other_epoch.clone(),
            list_generation: 1,
            copy: Weak::new(),
        };
        let later = super::HostWrittenRecord {
            info: HostWrittenInfo { at: info.at + 0x10000, resource: 0x8888, ..info },
            token: 44,
            generation: 12,
            baseline: 10,
            submission: 0,
            list_epoch: epoch.clone(),
            list_generation: later_generation,
            copy: Weak::new(),
        };
        {
            let mut map = super::HOST_WRITTEN_AT.lock().unwrap_or_else(|e| e.into_inner());
            map.insert((info.at, 40), super::HostWrittenRecord {
                info, token: 40, generation: 9, baseline: 7, submission: 0,
                list_epoch: epoch.clone(), list_generation: 3, copy: Weak::new(),
            });
            map.insert((info.at, 41), committed);
            map.insert((other.info.at, 42), other);
            map.insert((unrelated.info.at, 43), unrelated);
            map.insert((pending_other.info.at, 45), pending_other);
            map.insert((later.info.at, 44), later);
        }
        invalidate_host_written_list(&epoch, later_generation);
        {
            let map = super::HOST_WRITTEN_AT.lock().unwrap_or_else(|e| e.into_inner());
            assert!(!map.contains_key(&(info.at, 40)));
            assert!(map.contains_key(&(info.at, 41)));
            assert!(map.contains_key(&(info.at + 0x4000, 42)));
            assert!(map.contains_key(&(info.at + 0x8000, 43)));
            assert!(map.contains_key(&(info.at + 0x5000, 45)));
            assert!(map.contains_key(&(info.at + 0x10000, 44)));
        }
        super::invalidate_committed_host_written_range(info.at as usize, info.bytes as usize);
        assert!(!super::HOST_WRITTEN_AT.lock().unwrap_or_else(|e| e.into_inner()).contains_key(&(info.at, 41)));
        super::invalidate_committed_host_written_range((info.at + 0x4100) as usize, 0x1000);
        let mut map = super::HOST_WRITTEN_AT.lock().unwrap_or_else(|e| e.into_inner());
        assert!(!map.contains_key(&(info.at + 0x4000, 42)));
        assert!(map.contains_key(&(info.at + 0x8000, 43)));
        assert!(map.contains_key(&(info.at + 0x5000, 45)));
        assert!(map.contains_key(&(info.at + 0x10000, 44)));
        drop(map);
        super::invalidate_host_written_range((info.at + 0x5100) as usize, 0x100);
        let mut map = super::HOST_WRITTEN_AT.lock().unwrap_or_else(|e| e.into_inner());
        assert!(!map.contains_key(&(info.at + 0x5000, 45)));
        map.remove(&(info.at + 0x8000, 43));
        map.insert((info.at + 0xc000, 46), super::HostWrittenRecord {
            info: HostWrittenInfo { at: info.at + 0xc000, resource: 0x1357, ..info },
            token: 46,
            generation: 14,
            baseline: 12,
            submission: 1,
            list_epoch: other_epoch.clone(),
            list_generation: 1,
            copy: Weak::new(),
        });
        map.insert((info.at + 0xe000, 47), super::HostWrittenRecord {
            info: HostWrittenInfo { at: info.at + 0xe000, resource: 0x2468, ..info },
            token: 47,
            generation: 15,
            baseline: 13,
            submission: 0,
            list_epoch: other_epoch,
            list_generation: 1,
            copy: Weak::new(),
        });
        drop(map);
        super::invalidate_committed_all_host_written();
        let mut map = super::HOST_WRITTEN_AT.lock().unwrap_or_else(|e| e.into_inner());
        assert!(!map.contains_key(&(info.at + 0xc000, 46)));
        assert!(map.contains_key(&(info.at + 0xe000, 47)));
        map.remove(&(info.at + 0xe000, 47));
        assert!(pending_host_write_matches(map.get(&(info.at + 0x10000, 44)), 44, 12, &epoch, later_generation, 12));
        map.remove(&(info.at + 0x10000, 44));
        map.insert((info.at + 0x12000, 48), super::HostWrittenRecord {
            info: HostWrittenInfo { at: info.at + 0x12000, resource: 0x3579, ..info },
            token: 48,
            generation: 16,
            baseline: 14,
            submission: 1,
            list_epoch: Arc::new(AtomicU64::new(1)),
            list_generation: 1,
            copy: Weak::new(),
        });
        map.insert((info.at + 0x14000, 49), super::HostWrittenRecord {
            info: HostWrittenInfo { at: info.at + 0x14000, resource: 0x468a, ..info },
            token: 49,
            generation: 17,
            baseline: 15,
            submission: 0,
            list_epoch: Arc::new(AtomicU64::new(1)),
            list_generation: 1,
            copy: Weak::new(),
        });
        drop(map);
        super::invalidate_host_written_range(usize::MAX - 4, 16);
        assert!(super::HOST_WRITTEN_AT.lock().unwrap_or_else(|e| e.into_inner()).is_empty());
    }

    #[test]
    fn partial_texture_copy_preserves_its_box_and_uploads_the_rest_of_each_mip() {
        let written = [super::TextureWriteRegion {
            subresource: 0,
            left: 16,
            top: 16,
            front: 0,
            right: 32,
            bottom: 32,
            back: 1,
        }];
        let boxes = upload_boxes(64, 64, 1, &written, 1);
        let area: u32 = boxes.iter().map(|piece| {
            (piece.right - piece.left) * (piece.bottom - piece.top) * (piece.back - piece.front)
        }).sum();
        assert_eq!(area, 64 * 64 - 16 * 16);
        assert!(!boxes.iter().any(|piece| {
            piece.left < 32 && 16 < piece.right
                && piece.top < 32 && 16 < piece.bottom
                && piece.front < 1 && 0 < piece.back
        }));

        // The next mip has no write record, so its complete footprint uploads.
        assert_eq!(upload_boxes(32, 32, 1, &[], 1), vec![UploadBox {
            left: 0, top: 0, front: 0, right: 32, bottom: 32, back: 1,
        }]);
    }

    #[test]
    fn overlapping_write_boxes_are_subtracted_and_unaligned_blocks_fail_closed() {
        let written = [
            super::TextureWriteRegion { subresource: 0, left: 8, top: 8, front: 0, right: 24, bottom: 24, back: 1 },
            super::TextureWriteRegion { subresource: 0, left: 16, top: 16, front: 0, right: 32, bottom: 32, back: 1 },
        ];
        let boxes = upload_boxes(64, 64, 1, &written, 1);
        let area: u32 = boxes.iter().map(|piece| (piece.right - piece.left) * (piece.bottom - piece.top)).sum();
        assert_eq!(area, 64 * 64 - (16 * 16 + 16 * 16 - 8 * 8));

        let unaligned = [super::TextureWriteRegion {
            subresource: 0, left: 2, top: 0, front: 0, right: 10, bottom: 8, back: 1,
        }];
        assert!(upload_boxes(64, 64, 1, &unaligned, 4).is_empty());
    }
}

#[cfg(test)]
mod title_memory_tests {
    use super::with_title;

    /// Whether memory is all there is answered by the runtime's views of
    /// physical pages where they lie, and by Windows where none does.
    #[test]
    fn all_there_asks_the_views_where_they_lie() {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};
        const BLOCK: usize = 64 << 10;
        // SAFETY: a reservation of our own, its first two blocks committed.
        let at = unsafe {
            let at = VirtualAlloc(std::ptr::null(), 4 * BLOCK, MEM_RESERVE, PAGE_READWRITE);
            VirtualAlloc(at, 2 * BLOCK, MEM_COMMIT, PAGE_READWRITE);
            at as usize
        };
        let there = |len| super::all_there(at as *const u8, len);
        assert!(there(2 * BLOCK));
        assert!(!there(3 * BLOCK));
        // The runtime's views of the first two blocks answer for them.
        for block in 0..2 {
            crate::title_memory_view(at + block * BLOCK, BLOCK, 9, 0);
        }
        assert!(there(2 * BLOCK));
        assert!(!there(3 * BLOCK));
        crate::inplace::views_gone(at, 4 * BLOCK);
        // SAFETY: our reservation, released whole.
        unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) };
    }

    /// Title memory whose tail is reserved and not committed reads through
    /// the copy as its bytes and then zeros, without a fault; so does
    /// memory a page of which is taken away between two reads, and the
    /// zeros are zeros whatever the read buffer held before.
    #[test]
    fn an_uncommitted_tail_reads_as_zeros() {
        use windows_sys::Win32::System::Memory::*;
        const HEAD: usize = 0xb_0000;
        const SIZE: usize = 0x20_0000;
        // SAFETY: a private reservation of our own; only committed pages
        // are written in place, and nothing else reads them in place.
        unsafe {
            // The read buffer holds something else first.
            let other = vec![0x77u8; SIZE];
            with_title(other.as_ptr(), SIZE, |bytes| assert!(bytes.iter().all(|&b| b == 0x77)));
            let base = VirtualAlloc(std::ptr::null(), SIZE, MEM_RESERVE, PAGE_NOACCESS).cast::<u8>();
            assert!(!base.is_null());
            assert_eq!(VirtualAlloc(base.cast(), HEAD, MEM_COMMIT, PAGE_READWRITE), base.cast());
            base.write_bytes(0x5a, HEAD);
            with_title(base, SIZE, |bytes| {
                assert!(bytes[..HEAD].iter().all(|&b| b == 0x5a), "what is mapped");
                assert!(bytes[HEAD..].iter().all(|&b| b == 0), "what is not: zeros");
            });
            // The title takes a page in the middle away: zeros from then
            // on, the rest as before.
            assert_ne!(VirtualFree(base.add(0x4_0000).cast(), 0x1_0000, MEM_DECOMMIT), 0);
            with_title(base, SIZE, |bytes| {
                assert!(bytes[..0x4_0000].iter().all(|&b| b == 0x5a));
                assert!(bytes[0x4_0000..0x5_0000].iter().all(|&b| b == 0));
                assert!(bytes[0x5_0000..HEAD].iter().all(|&b| b == 0x5a));
                assert!(bytes[HEAD..].iter().all(|&b| b == 0));
            });
            assert_ne!(VirtualFree(base.cast(), 0, MEM_RELEASE), 0);
        }
    }

    /// The texture both device-loss runs named last (16 texels wide, 4 or 8
    /// high, format 10, layout 0x100, console flags 0x300000; its memory
    /// began 0x300 into a page in run 73 and 0x700 in run 72, and here also
    /// 0xf00, so that a page line runs through it): what the detiling is
    /// given and what it writes are the same read in place and read through
    /// the copy, and the rows it writes end where the staging buffer the
    /// host sizes for it ends (896 bytes for 4 rows of 128 bytes 256 apart,
    /// 1,920 for 8).
    #[test]
    fn the_small_texture_of_runs_72_and_73_detiles_the_same_both_ways() {
        use windows_sys::Win32::System::Memory::*;
        for (height, within) in [(4u32, 0x300usize), (8, 0x700), (4, 0xf00), (8, 0xf00)] {
            // The description as the log printed it, word for word.
            let words: [u32; 14] = [3, 0, 0, 0, 16, 0, height, 65537, 10, 1, 0, 256, 3_145_728, 0];
            // SAFETY: fourteen words are a resource description (56 bytes,
            // plain numbers).
            let desc: crate::resource::ResourceDesc = unsafe { std::mem::transmute(words) };
            let layout = crate::resource::texture_layout(&desc)
                .expect("a console layout")
                .planes[0]
                .layout
                .clone();
            let size = layout.size as usize;
            let (row, pitch) = (16 * 8, 256usize);
            assert!(size >= row * height as usize, "the layout holds every texel");
            // Committed pages and a reserved one after them; the texture
            // begins `within` bytes into the first, as the title placed it.
            // SAFETY: our own reservation; the committed part is written
            // and read in place, by this thread alone.
            unsafe {
                let pages = size.div_ceil(4096) + 1;
                let base = VirtualAlloc(std::ptr::null(), (pages + 1) * 4096, MEM_RESERVE, PAGE_NOACCESS).cast::<u8>();
                assert!(!base.is_null());
                assert_eq!(VirtualAlloc(base.cast(), pages * 4096, MEM_COMMIT, PAGE_READWRITE), base.cast());
                for i in 0..pages * 4096 {
                    base.add(i).write((i * 7 + i / 251) as u8);
                }
                let memory = base.add(within);
                let in_place = std::slice::from_raw_parts(memory, size);
                // The bytes: the same in place and through the copy.
                with_title(memory, size, |copied| assert_eq!(copied, in_place));
                // What the detiling writes: the same, and inside the bytes
                // the host's staging buffer for this texture has.
                let staged = (height as usize - 1) * pitch + row;
                assert_eq!(staged, if height == 4 { 896 } else { 1920 });
                let detile = |tiled: &[u8]| {
                    // The slice `Staging::detile` hands over: whole rows.
                    let mut linear = vec![0xeeu8; pitch * height as usize];
                    layout
                        .detile(tiled, 0, 0, &mut linear, pitch, pitch * height as usize)
                        .expect("detiled");
                    linear
                };
                let direct = detile(in_place);
                let through = with_title(memory, size, |copied| detile(copied));
                assert_eq!(direct, through);
                for y in 0..height as usize {
                    assert!(direct[y * pitch..][..row].iter().any(|&b| b != 0xee), "row {y} written");
                    assert!(direct[y * pitch + row..(y + 1) * pitch].iter().all(|&b| b == 0xee), "nothing past row {y}");
                }
                // A buffer of exactly the staged bytes is enough.
                let mut exact = vec![0u8; staged];
                layout
                    .detile(in_place, 0, 0, &mut exact, pitch, pitch * height as usize)
                    .expect("the staging buffer's bytes are enough");
                assert_ne!(VirtualFree(base.cast(), 0, MEM_RELEASE), 0);
            }
        }
    }
}

/// [`claim_upload`] (ported from Belobug/VIctory-Belobug-AMD 5d6bd84).
#[cfg(test)]
mod prelude_upload_tests {
    use super::claim_upload;
    use std::sync::atomic::{AtomicBool, Ordering::Release};

    /// The first upload is claimed, a second list of the submission skips,
    /// an unchanged texture skips, a changed one is claimed in the same
    /// submission, every time it changes.
    #[test]
    fn first_upload_clean_skip_and_immediate_same_frame_reupload() {
        let uploaded = AtomicBool::new(false);
        let dirty = AtomicBool::new(true);
        assert_eq!(claim_upload(&uploaded, &dirty), Some(true));
        assert_eq!(claim_upload(&uploaded, &dirty), None);
        assert_eq!(claim_upload(&uploaded, &dirty), None);
        dirty.store(true, Release);
        assert_eq!(claim_upload(&uploaded, &dirty), Some(false));
        dirty.store(true, Release);
        assert_eq!(claim_upload(&uploaded, &dirty), Some(false));
    }

    /// A ring of three buffers written in turn (a video's) never shows a
    /// picture older than the one its buffer holds, a held picture
    /// included.
    #[test]
    fn three_buffer_ring_never_displays_stale_frame() {
        let ring: [(AtomicBool, AtomicBool); 3] = std::array::from_fn(|_| (AtomicBool::new(false), AtomicBool::new(true)));
        let mut shown = [0u32; 3];
        let schedule = [
            (0, 1, true),
            (1, 2, true),
            (2, 3, true),
            (0, 4, true),
            (1, 5, true),
            (1, 5, false),
            (2, 6, true),
            (0, 7, true),
            (1, 8, true),
            (2, 9, true),
            (0, 10, true),
            (1, 11, true),
        ];
        for (slot, picture, changed) in schedule {
            let (uploaded, dirty) = &ring[slot];
            if changed {
                dirty.store(true, Release);
            }
            if claim_upload(uploaded, dirty).is_some() {
                shown[slot] = picture;
            }
            assert_eq!(shown[slot], picture, "slot {slot} shows picture {} instead of {picture}", shown[slot]);
        }
    }
}

/// How long this PC's card takes to make the allocations a staged texture needs, for
/// `cargo test -p victory-gpu allocation_costs -- --ignored --nocapture`.
#[cfg(test)]
mod allocation_costs {
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::*;

    fn texture(size: u32) -> D3D12_RESOURCE_DESC {
        D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: u64::from(size),
            Height: size,
            DepthOrArraySize: 1,
            MipLevels: 0,
            Format: DXGI_FORMAT_BC7_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            ..Default::default()
        }
    }

    fn buffer(size: u64) -> D3D12_RESOURCE_DESC {
        D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        }
    }

    fn committed(device: &ID3D12Device, kind: D3D12_HEAP_TYPE, flags: D3D12_HEAP_FLAGS, desc: &D3D12_RESOURCE_DESC) -> ID3D12Resource {
        let heap = D3D12_HEAP_PROPERTIES { Type: kind, ..Default::default() };
        let state = if kind == D3D12_HEAP_TYPE_UPLOAD { D3D12_RESOURCE_STATE_GENERIC_READ } else { D3D12_RESOURCE_STATE_COMMON };
        let mut out = None;
        // SAFETY: plain creation.
        unsafe { device.CreateCommittedResource(&heap, flags, desc, state, None, &mut out) }.expect("committed");
        out.unwrap()
    }

    fn timed(what: &str, n: usize, threads: usize, make: &(dyn Fn(usize) -> ID3D12Resource + Sync)) {
        let began = std::time::Instant::now();
        let all: Vec<_> = std::thread::scope(|s| {
            (0..threads)
                .map(|t| s.spawn(move || (t..n).step_by(threads).map(make).collect::<Vec<_>>()))
                .collect::<Vec<_>>()
                .into_iter()
                .flat_map(|h| h.join().unwrap())
                .collect()
        });
        let took = began.elapsed().as_secs_f64() * 1e3;
        println!("{what}, {threads} thread(s): {n} in {took:.1} ms, {:.0} us each", took * 1e3 / n as f64);
        drop(all);
    }

    /// What a look at how much of a texture is there costs: by questions to
    /// the host, and by the runtime's record of its views.
    #[test]
    #[ignore = "a measurement, not a check"]
    fn look_costs() {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
        const BLOCK: usize = 64 << 10;
        for (name, blocks, there) in [("350 KB, all there", 6, 6), ("22 MB, all there", 350, 350), ("22 MB, 1 MB there", 350, 16)] {
            let make = || {
                // SAFETY: a reservation of our own, of which the first part
                // is committed and touched.
                unsafe {
                    let at = VirtualAlloc(std::ptr::null(), blocks * BLOCK, MEM_RESERVE, PAGE_READWRITE);
                    VirtualAlloc(at, there * BLOCK, MEM_COMMIT, PAGE_READWRITE);
                    std::ptr::write_bytes(at.cast::<u8>(), 1, there * BLOCK);
                    at as usize
                }
            };
            let (asked, noted) = (make(), make());
            for block in 0..there {
                crate::title_memory_view(noted + block * BLOCK, BLOCK, 9, 0);
            }
            for (how, at) in [("asking the host", asked), ("by the views", noted)] {
                const N: u32 = 200;
                let began = std::time::Instant::now();
                for _ in 0..N {
                    assert_eq!(super::mapped_bytes(at as *const u8, blocks * BLOCK), (there * BLOCK) as u64);
                }
                println!("{name}, {how}: {:.1} us a look", began.elapsed().as_secs_f64() * 1e6 / f64::from(N));
            }
            crate::inplace::views_gone(noted, blocks * BLOCK);
        }
    }

    /// What the pass over textures picked by index pays per slot outside its
    /// timed parts (2026-11-26): asking whether a staged texture's memory is
    /// all there (`staged(_, true)`, a question per 256 pages), and the
    /// fingerprint of 48 KiB made after each upload and each texture found
    /// the same. For `cargo test -p victory-gpu --release --lib pass_costs --
    /// --ignored --nocapture`.
    #[test]
    #[ignore = "a measurement, not a check"]
    fn pass_costs() {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
        use windows_sys::Win32::System::ProcessStatus::K32EmptyWorkingSet;
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        for mb in [1usize, 4, 16] {
            let len = mb << 20;
            // SAFETY: memory of our own, committed and touched.
            let at = unsafe {
                let at = VirtualAlloc(std::ptr::null(), len, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
                std::ptr::write_bytes(at.cast::<u8>(), 1, len);
                at as usize
            };
            const N: u32 = 200;
            let began = std::time::Instant::now();
            for _ in 0..N {
                assert!(super::committed(at as *const u8, len));
            }
            println!("{mb} MB, all in the working set: whether it is all there, {:.1} us", began.elapsed().as_secs_f64() * 1e6 / f64::from(N));
            // Pages out of the working set (trimmed, as Windows does to a
            // process under pressure) are asked again by a read of a byte.
            let mut worst = 0f64;
            for _ in 0..5 {
                // SAFETY: our own process.
                unsafe { K32EmptyWorkingSet(GetCurrentProcess()) };
                let began = std::time::Instant::now();
                assert!(super::committed(at as *const u8, len));
                worst = worst.max(began.elapsed().as_secs_f64() * 1e6);
            }
            println!("{mb} MB, just trimmed from the working set: {worst:.1} us");
            let began = std::time::Instant::now();
            for _ in 0..N {
                std::hint::black_box(super::fingerprint(at as u64, len as u64));
            }
            println!("{mb} MB: a fingerprint, {:.1} us", began.elapsed().as_secs_f64() * 1e6 / f64::from(N));
        }
    }

    /// The digest tells every length and every changed byte apart, zeros
    /// among them.
    #[test]
    fn a_digest_tells_bytes_apart() {
        use super::digest;
        let zeros = [0u8; 400];
        let mut seen: Vec<super::Digest> = (0..400).map(|n| digest(&zeros[..n])).collect();
        for at in 0..400 {
            for value in [1u8, 0x80, 0xff] {
                let mut bytes = zeros;
                bytes[at] = value;
                seen.push(digest(&bytes));
            }
        }
        let text: Vec<u8> = (0..400u32).map(|i| (i * 37 >> 2) as u8).collect();
        for at in 0..399 {
            let mut bytes = text.clone();
            bytes.swap(at, at + 1);
            if bytes != text {
                seen.push(digest(&bytes));
            }
        }
        seen.push(digest(&text));
        let n = seen.len();
        seen.sort_unstable_by_key(|d| d.0);
        seen.dedup();
        assert_eq!(seen.len(), n);
        assert_eq!(digest(&text), digest(&text.clone()));
    }

    /// What a texture met for the first time costs, by step, in
    /// milliseconds a megabyte on one thread: for whether a store of
    /// detiled copies on disk could be worth it (its key is a hash of the
    /// title's bytes, so reading and hashing them stay; `VICTORY_BENCH_FILE`
    /// is a big file to read past the system's cache).
    #[test]
    #[ignore = "a measurement, not a check"]
    fn cold_texture_costs() {
        let Some(host) = crate::host::host() else { return };
        let desc = [3u32, 0, 0, 0, 1024, 0, 1024, 0xb_0001, 98, 1, 0, 0x105, 0, 0];
        // SAFETY: 56 bytes in the description's layout.
        let desc = unsafe { desc.as_ptr().cast::<crate::resource::ResourceDesc>().read_unaligned() };
        let layout = crate::resource::texture_layout(&desc).unwrap().planes[0].layout.clone();
        let size = layout.size as usize;
        let title: Vec<u8> = (0..size).map(|i| (i.wrapping_mul(2654435761) >> 13) as u8).collect();
        let (_buffer, up) = host.upload_buffer(2 * layout.size).unwrap();
        // SAFETY: the mapping.
        let up = unsafe { std::slice::from_raw_parts_mut(up, 2 * size) };
        let mut read = vec![0u8; size];
        const N: u32 = 200;
        let per_mb = |t: std::time::Duration| t.as_secs_f64() * 1e3 / (f64::from(N) * size as f64 / 1e6);
        let timed = |what: &str, f: &mut dyn FnMut()| {
            f();
            let started = std::time::Instant::now();
            (0..N).for_each(|_| f());
            println!("{what}: {:.3} ms/MB", per_mb(started.elapsed()));
        };
        timed("read through the kernel or a safe copy", &mut || {
            std::hint::black_box(crate::host::read_into(title.as_ptr(), &mut read));
        });
        timed("blake3", &mut || {
            std::hint::black_box(blake3::hash(&title));
        });
        timed("digest", &mut || {
            std::hint::black_box(super::digest(&title));
        });
        timed("detiled into upload memory", &mut || {
            let mut at = 0;
            for (mip, m) in layout.mips.iter().enumerate() {
                let pitch = (m.width as usize * 16).next_multiple_of(256);
                let len = pitch * m.height as usize;
                layout.detile(&title, mip as u32, 0, &mut up[at..at + len], pitch, len).unwrap();
                at += len.next_multiple_of(512);
            }
        });
        timed("copied into upload memory", &mut || up[..size].copy_from_slice(&title));
        if let Some(file) = std::env::var_os("VICTORY_BENCH_FILE") {
            use std::os::windows::fs::{FileExt, OpenOptionsExt};
            const NO_BUFFERING: u32 = 0x2000_0000;
            let file = std::fs::OpenOptions::new().read(true).custom_flags(NO_BUFFERING).open(file).unwrap();
            let len = file.metadata().unwrap().len();
            let mut block = vec![0u8; size + 4096];
            let skew = block.as_ptr().align_offset(4096);
            let n = size / 4096 * 4096;
            let mut at = 0u64;
            timed("read from the disk, one request at a time", &mut || {
                at = (at + 7919 * 4096 * 64) % (len - n as u64) / 4096 * 4096;
                file.seek_read(&mut block[skew..skew + n], at).unwrap();
            });
        }
    }

    #[test]
    #[ignore = "a measurement, not a check"]
    fn allocation_costs() {
        let Some(host) = crate::host::host() else { return };
        let device = &host.device;
        let not_zeroed = D3D12_HEAP_FLAG_CREATE_NOT_ZEROED;
        const N: usize = 1000;
        for size in [128u32, 512, 1024] {
            let (t, b) = (texture(size), buffer(u64::from(size * size) * 4 / 3 + 65536));
            println!("-- BC7 {size}x{size}");
            for threads in [1, 4, 8] {
                timed("texture committed", N, threads, &|_| committed(device, D3D12_HEAP_TYPE_DEFAULT, D3D12_HEAP_FLAG_NONE, &t));
                timed("texture committed not zeroed", N, threads, &|_| committed(device, D3D12_HEAP_TYPE_DEFAULT, not_zeroed, &t));
                let mapped = |flags| {
                    let b = &b;
                    move |_| {
                        let r = committed(device, D3D12_HEAP_TYPE_UPLOAD, flags, b);
                        let mut data = std::ptr::null_mut();
                        // SAFETY: a live upload buffer.
                        unsafe { r.Map(0, None, Some(&mut data)) }.unwrap();
                        // SAFETY: the first byte of the mapping (its first touch).
                        unsafe { data.cast::<u8>().write_volatile(1) };
                        r
                    }
                };
                timed("staging committed and mapped", N, threads, &mapped(D3D12_HEAP_FLAG_NONE));
                timed("staging committed and mapped, not zeroed", N, threads, &mapped(not_zeroed));
            }
            // SAFETY: plain query.
            let info = unsafe { device.GetResourceAllocationInfo(0, &[t]) };
            let per_heap = ((64u64 << 20) / info.SizeInBytes).max(1) as usize;
            let heaps: Vec<ID3D12Heap> = (0..N.div_ceil(per_heap))
                .map(|_| {
                    let desc = D3D12_HEAP_DESC {
                        SizeInBytes: per_heap as u64 * info.SizeInBytes,
                        Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                        Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES | not_zeroed,
                        ..Default::default()
                    };
                    let mut heap = None;
                    // SAFETY: plain creation.
                    unsafe { device.CreateHeap(&desc, &mut heap) }.expect("heap");
                    heap.unwrap()
                })
                .collect();
            let place = |i: usize| {
                let mut out: Option<ID3D12Resource> = None;
                let at = (i % per_heap) as u64 * info.SizeInBytes;
                // SAFETY: a part of a live heap no other texture has.
                unsafe { device.CreatePlacedResource(&heaps[i / per_heap], at, &t, D3D12_RESOURCE_STATE_COMMON, None, &mut out) }.expect("placed");
                out.unwrap()
            };
            timed("texture placed in 64 MB heaps", N, 1, &place);
            timed("texture placed in 64 MB heaps", N, 8, &place);
        }
    }
}
