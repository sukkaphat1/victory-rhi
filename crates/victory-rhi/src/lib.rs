//! `victory-rhi`: replacements for functions of the title's renderer backend, one function and one switch each
//! (`docs/rhi-replacement-plan.md`).
//!
//! `VICTORY_HOOK_<NAME>` is `0` (default: the title's code is left alone), `1` (ours runs) or `check` (ours runs,
//! with extra counting). The functions of the first batch (`batch.rs`) have a shadow mode instead: `check` runs the
//! title's function and ours and compares them (`shadow.rs`); `VICTORY_HOOK_SHADOW_ALL=1` turns it on for all of
//! them. A site names the bytes expected at
//! its address; another build, or bytes already changed, leaves the function alone and says so. The first 12 bytes
//! of a replaced function become `mov rax, imm64; jmp rax`. The installer runs before any title code does.

#![cfg(windows)]

pub mod batch;
pub mod batch2;
pub mod batch3;
mod batch4;
pub mod descriptor_flush;
mod format_lookup;
pub mod inline_packets;
pub mod layer_descriptors;
pub mod layer_tracker;
mod ring_outer;
mod ring_handout;
mod ring_block;
mod graphics_wrappers;
mod tracker_close;
mod tracker_resolve;
mod tracker_dispatch;
mod tracker_submit;
mod ring_provenance;
mod ring_backing;
mod ring_pressure;
mod ring_owner_release;
mod ring_context_release;
mod ring_arena_tagged;
mod ring_retire_packet;
pub mod shadow;
pub mod snap;
pub mod tracker_model;
pub mod tramp;

use std::sync::atomic::{AtomicBool, AtomicU64};
#[cfg(feature = "diagnostics")]
use std::sync::atomic::Ordering::Relaxed;

unsafe extern "system" {
    fn VirtualProtect(addr: *mut u8, size: usize, protect: u32, old: *mut u32) -> i32;
    fn FlushInstructionCache(process: isize, addr: *const u8, size: usize) -> i32;
    fn GetCurrentProcess() -> isize;
}

/// One function of the title: where it is (offset in the image) and the bytes expected there.
pub struct Site {
    pub name: &'static str,
    pub rva: usize,
    pub expected: &'static [u8],
}

/// Runtime static-TLS metadata supplied by the loader before title code runs.
/// The index is process-wide; the selected block is per-thread.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StaticTlsInfo {
    /// RVA of the PE TLS directory's `AddressOfIndex` DWORD.
    pub index_rva: u32,
    /// OS-assigned static TLS slot captured before `_tls_index` is cleared.
    pub index: u32,
    /// Static template bytes plus the TLS directory's zero-fill size.
    pub block_size: usize,
}

/// How a function is hooked. Only the full replacement exists so far (wrap and branch hooks come with the steps
/// that need them).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Replace,
}

/// A hook's switch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Off,
    On,
    Check,
}

impl Mode {
    /// Parses a switch value: `1` is on, `check` is check, anything else (or nothing) is off.
    pub fn parse(value: Option<&str>) -> Mode {
        match value.map(str::trim) {
            Some("1") => Mode::On,
            Some(v) if v.eq_ignore_ascii_case("check") => Mode::Check,
            _ => Mode::Off,
        }
    }

    /// The switch of the hook `name` (`VICTORY_HOOK_<NAME>`).
    pub fn of(name: &str) -> Mode {
        Mode::parse(std::env::var(format!("VICTORY_HOOK_{name}")).ok().as_deref())
    }
}

/// A hook's counters, printed in the summary lines. `calls` counts every call; `extra` is for the hook's own uses.
pub struct Counters {
    pub name: &'static str,
    pub calls: AtomicU64,
    pub extra: [AtomicU64; 3],
    pub check: AtomicBool,
    pub installed: AtomicBool,
}

impl Counters {
    pub const fn new(name: &'static str) -> Counters {
        Counters {
            name,
            calls: AtomicU64::new(0),
            extra: [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)],
            check: AtomicBool::new(false),
            installed: AtomicBool::new(false),
        }
    }
}

/// The twelve bytes `mov rax, imm64; jmp rax`.
pub fn jump_bytes(target: usize) -> [u8; 12] {
    let mut b = [0u8; 12];
    b[0] = 0x48;
    b[1] = 0xB8;
    b[2..10].copy_from_slice(&(target as u64).to_le_bytes());
    b[10] = 0xFF;
    b[11] = 0xE0;
    b
}

/// Checks `actual` (the bytes at the site) against what the site expects.
pub fn check_bytes(actual: &[u8], site: &Site) -> Result<(), String> {
    if site.expected.len() < 12 {
        return Err(format!("{}: the site names fewer than 12 bytes", site.name));
    }
    if actual.len() < site.expected.len() {
        return Err(format!("{}: the image ends before the site", site.name));
    }
    if actual[..site.expected.len()] != *site.expected {
        return Err(format!(
            "{}: the bytes at {:#x} are {:02x?}, not the expected ones (another build, or already changed)",
            site.name,
            site.rva,
            &actual[..site.expected.len().min(16)]
        ));
    }
    Ok(())
}

/// Checks the site in `image` and writes the jump over its first bytes. Pure: no protection, no flushing.
pub fn patch_image(image: &mut [u8], site: &Site, target: usize, kind: Kind) -> Result<(), String> {
    let Kind::Replace = kind;
    let end = site.rva.checked_add(site.expected.len()).filter(|&e| e <= image.len());
    let Some(end) = end else {
        return Err(format!("{}: the site at {:#x} lies outside the image", site.name, site.rva));
    };
    check_bytes(&image[site.rva..end], site)?;
    image[site.rva..site.rva + 12].copy_from_slice(&jump_bytes(target));
    Ok(())
}

/// Installs a hook at `base + site.rva` (`size` is the image's size). Logs what it did or why not.
pub fn install(base: usize, size: usize, site: &Site, target: usize, kind: Kind) -> Result<(), String> {
    let result = (|| {
        let end = site.rva.checked_add(site.expected.len()).filter(|&e| e <= size);
        if end.is_none() {
            return Err(format!("{}: the site at {:#x} lies outside the image", site.name, site.rva));
        }
        let at = (base + site.rva) as *mut u8;
        // SAFETY: inside the mapped image (checked above); title code has not run yet, so nothing else touches it.
        let actual = unsafe { std::slice::from_raw_parts(at, site.expected.len()) };
        check_bytes(actual, site)?;
        let Kind::Replace = kind;
        let jump = jump_bytes(target);
        let mut old = 0u32;
        // SAFETY: made writable for the copy and put back; the range was checked.
        unsafe {
            if VirtualProtect(at, jump.len(), 0x40, &mut old) == 0 {
                return Err(format!("{}: the page could not be made writable", site.name));
            }
            std::ptr::copy_nonoverlapping(jump.as_ptr(), at, jump.len());
            VirtualProtect(at, jump.len(), old, &mut old);
            FlushInstructionCache(GetCurrentProcess(), at, jump.len());
        }
        Ok(())
    })();
    match &result {
        Ok(()) => eprintln!("VIctory: hook {} installed at {:#x} (the title's function replaced)", site.name, site.rva),
        Err(why) => eprintln!("VIctory: hook not installed, the title's code is left alone: {why}"),
    }
    result
}

/// Installs every hook whose switch is on. Called once, before the title runs.
pub fn install_hooks(base: usize, size: usize, tls: Option<StaticTlsInfo>) {
    #[cfg(feature = "diagnostics")]
    victory_gpu::census::init(base, size);
    #[cfg(feature = "diagnostics")]
    victory_gpu::summary::register(log_summary);
    // Check the original callback bodies before their optional replacements.
    ring_context_release::configure_arena_slow_wait(base, size);
    ring_context_release::install(base, size);
    layer_descriptors::install(base, size, tls);
    layer_tracker::install(base, size);
    if !layer_descriptors::installed() {
        descriptor_flush::install(base, size);
    }
    batch::install(base, size);
    ring_outer::install(base, size);
    ring_block::install(base, size);
    ring_handout::install(base, size, tls);
    graphics_wrappers::install(base, size);
    tracker_dispatch::install(base, size, tls);
    tracker_submit::install(base, size, tls);
    tracker_resolve::install(base, size, tls);
    tracker_close::install(base, size);
    ring_provenance::install(base, size);
    ring_pressure::install(base, size);
    batch2::install(base, size);
    batch3::install(base, size, tls);
    batch4::install(base, size);
    tracker_dispatch::install_producer(base, size);
    // Other ring hooks check the original release leaf during install.
    // Install the optional exact owner release only after those checks.
    ring_owner_release::install(base, size);
    ring_retire_packet::install(base, size, tls);
    ring_context_release::install_arena_lifecycle(base, size);
    tracker_dispatch::install_arena_retire_leaf(base, size);
    ring_context_release::install_arena_reset(base, size);
    tracker_dispatch::install_arena_destroy(base, size);
}

/// The summary line of the hooks that are installed (one INFO line; nothing when none is). Registered with
/// `victory_gpu::summary` at install; the periodic log calls it.
#[cfg(feature = "diagnostics")]
fn log_summary() {
    let mut parts = Vec::new();
    for c in descriptor_flush::all() {
        if !c.installed.load(Relaxed) {
            continue;
        }
        let mut s = format!("{} {} calls", c.name, c.calls.load(Relaxed));
        s.push_str(&descriptor_flush::describe(c));
        parts.push(s);
    }
    if !parts.is_empty() {
        tracing::info!("hooks, since the start: {}", parts.join("; "));
    }
    if let Some(line) = layer_descriptors::summary() {
        tracing::info!("{line}");
    } else if coverage_report() {
        tracing::info!("layer 1 descriptors coverage: requested={:?} installed=false replacement_sites=0 wrapped_sites=0; original path uninstrumented", layer_descriptors::mode());
    }
    if let Some(line) = layer_tracker::summary() {
        tracing::info!("{line}");
    } else if coverage_report() {
        tracing::info!("layer 2 tracker coverage: requested={:?} installed=false replacement_sites=0 wrapped_sites=0; original path uninstrumented", layer_tracker::mode());
    }
    if let Some(line) = batch::summary() {
        tracing::info!("shadow, since the start: {line}");
    }
    if let Some(line) = batch::texture_view_summary() {
        tracing::info!("title texture view replacements, since the start: {line}");
    }
    if let Some(line) = format_lookup::summary() {
        tracing::info!("title format lookups, since the start: {line}");
    }
    if let Some(line) = batch2::summary() {
        tracing::info!("shadow (batch 2), since the start: {line}");
    }
    if let Some(line) = batch2::ring_summary() {
        tracing::info!("title ring cursor replacements, since the start: {line}");
    }
    if let Some(line) = ring_outer::summary() {
        tracing::info!("title outer ring replacements, since the start: {line}");
    }
    if let Some(line) = ring_handout::summary() {
        tracing::info!("title ring hand-out, since the start: {line}");
    }
    if let Some(line) = ring_block::summary() {
        tracing::info!("title ring block chain hand-out, since the start: {line}");
    }
    if let Some(line) = graphics_wrappers::summary() {
        tracing::info!("title graphics wrappers, since the start: {line}");
    }
    if let Some(line) = tracker_close::summary() {
        tracing::info!("title tracker close, since the start: {line}");
    }
    if let Some(line) = tracker_resolve::summary() {
        tracing::info!("title tracker resolver chains, since the start: {line}");
    }
    if let Some(line) = tracker_dispatch::summary() {
        tracing::info!("title tracker packet dispatcher, since the start: {line}");
    }
    if let Some(line) = tracker_submit::summary() {
        tracing::info!("title tracker submit producer, since the start: {line}");
    }
    if let Some(line) = ring_provenance::summary() {
        tracing::info!("{line}");
    }
    if let Some(line) = ring_owner_release::summary() {
        tracing::info!("{line}");
    }
    if let Some(line) = ring_context_release::summary() {
        tracing::info!("{line}");
    }
    if let Some(line) = ring_retire_packet::summary() {
        tracing::info!("{line}");
    }
    if let Some(line) = batch2::address_summary() {
        tracing::info!("title context address and allocator query replacements, since the start: {line}");
    }
    if let Some(line) = batch2::tracker_summary() {
        tracing::info!("title tracker range and usage replacements, since the start: {line}");
    }
    if let Some(line) = batch3::summary() {
        tracing::info!("shadow (batch 3), since the start: {line}");
    }
    if let Some(line) = batch4::summary() {
        tracing::info!("{line}");
    }
}

/// Opt-in explicit status for layers which did not install. The existing
/// diagnostic summaries of installed layers remain enabled as before.
#[cfg(feature = "diagnostics")]
fn coverage_report() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_RHI_COVERAGE").is_some_and(|v| v == "1"))
}

#[cfg(test)]
mod tests {
    use super::*;

    const SITE: Site = Site { name: "T", rva: 8, expected: &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13] };

    #[test]
    fn jump_encoding() {
        let j = jump_bytes(0x1122_3344_5566_7788);
        assert_eq!(j, [0x48, 0xB8, 0x88, 0x77, 0x66, 0x55, 0x44, 0x33, 0x22, 0x11, 0xFF, 0xE0]);
    }

    #[test]
    fn patch_checks_bytes_and_writes_jump() {
        let mut img = vec![0u8; 64];
        img[8..21].copy_from_slice(SITE.expected);
        patch_image(&mut img, &SITE, 0xAABB, Kind::Replace).unwrap();
        assert_eq!(&img[8..20], &jump_bytes(0xAABB));
        assert_eq!(img[20], 13); // bytes after the jump stay
        // already patched: the bytes no longer match
        assert!(patch_image(&mut img, &SITE, 0xAABB, Kind::Replace).is_err());
    }

    #[test]
    fn wrong_bytes_and_bounds_are_refused() {
        let mut img = vec![0u8; 64];
        assert!(patch_image(&mut img, &SITE, 1, Kind::Replace).is_err());
        assert!(img.iter().all(|&b| b == 0));
        let mut short = vec![0u8; 12];
        assert!(patch_image(&mut short, &SITE, 1, Kind::Replace).is_err());
        let tiny = Site { name: "S", rva: 0, expected: &[1, 2, 3] };
        assert!(check_bytes(&[1, 2, 3], &tiny).is_err());
    }

    #[test]
    fn switch_values() {
        assert_eq!(Mode::parse(None), Mode::Off);
        assert_eq!(Mode::parse(Some("0")), Mode::Off);
        assert_eq!(Mode::parse(Some("1")), Mode::On);
        assert_eq!(Mode::parse(Some("check")), Mode::Check);
        assert_eq!(Mode::parse(Some("CHECK")), Mode::Check);
        assert_eq!(Mode::parse(Some("yes")), Mode::Off);
    }
}
