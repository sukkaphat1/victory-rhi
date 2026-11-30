//! Shadow mode: `VICTORY_HOOK_<NAME>=check` for the functions of the first batch (`batch.rs`).
//!
//! The title's own function always runs. A wrapper (our `extern "win64"` function with the same signature) calls it
//! through its trampoline with the device-call log open, then runs ours on the same inputs, which appends what it
//! would call to a second log and returns its result, and compares the two. A mismatch is printed (the first few of
//! each function, with inputs and both logs), then only counted. `VICTORY_HOOK_SHADOW_ALL=1` turns `check` on for the
//! whole batch; a function's own switch (`0`, `check`) still decides for that function when it is set.

use victory_gpu::calllog::{self, Call};
use super::tramp::{self, ShadowSite};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};

/// How many mismatches of each function are printed in full (`VICTORY_SHADOW_LOG=<n>` changes it).
pub const LOGGED: u64 = 8;

/// The image's base, set by the installer; our versions read the title's globals through it.
pub static BASE: AtomicUsize = AtomicUsize::new(0);

pub fn base() -> usize {
    BASE.load(Relaxed)
}

/// Is the title's descriptor flush visible in the call logs (hooked, in either mode)? Then the title's callers'
/// logs hold a `FLUSH` entry per flush, and ours must make one.
pub static FLUSH_VISIBLE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// One shadowed function's counters.
pub struct Stats {
    pub name: &'static str,
    pub installed: std::sync::atomic::AtomicBool,
    pub calls: AtomicU64,
    pub matches: AtomicU64,
    pub mismatches: AtomicU64,
    /// Calls ours cannot judge (a case the model leaves out), not counted as matches.
    pub skipped: AtomicU64,
}

impl Stats {
    pub const fn new(name: &'static str) -> Stats {
        Stats {
            name,
            installed: std::sync::atomic::AtomicBool::new(false),
            calls: AtomicU64::new(0),
            matches: AtomicU64::new(0),
            mismatches: AtomicU64::new(0),
            skipped: AtomicU64::new(0),
        }
    }

    pub fn skip(&self) {
        self.skipped.fetch_add(1, Relaxed);
    }

    /// Counts one comparison; on a difference prints it (the first `LOGGED` times) with `inputs`.
    pub fn verdict(&self, result: Result<(), String>, inputs: impl FnOnce() -> String, extra: impl FnOnce() -> String) {
        match result {
            Ok(()) => {
                self.matches.fetch_add(1, Relaxed);
            }
            Err(why) => {
                let n = self.mismatches.fetch_add(1, Relaxed);
                if n < logged_limit() {
                    eprintln!("VIctory: shadow {} MISMATCH #{}: {why}; inputs {}; {}", self.name, n + 1, inputs(), extra());
                }
            }
        }
    }

    /// Compares two device-call logs.
    pub fn verdict_logs(&self, orig: &[Call], ours: &[Call], inputs: impl FnOnce() -> String) {
        self.verdict(calllog::compare(orig, ours), inputs, || {
            format!("original [{}], ours [{}]", calllog::describe_all(orig), calllog::describe_all(ours))
        });
    }

    /// Compares two values (the function's result, or what it wrote).
    pub fn verdict_values<T: PartialEq + std::fmt::Debug>(&self, orig: &T, ours: &T, inputs: impl FnOnce() -> String) {
        let result = if orig == ours { Ok(()) } else { Err("results differ".to_string()) };
        self.verdict(result, inputs, || format!("original {orig:x?}, ours {ours:x?}"));
    }

    /// `NAME calls/match/mismatch[/skipped]` for the summary line.
    pub fn line(&self) -> String {
        let mut s = format!(
            "{} {} calls, {} match, {} MISMATCH",
            self.name,
            self.calls.load(Relaxed),
            self.matches.load(Relaxed),
            self.mismatches.load(Relaxed)
        );
        let skipped = self.skipped.load(Relaxed);
        if skipped > 0 {
            s.push_str(&format!(", {skipped} skipped"));
        }
        s
    }
}

fn logged_limit() -> u64 {
    static LIMIT: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *LIMIT.get_or_init(|| std::env::var("VICTORY_SHADOW_LOG").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(LOGGED))
}

/// A shadowed function: its site, counters, and the trampoline (the title's original, once installed).
pub struct Shadow {
    pub name: &'static str,
    pub site: ShadowSite,
    pub stats: Stats,
    pub tramp: AtomicUsize,
}

impl Shadow {
    pub const fn new(name: &'static str, site: ShadowSite) -> Shadow {
        Shadow { name, site, stats: Stats::new(name), tramp: AtomicUsize::new(0) }
    }

    /// The title's original function (its address); only meaningful once installed.
    pub fn original(&self) -> usize {
        self.tramp.load(Relaxed)
    }
}

/// Whether `name` is to be shadowed: its own switch says `check`, or says nothing and `VICTORY_HOOK_SHADOW_ALL=1`.
pub fn wanted(name: &str) -> bool {
    let own = std::env::var(format!("VICTORY_HOOK_{name}")).ok();
    wanted_by(own.as_deref(), std::env::var("VICTORY_HOOK_SHADOW_ALL").ok().as_deref())
}

pub fn wanted_by(own: Option<&str>, all: Option<&str>) -> bool {
    match own {
        Some(v) => super::Mode::parse(Some(v)) == super::Mode::Check,
        None => all.map(str::trim) == Some("1"),
    }
}

unsafe extern "system" {
    fn VirtualProtect(addr: *mut u8, size: usize, protect: u32, old: *mut u32) -> i32;
    fn FlushInstructionCache(process: isize, addr: *const u8, size: usize) -> i32;
    fn GetCurrentProcess() -> isize;
}

/// Installs the wrapper over the title's function (after the byte check and the movable check): makes the stub,
/// then writes the jump. Returns why not on failure; the function is then untouched.
pub fn install(base: usize, size: usize, s: &'static Shadow, wrapper: usize) -> Result<(), String> {
    install_wrapper(base, size, s, wrapper, false)
}

/// Install a guarded replacement with an original trampoline for unsupported calls.
pub(super) fn install_replacement(base: usize, size: usize, s: &'static Shadow, wrapper: usize) -> Result<(), String> {
    install_wrapper(base, size, s, wrapper, true)
}

fn install_wrapper(base: usize, size: usize, s: &'static Shadow, wrapper: usize, replacement: bool) -> Result<(), String> {
    let site = &s.site.site;
    let result = (|| {
        let end = site.rva.checked_add(site.expected.len()).filter(|&e| e <= size);
        if end.is_none() {
            return Err(format!("{}: the site at {:#x} lies outside the image", site.name, site.rva));
        }
        let at = base + site.rva;
        // SAFETY: inside the mapped image (checked above); title code has not run yet.
        let actual = unsafe { std::slice::from_raw_parts(at as *const u8, site.expected.len()) };
        // The block comes first: its address is part of the plan. Stub: moved bytes + 14; island: 12.
        let stub_at = tramp::take(base + size, 64).ok_or_else(|| format!("{}: no room for a stub", site.name))?;
        let island_at = tramp::take(base + size, 16).ok_or_else(|| format!("{}: no room for a stub", site.name))?;
        let plan = tramp::plan(&s.site, actual, at, stub_at, island_at, wrapper)?;
        if plan.stub.len() > 64 {
            return Err(format!("{}: the stub is too long", site.name));
        }
        // SAFETY: both places are ours (an executable block of our own), large enough.
        unsafe {
            std::ptr::copy_nonoverlapping(plan.stub.as_ptr(), stub_at as *mut u8, plan.stub.len());
            if let Some(island) = &plan.island {
                std::ptr::copy_nonoverlapping(island.as_ptr(), island_at as *mut u8, island.len());
            }
            FlushInstructionCache(GetCurrentProcess(), stub_at as *const u8, 64);
            FlushInstructionCache(GetCurrentProcess(), island_at as *const u8, 16);
        }
        s.tramp.store(stub_at, Relaxed);
        let mut old = 0u32;
        // SAFETY: made writable for the copy and put back; the range was checked.
        unsafe {
            if VirtualProtect(at as *mut u8, plan.patch.len(), 0x40, &mut old) == 0 {
                return Err(format!("{}: the page could not be made writable", site.name));
            }
            std::ptr::copy_nonoverlapping(plan.patch.as_ptr(), at as *mut u8, plan.patch.len());
            VirtualProtect(at as *mut u8, plan.patch.len(), old, &mut old);
            FlushInstructionCache(GetCurrentProcess(), at as *const u8, plan.patch.len());
        }
        Ok(())
    })();
    match &result {
        Ok(()) => {
            s.stats.installed.store(true, Relaxed);
            if replacement {
                eprintln!("VIctory: guarded replacement {} installed at {:#x}", site.name, site.rva);
            } else {
                calllog::ANY.store(true, Relaxed);
                eprintln!("VIctory: shadow {} installed at {:#x} (the title's function runs, ours is compared)", site.name, site.rva);
            }
        }
        Err(why) => eprintln!("VIctory: {} not installed, the title's code is left alone: {why}",
            if replacement { "replacement" } else { "shadow" }),
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_switches() {
        assert!(!wanted_by(None, None));
        assert!(wanted_by(None, Some("1")));
        assert!(wanted_by(Some("check"), None));
        assert!(wanted_by(Some("CHECK"), Some("0")));
        assert!(!wanted_by(Some("0"), Some("1")), "a function's own switch wins");
        assert!(!wanted_by(Some("1"), Some("1")), "1 is replace, not shadow");
        assert!(!wanted_by(None, Some("0")));
    }

    #[test]
    fn counting_matches_and_mismatches() {
        let s = Stats::new("T");
        s.calls.fetch_add(3, Relaxed);
        s.verdict_values(&5u32, &5u32, String::new);
        s.verdict_values(&5u32, &6u32, || "in".to_string());
        s.skip();
        let a = [Call::new(calllog::CREATE_SRV, [1, 0, 0, 0], 2, Some(&[1]))];
        s.verdict_logs(&a, &a, String::new);
        s.verdict_logs(&a, &[], String::new);
        assert_eq!(s.matches.load(Relaxed), 2);
        assert_eq!(s.mismatches.load(Relaxed), 2);
        assert_eq!(s.line(), "T 3 calls, 2 match, 2 MISMATCH, 1 skipped");
    }
}
