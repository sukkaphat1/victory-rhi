//! The two documented live title format table entrypoints. No format
//! values are duplicated or inferred: both read the original table,
//! preserving its signed-low-byte and one-based index rules.
use super::{
    Mode, batch3, layer_descriptors,
    shadow::{self, Shadow},
};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};

#[derive(Clone, Copy)]
pub(super) enum Kind {
    Size,
    Element,
}
impl Kind {
    fn index(self) -> usize {
        match self {
            Self::Size => 0,
            Self::Element => 1,
        }
    }
    fn table(self) -> usize {
        match self {
            Self::Size => batch3::FORMAT_SIZES,
            Self::Element => batch3::FORMAT_ELEMS,
        }
    }
    fn end(self) -> usize {
        self.table() + 127 * 4
    }
    fn name(self) -> &'static str {
        match self {
            Self::Size => "FORMAT_TABLE",
            Self::Element => "FORMAT_ELEM",
        }
    }
    fn wrapper(self) -> usize {
        match self {
            Self::Size => size as *const () as usize,
            Self::Element => element as *const () as usize,
        }
    }
}
static INSTALLED: [AtomicBool; 2] = [const { AtomicBool::new(false) }; 2];
static HANDLED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

pub(super) fn install(base: usize, bytes: usize, site: &'static Shadow, kind: Kind) {
    if site.name != kind.name()
        || bytes < kind.end()
        || base.checked_add(kind.end()).is_none()
        || layer_descriptors::mode() == Mode::Check
    {
        eprintln!(
            "VIctory: {} replacement skipped: format globals or comparison mode",
            site.name
        );
        return;
    }
    if shadow::install_replacement(base, bytes, site, kind.wrapper()).is_ok() {
        INSTALLED[kind.index()].store(true, Relaxed);
    }
}
#[cfg(feature = "diagnostics")]
pub(super) fn installed(kind: Kind) -> bool {
    INSTALLED[kind.index()].load(Relaxed)
}
#[cfg(feature = "diagnostics")]
pub(super) fn summary() -> Option<String> {
    let lines: Vec<_> = [Kind::Size, Kind::Element]
        .into_iter()
        .filter(|&k| installed(k))
        .map(|k| {
            format!(
                "{} {} handled, 0 original fallback",
                k.name(),
                HANDLED[k.index()].load(Relaxed)
            )
        })
        .collect();
    (!lines.is_empty()).then(|| lines.join("; "))
}

fn lookup(code: u32, kind: Kind) -> u32 {
    // Existing public model: CL only; positive signed byte is 1..127.
    // SAFETY: the checked installer bounded the full 127-dword table
    // within the mapped image. Caller uses the title's live table.
    batch3::format_elem(code as u8, |i| unsafe {
        ((shadow::base() + kind.table() + i * 4) as *const u32).read_unaligned()
    })
}
extern "win64" fn size(code: u32) -> u32 {
    let result = lookup(code, Kind::Size);
    HANDLED[0].fetch_add(1, Relaxed);
    result
}
extern "win64" fn element(code: u32) -> u32 {
    let result = lookup(code, Kind::Element);
    HANDLED[1].fetch_add(1, Relaxed);
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn format_contract24_actual_register_semantics_and_live_tables() {
        const CHILD: &str = "VICTORY_FORMAT_CONTRACT24_CHILD";
        if std::env::var_os(CHILD).is_none() {
            let output = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact","format_lookup::tests::format_contract24_actual_register_semantics_and_live_tables"])
                .env(CHILD,"1").output().unwrap();
            let stdout = String::from_utf8_lossy(&output.stdout);
            assert!(
                output.status.success() && stdout.contains("1 passed"),
                "{}",
                stdout
            );
            return;
        }
        let first = Kind::Size.table();
        let mut mem = vec![0u8; Kind::Element.end() - first];
        shadow::BASE.store(mem.as_ptr() as usize - first, Relaxed);
        let fill = |mem: &mut [u8], k: Kind, seed: u32| {
            for i in 0..127usize {
                let at = k.table() - first + i * 4;
                mem[at..at + 4].copy_from_slice(&(seed + i as u32).to_le_bytes());
            }
        };
        fill(&mut mem, Kind::Size, 0x1000);
        fill(&mut mem, Kind::Element, 0x2000);
        let before = mem.clone();
        for c in 0..=255u32 {
            let expected = if (1..=127).contains(&c) {
                c - 1
            } else {
                u32::MAX
            };
            for high in [0, 0x12345600, 0xffff_ff00] {
                assert_eq!(
                    size(c | high),
                    if expected == u32::MAX {
                        0
                    } else {
                        0x1000 + expected
                    }
                );
                assert_eq!(
                    element(c | high),
                    if expected == u32::MAX {
                        0
                    } else {
                        0x2000 + expected
                    }
                );
            }
        }
        assert_eq!(mem, before);
        // The live title's value, not a copied table or a hardcoded DXGI
        // interpretation, must be observed on the very next call.
        fill(&mut mem, Kind::Size, 0x3000);
        fill(&mut mem, Kind::Element, 0x4000);
        assert_eq!(size(127), 0x307e);
        assert_eq!(element(127), 0x407e);
        assert_eq!(HANDLED[0].load(Relaxed), 769);
        assert_eq!(HANDLED[1].load(Relaxed), 769);
    }
}
