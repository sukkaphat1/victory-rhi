//! Supported original context address/table setters and inverse address conversions.
//! Keep the title's context, descriptor handles, dirty flags, and ownership.
//! Unknown mappings and virtual-object remaps stay with the original.
use super::{
    HEAP_DELTA, REMAP_GPU, RingReplacement, Shadow, gp, gpu_to_cpu, r8, r64, remap, remap_globals,
};
use std::sync::atomic::Ordering::Relaxed;

const COUNT: usize = 6;
static STATS: [RingReplacement; COUNT] = [const { RingReplacement::new() }; COUNT];

pub(super) fn replacement(s: &Shadow) -> Option<(usize, usize, usize)> {
    let (i, target, end) = match s.name {
        "ROOT_TABLE_A" => (0, root_a as *const () as usize, HEAP_DELTA + 8),
        "ROOT_TABLE_B" => (1, root_b as *const () as usize, HEAP_DELTA + 8),
        "ADDR_SET_DAC0" => (2, addr_dac0 as *const () as usize, REMAP_GPU + 8),
        "ADDR_SET_DA40" => (3, addr_da40 as *const () as usize, REMAP_GPU + 8),
        "GPU_TO_CPU" => (4, inverse_once as *const () as usize, REMAP_GPU + 8),
        "GPU_TO_CPU_TWICE" => (5, inverse_twice as *const () as usize, REMAP_GPU + 8),
        _ => return None,
    };
    Some((i, target, end))
}

pub(super) fn installed(i: usize) -> bool {
    STATS[i].installed.load(Relaxed)
}

pub(super) fn mark_installed(i: usize) {
    STATS[i].installed.store(true, Relaxed);
}

#[cfg(feature = "diagnostics")]
pub(super) fn summary() -> Option<String> {
    let parts: Vec<_> = super::all()
        .iter()
        .filter_map(|(site, _)| {
            let (i, _, _) = replacement(site)?;
            let s = &STATS[i];
            installed(i).then(|| {
                format!(
                    "{} {} handled, {} original fallback",
                    site.name,
                    s.handled.load(Relaxed),
                    s.fallback.load(Relaxed)
                )
            })
        })
        .collect();
    (!parts.is_empty()).then(|| parts.join("; "))
}

/// The original's CPU/GPU remap is one published interval. Validate both ends,
/// but do not invent a new translation for addresses outside that interval.
#[derive(Clone, Copy)]
struct Mapping {
    cpu: usize,
    gpu: usize,
    span: usize,
}

impl Mapping {
    fn new(cpu: usize, span: usize, gpu: usize) -> Option<Self> {
        cpu.checked_add(span)?;
        gpu.checked_add(span)?;
        if span != 0 && (cpu == 0 || gpu == 0) {
            return None;
        }
        Some(Self { cpu, gpu, span })
    }

    fn live() -> Option<Self> {
        let (cpu, span, gpu) = remap_globals();
        Self::new(cpu, span, gpu)
    }

    /// A range crossing either side of the remap must keep the original path.
    /// Only the original's base-address translation is performed.
    fn forward(self, ptr: usize, size: u32) -> Option<usize> {
        let end = ptr.checked_add(size as usize)?;
        let cpu_end = self.cpu + self.span;
        if self.span != 0 && ptr < cpu_end && end > self.cpu && (ptr < self.cpu || end > cpu_end) {
            return None;
        }
        let mapped = remap(ptr, self.cpu, self.span, self.gpu);
        mapped.checked_add(size as usize)?;
        Some(mapped)
    }

    fn inverse(self, ptr: usize, twice: bool) -> usize {
        let p = gpu_to_cpu(ptr, self.cpu, self.span, self.gpu);
        if twice {
            gpu_to_cpu(p, self.cpu, self.span, self.gpu)
        } else {
            p
        }
    }
}

/// As in the original, ctx and non-null view are live caller-owned objects.
/// No resource lifetime is transferred by these setters. The root table is
/// four entries (map 11.3); unknown slot values use the original.
fn set_root(ctx: usize, slot: u32, view: usize, table: usize, delta: usize) -> Option<()> {
    let slot = (slot & 0xff) as usize;
    if ctx == 0 || slot >= 4 {
        return None;
    }
    let dest = ctx.checked_add(table)?.checked_add(slot * 8)?;
    dest.checked_add(8)?;
    let dirty = ctx.checked_add(0x20)?;
    dirty.checked_add(8)?;
    let value = if view == 0 {
        0
    } else {
        let at = view.checked_add(0x10)?;
        at.checked_add(8)?;
        let handle = r64(at);
        if handle == 0 {
            return None;
        }
        // GPU minus CPU may be negative in unsigned representation.
        let value = delta.wrapping_add(handle);
        if value == 0 {
            return None;
        }
        value
    };
    let mask = r64(dirty) | (0x1011usize << slot);
    // SAFETY: documented original context fields, all arithmetic preflighted.
    unsafe {
        (dest as *mut usize).write_unaligned(value);
        (dirty as *mut usize).write_unaligned(mask);
    }
    Some(())
}

fn set_address(
    ctx: usize,
    ptr: usize,
    size: u32,
    da40: bool,
    mapping: Option<Mapping>,
) -> Option<()> {
    if ctx == 0 {
        return None;
    }
    let address = mapping?.forward(ptr, size)?;
    let (address_off, size_off, dirty_off) = if da40 {
        (0xDA40, 0xDA60, 0x24)
    } else {
        (0xDAC0, 0xDAE0, 0x1252C)
    };
    let at = ctx.checked_add(address_off)?;
    let count = ctx.checked_add(size_off)?;
    let dirty = ctx.checked_add(dirty_off)?;
    at.checked_add(8)?;
    count.checked_add(8)?;
    dirty.checked_add(1)?;
    let clear = if da40 {
        let clear = ctx.checked_add(0x47A00)?;
        clear.checked_add(8)?;
        Some(clear)
    } else {
        None
    };
    let flags = r8(dirty) | 0x10;
    // SAFETY: the same live context fields and order as the original.
    unsafe {
        if let Some(clear) = clear {
            (clear as *mut u64).write_unaligned(0);
        }
        (at as *mut usize).write_unaligned(address);
        (count as *mut u64).write_unaligned(u64::from(size));
        (dirty as *mut u8).write(flags);
    }
    Some(())
}

fn run<T>(s: &RingReplacement, replacement: Option<T>, original: impl FnOnce() -> T) -> T {
    match replacement {
        Some(v) => {
            s.handled.fetch_add(1, Relaxed);
            v
        }
        None => {
            s.fallback.fetch_add(1, Relaxed);
            original()
        }
    }
}

fn root_call(i: usize, site: &Shadow, ctx: usize, slot: u32, view: usize, table: usize) {
    run(
        &STATS[i],
        set_root(ctx, slot, view, table, r64(gp(HEAP_DELTA))),
        || {
            // SAFETY: this is the original function's checked trampoline.
            let original: extern "win64" fn(usize, u32, usize) =
                unsafe { std::mem::transmute(site.original()) };
            original(ctx, slot, view)
        },
    );
}

extern "win64" fn root_a(ctx: usize, slot: u32, view: usize) {
    root_call(0, &super::ROOT_TABLE_A, ctx, slot, view, 0x32160);
}

extern "win64" fn root_b(ctx: usize, slot: u32, view: usize) {
    root_call(1, &super::ROOT_TABLE_B, ctx, slot, view, 0x31CE0);
}

fn address_call(i: usize, site: &Shadow, ctx: usize, ptr: usize, size: u32, da40: bool) {
    run(
        &STATS[i],
        set_address(ctx, ptr, size, da40, Mapping::live()),
        || {
            // SAFETY: this is the original function's checked trampoline.
            let original: extern "win64" fn(usize, usize, u32) =
                unsafe { std::mem::transmute(site.original()) };
            original(ctx, ptr, size)
        },
    );
}

extern "win64" fn addr_dac0(ctx: usize, ptr: usize, size: u32) {
    address_call(2, &super::ADDR_SET_DAC0, ctx, ptr, size, false);
}

extern "win64" fn addr_da40(ctx: usize, ptr: usize, size: u32) {
    address_call(3, &super::ADDR_SET_DA40, ctx, ptr, size, true);
}

fn inverse_result(ptr: usize, obj: usize, twice: bool, mapping: Option<Mapping>) -> Option<usize> {
    // Non-null object invokes a virtual method whose contract is not known.
    if obj != 0 {
        return None;
    }
    Some(mapping?.inverse(ptr, twice))
}

fn inverse_call(i: usize, site: &Shadow, ptr: usize, obj: usize, twice: bool) -> usize {
    run(
        &STATS[i],
        inverse_result(ptr, obj, twice, Mapping::live()),
        || {
            // SAFETY: this is the original function's checked trampoline.
            let original: extern "win64" fn(usize, usize) -> usize =
                unsafe { std::mem::transmute(site.original()) };
            original(ptr, obj)
        },
    )
}

extern "win64" fn inverse_once(ptr: usize, obj: usize) -> usize {
    inverse_call(4, &super::GPU_TO_CPU, ptr, obj, false)
}

extern "win64" fn inverse_twice(ptr: usize, obj: usize) -> usize {
    inverse_call(5, &super::GPU_TO_CPU_TWICE, ptr, obj, true)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn put(mem: &mut [u8], off: usize, value: usize) {
        mem[off..off + 8].copy_from_slice(&value.to_le_bytes());
    }

    #[test]
    fn state_address18_root_tables_preserve_exact_context_and_dirty_bits() {
        let stats = RingReplacement::new();
        let mut view = [0u8; 0x18];
        put(&mut view, 0x10, 0x9000);
        for table in [0x32160, 0x31CE0] {
            for slot in 0..4u32 {
                for handle in [0, view.as_ptr() as usize] {
                    let mut mem = vec![0x5a; 0x48000];
                    let mut expected = mem.clone();
                    let delta = 0x7000usize.wrapping_sub(0x9000);
                    put(
                        &mut expected,
                        table + slot as usize * 8,
                        if handle == 0 { 0 } else { 0x7000 },
                    );
                    put(
                        &mut expected,
                        0x20,
                        0x5a5a5a5a5a5a5a5ausize | (0x1011 << slot),
                    );
                    let ctx = mem.as_mut_ptr() as usize;
                    run(
                        &stats,
                        set_root(ctx, slot | 0x100, handle, table, delta),
                        || panic!("supported root called original"),
                    );
                    assert_eq!(mem, expected);
                }
            }
        }
        assert_eq!(stats.handled.load(Relaxed), 16);
        assert_eq!(stats.fallback.load(Relaxed), 0);
    }

    #[test]
    fn state_address18_address_setters_preserve_exact_writes() {
        let stats = RingReplacement::new();
        let mapping = Mapping::new(0x10000, 0x1000, 0x20000);
        for da40 in [false, true] {
            for (ptr, size, expected_address) in [
                (0x10010, 12, 0x20010),
                (0x11000, 64, 0x11000),
                (0, 0, 0),
                (0x10ff0, 16, 0x20ff0),
            ] {
                let mut mem = vec![0x49; 0x48000];
                let mut expected = mem.clone();
                let (a, n, f) = if da40 {
                    (0xda40, 0xda60, 0x24)
                } else {
                    (0xdac0, 0xdae0, 0x1252c)
                };
                if da40 {
                    put(&mut expected, 0x47a00, 0);
                }
                put(&mut expected, a, expected_address);
                put(&mut expected, n, size as usize);
                expected[f] |= 0x10;
                let ctx = mem.as_mut_ptr() as usize;
                run(
                    &stats,
                    set_address(ctx, ptr, size, da40, mapping),
                    || panic!("supported address called original"),
                );
                assert_eq!(mem, expected);
            }
        }
        assert_eq!(stats.handled.load(Relaxed), 8);
    }

    #[test]
    fn state_address18_inverse_preserves_half_open_and_double_remap() {
        let stats = RingReplacement::new();
        // Deliberately overlapping regions: the second remap is observable.
        let m = Mapping::new(0x1000, 0x1000, 0x1800);
        for (p, once, twice) in [
            (0x17ff, 0x17ff, 0x17ff),
            (0x1800, 0x1000, 0x1000),
            (0x2000, 0x1800, 0x1000),
            (0x27ff, 0x1fff, 0x17ff),
            (0x2800, 0x2800, 0x2800),
        ] {
            assert_eq!(
                run(&stats, inverse_result(p, 0, false, m), || panic!()),
                once
            );
            assert_eq!(
                run(&stats, inverse_result(p, 0, true, m), || panic!()),
                twice
            );
        }
        assert_eq!(stats.handled.load(Relaxed), 10);
    }

    #[test]
    fn state_address18_unknown_cases_leave_context_unchanged_and_fall_back_once() {
        let stats = RingReplacement::new();
        let mut mem = vec![0x66; 0x48000];
        let before = mem.clone();
        let ctx = mem.as_mut_ptr() as usize;
        let mut calls = 0;
        let mut original = || {
            calls += 1;
        };
        let mapping = Mapping::new(0x10000, 0x1000, 0x20000);
        run(&stats, set_root(ctx, 4, 0, 0x32160, 0), &mut original);
        run(
            &stats,
            set_root(usize::MAX, 0, 0, 0x31ce0, 0),
            &mut original,
        );
        run(
            &stats,
            set_address(ctx, 0xfff0, 32, false, mapping),
            &mut original,
        );
        run(
            &stats,
            set_address(ctx, 0x10ff0, 32, true, mapping),
            &mut original,
        );
        run(
            &stats,
            set_address(ctx, usize::MAX - 4, 8, false, mapping),
            &mut original,
        );
        run(
            &stats,
            set_address(ctx, 0x10000, 4, true, Mapping::new(usize::MAX, 16, 0x20000)),
            &mut original,
        );
        run(
            &stats,
            set_address(ctx, 0x10000, 4, true, Mapping::new(0x10000, 16, 0)),
            &mut original,
        );
        assert_eq!(
            run(&stats, inverse_result(0x20000, 1, false, mapping), || {
                calls += 1;
                0x1234
            }),
            0x1234
        );
        assert_eq!(calls, 8);
        assert_eq!(mem, before);
        assert_eq!(stats.handled.load(Relaxed), 0);
        assert_eq!(stats.fallback.load(Relaxed), 8);
    }
}
