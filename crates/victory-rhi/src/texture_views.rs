//! The documented texture view family: native SRV selection, description
//! copy and the plain CPU-to-GPU address branch. No XG layout or allocator
//! behavior is inferred for the placed-resource branch.
use super::*;
use std::sync::atomic::{AtomicBool, AtomicU64};

struct Count {
    installed: AtomicBool,
    replaced: AtomicU64,
    fallback: AtomicU64,
}
impl Count {
    const fn new() -> Self {
        Self {
            installed: AtomicBool::new(false),
            replaced: AtomicU64::new(0),
            fallback: AtomicU64::new(0),
        }
    }
    fn run<T>(&self, result: Option<T>, original: impl FnOnce() -> T) -> T {
        if let Some(result) = result {
            self.replaced.fetch_add(1, Relaxed);
            result
        } else {
            self.fallback.fetch_add(1, Relaxed);
            original()
        }
    }
}
static COUNTS: [Count; 3] = [const { Count::new() }; 3];

pub(super) fn replacement(s: &Shadow) -> Option<(usize, usize, usize)> {
    Some(match s.name {
        "SRV_DESC_COPY" => (0, copy as *const () as usize, 0),
        "VIEW_GPU_ADDRESS" => (1, address as *const () as usize, GPU_REMAP_GPU_BASE + 8),
        "TEXTURE_SRV" => (2, chooser as *const () as usize, SRV_LIMIT + 2),
        _ => return None,
    })
}
pub(super) fn mark(i: usize) {
    COUNTS[i].installed.store(true, Relaxed);
}
#[cfg(feature = "diagnostics")]
pub(super) fn installed(i: usize) -> bool {
    COUNTS[i].installed.load(Relaxed)
}
#[cfg(feature = "diagnostics")]
pub(super) fn summary() -> Option<String> {
    let parts: Vec<_> = all()
        .iter()
        .filter_map(|(s, _)| {
            let (i, _, _) = replacement(s)?;
            installed(i).then(|| {
                format!(
                    "{} {} handled, {} original fallback",
                    s.name,
                    COUNTS[i].replaced.load(Relaxed),
                    COUNTS[i].fallback.load(Relaxed)
                )
            })
        })
        .collect();
    (!parts.is_empty()).then(|| parts.join("; "))
}

// All pointers here are caller-owned live objects/description ranges,
// exactly as in the original ABI. Arithmetic checks are not a claim to
// validate arbitrary pointers.
fn extent(ptr: usize, n: usize) -> Option<()> {
    (ptr != 0 && ptr.checked_add(n).is_some()).then_some(())
}

fn copy_description(dst: usize, src: usize) -> Option<()> {
    extent(src, 12)?;
    extent(dst, 12)?;
    let dim = r32(src + 4);
    let union = copy_union_len(dim);
    let n = union.map_or(12, |len| 16 + len);
    let ranges = [(0, 12), (16, union.unwrap_or(0))];
    extent(src, n)?;
    extent(dst, n)?;
    if src != dst && src.abs_diff(dst) < n {
        return None;
    }
    // Snapshot only the defined ranges. Padding (including the 4 bytes
    // before the union) is not read or written. Self-copy remains a write.
    let mut snapshot = [0u8; 40];
    for &(at, len) in &ranges {
        if len == 0 {
            continue;
        }
        // SAFETY: checked live source extent and stack destination.
        unsafe {
            std::ptr::copy_nonoverlapping(
                (src + at) as *const u8,
                snapshot.as_mut_ptr().add(at),
                len,
            )
        };
    }
    for (at, len) in ranges {
        if len == 0 {
            continue;
        }
        // SAFETY: the live destination and private stack snapshot.
        unsafe {
            std::ptr::copy_nonoverlapping(snapshot.as_ptr().add(at), (dst + at) as *mut u8, len)
        };
    }
    Some(())
}
extern "win64" fn copy(dst: usize, src: usize) {
    COUNTS[0].run(copy_description(dst, src), || {
        let original: extern "win64" fn(usize, usize) =
            unsafe { std::mem::transmute(COPY.original()) };
        original(dst, src)
    });
}

fn view_address(tex: usize, cpu: usize, len: usize, gpu: usize) -> Option<usize> {
    extent(tex, 0x28)?;
    if r64(tex + 0x20) != 0 {
        return None;
    }
    cpu.checked_add(len)?;
    gpu.checked_add(len)?;
    if len != 0 && (cpu == 0 || gpu == 0) {
        return None;
    }
    Some(remap(r64(tex + 0x18), cpu, len, gpu))
}
extern "win64" fn address(tex: usize) -> usize {
    let b = base();
    COUNTS[1].run(
        view_address(
            tex,
            r64(b + GPU_REMAP_CPU_BASE),
            r64(b + GPU_REMAP_SIZE),
            r64(b + GPU_REMAP_GPU_BASE),
        ),
        || {
            let original: extern "win64" fn(usize) -> usize =
                unsafe { std::mem::transmute(GPU_ADDRESS.original()) };
            original(tex)
        },
    )
}

#[repr(align(8))]
struct SrvDescription([u8; 40]);

fn create_choice(
    obj: usize,
    mip: u32,
    mode: u32,
    limit: u16,
    create: impl FnOnce(usize, &[u8; 40], usize) -> bool,
) -> Option<()> {
    extent(obj, 0x20)?;
    let tex = r64(obj + 8);
    extent(tex, 0x46)?;
    let handle = r64(obj + 0x18);
    extent(handle, 32)?;
    let resource = r64(tex + 0x20);
    let t = read_texture(tex);
    // Restrict replacement to the existing model's established native
    // resource shapes and valid mip inputs. XG's placed layout is missing.
    if resource == 0
        || t.sampler_limit_id == 0
        || t.sampler_limit_id.wrapping_sub(1) >= limit
        || t.levels == 0
        || t.array == 0
        || t.dim_code > 3
        || (mip != 0xf && mip >= u32::from(t.levels))
    {
        return None;
    }
    let (desc, _, _, _, _) = texture_srv_fields(&t, mip, mode);
    let desc = SrvDescription(desc);
    create(resource, &desc.0, handle).then_some(())
}
pub(super) extern "win64" fn chooser(obj: usize, mip: u32, mode: u32) {
    let limit = r16(base() + SRV_LIMIT);
    COUNTS[2].run(
        create_choice(
            obj,
            mip,
            mode,
            limit,
            super::super::layer_descriptors::try_create_texture_srv,
        ),
        || {
            let original: extern "win64" fn(usize, u32, u32) =
                unsafe { std::mem::transmute(CHOOSER.original()) };
            original(obj, mip, mode)
        },
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    static ORIGINAL: [AtomicUsize; 3] = [const { AtomicUsize::new(0) }; 3];
    extern "win64" fn original_copy(_: usize, _: usize) {
        ORIGINAL[0].fetch_add(1, Relaxed);
    }
    extern "win64" fn original_address(_: usize) -> usize {
        ORIGINAL[1].fetch_add(1, Relaxed);
        0xbad
    }
    extern "win64" fn original_chooser(_: usize, _: u32, _: u32) {
        ORIGINAL[2].fetch_add(1, Relaxed);
    }
    extern "win64" fn device_srv(_: usize, resource: usize, desc: usize, handle: usize) {
        // SAFETY: the production wrapper hands over its live stack description.
        let d = unsafe { std::slice::from_raw_parts(desc as *const u8, 40) };
        calllog::push(Call::new(
            calllog::CREATE_SRV,
            [resource as u64, 0, 0, 0],
            handle as u64,
            Some(d),
        ));
    }

    #[test]
    fn texture_view23_actual_entrypoints_preserve_device_then_flush() {
        const CHILD: &str = "VICTORY_TEXTURE_VIEW23_CHILD";
        if std::env::var_os(CHILD).is_none() {
            let name = "batch::texture_views::tests::texture_view23_actual_entrypoints_preserve_device_then_flush";
            let result = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", name, "--nocapture"])
                .env(CHILD, "1")
                .output()
                .unwrap();
            let stdout = String::from_utf8_lossy(&result.stdout);
            assert!(
                result.status.success() && stdout.contains("1 passed"),
                "{} {}",
                stdout,
                String::from_utf8_lossy(&result.stderr)
            );
            return;
        }
        const INCREMENT: usize = 0x75E7000;
        const DEVICE: usize = 0x8759D00;
        let mut globals = vec![0u8; SRV_LIMIT + 2 - INCREMENT];
        let b = globals.as_ptr() as usize - INCREMENT;
        globals[..4].copy_from_slice(&32u32.to_le_bytes());
        let mut table = [0usize; 19];
        table[18] = device_srv as *const () as usize;
        let mut device = [table.as_ptr() as usize, 0, 0, 1];
        put64(&mut globals, DEVICE - INCREMENT, device.as_ptr() as usize);
        for (off, value) in [
            (GPU_REMAP_CPU_BASE, 0x1000),
            (GPU_REMAP_SIZE, 0x100),
            (GPU_REMAP_GPU_BASE, 0x9000),
        ] {
            put64(&mut globals, off - INCREMENT, value);
        }
        globals[SRV_LIMIT - INCREMENT..SRV_LIMIT - INCREMENT + 2]
            .copy_from_slice(&5u16.to_le_bytes());
        shadow::BASE.store(b, Relaxed);
        super::super::super::layer_descriptors::texture_view23_fixture_base(b);
        calllog::ANY.store(true, Relaxed);
        COPY.tramp
            .store(original_copy as *const () as usize, Relaxed);
        GPU_ADDRESS
            .tramp
            .store(original_address as *const () as usize, Relaxed);
        CHOOSER
            .tramp
            .store(original_chooser as *const () as usize, Relaxed);
        let mut tex = [0u8; 0x46];
        let mut obj = [0u8; 0x20];
        put64(&mut obj, 8, tex.as_ptr() as usize);
        put64(&mut obj, 0x18, 0x4000);
        put64(&mut tex, 0x18, 0x1010);
        assert_eq!(address(tex.as_ptr() as usize), 0x9010);
        put64(&mut tex, 0x20, 0x1234);
        assert_eq!(address(tex.as_ptr() as usize), 0xbad);
        tex[0x12] = 1;
        tex[0x3c] = 1;
        tex[0x3e] = 1;
        tex[0x3f] = 0x1c;
        tex[0x42] = 4;
        put64(&mut obj, 8, tex.as_ptr() as usize);
        let (_, log) = calllog::scope(|| chooser(obj.as_ptr() as usize, 1, 2));
        assert_eq!(log.len(), 2);
        assert_eq!((log[0].slot, log[0].handle), (calllog::CREATE_SRV, 0x4000));
        assert_eq!(log[0].args[0], 0x1234);
        let mut expected = [0u8; 40];
        for (at, val) in [(0, 0x1c), (4, 4), (8, 0x1688), (16, 1), (20, 3)] {
            put(&mut expected, at, val);
        }
        assert_eq!(log[0].desc.as_deref(), Some(expected.as_slice()));
        assert_eq!((log[1].slot, log[1].handle), (calllog::FLUSH, 0x4000));
        // Unsupported placed path uses the original and makes no device call.
        tex[0x12] = 8;
        put64(&mut obj, 8, tex.as_ptr() as usize);
        assert!(
            calllog::scope(|| chooser(obj.as_ptr() as usize, 1, 2))
                .1
                .is_empty()
        );
        tex[0x12] = 1;
        put64(&mut obj, 8, tex.as_ptr() as usize);
        // All failures below occur before calling the device.
        unsafe { device.as_mut_ptr().add(3).write_volatile(0) };
        assert!(
            calllog::scope(|| chooser(obj.as_ptr() as usize, 1, 2))
                .1
                .is_empty()
        );
        unsafe { device.as_mut_ptr().add(3).write_volatile(1) };
        unsafe { table.as_mut_ptr().add(18).write_volatile(0) };
        assert!(
            calllog::scope(|| chooser(obj.as_ptr() as usize, 1, 2))
                .1
                .is_empty()
        );
        unsafe {
            table
                .as_mut_ptr()
                .add(18)
                .write_volatile(device_srv as *const () as usize)
        };
        unsafe { globals.as_mut_ptr().cast::<u32>().write_unaligned(16) };
        assert!(
            calllog::scope(|| chooser(obj.as_ptr() as usize, 1, 2))
                .1
                .is_empty()
        );
        let mut source = [0x61u8; 40];
        source[4..8].copy_from_slice(&4u32.to_le_bytes());
        let mut dest = [0u8; 40];
        copy(dest.as_mut_ptr() as usize, source.as_ptr() as usize);
        assert_eq!(&dest[..12], &source[..12]);
        assert_eq!(&dest[16..32], &source[16..32]);
        copy(source.as_mut_ptr() as usize + 1, source.as_ptr() as usize);
        for i in 0..3 {
            let expected = if i == 2 { 4 } else { 1 };
            assert_eq!(ORIGINAL[i].load(Relaxed), expected);
            assert_eq!(COUNTS[i].replaced.load(Relaxed), 1);
            assert_eq!(COUNTS[i].fallback.load(Relaxed), expected as u64);
        }
    }
    fn put64(buf: &mut [u8], offset: usize, value: usize) {
        buf[offset..offset + 8].copy_from_slice(&value.to_le_bytes());
    }
    #[test]
    fn texture_view23_description_copy_exact_bytes_and_overlap() {
        let lens = [0, 24, 12, 20, 16, 24, 4, 8, 12, 12, 20, 0];
        for (dim, len) in lens.into_iter().enumerate() {
            let mut src: [u8; 40] = std::array::from_fn(|i| i as u8);
            src[4..8].copy_from_slice(&(dim as u32).to_le_bytes());
            let mut dst = [0x9au8; 44];
            let mut expected = dst;
            expected[1..13].copy_from_slice(&src[..12]);
            expected[17..17 + len].copy_from_slice(&src[16..16 + len]);
            assert_eq!(
                copy_description(dst.as_mut_ptr() as usize + 1, src.as_ptr() as usize),
                Some(())
            );
            assert_eq!(dst, expected);
            let p = src.as_mut_ptr() as usize;
            let before = src;
            assert_eq!(copy_description(p + 1, p), None);
            assert_eq!(src, before);
            assert_eq!(copy_description(p, p), Some(()));
            assert_eq!(src, before);
        }
        assert_eq!(copy_description(usize::MAX, 0), None);
    }
    #[test]
    fn texture_view23_address_only_null_resource_and_valid_interval() {
        let mut tex = [0u8; 0x28];
        for (ptr, expected) in [
            (0xfff, 0xfff),
            (0x1000, 0x9000),
            (0x10ff, 0x90ff),
            (0x1100, 0x1100),
        ] {
            put64(&mut tex, 0x18, ptr);
            assert_eq!(
                view_address(tex.as_ptr() as usize, 0x1000, 0x100, 0x9000),
                Some(expected)
            );
        }
        assert_eq!(
            view_address(tex.as_ptr() as usize, usize::MAX, 1, 0x9000),
            None
        );
        assert_eq!(
            view_address(tex.as_ptr() as usize, 0x1000, 1, usize::MAX),
            None
        );
        put64(&mut tex, 0x20, 1);
        assert_eq!(
            view_address(tex.as_ptr() as usize, 0x1000, 0x100, 0x9000),
            None
        );
    }
    #[test]
    fn texture_view23_chooser_exact_native_desc_and_fallback() {
        let mut tex = [0u8; 0x46];
        let mut obj = [0u8; 0x20];
        put64(&mut obj, 8, tex.as_ptr() as usize);
        put64(&mut obj, 0x18, 0x4000);
        put64(&mut tex, 0x20, 0x1234);
        tex[0x12] = 1;
        tex[0x3c] = 1;
        tex[0x3e] = 1;
        tex[0x3f] = 0x1c;
        tex[0x42] = 10;
        for (dim, arr, flags, expected_dim, expected_count) in [
            (1, 1, 0, 4, 0),
            (1, 6, 0, 5, 6),
            (2, 6, 0, 9, 0),
            (3, 4, 0, 8, 0),
            (3, 4, 0x80, 5, 1),
        ] {
            tex[0x3e] = dim;
            tex[0x3c] = arr;
            tex[0x45] = flags;
            put64(&mut obj, 8, tex.as_ptr() as usize);
            let mut calls = 0;
            assert_eq!(
                create_choice(obj.as_ptr() as usize, 0xf, 2, 5, |resource, d, handle| {
                    calls += 1;
                    assert_eq!((resource, handle), (0x1234, 0x4000));
                    let mut expected = [0u8; 40];
                    for (at, v) in [
                        (0, 0x1c),
                        (4, expected_dim),
                        (8, 0x1688),
                        (16, 9),
                        (20, 1),
                        (28, expected_count),
                    ] {
                        put(&mut expected, at, v);
                    }
                    assert_eq!(*d, expected);
                    true
                }),
                Some(())
            );
            assert_eq!(calls, 1);
        }
        // Missing placement/mip/shape/device contract, no device call.
        let fail = |_, _: &[u8; 40], _| panic!("unsupported call reached device");
        assert_eq!(create_choice(obj.as_ptr() as usize, 0, 2, 0, fail), None);
        assert_eq!(create_choice(obj.as_ptr() as usize, 10, 2, 5, fail), None);
        assert_eq!(create_choice(0, 0, 2, 5, fail), None);
        assert_eq!(
            create_choice(obj.as_ptr() as usize, 0, 2, 5, |_, _, _| false),
            None
        );
        put64(&mut tex, 0x20, 0);
        put64(&mut obj, 8, tex.as_ptr() as usize);
        assert_eq!(create_choice(obj.as_ptr() as usize, 0, 2, 5, fail), None);
    }
}
