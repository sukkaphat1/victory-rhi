//! The three original allocator-header queries already modeled by batch 2.
//! They do not allocate, free, transfer ownership, or change the title ABI.
use super::*;

#[derive(Clone, Copy)]
struct Header {
    cpu: usize,
    offset: usize,
    size: usize,
    mapping: Mapping,
    mapped: bool,
}

impl Header {
    fn read(ptr: usize, mapping: Mapping) -> Option<Self> {
        if ptr == 0 {
            return None;
        }
        let cpu = mapping.inverse(ptr, false);
        let mapped = ptr >= mapping.gpu && ptr < mapping.gpu + mapping.span;
        let end = cpu.checked_add(0x30)?;
        if mapped && end > mapping.cpu + mapping.span {
            return None;
        }
        // The original caller owns a live allocation header at this CPU
        // address. Check arithmetic and the known remap interval, rather
        // than treating arbitrary addresses as valid allocations.
        let (a, size) = (r64(cpu + 0x20), r64(cpu + 0x28));
        let offset = a.checked_sub(size).unwrap_or(0x38);
        Some(Self {
            cpu,
            offset,
            size,
            mapping,
            mapped,
        })
    }

    fn field(self, offset: usize, len: usize) -> Option<usize> {
        let at = self.cpu.checked_add(self.offset)?.checked_add(offset)?;
        let end = at.checked_add(len)?;
        if self.mapped && end > self.mapping.cpu + self.mapping.span {
            return None;
        }
        Some(at)
    }

    // Leave ambiguous output aliases with the original. We do not know
    // its instruction-level read/write ordering for such callers.
    fn output(self, out: usize, len: usize, header_offset: usize, header_len: usize) -> Option<()> {
        if out == 0 {
            return None;
        }
        let end = out.checked_add(len)?;
        let field = self.field(header_offset, header_len)?;
        if (out < self.cpu + 0x30 && self.cpu + 0x20 < end)
            || (out < field + header_len && field < end)
        {
            return None;
        }
        Some(())
    }
}

pub(super) fn test(ptr: usize, mapping: Option<Mapping>) -> Option<u8> {
    let h = Header::read(ptr, mapping?)?;
    Some(u8::from(
        super::super::r32(h.field(0, 4)?) & 0x0108_0000 == 0x0100_0000,
    ))
}

pub(super) fn bits(ptr: usize, out: usize, mapping: Option<Mapping>) -> Option<u8> {
    let h = Header::read(ptr, mapping?)?;
    h.output(out, 1, 0, 4)?;
    let bits = super::super::r32(h.field(0, 4)?);
    // SAFETY: original caller's one-byte output, preflighted before write.
    unsafe { (out as *mut u8).write(((bits >> 18) & 1) as u8) };
    Some(u8::from(bits & (1 << 19) == 0))
}

pub(super) fn info(out: usize, ptr: usize, mapping: Option<Mapping>) -> Option<usize> {
    if ptr == 0 {
        return Some(0);
    }
    let h = Header::read(ptr, mapping?)?;
    if r8(h.field(2, 1)?) & 8 != 0 {
        return Some(0);
    }
    h.output(out, 8, 2, 1)?;
    let rounded = h.size.checked_add(0xff)? & !0xff;
    let result = ptr.checked_add(h.offset)?;
    // The original returns the incoming pointer plus offset, not the
    // translated CPU pointer. Output is unchanged on all failure paths.
    unsafe { (out as *mut usize).write_unaligned(rounded) };
    Some(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn set(mem: &mut [u8], at: usize, n: usize) {
        mem[at..at + 8].copy_from_slice(&n.to_le_bytes());
    }

    #[test]
    fn allocation_queries21_live_header_translation_flags_and_exact_outputs() {
        let mut data = [0xa5u8; 0x100];
        let gpu = 0x20000;
        let mut out = [0x6du8; 10];
        let dst = out.as_mut_ptr() as usize + 1;
        for (a, size, off) in [(0x141, 0x101, 0x40), (0, 0x81, 0x38)] {
            set(&mut data, 0x20, a);
            set(&mut data, 0x28, size);
            for flags in [0x0100_0000u32, 0x0104_0000, 0x0108_0000, 0x0004_0000, 0] {
                data[off..off + 4].copy_from_slice(&flags.to_le_bytes());
                let m = Mapping::new(data.as_ptr() as usize, data.len(), gpu);
                let before = data;
                let (expected_test, expected_bit, expected_result) = match flags {
                    0x0100_0000 => (1, 0, 1),
                    0x0104_0000 => (1, 1, 1),
                    0x0108_0000 => (0, 0, 0),
                    0x0004_0000 => (0, 1, 1),
                    _ => (0, 0, 1),
                };
                assert_eq!(test(gpu, m), Some(expected_test));
                out.fill(0x6d);
                assert_eq!(bits(gpu, dst, m), Some(expected_result));
                assert_eq!(out[1], expected_bit);
                assert_eq!(out[0], 0x6d);
                assert!(out[2..].iter().all(|&b| b == 0x6d));
                out.fill(0x6d);
                if expected_result == 0 {
                    assert_eq!(info(dst, gpu, m), Some(0));
                    assert_eq!(out, [0x6d; 10]);
                } else {
                    assert_eq!(info(dst, gpu, m), Some(gpu + off));
                    assert_eq!(
                        usize::from_le_bytes(out[1..9].try_into().unwrap()),
                        if size == 0x101 { 0x200 } else { 0x100 }
                    );
                    assert_eq!((out[0], out[9]), (0x6d, 0x6d));
                }
                assert_eq!(data, before);
            }
        }
        // A pointer outside the remap keeps its identity.
        let cpu = data.as_ptr() as usize;
        let m = Mapping::new(0, 0, 0);
        assert_eq!(info(dst, cpu, m), Some(cpu + 0x38));
        assert_eq!(info(0, 0, None), Some(0));
    }

    #[test]
    fn allocation_queries21_unknown_ranges_and_outputs_fall_back_without_writes() {
        let mut data = [0xa5u8; 0x100];
        let mut out = [0x7eu8; 8];
        let dst = out.as_mut_ptr() as usize;
        let gpu = 0x30000;
        set(&mut data, 0x20, 0x140);
        set(&mut data, 0x28, 0x100);
        data[0x40..0x44].copy_from_slice(&0x0104_0000u32.to_le_bytes());
        let cpu = data.as_ptr() as usize;
        let narrow = Mapping::new(cpu, 0x30, gpu);
        assert_eq!(test(gpu, narrow), None);
        assert_eq!(bits(gpu, dst, narrow), None);
        assert_eq!(info(dst, gpu, narrow), None);
        let m = Mapping::new(cpu, data.len(), gpu);
        let before = data;
        assert_eq!(bits(gpu, 0, m), None);
        assert_eq!(bits(gpu, cpu + 0x28, m), None);
        assert_eq!(info(cpu + 0x3c, gpu, m), None);
        assert_eq!(info(usize::MAX, gpu, m), None);
        assert_eq!(data, before);
        assert_eq!(test(0, m), None);
        assert_eq!(test(gpu, Mapping::new(usize::MAX, 0x100, gpu)), None);
        assert_eq!(out, [0x7e; 8]);
        // Overflow in rounded size and in derived header extent is not
        // interpreted as valid metadata.
        set(&mut data, 0x20, 0);
        set(&mut data, 0x28, usize::MAX);
        data[0x38..0x3c].fill(0);
        assert_eq!(info(dst, gpu, m), None);
        set(&mut data, 0x20, usize::MAX);
        set(&mut data, 0x28, 0);
        assert_eq!(test(gpu, m), None);
        assert_eq!(out, [0x7e; 8]);
    }
}
