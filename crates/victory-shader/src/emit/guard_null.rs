//! Shared immutable descriptor namespace for opt-in guarded direct heaps.
//! Only the actual annotations emitted by the translator are admitted.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GuardNull {
    pub kind: u8,
    pub uav: bool,
    pub component: u16,
    pub stride: u32,
}

const FLOAT: u16 = 0x409;
const UINT: u16 = 0x105;
const UINT64: u16 = 0x107;
const SRV_KINDS: [u8; 7] = [1, 2, 4, 5, 6, 7, 10];
const UAV_KINDS: [u8; 6] = [1, 2, 4, 6, 7, 10];
const INTEGER_KINDS: [u8; 5] = [1, 2, 4, 6, 7];
const FIXED: u32 = 26;
const STRIDES: u32 = 512;
pub const GUARD_NULL_COUNT: u32 = FIXED + 2 * STRIDES;

/// The last physical primary slot remains the old generic null and is
/// the intermediate invalid-index sentinel. The bank occupies padding
/// immediately before it, not title or renderer dynamic allocations.
pub fn guard_null_bank_start(null: u32) -> Option<u32> {
    null.checked_sub(GUARD_NULL_COUNT).filter(|&start| start != 0)
}

pub fn guard_null_spec(index: u32) -> Option<GuardNull> {
    let typed = |kind, uav, component| GuardNull { kind, uav, component, stride: 0 };
    Some(match index {
        0 => typed(13, false, 0),
        1 => typed(11, false, 0),
        2 => typed(11, true, 0),
        3..=9 => typed(SRV_KINDS[(index - 3) as usize], false, FLOAT),
        10..=15 => typed(UAV_KINDS[(index - 10) as usize], true, FLOAT),
        16..=20 => typed(INTEGER_KINDS[(index - 16) as usize], true, UINT),
        21..=25 => typed(INTEGER_KINDS[(index - 21) as usize], true, UINT64),
        FIXED..GUARD_NULL_COUNT => {
            let n = index - FIXED;
            GuardNull { kind: 12, uav: n >= STRIDES, component: 0,
                stride: (n % STRIDES + 1) * 4 }
        }
        _ => return None,
    })
}

pub fn guard_null_slot(null: u32, props: (u32, u32)) -> Option<u32> {
    let start = guard_null_bank_start(null)?;
    // ROV/coherent are shader access qualifiers, not descriptor kinds.
    if props.0 & !0x70ff != 0 || (props.0 & 0x6000 != 0 && props.0 & 0x1000 == 0) {
        return None;
    }
    let kind = (props.0 & 0xff) as u8;
    let uav = props.0 & 0x1000 != 0;
    let ordinal = match (kind, uav, props.1) {
        (13, false, 0x1_0000) => 0,
        (11, false, 0) => 1,
        (11, true, 0) => 2,
        (12, _, stride) if stride >= 4 && stride <= 2048 && stride.is_multiple_of(4) =>
            FIXED + u32::from(uav) * STRIDES + stride / 4 - 1,
        (_, false, 0x409) => 3 + SRV_KINDS.iter().position(|&k| k == kind)? as u32,
        (_, true, 0x409) => 10 + UAV_KINDS.iter().position(|&k| k == kind)? as u32,
        (_, true, 0x105) => 16 + INTEGER_KINDS.iter().position(|&k| k == kind)? as u32,
        (_, true, 0x107) => 21 + INTEGER_KINDS.iter().position(|&k| k == kind)? as u32,
        _ => return None,
    };
    start.checked_add(ordinal)
}

#[test]
fn cpu_b198_guarded_null_bank_is_exact_for_every_supported_annotation() {
    let null = 999_999;
    let start = guard_null_bank_start(null).unwrap();
    for i in 0..GUARD_NULL_COUNT {
        let spec = guard_null_spec(i).unwrap();
        let kind = u32::from(spec.kind) | if spec.uav { 0x1000 } else { 0 };
        let component = match spec.kind {
            12 => spec.stride,
            13 => 0x1_0000,
            _ => u32::from(spec.component),
        };
        assert_eq!(guard_null_slot(null, (kind, component)), Some(start + i));
        if spec.uav {
            assert_eq!(guard_null_slot(null, (kind | 0x6000, component)), Some(start + i));
        }
    }
    assert_eq!(start + GUARD_NULL_COUNT, null);
    assert!(guard_null_spec(GUARD_NULL_COUNT).is_none());
    for props in [(14, 0), (12, 0), (12, 2049), (0x1005, 0x409), (2, 0x107), (0x400b, 0)] {
        assert_eq!(guard_null_slot(null, props), None);
    }
    assert!(guard_null_bank_start(GUARD_NULL_COUNT).is_none());
}
