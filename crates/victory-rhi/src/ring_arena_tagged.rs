//! The arena's native aligned reclaim frontier and notification tag.
use std::sync::atomic::Ordering::SeqCst;

pub(crate) const WAITER: u64 = 1 << 32;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Tagged {
    pub(crate) head: u64,
    pub(crate) tag: u64,
}

impl Tagged {
    fn bits(self) -> u128 { u128::from(self.head) | (u128::from(self.tag) << 64) }
    fn from_bits(bits: u128) -> Self {
        Self { head: bits as u64, tag: (bits >> 64) as u64 }
    }
    pub(crate) fn advanced(self, offset: usize, seq: u32) -> Self {
        // Only a successful head advance consumes the parked bit.
        Self { head: (u64::from(seq) << 32) | offset as u64,
            tag: (self.tag & 0xffff_fffe_0000_0000) | u64::from((self.tag as u32).wrapping_add(1)) }
    }
    pub(crate) fn marked(self) -> Self {
        Self { head: self.head,
            tag: (self.tag & 0xffff_ffff_0000_0000) | u64::from((self.tag as u32).wrapping_add(1)) }
    }
    pub(crate) fn relative(self, token: u64) -> i32 {
        ((token >> 32) as u32).wrapping_sub((self.head >> 32) as u32) as i32
    }
    pub(crate) fn parked(self) -> Self {
        Self { head: self.head, tag: self.tag | WAITER }
    }
}

// Callers prove feature availability, alignment, mapping and the native
// arena lifetime before entering this shared protocol.
pub(crate) fn cas(cell: usize, expected: Tagged, desired: Tagged) -> Tagged {
    let old = unsafe { std::arch::x86_64::cmpxchg16b(
        cell as *mut u128, expected.bits(), desired.bits(), SeqCst, SeqCst) };
    Tagged::from_bits(old)
}

pub(crate) fn snapshot(cell: usize) -> Tagged {
    let zero = Tagged { head: 0, tag: 0 };
    cas(cell, zero, zero)
}
