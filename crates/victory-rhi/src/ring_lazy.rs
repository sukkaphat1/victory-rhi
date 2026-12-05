//! Exact graphics/class-zero and compute/class-two allocator acquisition
//! for the checked retail lazy
//! list entries. The tagged head CAS is the ownership transfer, not a
//! preflight observation. Existing original cache/sideband helpers
//! remain in charge of their own lifetimes.
use super::*;
use std::sync::RwLockReadGuard;

const CACHE_POP: usize = 0x2474BE0;
const CACHE_CREATE: usize = 0x2474C50;
const CACHE: [usize; 2] = [0x75E7360, 0x75E7370];
const ALLOCATE: [usize; 2] = [0x4D9F400, 0x4E32440];
const OWNER_TAG: [usize; 2] = [0x555DF10, 0x555DEA0];
const SIDEBAND: [usize; 2] = [0x4F202C0, 0x52234F0];
const FINISH: [usize; 2] = [0x575F0, 0x4E89D70];
const CTX_OFFSET: [usize; 2] = [0x12780, 0x12300];
const CHECKS: &[(usize, usize, u64)] = &[
    (0x4D9F400, 0x20, 0xa86a355c9439dbdc),
    (0x4E32440, 0x20, 0x1feb07554cb07038),
    (0x2474BE0, 0x70, 0x7091f69afa932205),
    (0x2474C50, 0x4B, 0xa1126e62a9d85593),
    (0x2474CC0, 0x28, 0xa1e5f25006ed2918),
    (0x4F202C0, 0x5E, 0x4363a5f1e7db1adf),
    (0x52234F0, 0x10, 0x75b9ff39ca556d69),
    (0x5223500, 0x10B, 0x3e4437c4b4c5cd3c),
    (0x575F0, 0x5E, 0x38e61d6439fda0e9),
    (0x4E89D70, 0x10, 0x93ce1f7f057eee5c),
    (0x4E89D80, 0x76, 0xe560558450077b0d),
];

pub(super) fn checked(base: usize, size: usize) -> bool {
    base != 0
        && base.checked_add(size).is_some()
        && CACHE[1] + 8 <= size
        && CHECKS.iter().all(|&(at, n, hash)| {
            at.checked_add(n).is_some_and(|end| end <= size)
                && crate::ring_outer::fingerprint(unsafe {
                    std::slice::from_raw_parts((base + at) as *const u8, n)
                }) == hash
        })
}

#[derive(Debug, PartialEq, Eq)]
enum Pop<T> {
    Reserved(T),
    Empty,
    Refused,
    Contended,
}

enum Claim<T> {
    Reserved(T),
    Refused,
    Contended,
}

/// Read only indices within the live count. The original low dword is
/// the next index and the high dword increments on a successful pop.
/// Re-read the exact head on every failed CAS or stale observation.
#[cfg(test)]
fn tagged_pop<T>(
    head: &AtomicU64,
    count: usize,
    read: impl FnMut(usize) -> Option<(u32, T)>,
) -> Pop<T> {
    tagged_pop_with(head, count, read, |value, commit| {
        if commit() { Claim::Reserved(value) } else { Claim::Contended }
    })
}

fn tagged_pop_with<T, U>(
    head: &AtomicU64,
    count: usize,
    mut read: impl FnMut(usize) -> Option<(u32, T)>,
    mut claim: impl FnMut(T, &mut dyn FnMut() -> bool) -> Claim<U>,
) -> Pop<U> {
    for _ in 0..128 {
        let old = head.load(Acquire);
        match classify_head(old, count) {
            PoolHead::Empty => return Pop::Empty,
            PoolHead::Unknown => return Pop::Refused,
            PoolHead::Available => {}
        }
        let index = old as u32 as usize;
        let Some((next, value)) =
            read(index).filter(|(next, _)| (*next as usize) <= count && (*next as usize) != index)
        else {
            if head.load(Acquire) != old {
                continue;
            }
            return Pop::Refused;
        };
        let new = ((old & 0xffffffff00000000) | u64::from(next)).wrapping_add(1u64 << 32);
        let mut attempted = false;
        let mut committed = false;
        let result = claim(value, &mut || {
            if attempted { return false; }
            attempted = true;
            committed = head.compare_exchange(old, new, AcqRel, Acquire).is_ok();
            committed
        });
        match result {
            Claim::Reserved(value) if committed => return Pop::Reserved(value),
            Claim::Reserved(_) => return Pop::Refused,
            // A successful CAS is irrevocable; never retry or return
            // an apparent ordinary contention after an ownership transfer.
            _ if committed => return Pop::Refused,
            Claim::Refused if head.load(Acquire) == old => return Pop::Refused,
            Claim::Refused | Claim::Contended => continue,
        }
    }
    Pop::Contended
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Reservation {
    at: usize,
    com: usize,
    serial: u32,
}

/// Caller owns the live pool lifetime read guard. A current serial
/// exactly one beyond completed is necessary, not sufficient; only a
/// registered quiescent synthetic allocator can enter the new epoch.
#[cfg(test)]
unsafe fn pop_slot(
    pool: PoolIdentity,
    head_at: usize,
    idle: impl Fn(usize) -> bool,
) -> Pop<Reservation> {
    unsafe { pop_slot_with(pool, head_at, |reservation, commit| {
        if !idle(reservation.com) { return Claim::Refused; }
        if commit() { Claim::Reserved(reservation) } else { Claim::Contended }
    }) }
}

unsafe fn pop_slot_with<T>(
    pool: PoolIdentity,
    head_at: usize,
    mut claim: impl FnMut(Reservation, &mut dyn FnMut() -> bool) -> Claim<T>,
) -> Pop<T> {
    let head = unsafe { &*(head_at as *const AtomicU64) };
    tagged_pop_with(head, pool.count, |index| unsafe {
        let at = pool.start.checked_add(index.checked_mul(SLOT_STRIDE)?)?;
        let slot = Slot::of(pool.start, pool.count, head_at, at, pool.class)?;
        let current = slot.current();
        if current != slot.completed().wrapping_add(1) {
            return None;
        }
        let com = get(at);
        if com == 0 {
            return None;
        }
        let next = (&*((at + 0x2c) as *const AtomicU32)).load(Acquire);
        Some((
            next,
            (Reservation {
                at,
                com,
                serial: current,
            }, next),
        ))
    }, |(reservation, next), commit| unsafe {
        // Revalidate the original slot identity inside the actual host
        // owner admission transaction, immediately before the head CAS.
        let Some(slot) = Slot::of(pool.start, pool.count, head_at, reservation.at, pool.class) else {
            return Claim::Refused;
        };
        let mut identity_changed = false;
        let result = claim(reservation, &mut || {
            identity_changed = !(get(slot.at) == reservation.com
                && slot.current() == reservation.serial
                && slot.completed().wrapping_add(1) == reservation.serial
                && (&*((reservation.at + 0x2c) as *const AtomicU32)).load(Acquire) == next);
            !identity_changed && commit()
        });
        // If the tagged head also changed, the outer loop will reread it.
        // Otherwise a changed identity/link is corruption, not contention.
        if identity_changed { Claim::Refused } else { result }
    })
}

/// Retain the exact allocation through the original cache and sideband
/// calls. Never hold this read lease while taking the ring lock to
/// replenish: that lock already takes a nonblocking pool read lease.
fn acquire(
    base: usize,
    class: PoolClass,
) -> Option<(RwLockReadGuard<'static, PoolLifetime>, Reservation, victory_gpu::list::AllocatorProducer)> {
    let mut contention = 0;
    loop {
        let lease = pool_lifetime().try_read().ok()?;
        let pool = unsafe { live_pool(base, &lease, class) }?;
        match unsafe {
            pop_slot_with(
                pool,
                base + class.head(),
                |reservation, commit| match victory_gpu::list::reserve_allocator_pool(reservation.com, commit) {
                    victory_gpu::list::AllocatorPoolClaim::Reserved(producer) => Claim::Reserved((reservation, producer)),
                    victory_gpu::list::AllocatorPoolClaim::Contended => Claim::Contended,
                    victory_gpu::list::AllocatorPoolClaim::Refused => Claim::Refused,
                },
            )
        } {
            Pop::Reserved((res, producer)) => return Some((lease, res, producer)),
            Pop::Refused => return None,
            Pop::Contended => {
                drop(lease);
                contention += 1;
                if contention >= 128 { return None; }
                std::thread::yield_now();
            }
            Pop::Empty => {
                drop(lease);
                if crate::ring_handout::replenish_for_lazy(class)
                    || pool_head(class) == PoolHead::Available {
                    // Availability is not a reservation. Retry the CAS.
                    contention += 1;
                    if contention >= 128 { return None; }
                    continue;
                }
                let Some(wait) = crate::ring_handout::landing_for_lazy(class) else {
                    // A producer can finish between the first scan and
                    // the receipt snapshot. Retry actual slot retirement
                    // before deciding no independently provable path exists.
                    if crate::ring_handout::replenish_for_lazy(class)
                        || pool_head(class) == PoolHead::Available {
                        contention += 1;
                        if contention >= 128 { return None; }
                        continue;
                    }
                    return None;
                };
                if !wait.wait() { return None; }
                // Only an exact independently landing epoch could wake
                // this wait. Revalidate the original token, pool generation
                // and head before taking a slot; no completion is invented.
                contention = 0;
            }
        }
    }
}

unsafe fn write(at: usize, value: usize) {
    unsafe { (at as *mut usize).write_unaligned(value) }
}

fn fault(reason: &str) -> ! {
    // Original lazy callers have no null-list/failure continuation.
    // Do not return fake success or retry a partially mutated original.
    eprintln!("VIctory: strict allocator acquisition refused: {reason}");
    std::process::abort()
}

/// Original order: allocate the chain record from the context's ring,
/// acquire a real slot, associate it with the record and current list,
/// then run the original cache/reset, sideband and finish operations.
/// The original unchecked pop cannot run after strict selection starts.
pub(super) unsafe fn create(l: usize, compute: bool) -> usize {
    let base = BASE.load(Relaxed);
    let i = usize::from(compute);
    let class = if compute {
        PoolClass::Compute
    } else {
        PoolClass::Graphics
    };
    let ctx = l
        .checked_sub(CTX_OFFSET[i])
        .filter(|&p| p != 0)
        .unwrap_or_else(|| fault("invalid list context"));
    if base == 0 || l.checked_add(0x58).is_none() || unsafe { get(l + 8) } != 0 {
        fault("unexpected lazy entry state");
    }
    unsafe {
        let allocate: unsafe extern "win64" fn(usize, u32, u32) -> usize =
            std::mem::transmute(base + ALLOCATE[i]);
        let record = allocate(ctx, RECORD as u32, 8);
        let block_base = get(base + BLOCK_BASE);
        let size = get32(base + SIZE) as usize;
        let index = record
            .checked_sub(block_base)
            .and_then(|offset| offset.checked_div(size))
            .filter(|&index| index < get32(base + COUNT) as usize)
            .unwrap_or_else(|| fault("record outside ring allocation"));
        let node_at_address = get(base + TABLE)
            .checked_add(
                index
                    .checked_mul(STRIDE)
                    .unwrap_or_else(|| fault("node offset overflow")),
            )
            .unwrap_or_else(|| fault("node address overflow"));
        let node = node_at(base, node_at_address)
            .filter(|node| node.record(record))
            .unwrap_or_else(|| fault("record outside live node"));
        let previous = get(node.at + 0x48);
        if previous == record || (previous != 0 && !node.record(previous)) {
            fault("invalid previous chain head");
        }
        let (lease, res, producer) =
            acquire(base, class).unwrap_or_else(|| fault("no provably available allocator slot"));
        // No original replay past the real ring allocation or slot pop.
        // Initialize the entire record before exposing its head.
        let tag: unsafe extern "win64" fn(usize, usize, usize) =
            std::mem::transmute(get(get(res.com) + 0x48));
        tag(res.com, base + OWNER_TAG[i], ctx);
        if get32(res.at + 8) != res.serial || get(res.at) != res.com {
            fault("reserved allocator identity changed");
        }
        write(record, previous);
        write(record + 8, res.at);
        (record.wrapping_add(0x10) as *mut u32).write_unaligned(res.serial);
        write(l + 0x10, node.at);
        write(node.at + 0x48, record);
        write(l + 8, res.at);

        let cache_pop: unsafe extern "win64" fn(usize, usize) -> usize =
            std::mem::transmute(base + CACHE_POP);
        let cache_create: unsafe extern "win64" fn(usize, usize, usize) -> usize =
            std::mem::transmute(base + CACHE_CREATE);
        let cache = get(base + CACHE[i]);
        if cache == 0 {
            fault("missing original list cache");
        }
        let mut entry = cache_pop(cache, res.at);
        let cache_owner = if entry == 0 {
            let embedded = l + 0x20;
            entry = cache_create(embedded, ctx, res.at);
            embedded
        } else {
            get(base + CACHE[i])
        };
        if entry == 0 {
            fault("original cache failed to publish list entry");
        }
        let list = get(entry);
        if list == 0 {
            fault("original cache returned null list");
        }
        let epoch = producer.recording_epoch(list)
            .unwrap_or_else(|| fault("original cache did not consume the reserved allocator through exact list ResetX"));
        write(l + 0x50, entry);
        write(l + 0x48, list);
        let sideband: unsafe extern "win64" fn(usize) -> usize =
            std::mem::transmute(base + SIDEBAND[i]);
        let side = sideband(l);
        if side == 0 || side.checked_add(0x29).is_none() {
            fault("missing original sideband");
        }
        (side as *mut u8).write(0);
        write(side + 8, list);
        write(side + 0x18, cache_owner);
        write(side + 0x10, entry);
        ((side + 0x28) as *mut u8).write(0);
        let finish: unsafe extern "win64" fn(usize) -> usize =
            std::mem::transmute(base + FINISH[i]);
        let result = finish(ctx);
        // Record provenance only after the actual list/reset exists.
        // The lease protects the allocator array until this finishes.
        if !lazy_after_locked(l, &lease, Some(&epoch)) || !producer.finish(list) {
            fault("reserved allocator producer lost before exact chain publication");
        }
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Barrier;

    #[test]
    fn b153_tagged_claim_refusal_and_failed_cas_never_transfer_slot() {
        let head = AtomicU64::new(0x100000000);
        assert_eq!(tagged_pop_with(&head, 1, |_| Some((1, 42)), |_, _| Claim::<usize>::Refused), Pop::Refused);
        assert_eq!(head.load(Acquire), 0x100000000);
        assert_eq!(tagged_pop_with(&head, 1, |_| Some((1, 42)), |_, _| Claim::Reserved(42)), Pop::Refused);
        assert_eq!(head.load(Acquire), 0x100000000);
        // The original head changed before the owner transaction's CAS.
        assert_eq!(tagged_pop_with(&head, 1, |_| Some((1, 42)), |_, commit| {
            head.store(0x200000001, Release);
            assert!(!commit());
            Claim::<usize>::Contended
        }), Pop::Empty);
        assert_eq!(head.load(Acquire), 0x200000001);
    }

    #[test]
    fn b153_successful_tagged_claim_cannot_retry_or_fake_second_slot() {
        let head = AtomicU64::new(0x100000000);
        let mut claims = 0;
        assert_eq!(tagged_pop_with(&head, 2, |_| Some((1, 42)), |value, commit| {
            claims += 1;
            assert!(commit());
            assert!(!commit());
            Claim::Reserved(value)
        }), Pop::Reserved(42));
        assert_eq!(claims, 1);
        assert_eq!(head.load(Acquire), 0x200000001);
        // A claim reporting refusal after CAS is terminal, not a retry.
        assert_eq!(tagged_pop_with(&head, 2, |_| Some((2, 43)), |_, commit| {
            claims += 1;
            assert!(commit());
            Claim::<usize>::Contended
        }), Pop::Refused);
        assert_eq!(claims, 2);
        assert_eq!(head.load(Acquire), 0x300000002);
    }

    #[test]
    fn b153_free_slot_link_revalidated_inside_admission_transaction() {
        let mut slots = [[0u64; 6]; 2];
        slots[0][0] = 0x1234;
        slots[0][1] = 1;
        slots[0][5] = 1u64 << 32;
        let pool = PoolIdentity {
            class: PoolClass::Graphics, start: slots.as_mut_ptr() as usize, count: 2, generation: 1,
        };
        let head = AtomicU64::new(0x100000000);
        let result = unsafe {
            pop_slot_with(pool, &head as *const _ as usize, |reservation, commit| {
                // An unexpected mutation with the same tagged head cannot
                // authorize a new read of a corrupt free-list link.
                (&*((reservation.at + 0x2c) as *const AtomicU32)).store(2, Release);
                assert!(!commit());
                Claim::<Reservation>::Contended
            })
        };
        assert_eq!(result, Pop::Refused);
        assert_eq!(head.load(Acquire), 0x100000000);
    }

    #[test]
    fn acquire46_two_threads_cannot_reserve_same_slot() {
        let head = AtomicU64::new(0x100000000);
        let meet = Barrier::new(2);
        let pair = std::thread::scope(|s| {
            let take = || {
                tagged_pop(&head, 1, |index| {
                    assert_eq!(index, 0);
                    meet.wait();
                    Some((1, 42))
                })
            };
            let a = s.spawn(take);
            let b = s.spawn(take);
            (a.join().unwrap(), b.join().unwrap())
        });
        assert!(matches!(
            pair,
            (Pop::Reserved(42), Pop::Empty) | (Pop::Empty, Pop::Reserved(42))
        ));
        assert_eq!(head.load(Acquire), 0x200000001);
    }

    #[test]
    fn acquire46_count_sentinel_and_bad_next_never_claim() {
        let head = AtomicU64::new(2);
        assert_eq!(
            tagged_pop::<()>(&head, 2, |_| panic!("empty sentinel read")),
            Pop::Empty
        );
        head.store(3, Release);
        assert_eq!(
            tagged_pop::<()>(&head, 2, |_| panic!("out of bounds read")),
            Pop::Refused
        );
        for next in [0, 3, u32::MAX] {
            head.store(0, Release);
            assert_eq!(tagged_pop(&head, 2, |_| Some((next, ()))), Pop::Refused);
            assert_eq!(head.load(Acquire), 0);
        }
    }

    #[test]
    fn acquire46_stale_observation_rechecks_head_and_tag_wrap() {
        let head = AtomicU64::new(0xffffffff00000000);
        let result = tagged_pop(&head, 2, |index| {
            if index == 0 {
                head.store(0x1, Release);
                None
            } else {
                Some((2, index))
            }
        });
        assert_eq!(result, Pop::Reserved(1));
        assert_eq!(head.load(Acquire), 0x100000002);
        head.store(0xffffffff00000000, Release);
        assert_eq!(tagged_pop(&head, 2, |_| Some((1, ()))), Pop::Reserved(()));
        assert_eq!(head.load(Acquire), 1);
    }

    #[test]
    fn acquire46_real_slot_requires_serial_class_and_idle_owner() {
        let mut slots = [[0u64; 6]; 2];
        slots[0][0] = 0x1234;
        slots[0][1] = 1;
        slots[0][5] = 1u64 << 32;
        slots[1][0] = 0x5678;
        slots[1][1] = (7u64 << 32) | 8;
        slots[1][5] = 2u64 << 32;
        let pool = PoolIdentity {
            class: PoolClass::Graphics,
            start: slots.as_mut_ptr() as usize,
            count: 2,
            generation: 1,
        };
        let head = AtomicU64::new(0);
        let at = &head as *const _ as usize;
        unsafe {
            assert_eq!(pop_slot(pool, at, |_| false), Pop::Refused);
            assert_eq!(head.load(Acquire), 0);
            slots[0][1] = 2;
            assert_eq!(pop_slot(pool, at, |_| panic!("wrong serial")), Pop::Refused);
            slots[0][1] = 1;
            slots[0][5] |= 1;
            assert_eq!(pop_slot(pool, at, |_| panic!("wrong class")), Pop::Refused);
            slots[0][5] &= !1;
            assert_eq!(
                pop_slot(pool, at, |com| com == 0x1234),
                Pop::Reserved(Reservation {
                    at: pool.start,
                    com: 0x1234,
                    serial: 1
                })
            );
            assert_eq!(
                pop_slot(pool, at, |com| com == 0x5678),
                Pop::Reserved(Reservation {
                    at: pool.start + 0x30,
                    com: 0x5678,
                    serial: 8
                })
            );
            assert_eq!(pop_slot(pool, at, |_| panic!("empty")), Pop::Empty);
        }
        assert_eq!(head.load(Acquire), 0x200000002);
    }

    #[test]
    fn classes50_compute_pop_never_uses_graphics_class() {
        let mut slots = [[0u64; 6]; 2];
        slots[0][0] = 0x1234;
        slots[0][1] = 1;
        slots[0][5] = (1u64 << 32) | 2;
        let pool = PoolIdentity {
            class: PoolClass::Compute,
            start: slots.as_mut_ptr() as usize,
            count: 1,
            generation: 1,
        };
        let head = AtomicU64::new(0);
        let at = &head as *const _ as usize;
        unsafe {
            assert_eq!(
                pop_slot(
                    PoolIdentity {
                        class: PoolClass::Graphics,
                        ..pool
                    },
                    at,
                    |_| panic!("wrong class")
                ),
                Pop::Refused
            );
            assert_eq!(head.load(Acquire), 0);
            assert_eq!(
                pop_slot(pool, at, |com| com == 0x1234),
                Pop::Reserved(Reservation {
                    at: pool.start,
                    com: 0x1234,
                    serial: 1
                })
            );
        }
        assert_eq!(head.load(Acquire), 0x100000001);
    }
}
