//! Checked continuation of the five original compute wrappers. The
//! original flush/lazy helper retains its allocator and resource
//! ownership contract; this module never replays those effects.
use super::*;
use crate::graphics_wrappers::{Callback, initialize_if_missing_at};

static ENABLED: AtomicBool = AtomicBool::new(false);
const LAZY: [usize; 2] = [0x188430, 0x2474A90];
const FLUSH: [usize; 2] = [0x248C2A0, 0x248C6B0];
const CHECKS: &[(usize, usize, u64)] = &[
    (0x188430, 0x14D, 0x81d513ea11d61330),
    (0x2474A90, 0x14D, 0x441ca84bdcab6447),
    (0x248C2A0, 0x403, 0x8ebf89f49f4b358f),
    (0x248C6B0, 0x3A7, 0x38b96d16b1146e47),
    (0x56A20, 0x175, 0x9750acd6e904acab),
    (0x13E340, 0x128, 0x42fa6ffa5283a666),
    (0x248CA90, 0x142, 0x490d9dfd935aad72),
    (0x248CBE0, 0x140, 0x7497149d3d817369),
    (0x248CD20, 0xE0, 0xe1098e8a1406fd78),
    (DIRTY_MASKS, 16, 0xeb6371b818805243),
];

pub(super) fn configure(image: usize, size: usize) {
    let requested = std::env::var_os("VICTORY_COMPUTE_CONTINUATION").is_some_and(|v| v == "1");
    let ok = requested
        && image != 0
        && image.checked_add(size).is_some()
        && SIG_DISPATCH + 8 <= size
        && CHECKS.iter().all(|&(at, n, hash)| {
            at.checked_add(n).is_some_and(|end| end <= size)
                && crate::ring_outer::fingerprint(unsafe {
                    std::slice::from_raw_parts((image + at) as *const u8, n)
                }) == hash
        });
    ENABLED.store(ok, Relaxed);
    if requested && !ok {
        eprintln!("VIctory: compute continuation fingerprint mismatch; existing paths retained");
    }
}

pub(super) fn enabled() -> bool {
    ENABLED.load(Relaxed)
}

unsafe fn get(at: usize) -> usize {
    unsafe { (at as *const usize).read_unaligned() }
}
unsafe fn put(at: usize, value: u64) {
    unsafe { (at as *mut u64).write_unaligned(value) }
}

#[derive(Clone, Copy)]
enum Tail {
    Direct([u32; 3]),
    Indirect {
        kind: usize,
        arg: usize,
        offset: u32,
    },
}

#[derive(Clone, Copy)]
struct Continuation {
    ctx: usize,
    flavor: Flavor,
    list: usize,
    lane0: u64,
    mask: u64,
    callback: Option<Callback>,
    tail: Tail,
}

/// Read-only admission once a list is published. Unlike the comparison
/// model, do not precompute a flush before an arbitrary callback. That
/// flush executes its original (or already-selected replacement) body
/// at the actual call position.
unsafe fn prepare(
    ctx: usize,
    f: Flavor,
    tail: Tail,
    masks: [u64; 2],
    list_ok: impl FnOnce(usize) -> bool,
    args_ok: impl FnOnce(Tail) -> bool,
    shared_ok: impl FnOnce(usize) -> bool,
) -> Option<Continuation> {
    if ctx == 0 || ctx.checked_add((f.list_at + 8).max(0x12530)).is_none() {
        return None;
    }
    unsafe {
        let list = get(ctx + f.list_at);
        if list == 0 || !list_ok(list) {
            return None;
        }
        let pending = get(ctx + 0x20) as u64;
        let (lane0, mask) = if f.main {
            (
                get(ctx + 0x12520) as u64 | (pending & masks[0]),
                get(ctx + 0x12528) as u64 | (pending & masks[1]),
            )
        } else {
            (0, pending)
        };
        let callback = Callback::capture(ctx, mask, true, shared_ok)?;
        if !args_ok(tail) {
            return None;
        }
        Some(Continuation {
            ctx,
            flavor: f,
            list,
            lane0,
            mask,
            callback,
            tail,
        })
    }
}

unsafe fn execute(
    plan: Continuation,
    callback: impl FnOnce(usize, usize, u64, usize),
    flush: impl FnOnce(usize),
    finish: impl FnOnce(usize, Tail),
) {
    let Continuation {
        ctx,
        flavor: f,
        list,
        lane0,
        mask,
        callback: cb,
        tail,
    } = plan;
    unsafe {
        if f.main {
            put(ctx + 0x12520, lane0);
            put(ctx + 0x12528, mask);
            put(ctx + 0x20, 0);
        }
        let current = if let Some(cb) = cb {
            cb.invoke(ctx, mask, callback);
            get(ctx + f.mask_at) as u64
        } else {
            mask
        };
        if current != 0 {
            flush(ctx);
        }
        if f.main && mask & LANE0_BITS != 0 {
            put(ctx + 0x12520, get(ctx + 0x12520) as u64 | LANE0_BITS);
        }
        // The original captures its list before invoking the callback
        // and flush, then fetches the final method and indirect args.
        finish(list, tail);
    }
}

unsafe fn final_args(image: usize, kind: usize, arg: usize, offset: u32) -> (usize, usize, u64) {
    unsafe {
        let signature = get(image + if kind == 2 { SIG_MESH } else { SIG_DISPATCH });
        if kind == 0 {
            let flags = ((arg + 0x10) as *const u16).read_unaligned();
            let extra = if flags & 0x2040 != 0 {
                ((arg + 0x14) as *const u32).read_unaligned()
            } else {
                0
            };
            (
                signature,
                get(arg + 0x20),
                u64::from(extra.wrapping_add(offset)),
            )
        } else {
            (
                signature,
                get(image + RING_RESOURCE),
                arg.wrapping_add(offset as usize)
                    .wrapping_sub(get(image + RING_CURSOR_BASE)) as u64,
            )
        }
    }
}

fn args_fit(image: usize, tail: Tail) -> bool {
    let Tail::Indirect { kind, arg, offset } = tail else {
        return true;
    };
    let args = if kind == 0 {
        victory_gpu::list::graphics_wrapper_object(arg).and_then(|(_, extra, resource)| {
            let at = extra.checked_add(offset)?;
            Some((
                unsafe { get(image + SIG_DISPATCH) },
                resource,
                u64::from(at),
            ))
        })
    } else {
        indirect_arguments(image, kind, arg, offset)
    };
    args.is_some_and(|(sig, res, at)| unsafe {
        victory_gpu::list::single_dispatch_arguments_fit(sig, res, at, kind == 2)
    })
}

fn run(ctx: usize, f: Flavor, tail: Tail) -> bool {
    let image = base();
    if image == 0 || ctx == 0 || ctx.checked_add((f.list_at + 8).max(0x12530)).is_none() {
        return false;
    }
    let i = usize::from(!f.main);
    unsafe {
        if get(ctx + f.list_at) == 0
            && !initialize_if_missing_at(ctx, f.list_at, f.obj_at, |l| {
                let lazy: extern "win64" fn(usize) = std::mem::transmute(image + LAZY[i]);
                lazy(l);
            })
        {
            eprintln!("VIctory: compute lazy initializer returned without a list");
            std::process::abort();
        }
        let masks = if f.main {
            [
                get(image + DIRTY_MASKS) as u64,
                get(image + DIRTY_MASKS + 8) as u64,
            ]
        } else {
            [0; 2]
        };
        let Some(plan) = prepare(
            ctx,
            f,
            tail,
            masks,
            |list| {
                victory_gpu::list::recording_wrapper_list(list, 0)
                    || (!f.main && victory_gpu::list::recording_wrapper_list(list, 2))
            },
            |tail| args_fit(image, tail),
            |shared| crate::tracker_close::writable(shared, 4),
        ) else {
            // If lazy ran successfully, the original will see the
            // published nonzero list and cannot repeat initialization.
            return false;
        };
        execute(
            plan,
            |function, ctx, mask, arg| {
                let cb: extern "win64" fn(usize, u64, usize) = std::mem::transmute(function);
                cb(ctx, mask, arg);
            },
            |ctx| {
                let flush: extern "win64" fn(usize) = std::mem::transmute(image + FLUSH[i]);
                flush(ctx);
            },
            |list, tail| match tail {
                Tail::Direct([x, y, z]) => {
                    let dispatch: extern "win64" fn(usize, u32, u32, u32) =
                        std::mem::transmute(get(get(list) + usize::from(ls::DISPATCH)));
                    dispatch(list, x, y, z);
                }
                Tail::Indirect { kind, arg, offset } => {
                    let (sig, res, at) = final_args(image, kind, arg, offset);
                    let indirect: extern "win64" fn(usize, usize, u32, usize, u64, usize, u64) =
                        std::mem::transmute(get(get(list) + usize::from(ls::EXECUTE_INDIRECT)));
                    indirect(list, sig, 1, res, at, 0, 0);
                }
            },
        );
    }
    true
}

pub(super) fn dispatch(ctx: usize, f: Flavor, x: u32, y: u32, z: u32) -> bool {
    run(ctx, f, Tail::Direct([x, y, z]))
}
pub(super) fn indirect(ctx: usize, kind: usize, arg: usize, offset: u32) -> bool {
    run(
        ctx,
        if kind == 2 { FLAVOR_LIST } else { FLAVOR_MAIN },
        Tail::Indirect { kind, arg, offset },
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{
        cell::RefCell,
        sync::atomic::{AtomicU32, Ordering::SeqCst},
    };

    fn fixture(f: Flavor) -> (Vec<usize>, usize) {
        let mut mem = vec![0usize; 0x127d0 / 8];
        let ctx = mem.as_mut_ptr() as usize;
        unsafe {
            put(ctx + f.list_at, 0x1234);
        }
        (mem, ctx)
    }

    #[test]
    fn compute45_main_callback_uses_second_lane_and_initial_redirty() {
        let (_mem, ctx) = fixture(FLAVOR_MAIN);
        let credit = AtomicU32::new(0x21);
        let other = AtomicU32::new(3);
        let shared = &credit as *const _ as usize;
        let initial = CALLBACK_BITS | LANE0_BITS;
        let events = RefCell::new(Vec::new());
        unsafe {
            put(ctx + 0x20, initial);
            put(ctx + 0x12520, 0x80);
            put(ctx + 0x12198, shared as u64);
            put(ctx + 0x122C0, 0x1122);
            put(ctx + 0x122C8, 0x3344);
            let plan = prepare(
                ctx,
                FLAVOR_MAIN,
                Tail::Direct([1, 2, 3]),
                [0, u64::MAX],
                |l| l == 0x1234,
                |_| true,
                |p| p == shared,
            )
            .unwrap();
            execute(
                plan,
                |callback, c, mask, arg| {
                    assert_eq!((callback, c, mask, arg), (0x1122, ctx, initial, 0x3344));
                    assert_eq!(get(ctx + 0x20), 0);
                    assert_eq!(get(ctx + 0x12528), initial as usize);
                    assert_eq!(credit.load(SeqCst), 0x4000021);
                    credit.fetch_add(4, SeqCst);
                    put(ctx + 0x12198, &other as *const _ as u64);
                    put(ctx + 0x12528, 0x200);
                    put(ctx + 0x12520, 0x1000);
                    put(ctx + 0x127C8, 0x5678);
                    events.borrow_mut().push("callback");
                },
                |c| {
                    assert_eq!(c, ctx);
                    assert_eq!(get(ctx + 0x12528), 0x200);
                    assert_eq!(credit.load(SeqCst), 0x25);
                    assert_eq!(other.load(SeqCst), 3);
                    put(ctx + 0x12528, 0);
                    put(ctx + 0x12520, 0x400);
                    events.borrow_mut().push("flush");
                },
                |l, t| {
                    assert_eq!(l, 0x1234);
                    assert!(matches!(t, Tail::Direct([1, 2, 3])));
                    assert_eq!(get(ctx + 0x12520), 0x400 | LANE0_BITS as usize);
                    events.borrow_mut().push("dispatch");
                },
            );
        }
        assert_eq!(*events.borrow(), ["callback", "flush", "dispatch"]);
    }

    #[test]
    fn compute45_separate_list_callback_clears_pending_without_merging_graphics_lanes() {
        let (_mem, ctx) = fixture(FLAVOR_LIST);
        let credit = AtomicU32::new(u32::MAX - 1);
        unsafe {
            put(ctx + 0x20, CALLBACK_BITS);
            put(ctx + 0x12520, 0x222);
            put(ctx + 0x12528, 0x333);
            put(ctx + 0x12198, &credit as *const _ as u64);
            put(ctx + 0x122C0, 1);
            let plan = prepare(
                ctx,
                FLAVOR_LIST,
                Tail::Direct([4, 5, 6]),
                [u64::MAX; 2],
                |_| true,
                |_| true,
                |_| true,
            )
            .unwrap();
            execute(
                plan,
                |_, _, mask, _| {
                    assert_eq!(mask, CALLBACK_BITS);
                    assert_eq!(get(ctx + 0x20), CALLBACK_BITS as usize);
                    assert_eq!(credit.load(SeqCst), (u32::MAX - 1).wrapping_add(0x4000000));
                    put(ctx + 0x20, 0);
                },
                |_| panic!("callback cleared mask"),
                |l, t| {
                    assert_eq!(l, 0x1234);
                    assert!(matches!(t, Tail::Direct([4, 5, 6])));
                    assert_eq!(credit.load(SeqCst), u32::MAX - 1);
                    assert_eq!(get(ctx + 0x12520), 0x222);
                    assert_eq!(get(ctx + 0x12528), 0x333);
                },
            );
        }
    }

    #[test]
    fn compute45_refuses_before_dirty_writes_and_lazy_only_once() {
        let (mem, ctx) = fixture(FLAVOR_LIST);
        unsafe {
            put(ctx + 0x20, CALLBACK_BITS);
            put(ctx + 0x122C0, 1);
            put(ctx + 0x12198, 3);
            let before = mem.clone();
            assert!(
                prepare(
                    ctx,
                    FLAVOR_LIST,
                    Tail::Direct([1, 1, 1]),
                    [0; 2],
                    |_| true,
                    |_| panic!("no argument admission"),
                    |_| true
                )
                .is_none()
            );
            assert_eq!(mem, before);
            put(ctx + 0x122C0, 0);
            put(ctx + FLAVOR_LIST.list_at, 0);
            assert!(initialize_if_missing_at(
                ctx,
                FLAVOR_LIST.list_at,
                FLAVOR_LIST.obj_at,
                |l| {
                    assert_eq!(l, ctx + FLAVOR_LIST.obj_at);
                    put(ctx + FLAVOR_LIST.list_at, 0x1234);
                    put(ctx + 0x20, 0x800);
                }
            ));
            assert!(initialize_if_missing_at(
                ctx,
                FLAVOR_LIST.list_at,
                FLAVOR_LIST.obj_at,
                |_| panic!("repeat lazy initialization")
            ));
            let p = prepare(
                ctx,
                FLAVOR_LIST,
                Tail::Direct([1, 1, 1]),
                [0; 2],
                |l| l == 0x1234,
                |_| true,
                |_| false,
            )
            .unwrap();
            assert_eq!(p.mask, 0x800);
        }
    }

    #[test]
    fn compute45_indirect_arguments_are_read_at_final_call_position() {
        // Use the same real global offsets as the wrapper, with an
        // authored compact image slice spanning only those fields.
        let mut image = vec![0usize; (SIG_DISPATCH - RING_RESOURCE + 8) / 8];
        let base = image.as_mut_ptr() as usize - RING_RESOURCE;
        let (_mem, ctx) = fixture(FLAVOR_MAIN);
        let mut arg = [0u64; 5];
        arg[2] = (8u64 << 32) | 0x40;
        arg[4] = 0x1111;
        let arg_at = arg.as_mut_ptr() as usize;
        unsafe {
            put(base + SIG_DISPATCH, 0x123);
            put(ctx + 0x12528, 0x100);
            let tail = Tail::Indirect {
                kind: 0,
                arg: arg_at,
                offset: 4,
            };
            let plan = prepare(
                ctx,
                FLAVOR_MAIN,
                tail,
                [0; 2],
                |_| true,
                |_| true,
                |_| false,
            )
            .unwrap();
            execute(
                plan,
                |_, _, _, _| panic!("no callback"),
                |_| {
                    put(arg_at + 0x20, 0x2222);
                    put(arg_at + 0x10, (20u64 << 32) | 0x2040);
                    put(base + SIG_DISPATCH, 0x456);
                },
                |l, t| {
                    let Tail::Indirect { kind, arg, offset } = t else {
                        panic!("direct")
                    };
                    assert_eq!(l, 0x1234);
                    assert_eq!(final_args(base, kind, arg, offset), (0x456, 0x2222, 24));
                },
            );
            put(arg_at + 0x10, (u64::from(u32::MAX) << 32) | 0x2040);
            assert_eq!(final_args(base, 0, arg_at, 4).2, 3);
            put(base + RING_RESOURCE, 0x3333);
            put(base + RING_CURSOR_BASE, 0x1000);
            assert_eq!(final_args(base, 1, 0x1010, 8), (0x456, 0x3333, 24));
            put(base + SIG_MESH, 0x789);
            assert_eq!(final_args(base, 2, 0x1020, 0), (0x789, 0x3333, 32));
        }
        assert_eq!(arg[4], 0x2222);
    }
}
