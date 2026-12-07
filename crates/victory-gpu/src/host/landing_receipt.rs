//! Exact completion evidence for native submissions and their split consumer.
use std::sync::{Arc, atomic::{AtomicBool, Ordering}};

pub(crate) type Landing = Arc<LandingReceipt>;

/// A leaf is completed only by its actual fence-confirmed landing marker.
/// A composite observes every constituent receipt; it owns no native
/// signal and cannot itself be completed by a later submission.
pub(crate) struct LandingReceipt {
    first: u64,
    last: u64,
    done: AtomicBool,
    children: Option<[Landing; 2]>,
}

impl LandingReceipt {
    pub(super) fn new(number: u64) -> Self {
        Self { first: number, last: number, done: AtomicBool::new(false), children: None }
    }

    // Only a native leaf has a submission number. Composite receipts
    // must never be substituted for a single owned present occurrence.
    pub(super) fn leaf_number(&self) -> Option<u64> {
        self.children.is_none().then_some(self.first)
    }

    pub(crate) fn landed(&self) -> bool {
        if self.done.load(Ordering::Acquire) { return true; }
        if self.children.as_ref().is_some_and(|parts| parts.iter().all(|part| part.landed())) {
            self.done.store(true, Ordering::Release);
            return true;
        }
        false
    }

    pub(super) fn complete(&self) {
        if self.children.is_some() {
            super::fail(format_args!("a compound landing has no native completion marker"));
        }
        self.done.store(true, Ordering::Release);
    }

    fn combine(prefix: Landing, suffix: Landing) -> Option<Landing> {
        if prefix.last >= suffix.first { return None; }
        Some(Arc::new(Self {
            first: prefix.first,
            last: suffix.last,
            done: AtomicBool::new(false),
            children: Some([prefix, suffix]),
        }))
    }
}

/// Both halves are nonempty actual submissions. Strict consumers must
/// receive both ordered receipts, even when the suffix is already done.
pub(super) fn split_landing(strict: bool, prefix: Option<Landing>, suffix: Option<Landing>) -> Result<Option<Landing>, ()> {
    if !strict { return Ok(suffix.or(prefix)); }
    let (Some(prefix), Some(suffix)) = (prefix, suffix) else { return Err(()); };
    LandingReceipt::combine(prefix, suffix).map(Some).ok_or(())
}

/// Empty joined parts carry no native work. Every retained owner must be
/// named, all indices must exist, and part boundaries must stay ordered.
pub(super) fn valid_order(owners: usize, order: &[usize], parts: &[usize]) -> bool {
    if parts.iter().any(|&p| p > order.len()) || parts.windows(2).any(|p| p[0] > p[1]) {
        return false;
    }
    let mut named = vec![false; owners];
    for &index in order {
        let Some(used) = named.get_mut(index) else { return false; };
        *used = true;
    }
    named.into_iter().all(|used| used)
}

/// Preserve the first original nonempty submission boundary. Empty parts
/// can occur at either end or between equal boundaries and issue no list.
pub(super) fn original_cut(strict: bool, count: usize, parts: &[usize]) -> Option<usize> {
    strict.then(|| parts.iter().copied().find(|&p| p > 0 && p < count)).flatten()
}

pub(super) fn split_parts(parts: &[usize], cut: usize) -> [Vec<usize>; 2] {
    [parts.iter().copied().filter(|&p| p < cut).collect(),
     parts.iter().copied().filter(|&p| p > cut).map(|p| p - cut).collect()]
}

#[test]
fn cpu_b189_split_landing_retains_every_exact_native_receipt() {
    let a = Arc::new(LandingReceipt::new(11));
    let b = Arc::new(LandingReceipt::new(13));
    let c = Arc::new(LandingReceipt::new(17));
    let foreign = Arc::new(LandingReceipt::new(17));
    let ab = split_landing(true, Some(a.clone()), Some(b.clone())).unwrap().unwrap();
    let abc = split_landing(true, Some(ab.clone()), Some(c.clone())).unwrap().unwrap();
    assert_eq!(a.leaf_number(), Some(11));
    assert_eq!(abc.leaf_number(), None);
    assert!(split_landing(true, None, Some(c.clone())).is_err());
    assert!(split_landing(true, Some(c.clone()), None).is_err());
    assert!(split_landing(true, Some(c.clone()), Some(a.clone())).is_err());
    assert!(split_landing(true, Some(c.clone()), Some(foreign.clone())).is_err());
    foreign.complete();
    c.complete();
    b.complete();
    assert!(!abc.landed() && !ab.landed());
    a.complete();
    assert!(ab.landed() && abc.landed());
}

#[test]
fn cpu_b189_split_order_requires_every_retained_owner_and_valid_parts() {
    assert!(valid_order(3, &[2, 0, 1, 2], &[0, 2, 2, 4]));
    assert!(valid_order(0, &[], &[0]));
    assert!(!valid_order(3, &[0, 1], &[1]));
    assert!(!valid_order(2, &[0, 2], &[]));
    assert!(!valid_order(2, &[0, 1], &[2, 1]));
    assert!(!valid_order(2, &[0, 1], &[3]));
    assert!(!valid_order(1, &[], &[]));
    assert_eq!(original_cut(true, 4, &[0, 2, 2, 3, 4]), Some(2));
    assert_eq!(original_cut(true, 4, &[0, 4]), None);
    assert_eq!(original_cut(false, 4, &[2]), None);
    assert_eq!(split_parts(&[0, 2, 2, 3, 4], 2), [vec![0], vec![1, 2]]);
    // The existing actual splitter reindexes both owner collections.
    let [(left, l), (right, r)] = super::split(vec![10, 20, 30], vec![2, 0, 1], 2).unwrap();
    assert_eq!((left, l), (vec![10, 30], vec![1, 0]));
    assert_eq!((right, r), (vec![20], vec![0]));
    assert!(super::split(vec![10, 20], vec![0, 1, 0], 1).is_err());
}
