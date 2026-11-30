use super::replay::{Args, Error, MAX_WORDS, State, prepare, record_with};
use super::{DecodeError, ErrorKind};
use victory_gpu::list::fixed::{Command, IndexView, VertexView};

fn batch() -> (Vec<u32>, Vec<Args>, Vec<Command>) {
    let index = IndexView {
        address: 0x1000,
        size: 40,
        format: 0x39,
    };
    let vertices = vec![VertexView {
        address: 0x2000,
        size: 128,
        stride: 16,
    }];
    (
        vec![
            0xC000_B600,
            4,
            0xC000_B800,
            0x12,
            0x4001_B739,
            0x1000,
            0,
            0x4001_C600,
            0x2000,
            0x0010_0000,
            0x4003_C300,
            2,
            3,
            1,
            0,
            0x4004_E700,
            3,
            2,
            4,
            (-7i32) as u32,
            0,
        ],
        vec![
            Args::Topology {
                encoded: 4,
                fallback: 6,
            },
            Args::None,
            Args::Index(index),
            Args::Vertices(vertices.clone()),
            Args::None,
            Args::None,
        ],
        vec![
            Command::Topology(6),
            Command::Stencil(0x12),
            Command::Index(index),
            Command::Vertices(vertices),
            Command::Draw {
                vertices: 3,
                instances: 2,
                first: 1,
            },
            Command::DrawIndexed {
                indices: 4,
                instances: 3,
                first: 2,
                base: -7,
            },
        ],
    )
}

#[test]
fn command_replay_exact_fallbacks_in_order() {
    let (words, mut args, mut expected) = batch();
    let state = State::DrawReady { index: None };
    let mut recorded = Vec::new();
    record_with(&words, &args, state, |commands| {
        recorded.extend_from_slice(commands)
    })
    .unwrap();
    assert_eq!(recorded, expected);
    // The same encoded topology needs a different host argument.
    args[0] = Args::Topology {
        encoded: 4,
        fallback: 0x13,
    };
    expected[0] = Command::Topology(0x13);
    assert_eq!(prepare(&words, &args, state), Ok(expected));
}

#[test]
fn command_replay_rejects_entire_batch_before_recording() {
    let (mut words, mut args, _) = batch();
    let state = State::DrawReady { index: None };
    let mut calls = 0;
    words.push(0xDEAD_BEEF);
    let error = record_with(&words, &args, state, |_| calls += 1);
    assert_eq!(
        error,
        Err(Error::Decode(DecodeError {
            word: 21,
            kind: ErrorKind::UnknownHeader
        }))
    );
    words.pop();
    args[3] = Args::Vertices(vec![VertexView {
        address: 0x2000,
        size: 128,
        stride: 32,
    }]);
    assert_eq!(
        record_with(&words, &args, state, |_| calls += 1),
        Err(Error::Arguments(3))
    );
    assert_eq!(calls, 0);
}

#[test]
fn command_replay_requires_exact_sideband_and_known_topology() {
    let (words, args, _) = batch();
    let state = State::DrawReady { index: None };
    assert_eq!(
        prepare(&words, &args[..5], state),
        Err(Error::ArgumentCount)
    );
    for invalid in [
        Args::None,
        Args::Topology {
            encoded: 4,
            fallback: 4,
        },
        Args::Topology {
            encoded: 3,
            fallback: 6,
        },
    ] {
        let mut a = args.clone();
        a[0] = invalid;
        assert_eq!(prepare(&words, &a, state), Err(Error::Arguments(0)));
    }
    for invalid in [
        Args::None,
        Args::Index(IndexView {
            address: 0x1002,
            size: 40,
            format: 0x39,
        }),
        Args::Index(IndexView {
            address: 0x1000,
            size: 40,
            format: 0x2A,
        }),
        Args::Index(IndexView {
            address: 0x1000,
            size: 0,
            format: 0x39,
        }),
        Args::Index(IndexView {
            address: 0x1000,
            size: 3,
            format: 0x39,
        }),
    ] {
        let mut a = args.clone();
        a[2] = invalid;
        assert_eq!(prepare(&words, &a, state), Err(Error::Arguments(2)));
    }
    assert_eq!(
        prepare(
            &[0x4001_B739, 0xFFFF_FFFE, 0xFFFF_FFFF],
            &[Args::Index(IndexView {
                address: u64::MAX - 1,
                size: 2,
                format: 0x39
            })],
            State::BindingsOnly
        ),
        Err(Error::Arguments(0))
    );
}

#[test]
fn command_replay_checks_index_binding_and_range_for_each_draw() {
    let words = [0x4004_C200, 1, 2, 3, 0, 0];
    let view = IndexView {
        address: 0x1000,
        size: 10,
        format: 0x39,
    };
    assert_eq!(
        prepare(&words, &[Args::None], State::BindingsOnly),
        Err(Error::DrawState(0))
    );
    assert_eq!(
        prepare(&words, &[Args::None], State::DrawReady { index: None }),
        Err(Error::DrawState(0))
    );
    assert!(
        prepare(
            &words,
            &[Args::None],
            State::DrawReady { index: Some(view) }
        )
        .is_ok()
    );
    assert_eq!(
        prepare(
            &words,
            &[Args::None],
            State::DrawReady {
                index: Some(IndexView { size: 8, ..view })
            }
        ),
        Err(Error::DrawRange(0))
    );
    let (words, mut args, _) = batch();
    args[2] = Args::Index(IndexView { size: 10, ..view });
    assert_eq!(
        prepare(&words, &args, State::DrawReady { index: Some(view) }),
        Err(Error::DrawRange(5))
    );
    assert_eq!(
        prepare(&words, &args, State::BindingsOnly),
        Err(Error::DrawState(4))
    );
}

#[test]
fn command_replay_limits_work_and_handles_empty_batch() {
    assert_eq!(
        prepare(&vec![0; MAX_WORDS + 1], &[], State::BindingsOnly),
        Err(Error::TooLarge)
    );
    assert_eq!(prepare(&[], &[], State::BindingsOnly), Ok(vec![]));
    assert_eq!(
        prepare(
            &[0x4003_E600, 1, 3, u32::MAX, 0],
            &[Args::None],
            State::DrawReady { index: None }
        ),
        Err(Error::DrawRange(0))
    );
    assert_eq!(
        prepare(&[0xC000_B800, 9], &[Args::None], State::BindingsOnly),
        Ok(vec![Command::Stencil(9)])
    );
}
