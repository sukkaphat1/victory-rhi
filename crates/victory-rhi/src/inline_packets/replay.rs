//! Explicit replay of a known fixed-packet batch. All omitted arguments
//! are supplied by a trusted caller, never guessed from a packet.
use super::{DecodeError, IndexFormat, Packet, decode};
use victory_gpu::list::fixed::{self, Command, IndexView, VertexView};
use victory_gpu::object::Object;

/// Bound this opt-in API's work; this is not a title put-pointer limit.
pub const MAX_WORDS: usize = 4096;

/// Sideband information for each packet, in exactly the same order.
#[derive(Clone, Debug, PartialEq)]
pub enum Args {
    None,
    Topology { encoded: u8, fallback: u8 },
    Index(IndexView),
    Vertices(Vec<VertexView>),
}

/// Whether the caller knows the complete nonpacket state of each draw.
/// Inherited index bindings must also be supplied for range checking.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum State {
    BindingsOnly,
    DrawReady { index: Option<IndexView> },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    TooLarge,
    Decode(DecodeError),
    ArgumentCount,
    Arguments(usize),
    DrawState(usize),
    DrawRange(usize),
    NullList,
}

fn bytes_per_index(format: u32) -> Option<u64> {
    match format {
        0x39 => Some(2),
        0x2A => Some(4),
        _ => None,
    }
}

fn valid_index(v: &IndexView) -> bool {
    bytes_per_index(v.format).is_some_and(|width| {
        v.address != 0
            && v.size != 0
            && v.address.is_multiple_of(width)
            && u64::from(v.size).is_multiple_of(width)
            && v.address.checked_add(u64::from(v.size)).is_some()
    })
}

fn valid_vertex(v: &VertexView) -> bool {
    v.address != 0 && v.size != 0 && v.address.checked_add(u64::from(v.size)).is_some()
}

/// Decode and preflight the entire batch before any command is recorded.
/// Metadata mismatches, ambiguous missing arguments, and unsupported draws
/// return an error at the packet index. No partial command batch escapes.
///
/// The caller certifies that these words contain only fixed packets, that
/// sideband values are their exact fallback arguments (including topology),
/// and, for DrawReady, that the existing pipeline, root arguments, targets,
/// topology, vertex layout, other bindings and resource lifetimes make each
/// draw valid. Packet bytes cannot establish those facts.
pub fn prepare(words: &[u32], args: &[Args], state: State) -> Result<Vec<Command>, Error> {
    if words.len() > MAX_WORDS {
        return Err(Error::TooLarge);
    }
    let packets = decode(words).map_err(Error::Decode)?;
    if packets.len() != args.len() {
        return Err(Error::ArgumentCount);
    }
    let (ready, mut index) = match state {
        State::BindingsOnly => (false, None),
        State::DrawReady { index } => (true, index),
    };
    let mut commands = Vec::with_capacity(packets.len());
    for (i, (packet, arg)) in packets.into_iter().zip(args).enumerate() {
        let invalid = Error::Arguments(i);
        let command = match (packet, arg) {
            // The map documents just these two mappings. The encoded byte
            // alone cannot distinguish them, and other pairs need evidence.
            (
                Packet::Topology(encoded),
                Args::Topology {
                    encoded: supplied,
                    fallback,
                },
            ) if encoded == *supplied && encoded == 4 && matches!(*fallback, 6 | 0x13) => {
                Command::Topology(u32::from(*fallback))
            }
            (Packet::Stencil(value), Args::None) => Command::Stencil(value),
            (Packet::Index { format, address }, Args::Index(view)) => {
                let expected = match format {
                    IndexFormat::U16 => 0x39,
                    IndexFormat::U32 => 0x2A,
                };
                if view.address != address || view.format != expected || !valid_index(view) {
                    return Err(invalid);
                }
                index = Some(*view);
                Command::Index(*view)
            }
            (Packet::Vertices(vertices), Args::Vertices(views)) => {
                if vertices.len() != views.len()
                    || !vertices.iter().zip(views).all(|(packet, view)| {
                        packet.address == view.address
                            && u32::from(packet.stride) == view.stride
                            && valid_vertex(view)
                    })
                {
                    return Err(invalid);
                }
                Command::Vertices(views.clone())
            }
            (
                Packet::Draw {
                    vertices,
                    instances,
                    first_vertex,
                    ..
                },
                Args::None,
            ) => {
                if !ready {
                    return Err(Error::DrawState(i));
                }
                if first_vertex.checked_add(vertices).is_none() {
                    return Err(Error::DrawRange(i));
                }
                Command::Draw {
                    vertices,
                    instances,
                    first: first_vertex,
                }
            }
            (
                Packet::DrawIndexed {
                    indices,
                    instances,
                    first_index,
                    base_vertex,
                    ..
                },
                Args::None,
            ) => {
                if !ready {
                    return Err(Error::DrawState(i));
                }
                let view = index.filter(valid_index).ok_or(Error::DrawState(i))?;
                let end = first_index
                    .checked_add(indices)
                    .ok_or(Error::DrawRange(i))?;
                if u64::from(end) * bytes_per_index(view.format).unwrap() > u64::from(view.size) {
                    return Err(Error::DrawRange(i));
                }
                Command::DrawIndexed {
                    indices,
                    instances,
                    first: first_index,
                    base: base_vertex,
                }
            }
            _ => return Err(invalid),
        };
        commands.push(command);
    }
    Ok(commands)
}

pub(super) fn record_with(
    words: &[u32],
    args: &[Args],
    state: State,
    record: impl FnOnce(&[Command]),
) -> Result<(), Error> {
    let commands = prepare(words, args, state)?;
    record(&commands);
    Ok(())
}

/// Record a preflighted batch through the production list table. An error
/// leaves the list untouched, so the caller may use its original fallback.
///
/// # Safety
/// A nonnull list must be a live, open graphics list of ours, on its sole
/// recording thread. The caller must establish the packet provenance,
/// exact sideband and state/lifetime conditions described in [prepare] and
/// [fixed::record]. In particular, vertex access validity requires the
/// actual input layout and index data; it cannot be inferred from a stride.
/// Full/light headers have the same fallback method; this API does not
/// manipulate any title inline-state flags or enable inline recording.
pub unsafe fn record(
    list: *const Object,
    words: &[u32],
    args: &[Args],
    state: State,
) -> Result<(), Error> {
    if list.is_null() {
        return Err(Error::NullList);
    }
    // SAFETY: the caller provides the live list and its state/lifetimes;
    // record_with calls this only after the entire batch validates.
    record_with(words, args, state, |commands| unsafe {
        fixed::record(list, commands)
    })
}
