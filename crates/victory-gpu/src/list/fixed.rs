//! Typed recording of an already validated fixed-command batch through the
//! list's current method table. No inline put pointer is exposed.

use super::{This, object};
pub use crate::draw::{IndexView, VertexView};

#[derive(Clone, Debug, PartialEq)]
pub enum Command {
    Topology(u32),
    Stencil(u32),
    Index(IndexView),
    Vertices(Vec<VertexView>),
    Draw {
        vertices: u32,
        instances: u32,
        first: u32,
    },
    DrawIndexed {
        indices: u32,
        instances: u32,
        first: u32,
        base: i32,
    },
}

/// Record in order through the same slots as the existing inline fallbacks.
/// This retains normal, thin and census-table behavior and copies view
/// descriptors at the call just as the existing methods do.
///
/// # Safety
/// `list` must be a live, open graphics list of ours, exclusively recorded
/// by the caller, with the required pipeline, bindings and resource state
/// already established. All commands and their resource lifetimes must be
/// valid for the existing list methods; all referenced memory must remain
/// valid as those methods require. The caller has preflighted the batch.
pub unsafe fn record(list: *const object::Object, commands: &[Command]) {
    for command in commands {
        // SAFETY: these are the typed fallback slots shared by both list
        // layouts, and the caller guarantees a live graphics list.
        unsafe {
            match command {
                Command::Topology(v) => {
                    object::method::<extern "system" fn(This, u32)>(list, 0xA0)(list, *v)
                }
                Command::Stencil(v) => {
                    object::method::<extern "system" fn(This, u32)>(list, 0xC0)(list, *v)
                }
                Command::Index(v) => object::method::<extern "system" fn(This, *const IndexView)>(
                    list, 0x178,
                )(list, v),
                Command::Vertices(v) => {
                    object::method::<extern "system" fn(This, u32, u32, *const VertexView)>(
                        list, 0x180,
                    )(list, 0, v.len() as u32, v.as_ptr())
                }
                Command::Draw {
                    vertices,
                    instances,
                    first,
                } => object::method::<extern "system" fn(This, u32, u32, u32, u32)>(list, 0x60)(
                    list, *vertices, *instances, *first, 0,
                ),
                Command::DrawIndexed {
                    indices,
                    instances,
                    first,
                    base,
                } => object::method::<extern "system" fn(This, u32, u32, u32, i32, u32)>(
                    list, 0x68,
                )(list, *indices, *instances, *first, *base, 0),
            }
        }
    }
}
