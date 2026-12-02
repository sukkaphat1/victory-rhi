//! Host work that a host library records into a title's command list in
//! place of a console one (DLSS in place of the title's FidelityFX
//! upscaling, `crate::streamline`): the title textures' host copies in the
//! states the library is told, prepared as a compute shader's inputs would
//! be, and what was written.
//!
//! Ported from DexNom's fork (DexNom/VIctory, `crates/victory-gpu/src/external.rs`,
//! GPL-3.0-or-later); the work runs where the title's list is translated
//! (`crate::list::external`, also with `VICTORY_THIN=1`).

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

use crate::host::HostList;
use crate::object::This;

/// A title texture's host copy, moved to the host resource `state` in
/// `list`, and the state it is in: `state` without the bits the host copy
/// cannot take (see `host::legal_state`). What the list records next finds
/// it there and must leave it there. The list holds the texture until it is
/// reset. `None` for a buffer.
pub(crate) fn host_texture(list: &HostList, resource: This, state: u32) -> Option<(ID3D12Resource, u32)> {
    let copy = crate::resource::host_copy(resource)?;
    let texture = copy.texture.clone();
    if crate::texture::ahead::publication_deferred(&copy)
        && !crate::texture::upload(list, resource, &texture)
    {
        return None;
    }
    crate::list::ensure_state_copy(list, copy, state);
    let state = crate::host::legal_state(&texture, state);
    Some((texture, state))
}

/// Prepares a title-authored input with the alias, upload and depth twin
/// rules a compute shader's resource view has in the renderer.
pub(crate) fn prepare_input(list: &HostList, resource: This) -> Option<()> {
    let texture = crate::resource::host_resource(resource)?;
    let aliased = crate::resource::alias_of(resource).is_some_and(|source| crate::texture::alias(list, resource, source));
    if !aliased && (crate::resource::ahead_publication_deferred(resource) || crate::texture::title_written(texture)) {
        if !crate::texture::upload(list, resource, texture) {
            return None;
        }
    }
    list.twin_use(resource, false, false);
    Some(())
}

/// The library wrote `resource` on the host: its contents are there, not in
/// title memory.
pub(crate) fn output_written(list: &HostList, resource: This, native: &ID3D12Resource) {
    use windows::core::Interface;
    // An external recorder must not attribute a write to a newly allocated
    // replacement at the same guest address.
    // External recorders use the ordinary generation even when a
    // read-only sparse snapshot coexists for private shader tables.
    if let Some(copy) = crate::resource::existing_ordinary_copy(resource)
        && copy.texture.as_raw() == native.as_raw()
    {
        if crate::resource::texture_subresources(resource) == Some(1) {
            crate::texture::full_host_write(list, resource, &copy);
        } else {
            crate::texture::host_written_on_list(list, resource, &copy, crate::host::TextureWrite::Subresource(0));
        }
    }
}

/// Sends what the title submitted (the line of submissions first) and
/// settles it, before a library lets go of resources the GPU may still use.
pub(crate) fn finish_submitted() {
    crate::queue::before_sync();
    crate::host::settle_for_fence();
}
