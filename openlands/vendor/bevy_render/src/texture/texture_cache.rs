use crate::{
    render_resource::{Texture, TextureView},
    renderer::RenderDevice,
};
use bevy_ecs::{prelude::ResMut, resource::Resource};
use bevy_platform::collections::{hash_map::Entry, HashMap};
use wgpu::{TextureDescriptor, TextureViewDescriptor};

/// The internal representation of a [`CachedTexture`] used to track whether it was recently used
/// and is currently taken.
struct CachedTextureMeta {
    texture: Texture,
    default_view: TextureView,
    taken: bool,
    frames_since_last_use: usize,
}

/// A cached GPU [`Texture`] with corresponding [`TextureView`].
///
/// This is useful for textures that are created repeatedly (each frame) in the rendering process
/// to reduce the amount of GPU memory allocations.
#[derive(Clone)]
pub struct CachedTexture {
    pub texture: Texture,
    pub default_view: TextureView,
}

// openlands patch (own, oxide: texture cache retention)
// Ported from Oxide (`third_party/bevy_render/src/texture/texture_cache.rs`, commit `0f3f098`,
// MIT OR Apache-2.0): textures requested intermittently (shelter/canopy/probe captures) were
// dropped after 3 frames and reallocated on every redraw (~10 ms spike).
/// Frames a texture that nobody asks for is kept.
const KEPT: usize = 3;

/// Frames a texture of a kind that was let go and asked for again within as many frames is kept.
const KEPT_IF_WANTED_AGAIN: usize = 240;

/// Maximum GPU memory (bytes) held by textures waiting past [`KEPT`] frames, capping retention
/// during window resize churn.
const WAITING_BYTES: u64 = 128 << 20;

/// This resource caches textures that are created repeatedly in the rendering process and
/// are only required for one frame.
#[derive(Resource, Default)]
pub struct TextureCache {
    textures: HashMap<TextureDescriptor<'static>, Vec<CachedTextureMeta>>,
    // openlands patch (own, oxide: texture cache retention)
    /// Frames since a texture of this kind was let go, and whether one was asked for since.
    let_go: HashMap<TextureDescriptor<'static>, (usize, bool)>,
}

impl TextureCache {
    /// Retrieves a texture that matches the `descriptor`. If no matching one is found a new
    /// [`CachedTexture`] is created.
    pub fn get(
        &mut self,
        render_device: &RenderDevice,
        descriptor: TextureDescriptor<'static>,
    ) -> CachedTexture {
        // openlands patch (own, oxide: texture cache retention)
        let let_go = &mut self.let_go;
        let mut made = |descriptor: &TextureDescriptor<'static>| {
            if let Some((_, wanted_again)) = let_go.get_mut(descriptor) {
                *wanted_again = true;
            }
        };
        match self.textures.entry(descriptor) {
            Entry::Occupied(mut entry) => {
                for texture in entry.get_mut().iter_mut() {
                    if !texture.taken {
                        texture.frames_since_last_use = 0;
                        texture.taken = true;
                        return CachedTexture {
                            texture: texture.texture.clone(),
                            default_view: texture.default_view.clone(),
                        };
                    }
                }

                made(entry.key());
                let texture = render_device.create_texture(&entry.key().clone());
                let default_view = texture.create_view(&TextureViewDescriptor::default());
                entry.get_mut().push(CachedTextureMeta {
                    texture: texture.clone(),
                    default_view: default_view.clone(),
                    frames_since_last_use: 0,
                    taken: true,
                });
                CachedTexture {
                    texture,
                    default_view,
                }
            }
            Entry::Vacant(entry) => {
                made(entry.key());
                let texture = render_device.create_texture(entry.key());
                let default_view = texture.create_view(&TextureViewDescriptor::default());
                entry.insert(vec![CachedTextureMeta {
                    texture: texture.clone(),
                    default_view: default_view.clone(),
                    taken: true,
                    frames_since_last_use: 0,
                }]);
                CachedTexture {
                    texture,
                    default_view,
                }
            }
        }
    }

    /// Returns `true` if the texture cache contains no textures.
    pub fn is_empty(&self) -> bool {
        self.textures.is_empty()
    }

    /// Updates the cache and only retains recently used textures.
    pub fn update(&mut self) {
        // openlands patch (own, oxide: texture cache retention)
        let let_go = &mut self.let_go;
        let_go.retain(|_, (frames, _)| {
            *frames += 1;
            *frames < KEPT_IF_WANTED_AGAIN
        });
        let mut waiting = 0;
        self.textures.retain(|descriptor, textures| {
            let waits = let_go
                .get(descriptor)
                .is_some_and(|(_, wanted_again)| *wanted_again);
            let count = textures.len();
            textures.retain_mut(|texture| {
                texture.frames_since_last_use += 1;
                texture.taken = false;
                if texture.frames_since_last_use < KEPT {
                    return true;
                }
                let fits = waits && texture.frames_since_last_use < KEPT_IF_WANTED_AGAIN;
                waiting += u64::from(fits) * bytes_of(descriptor);
                fits && waiting <= WAITING_BYTES
            });
            if waits && !textures.is_empty() {
                // As long as there is one its kind is known.
                let_go.insert(descriptor.clone(), (0, true));
            } else if textures.len() < count {
                let_go.insert(descriptor.clone(), (0, false));
            }
            !textures.is_empty()
        });
    }
}

// openlands patch (own, oxide: texture cache retention)
/// Approximate GPU bytes of a cached texture descriptor.
fn bytes_of(descriptor: &TextureDescriptor) -> u64 {
    let size = descriptor.size;
    let texel = descriptor.format.block_copy_size(None).unwrap_or(4);
    u64::from(size.width)
        * u64::from(size.height)
        * u64::from(size.depth_or_array_layers)
        * u64::from(texel * descriptor.sample_count)
}

/// Updates the [`TextureCache`] to only retains recently used textures.
pub fn update_texture_cache_system(mut texture_cache: ResMut<TextureCache>) {
    texture_cache.update();
}
