//! Fog on blended translucent surfaces for any host (render-order.md RO-4).
//!
//! The fog composite runs on the depth buffer before the transparent pass, so
//! alpha-blended and additive surfaces (foliage without an alpha test, energy
//! fields, glows, glass, particles) draw over it unfogged at any distance. As
//! in UE and Frostbite, each translucent material fogs itself from the froxel
//! volume at its own screen position and distance: [`FogTranslucentsPlugin`]
//! swaps every blended `StandardMaterial` for a [`FroxelFogMaterial`] (blend:
//! dimmed + in-scatter; additive: dimmed only, so a glow fades with the
//! transmittance and adds no fog light). The fog material also carries the
//! shadow policy (rule 4: translucents don't cast).
//!
//! One fogged copy per source material, swapped onto the entity; a host's
//! material animation keeps changing the source, and every change is copied
//! over. Hosts that don't want it simply don't add the plugin.

use std::collections::{HashMap, HashSet};

use bevy_app::{App, Plugin, PostUpdate};
use bevy_asset::{AssetEvent, AssetId, Assets, Handle};
use bevy_ecs::prelude::*;
use bevy_image::Image;
use bevy_light::NotShadowCaster;
use bevy_pbr::{MeshMaterial3d, StandardMaterial};
use bevy_material::AlphaMode;

use crate::{FroxelFogExt, FroxelFogMaterial, FroxelVolume};
use ol_render_order_bevy::{RenderOrderPlugin, TranslucentMedium};

/// Swaps blended `StandardMaterial`s for the fogged [`FroxelFogMaterial`]
/// (needs `AtmosPlugin`'s [`FroxelVolume`]).
pub struct FogTranslucentsPlugin;

impl Plugin for FogTranslucentsPlugin {
    fn build(&self, app: &mut App) {
        if app.world().contains_resource::<Assets<bevy_shader::Shader>>() && !app.is_plugin_added::<RenderOrderPlugin>() {
            app.add_plugins(RenderOrderPlugin);
        }
        app.init_resource::<Fogged>().add_systems(PostUpdate, (swap, sync).chain());
    }
}

/// Keeps the source `StandardMaterial` handle alive on swapped entities so uncached blended
/// materials aren't dropped when `MeshMaterial3d<StandardMaterial>` is removed (live emitter
/// sliders and material animations keep syncing through [`sync`], and the source frees cleanly
/// once the last entity despawns).
#[derive(Component, Clone, Debug)]
pub struct SourceStandardMaterial(pub Handle<StandardMaterial>);

/// The fogged copy of each blended source material.
#[derive(Resource, Default)]
struct Fogged(HashMap<AssetId<StandardMaterial>, Handle<FroxelFogMaterial>>);


fn blended(m: &StandardMaterial) -> bool {
    matches!(m.alpha_mode, AlphaMode::Blend | AlphaMode::Add | AlphaMode::Premultiplied | AlphaMode::Multiply)
}

/// Puts the fogged copy on every entity drawing a blended `StandardMaterial`
/// (retried while the material isn't loaded yet).
#[allow(clippy::too_many_arguments)] // a system's parameters
fn swap(
    mut commands: Commands,
    changed: Query<(Entity, &MeshMaterial3d<StandardMaterial>), Changed<MeshMaterial3d<StandardMaterial>>>,
    all: Query<(&MeshMaterial3d<StandardMaterial>, Has<SourceStandardMaterial>)>,
    standard: Res<Assets<StandardMaterial>>,
    mut fog_materials: ResMut<Assets<FroxelFogMaterial>>,
    mut images: ResMut<Assets<Image>>,
    volume: Res<FroxelVolume>,
    medium: Option<Res<TranslucentMedium>>,
    mut fogged: ResMut<Fogged>,
    mut pending: Local<Vec<Entity>>,
    mut fallback_medium: Local<Option<Handle<Image>>>,
) {
    let ext = match medium.as_deref() {
        Some(m) => FroxelFogExt::with_medium(&volume, m),
        None if images.contains(&volume.medium) => FroxelFogExt::new(&volume),
        None => {
            let handle = fallback_medium.get_or_insert_with(|| images.add(crate::transparent::clear_medium_image())).clone();
            FroxelFogExt { params: volume.params, volume: volume.image.clone(), medium: handle }
        }
    };
    let retry = std::mem::take(&mut *pending);
    let mut seen = HashSet::new();
    for entity in changed.iter().map(|(e, _)| e).chain(retry) {
        if !seen.insert(entity) {
            continue;
        }
        let Ok((material, had_source)) = all.get(entity) else { continue };
        let Some(base) = standard.get(&material.0) else {
            pending.push(entity);
            continue;
        };
        if !blended(base) {
            if had_source {
                commands
                    .entity(entity)
                    .try_remove::<(MeshMaterial3d<FroxelFogMaterial>, SourceStandardMaterial, NotShadowCaster)>();
            }
            continue;
        }
        let handle = fogged
            .0
            .entry(material.id())
            .or_insert_with(|| fog_materials.add(FroxelFogMaterial { base: base.clone(), extension: ext.clone() }))
            .clone();
        // The marker too (rule 4): the material casts none, and without it shadow-map
        // visibility and caster tracking (lamp cache) still treat the mesh as a caster.
        commands
            .entity(entity)
            .try_remove::<MeshMaterial3d<StandardMaterial>>()
            .try_insert((MeshMaterial3d(handle), SourceStandardMaterial(material.0.clone()), NotShadowCaster));
    }
}

/// Copies changed source materials (NIF controllers: alpha, colour, UV) into
/// their fogged copies, and forgets sources that are gone.
fn sync(
    mut events: MessageReader<AssetEvent<StandardMaterial>>,
    standard: Res<Assets<StandardMaterial>>,
    mut fog_materials: ResMut<Assets<FroxelFogMaterial>>,
    mut fogged: ResMut<Fogged>,
) {
    for event in events.read() {
        match event {
            AssetEvent::Modified { id } => {
                if let (Some(handle), Some(base)) = (fogged.0.get(id), standard.get(*id))
                    && let Some(mut m) = fog_materials.get_mut(handle)
                {
                    m.base = base.clone();
                }
            }
            AssetEvent::Removed { id } => {
                fogged.0.remove(id);
            }
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use bevy_app::App;
    use bevy_asset::{AssetApp, AssetPlugin};
    use bevy::color::Color;
    use bevy_image::Image;
    use bevy_pbr::{MeshMaterial3d, StandardMaterial};

    use super::*;

    /// Swapping an uncached blended `StandardMaterial` keeps its source handle alive on the entity
    /// (`SourceStandardMaterial`) so live mutations still sync to `FroxelFogMaterial`, binds a valid
    /// `NO_MEDIUM` `TranslucentMedium` by default (never Bevy's 1×1 white fallback), cleans up when
    /// replaced by an opaque material, and frees the source once the entity despawns.
    #[test]
    fn uncached_blended_material_stays_alive_syncs_and_frees_on_despawn() {
        let mut app = App::new();
        app.add_plugins((bevy::MinimalPlugins, AssetPlugin::default()))
            .init_asset::<bevy_shader::Shader>()
            .init_asset::<Image>()
            .init_asset::<StandardMaterial>()
            .init_asset::<FroxelFogMaterial>()
            .init_resource::<FroxelVolume>()
            .add_plugins(FogTranslucentsPlugin);
        let default_medium = app.world().resource::<TranslucentMedium>().texels.clone();
        assert_ne!(default_medium, Handle::default(), "RenderOrderPlugin creates a real 3x1 NO_MEDIUM image");
        let med_img = app.world().resource::<Assets<Image>>().get(&default_medium).unwrap();
        assert_eq!(med_img.texture_descriptor.size.width, ol_render_order_bevy::MEDIUM_TEXELS);

        let src_id = {
            let handle = app.world_mut().resource_mut::<Assets<StandardMaterial>>().add(StandardMaterial {
                base_color: Color::srgba(1.0, 0.5, 0.25, 0.6),
                alpha_mode: AlphaMode::Blend,
                ..StandardMaterial::default()
            });
            let id = handle.id();
            // Only the entity owns the strong handle (uncached material).
            app.world_mut().spawn(MeshMaterial3d(handle));
            id
        };

        app.update();
        app.update();

        assert!(app.world().resource::<Assets<StandardMaterial>>().get(src_id).is_some(), "source material stays alive while entity exists");
        let (entity, fog_mat, src_comp) = {
            let mut q = app.world_mut().query::<(Entity, &MeshMaterial3d<FroxelFogMaterial>, &SourceStandardMaterial)>();
            let (e, f, s) = q.single(app.world()).expect("entity swapped to FroxelFogMaterial with SourceStandardMaterial");
            (e, f.0.clone(), s.0.id())
        };
        assert_eq!(src_comp, src_id);
        assert!(app.world().entity(entity).contains::<NotShadowCaster>());
        assert_eq!(app.world().resource::<Assets<FroxelFogMaterial>>().get(&fog_mat).unwrap().extension.medium, default_medium);

        // Mutating the source material still reaches the fogged copy.
        app.world_mut().resource_mut::<Assets<StandardMaterial>>().get_mut(src_id).unwrap().base_color = Color::srgba(0.2, 0.8, 0.4, 0.5);
        app.update();
        assert_eq!(
            app.world().resource::<Assets<FroxelFogMaterial>>().get(&fog_mat).unwrap().base.base_color,
            Color::srgba(0.2, 0.8, 0.4, 0.5),
            "live modification synced to FroxelFogMaterial"
        );

        // Replacing a swapped entity's material with an opaque one cleans up the fogged components.
        let opaque = app.world_mut().resource_mut::<Assets<StandardMaterial>>().add(StandardMaterial::default());
        app.world_mut().entity_mut(entity).insert(MeshMaterial3d(opaque));
        app.update();
        app.update();
        assert!(!app.world().entity(entity).contains::<MeshMaterial3d<FroxelFogMaterial>>(), "opaque replacement strips FroxelFogMaterial");
        assert!(!app.world().entity(entity).contains::<SourceStandardMaterial>(), "opaque replacement strips SourceStandardMaterial");
        assert!(!app.world().entity(entity).contains::<NotShadowCaster>(), "opaque replacement strips NotShadowCaster");
        assert!(app.world().resource::<Assets<StandardMaterial>>().get(src_id).is_none(), "source freed once last entity stops using it");
        assert!(!app.world().resource::<Fogged>().0.contains_key(&src_id), "removed source evicted from Fogged");
    }
}
