//! Time-sliced sky environment map (sky-lighting.md "Environment map refresh").
//!
//! Bevy 0.20 re-filters a `GeneratedEnvironmentMapLight` (the sky's
//! `AtmosphereEnvironmentMapLight`) every frame: a copy, a mip chain and the
//! irradiance and radiance convolutions, ~0.8 ms of GPU at 1440p on a laptop
//! RTX 4060 (Nsight, scrib perf.md). The sky changes slowly, so engines
//! refresh sky captures at a lower rate (UE sky light real-time capture time
//! slicing, HDRP reflection probe update modes). Here the filtered maps keep
//! their last result and are refreshed every [`EnvMapRefresh`] frames: the
//! generator's systems only run for render entities that carry Bevy's
//! `RenderEnvironmentMap`, so on the other frames it is removed right after
//! extraction. A camera is always filtered on the first frame it is seen.

use bevy_app::App;
use bevy_ecs::entity::EntityHashSet;
use bevy_ecs::prelude::*;
use bevy_math::Vec3;
use bevy_pbr::generate::RenderEnvironmentMap;
use bevy_render::extract_resource::{ExtractResource, ExtractResourcePlugin};
use bevy_render::{Render, RenderApp, RenderSystems};

/// Re-filter the sky environment map every this many frames (1: every frame,
/// Bevy's behaviour). A graphics setting.
#[derive(Resource, Clone, Copy, Debug, PartialEq, Eq)]
pub struct EnvMapRefresh(pub u32);

impl ExtractResource<RenderApp> for EnvMapRefresh {
    type Source = Self;

    fn extract_resource(source: &Self) -> Self {
        *source
    }
}

impl Default for EnvMapRefresh {
    fn default() -> Self {
        Self(8)
    }
}

/// Render-world snapshot of sky exposure and sun direction so clock or weather jumps force an
/// immediate environment-map re-filter instead of waiting up to `EnvMapRefresh` frames.
#[derive(Resource, Clone, Copy, Debug, Default, PartialEq)]
struct EnvMapSkyStamp {
    ev100: f32,
    sun_dir: Vec3,
}

impl ExtractResource<RenderApp> for EnvMapSkyStamp {
    type Source = crate::CurrentSky;

    fn extract_resource(source: &Self::Source) -> Self {
        Self { ev100: source.0.ev100, sun_dir: source.0.sun.direction }
    }
}

fn sky_stamp_jumped(prev: EnvMapSkyStamp, curr: EnvMapSkyStamp) -> bool {
    (curr.ev100 - prev.ev100).abs() > 0.25
        || curr.sun_dir.normalize_or_zero().dot(prev.sun_dir.normalize_or_zero()) < 0.9985
}

pub(crate) fn build(app: &mut App) {
    app.init_resource::<EnvMapRefresh>()
        .add_plugins((
            ExtractResourcePlugin::<EnvMapRefresh>::default(),
            ExtractResourcePlugin::<EnvMapSkyStamp>::default(),
        ));
    if let Some(render_app) = app.get_sub_app_mut(RenderApp) {
        render_app.add_systems(Render, skip_env_map_filtering.in_set(RenderSystems::CreateViews));
    }
}

fn skip_env_map_filtering(
    mut commands: Commands,
    refresh: Option<Res<EnvMapRefresh>>,
    stamp: Option<Res<EnvMapSkyStamp>>,
    maps: Query<Entity, With<RenderEnvironmentMap>>,
    mut frame: Local<u32>,
    mut seen: Local<EntityHashSet>,
    mut prev_stamp: Local<Option<EnvMapSkyStamp>>,
) {
    let every = refresh.map_or(1, |r| r.0.max(1));
    let jumped = match (stamp.as_deref().copied(), *prev_stamp) {
        (Some(curr), Some(prev)) => sky_stamp_jumped(prev, curr),
        _ => false,
    };
    if let Some(curr) = stamp.as_deref().copied() {
        *prev_stamp = Some(curr);
    }
    let due = jumped || frame.is_multiple_of(every);
    *frame = frame.wrapping_add(1);
    for entity in &maps {
        if !seen.insert(entity) && !due {
            commands.entity(entity).remove::<RenderEnvironmentMap>();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sky_stamp_jump_triggers_immediate_env_map_refresh() {
        let noon = EnvMapSkyStamp { ev100: 14.0, sun_dir: Vec3::Y };
        let night = EnvMapSkyStamp { ev100: 4.5, sun_dir: Vec3::NEG_Y };
        let tiny_drift = EnvMapSkyStamp {
            ev100: 14.05,
            sun_dir: Vec3::new(1f32.to_radians().sin(), 1f32.to_radians().cos(), 0.0),
        };
        let sun_snap = EnvMapSkyStamp {
            ev100: 14.0,
            sun_dir: Vec3::new(5f32.to_radians().sin(), 5f32.to_radians().cos(), 0.0),
        };
        let ev_jump = EnvMapSkyStamp { ev100: 13.5, sun_dir: Vec3::Y };

        assert!(!sky_stamp_jumped(noon, noon));
        assert!(!sky_stamp_jumped(noon, tiny_drift));
        assert!(sky_stamp_jumped(noon, night));
        assert!(sky_stamp_jumped(noon, sun_snap));
        assert!(sky_stamp_jumped(noon, ev_jump));
    }
}
