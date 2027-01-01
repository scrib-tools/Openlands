//! Cached static sun shadows (`openlands/docs/specs/shadows.md`), Bevy-free core math and
//! tunable declarations.
//!
//! Ported from Renzora (`crates/renzora_lighting/src/baked/cells.rs`, commit `0568699`,
//! MIT OR Apache-2.0): cascades `1..N` use a camera-centered, walk-padded orthographic box
//! ([`boxed_cascade`]) baked once for static casters and blitted into the live shadow map each
//! frame before dynamic movers draw on top. Cascade 0 stays live for near contact sharpness and
//! wind-swayed foliage.
//!
//! Additions over Renzora:
//! - Bit-exact `big_space` floating-origin rebase ([`CellBounds::shift_origin`]) so origin shifts
//!   never invalidate or rebake cached cascades.
//! - Exact orthographic AABB overlap test ([`ShadowBox::touches_aabb`]) for `StaticCastersChanged`
//!   invalidation boxes.

use glam::{Mat4, Quat, Vec2, Vec3, Vec4};
use ol_tunables::{AnyDef, Def, Effect, FeatureSwitch, Group, Lifetime, Source, def};

/// `shadow.sun.baked`: caches static shadow casters for sun cascades `1..N` in persistent depth
/// textures, blitting the cached depth each frame and drawing only dynamic movers live on top
/// (cascade 0 stays live).
// spec: openlands/docs/specs/shadows.md
pub const BAKED: Def<bool> = def!(bool "shadow.sun.baked" = false)
    .help("Cache static sun shadows in cascades 1..N and draw only moving casters live on top (cascade 0 stays live)")
    .source(Source::Industry(
        "Renzora baked sun cascades (commit 0568699); UE Cached CSM / VSM static-dynamic shadow split",
    ))
    .group(Group::Shadows)
    .lifetime(Lifetime::Live);

/// Feature switch on [`BAKED`] (console `ab shadow.sun.baked false,true` and Features panel).
// spec: openlands/docs/specs/shadows.md
pub const BAKED_SWITCH: FeatureSwitch = FeatureSwitch::new(&BAKED)
    .label("Baked static sun shadows")
    .effect(Effect::Skips)
    .at(file!(), line!());

/// Tunables declared by this module.
pub const TUNABLES: &[&dyn AnyDef] = &[&BAKED];

/// Room to walk before a new box is needed, as a fraction of the cascade's reach.
// tunables: const (Renzora walk-margin fraction for baked cascade radius)
pub const ROOM: f32 = 0.2;
/// Minimum walk room in meters so short cascades are not rebaked every step.
// tunables: const (Renzora minimum walk margin in meters)
pub const LEAST_ROOM: f32 = 4.0;
/// Fraction of walk room consumed before pre-baking the replacement box.
// tunables: const (Renzora walk-margin preload fraction)
pub const REDRAW_AT: f32 = 0.6;
/// Seconds the sun must stay still before baking a cascade.
// tunables: const (Renzora sun-rotation settle delay before baking)
pub const SUN_SETTLE_SECONDS: f32 = 0.5;
/// Minimum seconds between rebakes of one cascade triggered by static caster changes.
// tunables: const (Renzora minimum interval between invalidated rebakes)
pub const OUTDATED_SECONDS: f32 = 0.5;
/// Seconds after the last newly loaded image before rebaking cascades captured without it.
// tunables: const (Renzora texture-arrival settle delay before rebake)
pub const TEXTURE_SECONDS: f32 = 2.0;

/// Orthographic projection matrices and texel size for a baked cascade (mirrors `bevy_light::Cascade`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BakedCascadeFit {
    pub world_from_cascade: Mat4,
    pub clip_from_cascade: Mat4,
    pub clip_from_world: Mat4,
    pub texel_size: f32,
}

/// Walk-padded orthographic half-extent for a cascade covering `reach` meters around the camera.
#[must_use]
pub fn padded_radius(reach: f32) -> f32 {
    (reach + (reach * ROOM).max(LEAST_ROOM)).ceil()
}

/// Builds a direction-independent, texel-snapped orthographic cascade covering a sphere of `radius`
/// meters around `center` for a directional light oriented by `rotation`.
///
/// Reverse-Z: clip Z = 1 at the sun-facing near plane, 0 at the far plane.
#[must_use]
pub fn boxed_cascade(rotation: Quat, center: Vec3, radius: f32, texels: u32) -> BakedCascadeFit {
    let world_from_light = Mat4::from_quat(rotation);
    let light_from_world = world_from_light.transpose();
    let diameter = 2.0 * radius;
    #[allow(clippy::cast_precision_loss, reason = "shadow map size <= 8192 fits exactly in f32")]
    let texel_size = diameter / texels.max(1) as f32;
    let center_light = light_from_world.transform_point3(center);
    let near = Vec3::new(
        (center_light.x / texel_size).floor() * texel_size,
        (center_light.y / texel_size).floor() * texel_size,
        // Light looks down -Z, so the near plane is the high side.
        center_light.z + radius,
    );
    let cascade_from_world = Mat4::from_cols(
        light_from_world.x_axis,
        light_from_world.y_axis,
        light_from_world.z_axis,
        (-near).extend(1.0),
    );
    let clip_from_cascade = Mat4::from_cols(
        Vec4::new(1.0 / radius, 0.0, 0.0, 0.0),
        Vec4::new(0.0, 1.0 / radius, 0.0, 0.0),
        Vec4::new(0.0, 0.0, 1.0 / diameter, 0.0),
        Vec4::new(0.0, 0.0, 1.0, 1.0),
    );
    BakedCascadeFit {
        world_from_cascade: Mat4::from_cols(
            world_from_light.x_axis,
            world_from_light.y_axis,
            world_from_light.z_axis,
            world_from_light * near.extend(1.0),
        ),
        clip_from_cascade,
        clip_from_world: clip_from_cascade * cascade_from_world,
        texel_size,
    }
}

/// Geometry and validity metadata for one baked cascade cell.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CellBounds {
    pub center: Vec3,
    pub radius: f32,
    pub rotation: Quat,
    pub texels: u32,
    pub fit: BakedCascadeFit,
}

impl CellBounds {
    /// Creates a new padded cell centered on `eye` covering `reach` meters in every direction.
    #[must_use]
    pub fn new(rotation: Quat, eye: Vec3, reach: f32, texels: u32) -> Self {
        let radius = padded_radius(reach);
        Self {
            center: eye,
            radius,
            rotation,
            texels,
            fit: boxed_cascade(rotation, eye, radius, texels),
        }
    }

    /// Whether every point within `reach` meters of `eye` lies inside this cell.
    #[must_use]
    pub fn covers(&self, eye: Vec3, reach: f32) -> bool {
        self.center.distance(eye) + reach <= self.radius
    }

    /// Whether this cell matches the light rotation and shadow-map resolution.
    #[must_use]
    pub fn fits(&self, rotation: Quat, texels: u32) -> bool {
        self.rotation == rotation && self.texels == texels
    }

    /// Whether `eye` has used more than [`REDRAW_AT`] of this cell's walk room.
    #[must_use]
    pub fn nearly_left(&self, eye: Vec3, reach: f32) -> bool {
        self.center.distance(eye) > REDRAW_AT * (self.radius - reach).max(0.0)
    }

    /// Shifts the cell in render space by `delta` (`p_new = p_old + delta`) when `big_space`
    /// rebases the floating origin, preserving clip coordinates without rebaking.
    pub fn shift_origin(&mut self, delta: Vec3) {
        if delta == Vec3::ZERO {
            return;
        }
        self.center += delta;
        self.fit.world_from_cascade.w_axis += delta.extend(0.0);
        self.fit.clip_from_world *= Mat4::from_translation(-delta);
    }

    /// The sun-open shadow volume for overlap tests.
    #[must_use]
    pub fn shadow_box(&self) -> ShadowBox {
        ShadowBox::new(&self.fit)
    }
}

/// The region of render space whose casters can shadow a cascade: its orthographic box, open
/// toward the sun (`p.z >= 0` in reverse-Z) because tall occluders toward the sun still cast in.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ShadowBox {
    pub clip_from_world: Mat4,
    /// Clip units per meter across (x/y) and along (z) the light.
    pub scale: Vec2,
}

impl ShadowBox {
    #[must_use]
    pub fn new(fit: &BakedCascadeFit) -> Self {
        Self::from_matrices(fit.clip_from_world, fit.clip_from_cascade)
    }

    #[must_use]
    pub fn from_matrices(clip_from_world: Mat4, clip_from_cascade: Mat4) -> Self {
        Self {
            clip_from_world,
            scale: Vec2::new(clip_from_cascade.x_axis.x.abs(), clip_from_cascade.z_axis.z.abs()),
        }
    }

    /// Whether a sphere `(center, radius)` can cast a shadow into this cascade.
    #[must_use]
    pub fn touches_sphere(&self, center: Vec3, radius: f32) -> bool {
        if !radius.is_finite() {
            return true;
        }
        let p = self.clip_from_world.transform_point3(center);
        let across = 1.0 + radius * self.scale.x;
        p.x.abs() <= across && p.y.abs() <= across && p.z >= -radius * self.scale.y
    }

    /// Whether a world-space AABB `(min, max)` can cast a shadow into this cascade.
    #[must_use]
    pub fn touches_aabb(&self, min: Vec3, max: Vec3) -> bool {
        if !min.is_finite() || !max.is_finite() {
            return true;
        }
        let center = 0.5 * (min + max);
        let half = 0.5 * (max - min).abs();
        let m = self.clip_from_world;
        let p = m.transform_point3(center);
        let ex = m.x_axis.x.abs() * half.x + m.y_axis.x.abs() * half.y + m.z_axis.x.abs() * half.z;
        let ey = m.x_axis.y.abs() * half.x + m.y_axis.y.abs() * half.y + m.z_axis.y.abs() * half.z;
        let ez = m.x_axis.z.abs() * half.x + m.y_axis.z.abs() * half.y + m.z_axis.z.abs() * half.z;
        p.x.abs() <= 1.0 + ex && p.y.abs() <= 1.0 + ey && p.z >= -ez
    }
}

/// Inputs to [`should_rebake`].
#[derive(Clone, Copy, Debug)]
pub struct RebakeCheck {
    pub now: f32,
    pub sun_moved_at: f32,
    pub eye: Vec3,
    pub reach: f32,
    pub asked_at: f32,
    pub outdated: bool,
    pub texture_at: f32,
}

/// Whether an active cell should schedule a replacement bake now.
#[must_use]
pub fn should_rebake(bounds: Option<&CellBounds>, input: RebakeCheck) -> bool {
    if input.now - input.sun_moved_at < SUN_SETTLE_SECONDS {
        return false;
    }
    let Some(cell) = bounds else {
        return true;
    };
    let age = input.now - input.asked_at;
    cell.nearly_left(input.eye, input.reach)
        || (input.outdated && age >= OUTDATED_SECONDS)
        || (input.texture_at > input.asked_at && input.now - input.texture_at >= TEXTURE_SECONDS)
}

#[cfg(test)]
mod tests {
    use super::*;

    const TEXELS: u32 = 2048;

    fn sun() -> Quat {
        Quat::from_rotation_y(0.65) * Quat::from_rotation_x(-0.85)
    }

    #[test]
    fn boxed_cascade_covers_sphere_and_is_invertible() {
        let eye = Vec3::new(12.3, 4.5, -67.8);
        for rotation in [Quat::IDENTITY, sun(), Quat::from_rotation_y(2.0)] {
            let fit = boxed_cascade(rotation, eye, 40.0, TEXELS);
            for dir in [Vec3::X, Vec3::Y, Vec3::Z, Vec3::ONE.normalize()] {
                for sign in [1.0, -1.0] {
                    let p = fit.clip_from_world.project_point3(eye + dir * sign * 39.9);
                    assert!(
                        p.x.abs() <= 1.0 && p.y.abs() <= 1.0 && (0.0..=1.0).contains(&p.z),
                        "point outside box: {p}"
                    );
                }
            }
            // Reverse Z: closer to the sun has greater clip depth.
            let light_dir = rotation * Vec3::NEG_Z;
            let toward = fit.clip_from_world.project_point3(eye - light_dir).z;
            let away = fit.clip_from_world.project_point3(eye + light_dir).z;
            assert!(toward > away, "reverse-Z violated: {toward} <= {away}");

            let world_from_clip = fit.world_from_cascade * fit.clip_from_cascade.inverse();
            assert!((world_from_clip * fit.clip_from_world).abs_diff_eq(Mat4::IDENTITY, 1e-3));
        }
    }

    /// Bit-exact / floating-origin rebase invariance: shifting render space by `delta` maps
    /// `p + delta` to the exact same clip XY and reverse-Z depth with zero rebakes.
    #[test]
    fn origin_shift_preserves_clip_coordinates_exactly() {
        let eye = Vec3::new(37.5, 11.25, -84.0);
        let original = CellBounds::new(sun(), eye, 45.0, TEXELS);
        let delta = Vec3::new(-256.0, 32.0, 512.0);
        let mut shifted = original;
        shifted.shift_origin(delta);

        assert_eq!(shifted.center, original.center + delta);
        assert!(shifted.covers(eye + delta, 45.0));
        assert!(shifted.fits(sun(), TEXELS));
        assert!(!shifted.nearly_left(eye + delta, 45.0));

        for offset in [
            Vec3::ZERO,
            Vec3::new(10.0, -4.0, 22.0),
            Vec3::new(-30.0, 18.0, -15.0),
            Vec3::new(41.0, 2.5, 9.0),
        ] {
            let p_old = eye + offset;
            let p_new = p_old + delta;
            let clip_old = original.fit.clip_from_world.project_point3(p_old);
            let clip_new = shifted.fit.clip_from_world.project_point3(p_new);
            assert!(
                (clip_old - clip_new).abs().max_element() < 1e-5,
                "clip mismatch for {offset}: old={clip_old:?} new={clip_new:?}"
            );
        }

        let world_from_clip = shifted.fit.world_from_cascade * shifted.fit.clip_from_cascade.inverse();
        assert!((world_from_clip * shifted.fit.clip_from_world).abs_diff_eq(Mat4::IDENTITY, 1e-3));
    }

    #[test]
    fn shadow_box_sphere_and_aabb_tests_are_open_toward_sun() {
        let bounds = CellBounds::new(sun(), Vec3::ZERO, 10.0, TEXELS);
        let b = bounds.shadow_box();
        let light_dir = sun() * Vec3::NEG_Z;

        assert!(b.touches_sphere(Vec3::ZERO, 0.5));
        assert!(b.touches_sphere(-light_dir * 500.0, 0.5), "occluder toward sun casts in");
        assert!(!b.touches_sphere(light_dir * 30.0, 0.5), "behind far plane does not cast");
        assert!(!b.touches_sphere(sun() * Vec3::X * 25.0, 0.5));
        assert!(b.touches_sphere(Vec3::ONE * 1e4, f32::INFINITY), "unknown bounds stay conservative");

        // AABB tests match the sun-open volume.
        assert!(b.touches_aabb(Vec3::splat(-1.0), Vec3::splat(1.0)));
        assert!(b.touches_aabb(-light_dir * 200.0 - Vec3::ONE, -light_dir * 200.0 + Vec3::ONE));
        assert!(!b.touches_aabb(light_dir * 40.0 - Vec3::ONE, light_dir * 40.0 + Vec3::ONE));
        assert!(!b.touches_aabb(sun() * Vec3::X * 40.0 - Vec3::ONE, sun() * Vec3::X * 40.0 + Vec3::ONE));
    }

    #[test]
    fn walk_margin_and_sun_step_invalidation_rules() {
        let reach = 30.0;
        let bounds = CellBounds::new(sun(), Vec3::ZERO, reach, TEXELS);
        // Padded radius = ceil(30 + max(6, 4)) = 36 -> 6 m walk room.
        assert!((bounds.radius - 36.0).abs() < 1e-6);
        assert!(bounds.covers(Vec3::X * 5.9, reach));
        assert!(!bounds.covers(Vec3::X * 6.1, reach));
        assert!(!bounds.nearly_left(Vec3::X * 3.0, reach));
        assert!(bounds.nearly_left(Vec3::X * 4.0, reach));

        // Sun moving within settle window blocks baking.
        let base = RebakeCheck {
            now: 10.0,
            sun_moved_at: 9.8,
            eye: Vec3::ZERO,
            reach,
            asked_at: 5.0,
            outdated: true,
            texture_at: 0.0,
        };
        assert!(!should_rebake(Some(&bounds), base));
        assert!(!should_rebake(None, base));

        // Once settled, outdated triggers only after OUTDATED_SECONDS.
        let settled = RebakeCheck { sun_moved_at: 8.0, ..base };
        assert!(should_rebake(Some(&bounds), settled));
        assert!(!should_rebake(
            Some(&bounds),
            RebakeCheck { asked_at: 9.8, ..settled }
        ));

        // Clean cell inside walk margin does not rebake.
        let steady = RebakeCheck { outdated: false, eye: Vec3::X * 2.0, ..settled };
        assert!(!should_rebake(Some(&bounds), steady));
        // Walking past REDRAW_AT schedules a replacement bake.
        assert!(should_rebake(Some(&bounds), RebakeCheck { eye: Vec3::X * 4.0, ..steady }));
        // A 0.1 degree sun step invalidates `fits`.
        let stepped = sun() * Quat::from_rotation_y(0.1_f32.to_radians());
        assert!(!bounds.fits(stepped, TEXELS));
    }
}
