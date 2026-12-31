//! The DDGI probes as the fog passes read them (`gi_air_vis.wesl`: outdoor fog and haze stay out of
//! enclosed rooms): one set of bindings for all of them, and what stands in while a view has no probes.
//!
//! The bindings sit in group 1 of every pass: beside its own in the composite and the translucent media
//! ([`layout_entries`], [`GiAir::entries`]), alone in the froxel inject and the valley march
//! ([`GiAir::layout`], [`GiAir::group`]).

use bevy_ecs::prelude::*;
use bevy_math::Vec4;
use bevy_pbr::{GiProbeVolumeUniform, GiProbeVolumeView};
use bevy_render::render_resource::binding_types::{sampler, storage_buffer_read_only, texture_2d, uniform_buffer};
use bevy_render::render_resource::{
    BindGroup, BindGroupEntry, BindGroupLayoutDescriptor, BindGroupLayoutEntries, BindGroupLayoutEntry, BindingResource, Buffer, BufferInitDescriptor, BufferUsages,
    Extent3d, FilterMode, PipelineCache, Sampler, SamplerBindingType, SamplerDescriptor, ShaderStages, TextureDescriptor, TextureDimension, TextureFormat,
    TextureSampleType, TextureUsages, TextureView, TextureViewDescriptor, UniformBuffer,
};
use bevy_render::renderer::{RenderDevice, RenderQueue};

/// The bindings of `gi_air_vis.wesl`: volume, irradiance, visibility, probe states, sampler.
// tunables: const (layout: the shader's bindings)
pub(crate) const BINDINGS: [u32; 5] = [16, 17, 18, 19, 20];

pub(crate) fn layout_entries(visible_to: ShaderStages) -> Vec<BindGroupLayoutEntry> {
    let [volume, irradiance, visibility, states, samp] = BINDINGS;
    BindGroupLayoutEntries::with_indices(
        visible_to,
        (
            (volume, uniform_buffer::<GiProbeVolumeUniform>(false)),
            (irradiance, texture_2d(TextureSampleType::default())),
            (visibility, texture_2d(TextureSampleType::default())),
            (states, storage_buffer_read_only::<Vec4>(false)),
            (samp, sampler(SamplerBindingType::Filtering)),
        ),
    )
    .to_vec()
}

/// Render world: the stand-ins of a view without probes (no cascades, so no texture is read), and the
/// layout of the passes that have the probes in a group of their own.
#[derive(Resource)]
pub(crate) struct GiAir {
    uniform: Buffer,
    states: Buffer,
    atlas: TextureView,
    sampler: Sampler,
    pub layout: BindGroupLayoutDescriptor,
}

impl FromWorld for GiAir {
    fn from_world(world: &mut World) -> Self {
        let device = world.resource::<RenderDevice>();
        let mut uniform = UniformBuffer::from(GiProbeVolumeUniform::default());
        uniform.write_buffer(device, world.resource::<RenderQueue>());
        let atlas = device.create_texture(&TextureDescriptor {
            label: Some("atmos_gi_none"),
            size: Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: TextureFormat::Rgba16Float,
            usage: TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        Self {
            uniform: uniform.buffer().expect("just written").clone(),
            states: device.create_buffer_with_data(&BufferInitDescriptor {
                label: Some("atmos_gi_none_states"),
                contents: &[0_u8; 16],
                usage: BufferUsages::STORAGE,
            }),
            atlas: atlas.create_view(&TextureViewDescriptor::default()),
            sampler: device.create_sampler(&SamplerDescriptor {
                label: Some("atmos_gi_none"),
                mag_filter: FilterMode::Linear,
                min_filter: FilterMode::Linear,
                ..SamplerDescriptor::default()
            }),
            layout: BindGroupLayoutDescriptor::new("atmos_gi_air", &layout_entries(ShaderStages::COMPUTE)),
        }
    }
}

impl GiAir {
    /// The view's probes, or the stand-ins.
    pub(crate) fn entries<'a>(&'a self, probes: Option<&'a GiProbeVolumeView>) -> [BindGroupEntry<'a>; 5] {
        let (uniform, irradiance, visibility, states, sampler) = probes.map_or((&self.uniform, &self.atlas, &self.atlas, &self.states, &self.sampler), |p| {
            (&p.0.uniform, &p.0.irradiance, &p.0.visibility, &p.0.states, &p.0.sampler)
        });
        let resources = [
            uniform.as_entire_binding(),
            BindingResource::TextureView(irradiance),
            BindingResource::TextureView(visibility),
            states.as_entire_binding(),
            BindingResource::Sampler(sampler),
        ];
        let mut bindings = BINDINGS.into_iter();
        resources.map(|resource| BindGroupEntry { binding: bindings.next().unwrap_or_default(), resource })
    }

    /// Those entries as a group of [`Self::layout`].
    pub(crate) fn group(&self, device: &RenderDevice, cache: &PipelineCache, probes: Option<&GiProbeVolumeView>) -> BindGroup {
        device.create_bind_group("atmos_gi_air", &cache.get_bind_group_layout(&self.layout), &self.entries(probes))
    }
}

/// The sampler's choice between probes (`gi_air_vis.wesl` `gi_air_sky_visibility`) in numbers. The twin takes
/// what the shader fetches; [`tests::the_twin_has_the_shaders_numbers`] ties its constants to the source.
#[cfg(test)]
mod tests {
    use ol_atmos::translucent::TranslucentGrid;
    use ol_atmos::FroxelSettings;

    const CRUSH: f32 = 0.2;
    const CONFIDENCE: f32 = 0.004;

    /// One of the 8 probes around a point: open sky it sees, its distance to the point, the moments of what
    /// it sees that way (mean, standard deviation), its trilinear weight.
    #[derive(Clone, Copy)]
    struct Probe {
        sky: f32,
        dist: f32,
        mean: f32,
        std_dev: f32,
        tri: f32,
    }

    impl Probe {
        /// Sees the point.
        fn open(sky: f32) -> Self {
            Self { sky, dist: 1.0, mean: 2.0, std_dev: 0.0, tri: 0.125 }
        }

        /// The point lies `behind` meters past what the probe sees.
        fn blocked(sky: f32, behind: f32, std_dev: f32) -> Self {
            Self { sky, dist: 1.0 + behind, mean: 1.0, std_dev, tri: 0.125 }
        }

        /// Chebyshev, cubed.
        fn raw(&self, spacing: f32) -> f32 {
            if self.dist <= self.mean {
                return 1.0;
            }
            let min_std = (0.03 * spacing).min(0.035);
            let second = self.mean * self.mean + self.std_dev * self.std_dev;
            let variance = (self.mean * self.mean - second).abs().max(min_std * min_std);
            let d = self.dist - self.mean;
            (variance / (variance + d * d)).powi(3)
        }
    }

    /// One cascade's answer, `None`: ask the next. `edge`: cells to its border, for the outermost one.
    fn cascade(spacing: f32, probes: &[Probe], edge: Option<f32>) -> Option<f32> {
        let (mut sky_sum, mut w_sum, mut tri_sum, mut raw_sum) = (0.0, 0.0, 0.0, 0.0);
        for p in probes.iter().filter(|p| p.tri > 0.0) {
            let raw = p.raw(spacing);
            tri_sum += p.tri;
            raw_sum += raw * p.tri;
            let w = p.tri * if raw < CRUSH { raw * raw * raw / (CRUSH * CRUSH) } else { raw };
            sky_sum += p.sky * w;
            w_sum += w;
        }
        (w_sum > 1e-6 && raw_sum > CONFIDENCE * tri_sum).then(|| {
            let vis = (sky_sum / w_sum).clamp(0.0, 1.0);
            edge.map_or(vis, |e| 1.0 + (vis - 1.0) * e.clamp(0.0, 1.0))
        })
    }

    /// `gi_fog_visibility`.
    fn fog(sky: f32) -> f32 {
        let t = ((sky.clamp(0.0, 1.0) - 0.06) / (0.28 - 0.06)).clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    }

    #[test]
    fn the_twin_has_the_shaders_numbers() {
        let shader = include_str!("shaders/gi_air_vis.wesl");
        for line in [
            "let min_var_s = min(0.03 * spacing, 0.035);",
            "raw_w = max(cheb * cheb * cheb, 0.0);",
            &format!("let crush = {CRUSH};"),
            "w *= w * w / (crush * crush);",
            &format!("if w_sum > 1e-6 && raw_sum > {CONFIDENCE} * tri_sum {{"),
            "vis = mix(1.0, vis, edge);",
            "return smoothstep(0.06, 0.28, saturate(sky_vis));",
        ] {
            assert!(shader.contains(line), "gi_air_vis.wesl: {line}");
        }
    }

    /// Only outdoor probes a meter behind the wall: no answer, never their full sky from a sliver of weight.
    #[test]
    fn outdoor_probes_behind_a_wall_are_no_answer() {
        let outdoors = [Probe::blocked(1.0, 1.0, 0.2); 8];
        let raw = outdoors[0].raw(1.0);
        assert!(raw > 1e-5 && raw < CONFIDENCE, "leaks a little: {raw}");
        assert_eq!(cascade(1.0, &outdoors, None), None);
        // The confidence by itself: weights that pass the sum's own floor.
        let near = [Probe { tri: 1.0, ..Probe::blocked(1.0, 0.471, 0.2) }];
        let raw = near[0].raw(1.0);
        assert!(raw * raw * raw / (CRUSH * CRUSH) > 1e-6 && raw < CONFIDENCE, "{raw}");
        assert_eq!(cascade(1.0, &near, None), None);
    }

    /// Four probes in the room, four outside that leak a tenth: the room's win, so no fog.
    #[test]
    fn indoor_probes_win_over_leaking_outdoor_ones() {
        // cheb^3 = 0.1 at a standard deviation of 0.2 m.
        let behind = 0.2 * (0.1_f32.powf(-1.0 / 3.0) - 1.0).sqrt();
        let (inside, outside) = (Probe::open(0.05), Probe::blocked(1.0, behind, 0.2));
        assert!((outside.raw(1.0) - 0.1).abs() < 1e-3, "{}", outside.raw(1.0));
        let mixed = [inside, inside, inside, inside, outside, outside, outside, outside];
        let sky = cascade(1.0, &mixed, None).expect("the room's probes see the point");
        assert!(fog(sky) <= 0.02, "sky {sky}, fog {}", fog(sky));
        // Without the crush a quarter of the fog would stand in the room.
        assert!(fog((0.05 + 0.1) / 1.1) > 0.25);
    }

    #[test]
    #[allow(clippy::float_cmp)] // clamped ends
    fn a_street_keeps_all_its_fog() {
        let sky = cascade(1.0, &[Probe::open(0.4); 8], None).expect("open");
        assert_eq!(fog(sky), 1.0);
    }

    /// The outermost cascade ends in open air: a room there fades out over the last cell.
    #[test]
    fn the_last_cascade_fades_to_open_air() {
        let at = |edge| cascade(14.0, &[Probe::open(0.0); 8], Some(edge)).expect("seen");
        assert!((at(0.0) - 1.0).abs() < 1e-6 && (at(0.5) - 0.5).abs() < 1e-6);
        assert!(at(1.0).abs() < 1e-6 && at(9.0).abs() < 1e-6);
    }

    /// `translucent_media.wesl` reads a segment's middle from the slices before its end: on every preset the
    /// way back fits its ring, and lands on half the distance.
    #[test]
    #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    fn the_media_slices_hold_every_segments_middle() {
        for (name, froxels) in [("medium", FroxelSettings::medium()), ("high", FroxelSettings::high()), ("ultra", FroxelSettings::ultra())] {
            let grid = TranslucentGrid::new(&froxels, crate::TRANSLUCENT_FOG_REACH.default_value());
            let half_shift = 2.0_f32.ln() * grid.size[2] as f32 / (grid.reach / grid.near).ln();
            println!("{name}: {} slices, the middle {half_shift} back", grid.size[2]);
            assert!(half_shift < 15.0, "{name}: {half_shift} slices back");
            for s in half_shift.ceil() as u32..grid.size[2] {
                let back = s as f32 - half_shift;
                let (lo, hi) = (back as u32, (back as u32 + 1).min(s));
                assert!(s - lo < 16, "{name}: slice {lo} left the ring at {s}");
                let half = 0.5 * grid.boundary(s);
                let (a, b) = (grid.boundary(lo), grid.boundary(hi));
                assert!(a <= half * 1.001 && half <= b * 1.001, "{name} {s}: {half} m not in {a}..{b}");
            }
        }
    }
}
