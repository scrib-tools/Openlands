use std::borrow::Cow;

use bevy::prelude::*;
use bevy::render::render_resource::ShaderType;
use ol_tunables_bevy::{SetBy, SetTunable, TunablesPlugin};
use wesl::syntax::{ModulePath, PathOrigin};

use crate::{GroundFogCamera, GroundFogDraw, GroundFogParams, GroundFogPlugin, GroundFogSettings, GroundFogStats};

/// Validates `shaders/fluid.wgsl` with naga and checks all 8 compute entry points & uniform layout.
#[test]
fn fluid_compute_shader_compiles_and_matches_uniform_layout() {
    let src = include_str!("shaders/fluid.wgsl");
    let module = naga::front::wgsl::parse_str(src).map_err(|e| e.emit_to_string(src)).expect("fluid.wgsl parses");
    naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
        .validate(&module)
        .map_err(|e| e.emit_to_string(src))
        .expect("fluid.wgsl validates");
    for entry in ["splat_vel", "splat_dens", "curl", "advect_vel", "divergence", "pressure", "project", "advect_density"] {
        assert!(module.entry_points.iter().any(|e| e.name == entry), "missing entry point {entry}");
    }
    let span = module.types.iter().find_map(|(_, t)| match &t.inner {
        naga::TypeInner::Struct { span, .. } if t.name.as_deref() == Some("FluidParams") => Some(u64::from(*span)),
        _ => None,
    });
    assert_eq!(span, Some(crate::sim::FluidParamsGpu::min_size().get()));
}

/// Validates `shaders/ground_fog.wesl` syntax & uniform struct size using a minimal stub resolver for Bevy PBR imports.
struct StubResolver;

impl wesl::Resolver for StubResolver {
    fn resolve_source<'a>(&'a self, path: &ModulePath) -> Result<Cow<'a, str>, wesl::error::ResolveError> {
        let last = path.components.last().map(String::as_str);
        match last {
            Some("ground_fog") => Ok(Cow::Borrowed(include_str!("shaders/ground_fog.wesl"))),
            Some("translucent_fog") => Ok(Cow::Borrowed(
                "const FOG_BLEND: u32 = 0u;\n\
                 fn view_fog(vol: texture_3d<f32>, s: sampler, p: vec4<f32>, m: texture_2d<f32>, wfc: mat4x4<f32>, uv: vec2<f32>, cam: vec3<f32>, pos: vec3<f32>, exp: f32) -> vec4<f32> { return vec4<f32>(0.0, 0.0, 0.0, 1.0); }\n\
                 fn view_fog_apply(c: vec4<f32>, fog: vec4<f32>, mode: u32) -> vec4<f32> { return c; }\n",
            )),
            Some("mesh_view_bindings") => Ok(Cow::Borrowed(
                "struct View { world_position: vec3<f32>, exposure: f32, clip_from_view: mat4x4<f32>, world_from_clip: mat4x4<f32>, main_pass_viewport: vec4<f32> }\n\
                 @group(0) @binding(0) var<uniform> view: View;\n",
            )),
            Some("mesh_types") => Ok(Cow::Borrowed("const MESH_FLAGS_SHADOW_RECEIVER_BIT: u32 = 1u;\n")),
            Some("pbr_types") => Ok(Cow::Borrowed(
                "const STANDARD_MATERIAL_FLAGS_ALPHA_MODE_BLEND: u32 = 1u;\n\
                 struct Mat { base_color: vec4<f32>, perceptual_roughness: f32, metallic: f32, reflectance: vec3<f32>, flags: u32 }\n\
                 struct PbrInput { material: Mat, frag_coord: vec4<f32>, world_position: vec4<f32>, world_normal: vec3<f32>, N: vec3<f32>, V: vec3<f32>, is_orthographic: bool, flags: u32 }\n\
                 fn pbr_input_new() -> PbrInput { var p: PbrInput; return p; }\n",
            )),
            Some("pbr_functions") => Ok(Cow::Borrowed(
                "import bevy_pbr::render::pbr_types::PbrInput;\n\
                 fn apply_pbr_lighting(p: PbrInput) -> vec4<f32> { return p.material.base_color; }\n\
                 fn calculate_view(pos: vec4<f32>, ortho: bool) -> vec3<f32> { return vec3<f32>(0.0, 1.0, 0.0); }\n",
            )),
            Some("view_transformations") => Ok(Cow::Borrowed(
                "fn position_world_to_clip(p: vec3<f32>) -> vec4<f32> { return vec4<f32>(p, 1.0); }\n\
                 fn depth_ndc_to_view_z(z: f32) -> f32 { return z; }\n",
            )),
            Some("utils") => Ok(Cow::Borrowed(
                "fn prepass_depth(frag_coord: vec4<f32>, sample_index: u32) -> f32 { return 0.5; }\n",
            )),
            Some("constants") => Ok(Cow::Borrowed("const MATERIAL_BIND_GROUP: u32 = 2u;\n")),
            _ => Err(wesl::error::ResolveError::ModuleNotFound(path.clone(), "stub".to_string())),
        }
    }
}

struct LocalResolver(String);

impl wesl::Resolver for LocalResolver {
    fn resolve_source<'a>(&'a self, path: &ModulePath) -> Result<Cow<'a, str>, wesl::error::ResolveError> {
        if path.components.last().map(String::as_str) == Some("ground_fog") {
            return Ok(Cow::Borrowed(&self.0));
        }
        StubResolver.resolve_source(path)
    }
}

#[test]
fn ground_fog_material_shader_links_validates_and_matches_params_layout() {
    let path = ModulePath {
        origin: PathOrigin::Package("ol_ground_fog_bevy".into()),
        components: vec!["shaders".into(), "ground_fog".into()],
    };
    let src = include_str!("shaders/ground_fog.wesl").replace("constants::MATERIAL_BIND_GROUP", "2");
    for prepass in [wesl::Feature::Disable, wesl::Feature::Enable] {
        let mut options = wesl::CompileOptions { imports: true, condcomp: true, visibility: false, strip: true, ..Default::default() };
        options.features.flags.insert("DEPTH_PREPASS".into(), prepass);
        let wgsl = wesl::compile(&path, &options, &LocalResolver(src.clone()))
            .map_err(|e| e.diagnostic().render_plain())
            .expect("links")
            .to_string();
        let module = naga::front::wgsl::parse_str(&wgsl).map_err(|e| e.emit_to_string(&wgsl)).expect("parses");
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
            .validate(&module)
            .map_err(|e| e.emit_to_string(&wgsl))
            .expect("validates");
        let span = module.types.iter().find_map(|(_, t)| match &t.inner {
            naga::TypeInner::Struct { span, .. } if t.name.as_deref().is_some_and(|n| n.contains("GroundFogParams")) => Some(u64::from(*span)),
            _ => None,
        });
        assert_eq!(span, Some(GroundFogParams::min_size().get()));
        assert!(module.entry_points.iter().any(|e| e.name == "vertex"));
        assert!(module.entry_points.iter().any(|e| e.name == "fragment"));
    }
}

#[test]
fn off_by_default_and_tunable_overrides_update_live_settings() {
    let mut app = App::new();
    app.add_plugins((MinimalPlugins, AssetPlugin::default(), TransformPlugin, TunablesPlugin))
        .init_asset::<Mesh>()
        .init_asset::<Image>()
        .init_asset::<Shader>()
        .add_plugins(GroundFogPlugin);
    app.world_mut().spawn((GroundFogCamera, Transform::from_xyz(0.0, 2.0, 5.0)));
    app.update();

    assert!(!app.world().resource::<GroundFogSettings>().enabled);
    let vis = *app.world_mut().query_filtered::<&Visibility, With<GroundFogDraw>>().single(app.world()).expect("draw entity");
    assert_eq!(vis, Visibility::Hidden);

    app.world_mut().write_message(SetTunable::new("ground_fog.enabled", "true", SetBy::Console));
    app.world_mut().write_message(SetTunable::new("ground_fog.layers", "10", SetBy::Console));
    app.world_mut().write_message(SetTunable::new("ground_fog.vorticity", "15.0", SetBy::Console));
    app.update();
    app.update();

    let s = *app.world().resource::<GroundFogSettings>();
    assert!(s.enabled);
    assert_eq!(s.layers, 10);
    assert!((s.vorticity - 15.0).abs() < 1e-4);
    let vis = *app.world_mut().query_filtered::<&Visibility, With<GroundFogDraw>>().single(app.world()).expect("draw entity");
    assert_eq!(vis, Visibility::Visible);

    // Turning back off hides the draw and resets stats.
    app.world_mut().write_message(SetTunable::new("ground_fog.enabled", "false", SetBy::Console));
    app.update();
    app.update();
    let vis = *app.world_mut().query_filtered::<&Visibility, With<GroundFogDraw>>().single(app.world()).expect("draw entity");
    assert_eq!(vis, Visibility::Hidden);
    assert_eq!(*app.world().resource::<GroundFogStats>(), GroundFogStats::default());
}
