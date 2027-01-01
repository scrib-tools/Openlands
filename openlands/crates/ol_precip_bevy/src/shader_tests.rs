//! `shaders/precip.wesl` without a GPU or a picture: linked by `wesl` against the vendored `bevy_pbr`, as
//! Bevy's shader cache does, and validated by naga (the `ol_surface_bevy` shader-test pattern).

use std::borrow::Cow;
use std::path::PathBuf;

use wesl::syntax::{ModulePath, PathOrigin};

const CRATE: &str = env!("CARGO_MANIFEST_DIR");
const MODULE: &str = "ol_precip_bevy::shaders::precip";

/// Bevy's integer defs the shaders read through `constants::` (desktop values; only their
/// presence and type matter here).
const CONSTANTS: &str = "\
const MATERIAL_BIND_GROUP = 3;
const MAX_CASCADES_PER_LIGHT = 4;
const MAX_DIRECTIONAL_LIGHTS = 10;
const MAX_RECT_LIGHTS = 16;
const PER_OBJECT_BUFFER_BATCH_SIZE = 64;
const SAMPLES_PER_SLICE_SIDE = 3;
const SLICE_COUNT = 3;
const SORTED_FRAGMENT_MAX_COUNT = 8;
const SCREEN_SPACE_SPECULAR_TRANSMISSION_BLUR_TAPS = 8;
const TONEMAPPING_LUT_TEXTURE_BINDING_INDEX = 20;
const TONEMAPPING_LUT_SAMPLER_BINDING_INDEX = 21;
";

/// Module paths to files: the vendored Bevy crates, the fog module and this crate.
struct Files;

impl Files {
    fn root(package: &str) -> Option<PathBuf> {
        let crates = PathBuf::from(CRATE).join("..");
        match package {
            "bevy_pbr" | "bevy_render" | "bevy_core_pipeline" => Some(crates.join("../vendor").join(package).join("src")),
            "ol_render_order_bevy" | "ol_precip_bevy" => Some(crates.join(package).join("src")),
            _ => None,
        }
    }
}

impl wesl::Resolver for Files {
    fn resolve_source<'a>(&'a self, path: &ModulePath) -> Result<Cow<'a, str>, wesl::error::ResolveError> {
        let missing = |why: &str| wesl::error::ResolveError::ModuleNotFound(path.clone(), why.to_string());
        let PathOrigin::Package(package) = &path.origin else {
            return Err(missing("not a package path"));
        };
        // Imports from inside a package arrive as `importer/package` (bevy_shader canonical_path).
        let package = package.rsplit('/').next().unwrap_or(package);
        if package == "constants" && path.components.is_empty() {
            return Ok(Cow::Borrowed(CONSTANTS));
        }
        let mut file = Self::root(package).ok_or_else(|| missing("unknown package"))?;
        for c in &path.components {
            file.push(c);
        }
        for ext in ["wesl", "wgsl"] {
            if let Ok(src) = std::fs::read_to_string(file.with_extension(ext)) {
                return Ok(Cow::Owned(src));
            }
        }
        Err(missing(&format!("no file {}", file.display())))
    }

    /// As `bevy_shader`'s resolver: `importer/package` is `package` (one module, one type).
    fn canonical_path(&self, path: &ModulePath) -> ModulePath {
        match &path.origin {
            PathOrigin::Package(p) if p.contains('/') => ModulePath {
                origin: PathOrigin::Package(p.rsplit('/').next().unwrap_or(p).to_string()),
                components: path.components.clone(),
            },
            _ => path.clone(),
        }
    }
}

/// Links the precipitation shader with `defs` on and validates the result; the error names the defs.
fn compile(defs: &[&str]) -> Result<String, String> {
    let mut parts = MODULE.split("::");
    let path = ModulePath {
        origin: PathOrigin::Package(parts.next().unwrap().to_string()),
        components: parts.map(str::to_string).collect(),
    };
    let mut options = wesl::CompileOptions { imports: true, condcomp: true, visibility: false, strip: true, ..Default::default() };
    for d in defs {
        options.features.flags.insert((*d).to_string(), true.into());
    }
    let wgsl = wesl::compile(&path, &options, &Files)
        .map_err(|e| format!("{defs:?}: link: {}", e.diagnostic().render_plain()))?
        .to_string();
    let parsed = naga::front::wgsl::parse_str(&wgsl).map_err(|e| format!("{defs:?}: parse: {}", e.emit_to_string(&wgsl)))?;
    naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
        .validate(&parsed)
        .map_err(|e| format!("{defs:?}: validate: {}", e.emit_to_string(&wgsl)))?;
    Ok(wgsl)
}

#[test]
fn precipitation_shader_compiles_and_exposes_its_colour() {
    let sky = ["ATMOSPHERE", "ENVIRONMENT_MAP", "DISTANCE_FOG", "VIEW_PROJECTION_PERSPECTIVE", "AVAILABLE_STORAGE_BUFFER_BINDINGS__GE_3"];
    for defs in [&[][..], &sky[..]] {
        let wgsl = compile(defs).unwrap_or_else(|e| panic!("{e}"));
        // The colour is nits (`PrecipParams::color`): the one place it is read as a colour, times the exposure.
        assert!(wgsl.contains("light * ") && wgsl.contains("exposure, alpha)"), "{defs:?}: the linked colour");
    }
    let src = include_str!("shaders/precip.wesl");
    assert_eq!(src.matches("precip.color.rgb").count(), 1);
    assert!(src.contains("vec4<f32>(in.light * view.exposure, alpha)"));
    // A drop asks four texels of the roof map: one alone let rain in through seams.
    assert!(src.contains("i < 4") && src.contains("top = max(top, textureLoad(occ_map, texel, 0))"));
}

/// RO-6 reactive mask entry point (`precip.wesl` `fn reactive`) compiles behind `PRECIP_REACTIVE`
/// while leaving a single `@fragment` entry point in each variant for `entry_point: None` pipelines.
#[test]
fn precipitation_reactive_mask_entry_point_compiles() {
    let default_wgsl = compile(&[]).unwrap_or_else(|e| panic!("{e}"));
    let default_parsed = naga::front::wgsl::parse_str(&default_wgsl).expect("default wgsl parses");
    assert_eq!(
        default_parsed.entry_points.iter().filter(|ep| ep.stage == naga::ShaderStage::Fragment).count(),
        1,
        "default precip.wesl variant must have exactly 1 @fragment entry point"
    );

    let wgsl = compile(&["PRECIP_REACTIVE"]).unwrap_or_else(|e| panic!("{e}"));
    let parsed = naga::front::wgsl::parse_str(&wgsl).expect("reactive wgsl parses");
    assert_eq!(
        parsed.entry_points.iter().filter(|ep| ep.stage == naga::ShaderStage::Fragment).count(),
        1,
        "PRECIP_REACTIVE variant must have exactly 1 @fragment entry point"
    );
    assert!(
        parsed.entry_points.iter().any(|ep| ep.name == "reactive" && ep.stage == naga::ShaderStage::Fragment),
        "precip.wesl exports @fragment fn reactive under PRECIP_REACTIVE"
    );
    let src = include_str!("shaders/precip.wesl");
    assert!(src.contains("fn reactive(in: VertexOutput) -> @location(0) f32"));
    assert!(src.contains("return saturate(alpha * 4.0);"));
}
