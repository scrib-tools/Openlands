//! Headless shader validation (WESL + Naga) and Rust/WGSL layout checks for the terrain RVT
//! (`compress.wesl`, `feedback.wesl`, `page_render.wesl`, `rvt.wesl`, and `terrain.wesl`).

use std::borrow::Cow;
use std::path::PathBuf;

use ol_terrain::rvt::{BORDER, HEADER_BYTES, PAGE, REQUEST_CAPACITY, SCRATCH_BLOCKS, SLOT};
use wesl::syntax::{ModulePath, PathOrigin};

use super::requests::parse_request_bytes;

const CRATE: &str = env!("CARGO_MANIFEST_DIR");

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

struct Files;

impl wesl::Resolver for Files {
    fn resolve_source<'a>(&'a self, path: &ModulePath) -> Result<Cow<'a, str>, wesl::error::ResolveError> {
        let missing = |why: &str| wesl::error::ResolveError::ModuleNotFound(path.clone(), why.to_string());
        let PathOrigin::Package(package) = &path.origin else {
            return Err(missing("not a package path"));
        };
        let package = package.rsplit('/').next().unwrap_or(package);
        if package == "constants" && path.components.is_empty() {
            return Ok(Cow::Borrowed(CONSTANTS));
        }
        let crates = PathBuf::from(CRATE).join("..");
        let vendor = crates.join("../vendor");
        let mut file = match package {
            "bevy_pbr" | "bevy_render" | "bevy_core_pipeline" => vendor.join(package).join("src"),
            "ol_terrain_bevy" | "ol_surface_bevy" | "ol_render_order_bevy" | "ol_bigworld_bevy" => {
                crates.join(package).join("src")
            }
            _ => return Err(missing("unknown package")),
        };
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

fn compile(module: &str, defs: &[&str]) -> Result<String, String> {
    let mut parts = module.split("::");
    let path = ModulePath {
        origin: PathOrigin::Package(parts.next().unwrap_or_default().to_string()),
        components: parts.map(str::to_string).collect(),
    };
    let mut options = wesl::CompileOptions {
        imports: true,
        condcomp: true,
        visibility: false,
        strip: true,
        ..Default::default()
    };
    for d in defs {
        options.features.flags.insert((*d).to_string(), true.into());
    }
    let wgsl = wesl::compile(&path, &options, &Files)
        .map_err(|e| format!("{module} {defs:?}: link: {}", e.diagnostic().render_plain()))?
        .to_string();
    let parsed = naga::front::wgsl::parse_str(&wgsl)
        .map_err(|e| format!("{module} {defs:?}: parse: {}", e.emit_to_string(&wgsl)))?;
    naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
        .validate(&parsed)
        .map_err(|e| format!("{module} {defs:?}: validate: {}", e.emit_to_string(&wgsl)))?;
    Ok(wgsl)
}

#[test]
fn compress_shader_validates_and_matches_rust_constants() {
    let src = include_str!("compress.wesl");
    assert!(src.contains(&format!("const SIDE: u32 = {SCRATCH_BLOCKS}u;")));
    let parsed = naga::front::wgsl::parse_str(src)
        .unwrap_or_else(|e| panic!("compress.wesl parse:\n{}", e.emit_to_string(src)));
    naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
        .validate(&parsed)
        .unwrap_or_else(|e| panic!("compress.wesl validate:\n{}", e.emit_to_string(src)));
}

#[test]
fn feedback_shader_links_validates_and_has_no_immediates() {
    let src = include_str!("feedback.wesl");
    assert!(src.contains(&format!("const REQUEST_CAPACITY: u32 = {REQUEST_CAPACITY}u;")));
    let wgsl = compile("ol_terrain_bevy::rvt::feedback", &[]).unwrap_or_else(|e| panic!("{e}"));
    assert!(!wgsl.contains("var<immediate>"), "feedback shader must not require Features::IMMEDIATES");
    assert!(wgsl.contains("fn rvt_feedback"));
}

#[test]
fn page_render_shader_links_and_validates() {
    let wgsl = compile("ol_terrain_bevy::rvt::page_render", &["RVT_PAGE_RENDER"])
        .unwrap_or_else(|e| panic!("{e}"));
    assert!(wgsl.contains("fn vertex") && wgsl.contains("fn fragment"));
    assert!(wgsl.contains("terrain_surface_ground"));
}

#[test]
fn terrain_shader_with_rvt_links_validates_and_header_layout_matches() {
    let rvt_src = include_str!("../shaders/rvt.wesl");
    assert!(rvt_src.contains(&format!("const RVT_PAGE: f32 = {PAGE}.0;")));
    assert!(rvt_src.contains(&format!("const RVT_BORDER: f32 = {BORDER}.0;")));
    assert!(rvt_src.contains(&format!("const RVT_SLOT: f32 = {SLOT}.0;")));

    let defs = ["GROUND_WINDOW", "SAND_LOOK", "SURFACE_WEATHER", "ENVIRONMENT_MAP"];
    let wgsl = compile("ol_terrain_bevy::shaders::terrain", &defs).unwrap_or_else(|e| panic!("{e}"));
    assert!(wgsl.contains("rvt_sample") && wgsl.contains("terrain_cliff_overlay"));

    // Verify `RvtGpuParams.page_table` byte offset matches Rust `HEADER_BYTES` (224).
    let module = naga::front::wgsl::parse_str(&wgsl).expect("parse linked terrain wgsl");
    let (_, ty) = module
        .types
        .iter()
        .find(|(_, t)| t.name.as_deref().is_some_and(|n| n.ends_with("RvtGpuParams")))
        .expect("RvtGpuParams in linked terrain wgsl");
    let naga::TypeInner::Struct { members, span } = &ty.inner else {
        panic!("RvtGpuParams is not a struct");
    };
    let page_table = members
        .iter()
        .find(|m| m.name.as_deref() == Some("page_table"))
        .expect("page_table field");
    assert_eq!(page_table.offset as usize, HEADER_BYTES, "WGSL vs Rust RVT header bytes");
    assert_eq!(*span as usize, HEADER_BYTES + 16, "WGSL RvtGpuParams 16B-aligned min_binding_size");

    let mut images = bevy_asset::Assets::default();
    let mut buffers = bevy_asset::Assets::default();
    let dummy = super::RvtAssets::new_dummy(&mut images, &mut buffers);
    let dummy_bytes = buffers.get(&dummy.params).map_or(0, |b| match &b.data {
        bevy_render::storage::ShaderBufferData::Uninitialized(size) => usize::try_from(*size).unwrap_or(0),
        bevy_render::storage::ShaderBufferData::Initialized { buffer_size, .. } => {
            usize::try_from(*buffer_size).unwrap_or(0)
        }
    });
    assert!(
        dummy_bytes >= *span as usize,
        "dummy RvtGpuParams buffer ({dummy_bytes} B) < WGSL min_binding_size ({span} B)"
    );
}

#[test]
fn parse_request_bytes_clamps_to_capacity_and_buffer_length() {
    let encode = |words: &[u32]| {
        let mut out = Vec::with_capacity(words.len() * 4);
        for &w in words {
            out.extend_from_slice(&w.to_ne_bytes());
        }
        out
    };
    assert!(parse_request_bytes(&[]).is_empty());
    assert!(parse_request_bytes(&encode(&[0, 9, 10])).is_empty());
    assert_eq!(parse_request_bytes(&encode(&[2, 11, 22, 33])), vec![11, 22]);
    assert_eq!(parse_request_bytes(&encode(&[999, 7, 8])), vec![7, 8]);
}
