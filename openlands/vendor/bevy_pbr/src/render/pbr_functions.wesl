import package::{
    render::{
        pbr_types,
        pbr_bindings,
        mesh_view_bindings as view_bindings,
        mesh_view_types,
        pbr_lighting as lighting,
        pbr_lighting::{LAYER_BASE, LAYER_CLEARCOAT},
        clustered_forward as clustering,
        shadows,
        pbr_ambient as ambient,
        view_transformations,
        utils,
        mesh_types::{
            MESH_FLAGS_SHADOW_RECEIVER_BIT,
            MESH_FLAGS_SIGN_DETERMINANT_MODEL_3X3_BIT,
            MESH_FLAGS_TRANSMITTED_SHADOW_RECEIVER_BIT,
        },
    },
    ssr::raymarch,
};
import package::render::mesh_view_bindings::globals;
import package::render::view_transformations::{position_world_to_ndc};
import bevy_render::maths::{E, powsafe};
import bevy_render::view::apply_hdr_ceiling; // openlands patch (bevyengine/bevy#26211)

@if(STANDARD_MATERIAL_SPECULAR_TRANSMISSION) import package::transmission;

@if(IRRADIANCE_VOLUME) import package::light_probe::irradiance_volume;
// openlands patch (own, GI)
@if(SURFACE_WEATHER) import ol_surface_bevy::view::{surface_sky_visibility, surface_sky_visibility_through, surface_sky_bounce}; // openlands patch (own, SW)

@if(GI_PROBES) import package::render::gi_probes;
@if(STANDARD_MATERIAL_SHEEN) import package::render::pbr_sheen::{sheen_albedo, sheen_cover}; // openlands patch (own, PA-13: sheen)
@if(STANDARD_MATERIAL_LIGHT_THROUGH) import package::render::pbr_through::{light_through, evenly_through}; // openlands patch (own, BG-634: light seen through)

@if(MESHLET_MESH_MATERIAL_PASS) import package::meshlet::visibility_buffer_resolve::VertexOutput;
@elif(PREPASS_PIPELINE) import package::prepass::io::VertexOutput;
@else import package::render::forward_io::VertexOutput;

@if(ENVIRONMENT_MAP) import package::light_probe::environment_map;

@if(TONEMAP_IN_SHADER) import bevy_core_pipeline::tonemapping::{tone_mapping, screen_space_dither};


/// Biasing info needed to sample from a texture. How this is done depends on
/// whether we're rendering meshlets or regular meshes.
struct SampleBias {
    @if(MESHLET_MESH_MATERIAL_PASS)
    ddx_uv: vec2<f32>,
    @if(MESHLET_MESH_MATERIAL_PASS)
    ddy_uv: vec2<f32>,
    @else   // MESHLET_MESH_MATERIAL_PASS
    mip_bias: f32,
}

/// This is the standard 4x4 ordered dithering pattern from [1].
///
/// We can't use `array<vec4<u32>, 4>` because they can't be indexed dynamically
/// due to Naga limitations. So instead we pack into a single `vec4` and extract
/// individual bytes.
///
/// [1]: https://en.wikipedia.org/wiki/Ordered_dithering#Threshold_map
const DITHER_THRESHOLD_MAP: vec4<u32> = vec4(
    0x0a020800,
    0x060e040c,
    0x09010b03,
    0x050d070f
);

/// Processes a visibility range dither value and discards the fragment if
/// needed.
///
/// Visibility ranges, also known as HLODs, are crossfades between different
/// levels of detail.
///
/// The `dither` value ranges from [-16, 16]. When zooming out, positive values
/// are used for meshes that are in the process of disappearing, while negative
/// values are used for meshes that are in the process of appearing. In other
/// words, when the camera is moving backwards, the `dither` value counts up from
/// -16 to 0 when the object is fading in, stays at 0 while the object is
/// visible, and then counts up to 16 while the object is fading out.
/// Distinguishing between negative and positive values allows the dither
/// patterns for different LOD levels of a single mesh to mesh together properly.
@if(VISIBILITY_RANGE_DITHER)
fn visibility_range_dither(frag_coord: vec4<f32>, dither: i32) {
    // If `dither` is 0, the object is visible.
    if (dither == 0) {
        return;
    }

    // If `dither` is less than -15 or greater than 15, the object is culled.
    if (dither <= -16 || dither >= 16) {
        discard;
    }

    // Otherwise, check the dither pattern.
    let coords = vec2<u32>(floor(frag_coord.xy)) % 4u;
    let threshold = i32((DITHER_THRESHOLD_MAP[coords.y] >> (coords.x * 8)) & 0xff);
    if ((dither >= 0 && dither + threshold >= 16) || (dither < 0 && 1 + dither + threshold <= 0)) {
        discard;
    }
}

fn alpha_discard(material_flags: u32, alpha_cutoff: f32, output_color: vec4<f32>) -> vec4<f32> {
    var color = output_color;
    let alpha_mode = material_flags & pbr_types::STANDARD_MATERIAL_FLAGS_ALPHA_MODE_RESERVED_BITS;
    if alpha_mode == pbr_types::STANDARD_MATERIAL_FLAGS_ALPHA_MODE_OPAQUE {
        // NOTE: If rendering as opaque, alpha should be ignored so set to 1.0
        color.a = 1.0;
    }

    else {
        // NOTE: `MAY_DISCARD` is only defined in the alpha to coverage case if MSAA
        // was off. This special situation causes alpha to coverage to fall back to
        // alpha mask.
        @if(MAY_DISCARD)
        if alpha_mode == pbr_types::STANDARD_MATERIAL_FLAGS_ALPHA_MODE_MASK ||
                alpha_mode == pbr_types::STANDARD_MATERIAL_FLAGS_ALPHA_MODE_ALPHA_TO_COVERAGE {
            if color.a >= alpha_cutoff {
                // NOTE: If rendering as masked alpha and >= the cutoff, render as fully opaque
                color.a = 1.0;
            } else {
                // NOTE: output_color.a < in.material.alpha_cutoff should not be rendered
                discard;
            }
        }
    }

    return color;
}

fn prepare_world_normal(
    world_normal: vec3<f32>,
    double_sided: bool,
    is_front: bool,
) -> vec3<f32> {
    var output: vec3<f32> = world_normal;
    @if(!VERTEX_TANGENTS || !STANDARD_MATERIAL_NORMAL_MAP)
    // NOTE: When NOT using normal-mapping, if looking at the back face of a double-sided
    // material, the normal needs to be inverted. This is a branchless version of that.
    output = (f32(!double_sided || is_front) * 2.0 - 1.0) * output;
    return output;
}

fn winding_corrected_front_facing(mesh_flags: u32, is_front: bool) -> bool {
    let positive_determinant = (mesh_flags & MESH_FLAGS_SIGN_DETERMINANT_MODEL_3X3_BIT) != 0u;
    return is_front == positive_determinant;
}

/// Calculates the three TBN vectors according to [mikktspace]. Returns a matrix
/// with T, B, N columns in that order.
///
/// [mikktspace]: http://www.mikktspace.com/
fn calculate_tbn_mikktspace(world_normal: vec3<f32>, world_tangent: vec4<f32>) -> mat3x3<f32> {
    // NOTE: The mikktspace method of normal mapping explicitly requires that the world normal NOT
    // be re-normalized in the fragment shader. This is primarily to match the way mikktspace
    // bakes vertex tangents and normal maps so that this is the exact inverse. Blender, Unity,
    // Unreal Engine, Godot, and more all use the mikktspace method. Do not change this code
    // unless you really know what you are doing.
    // http://www.mikktspace.com/
    var N: vec3<f32> = world_normal;

    // NOTE: The mikktspace method of normal mapping explicitly requires that these NOT be
    // normalized nor any Gram-Schmidt applied to ensure the vertex normal is orthogonal to the
    // vertex tangent! Do not change this code unless you really know what you are doing.
    // http://www.mikktspace.com/
    var T: vec3<f32> = world_tangent.xyz;
    var B: vec3<f32> = world_tangent.w * cross(N, T);

@if(MESHLET_MESH_MATERIAL_PASS) {
    // https://www.jeremyong.com/graphics/2023/12/16/surface-gradient-bump-mapping/#a-note-on-mikktspace-usage
    let inverse_length_n = 1.0 / length(N);
    T *= inverse_length_n;
    B *= inverse_length_n;
    N *= inverse_length_n;
}

    return mat3x3(T, B, N);
}

fn apply_normal_mapping(
    standard_material_flags: u32,
    TBN: mat3x3<f32>,
    double_sided: bool,
    is_front: bool,
    in_Nt: vec3<f32>,
) -> vec3<f32> {
    // Unpack the TBN vectors.
    var T = TBN[0];
    var B = TBN[1];
    var N = TBN[2];

    // Nt is the tangent-space normal.
    var Nt = in_Nt;
    if (standard_material_flags & pbr_types::STANDARD_MATERIAL_FLAGS_TWO_COMPONENT_NORMAL_MAP) != 0u {
        // Only use the xy components and derive z for 2-component normal maps.
        Nt = vec3<f32>(Nt.rg * 2.0 - 1.0, 0.0);
        Nt.z = sqrt(1.0 - Nt.x * Nt.x - Nt.y * Nt.y);
    } else {
        Nt = Nt * 2.0 - 1.0;
    }
    // Normal maps authored for DirectX require flipping the y component
    if (standard_material_flags & pbr_types::STANDARD_MATERIAL_FLAGS_FLIP_NORMAL_MAP_Y) != 0u {
        Nt.y = -Nt.y;
    }

    if double_sided && !is_front {
        Nt = -Nt;
    }

    // NOTE: The mikktspace method of normal mapping applies maps the tangent-space normal from
    // the normal map texture in this way to be an EXACT inverse of how the normal map baker
    // calculates the normal maps so there is no error introduced. Do not change this code
    // unless you really know what you are doing.
    // http://www.mikktspace.com/
    N = Nt.x * T + Nt.y * B + Nt.z * N;

    return normalize(N);
}

/// Modifies the normal to achieve a better approximate direction from the
/// environment map when using anisotropy.
///
/// This follows the suggested implementation in the `KHR_materials_anisotropy` specification:
/// https://github.com/KhronosGroup/glTF/blob/main/extensions/2.0/Khronos/KHR_materials_anisotropy/README.md#image-based-lighting
@if(STANDARD_MATERIAL_ANISOTROPY)
fn bend_normal_for_anisotropy(lighting_input: ptr<function, lighting::LightingInput>) {
    // Unpack.
    let N = (*lighting_input).layers[LAYER_BASE].N;
    let roughness = (*lighting_input).layers[LAYER_BASE].roughness;
    let V = (*lighting_input).V;
    let anisotropy = (*lighting_input).anisotropy;
    let Ba = (*lighting_input).Ba;

    var bent_normal = normalize(cross(cross(Ba, V), Ba));

    // The `KHR_materials_anisotropy` spec states:
    //
    // > This heuristic can probably be improved upon
    let bendFactor = 1.0 - anisotropy * (1.0 - roughness);
    let bendFactorPow4 = bendFactor * bendFactor * bendFactor * bendFactor;
    bent_normal = normalize(mix(bent_normal, N, bendFactorPow4));

    // The `KHR_materials_anisotropy` spec states:
    //
    // > Mixing the reflection with the normal is more accurate both with and
    // > without anisotropy and keeps rough objects from gathering light from
    // > behind their tangent plane.
    let R = normalize(mix(reflect(-V, bent_normal), bent_normal, roughness * roughness));

    (*lighting_input).layers[LAYER_BASE].N = bent_normal;
    (*lighting_input).layers[LAYER_BASE].R = R;
}

/// NOTE: Correctly calculates the view vector depending on whether
/// the projection is orthographic or perspective.
fn calculate_view(
    world_position: vec4<f32>,
    is_orthographic: bool,
) -> vec3<f32> {
    var V: vec3<f32>;
    if is_orthographic {
        // Orthographic view vector
        V = normalize(vec3<f32>(view_bindings::view.clip_from_world[0].z, view_bindings::view.clip_from_world[1].z, view_bindings::view.clip_from_world[2].z));
    } else {
        // Only valid for a perspective projection
        V = normalize(view_bindings::view.world_position.xyz - world_position.xyz);
    }
    return V;
}

/// Diffuse strength is inversely related to metallicity, specular and diffuse transmission
fn calculate_diffuse_color(
    base_color: vec3<f32>,
    metallic: f32,
    specular_transmission: f32,
    diffuse_transmission: f32
) -> vec3<f32> {
    return base_color * (1.0 - metallic) * (1.0 - specular_transmission) *
        (1.0 - diffuse_transmission);
}

/// Remapping [0,1] reflectance to F0 for dielectrics
fn calculate_F0_dielectric(reflectance: vec3<f32>) -> vec3<f32> {
    return 0.16 * reflectance * reflectance;
}

/// Remapping [0,1] reflectance to F0
/// See https://google.github.io/filament/Filament.md.html#materialsystem/parameterization/remapping
fn calculate_F0(base_color: vec3<f32>, metallic: f32, reflectance: vec3<f32>) -> vec3<f32> {
    return mix(calculate_F0_dielectric(reflectance), base_color, metallic);
}

// openlands patch (own, SH-14 / Bend SSS contact shadows): single-fetch screen-space-clamped
// contact shadow marcher replacing stock Bevy's dual-fetch fixed-world-length raymarch.
// - 1 nearest depth fetch per step (half bandwidth vs linear+nearest; DLSS viewport-aware via RO-11).
// - Screen-space clamped ray length (`min(world_len, max(0.03, view_dist * 0.05))`) + distance-aware
//   thickness eliminate SH-14 view-angle silhouette bands up close while catching thin props mid-range.
// - Smooth ray-end, thickness, screen-edge, distance, and grazing-angle feathering prevent hard pops.
@if(CONTACT_SHADOWS && DEPTH_PREPASS)
fn calculate_contact_shadow(
    world_position: vec3<f32>,
    world_normal: vec3<f32>,
    frag_coord: vec2<f32>,
    light_dir: vec3<f32>,
    view_z: f32,
    max_ray_length: f32,
    max_view_dist: f32,
    contact_shadow_steps: u32,
) -> f32 {
    let view_dist = abs(view_z);
    if view_dist >= max_view_dist || contact_shadow_steps == 0u {
        return 1.0;
    }

    let ndotl = dot(world_normal, light_dir);
    if ndotl <= 0.02 {
        return 1.0;
    }
    let grazing_fade = smoothstep(0.02, 0.15, ndotl);
    let dist_fade = smoothstep(max_view_dist, max_view_dist * 0.75, view_dist);

    // Clamp world-space ray length by a screen-proportional ceiling so close objects do not march
    // hundreds of pixels and cast detached silhouette bands (SH-14).
    let world_len = min(view_bindings::contact_shadows_settings.length, max_ray_length);
    let scaled_len = min(world_len, max(0.03, view_dist * 0.05));
    if scaled_len <= 1e-4 {
        return 1.0;
    }

    let start_ws = world_position + world_normal * max(0.003, view_dist * 0.0025);
    let end_ws = start_ws + light_dir * scaled_len;

    let start_clip = view_bindings::view.clip_from_world * vec4<f32>(start_ws, 1.0);
    if start_clip.w <= 1e-4 {
        return 1.0;
    }
    var end_clip = view_bindings::view.clip_from_world * vec4<f32>(end_ws, 1.0);
    if end_clip.w < 1e-3 {
        let clip_t = clamp((start_clip.w - 1e-3) / max(start_clip.w - end_clip.w, 1e-6), 0.0, 1.0);
        end_clip = mix(start_clip, end_clip, clip_t);
    }

    let start_ndc = start_clip.xyz / start_clip.w;
    let end_ndc = end_clip.xyz / end_clip.w;
    let start_uv = view_transformations::ndc_to_uv(start_ndc.xy);
    let end_uv = view_transformations::ndc_to_uv(end_ndc.xy);

    let depth_size = view_bindings::view.main_pass_viewport.zw;
    let screen_len_px = length((end_uv - start_uv) * depth_size);
    if screen_len_px < 1.25 {
        return 1.0;
    }

    let steps = clamp(u32(ceil(screen_len_px)), 2u, contact_shadow_steps);

    @if(BLUE_NOISE_TEXTURE)
    let noise_size = textureDimensions(view_bindings::blue_noise_texture, 0);
    @if(BLUE_NOISE_TEXTURE)
    let noise_layers = textureNumLayers(view_bindings::blue_noise_texture);
    @if(BLUE_NOISE_TEXTURE)
    let noise = textureLoad(
        view_bindings::blue_noise_texture,
        vec2<i32>(frag_coord) % vec2<i32>(noise_size),
        i32(view_bindings::globals.frame_count % noise_layers),
        0
    ).x;
    @else
    let noise = utils::interleaved_gradient_noise(frag_coord, view_bindings::globals.frame_count);

    let base_thickness = view_bindings::contact_shadows_settings.thickness;
    let thickness = min(base_thickness, max(0.02, scaled_len * 0.45)) + view_dist * 0.008;
    let min_diff = max(0.004, view_dist * 0.002);
    let inv_steps = 1.0 / f32(steps);

    var max_occlusion = 0.0;
    for (var step = 0u; step < steps; step = step + 1u) {
        let t = (f32(step) + 0.35 + 0.65 * noise) * inv_steps;
        let sample_uv = mix(start_uv, end_uv, t);
        if sample_uv.x <= 0.0 || sample_uv.x >= 1.0 || sample_uv.y <= 0.0 || sample_uv.y >= 1.0 {
            break;
        }
        let scene_ndc_z = raymarch::depth_sample_nearest(sample_uv);
        if scene_ndc_z <= 1e-6 {
            continue;
        }
        let ray_ndc_z = mix(start_ndc.z, end_ndc.z, t);
        let ray_z = -view_transformations::depth_ndc_to_view_z(ray_ndc_z);
        let scene_z = -view_transformations::depth_ndc_to_view_z(scene_ndc_z);
        let depth_diff = ray_z - scene_z;
        if depth_diff > min_diff && depth_diff < thickness {
            let ray_fade = smoothstep(1.0, 0.72, t);
            let thick_fade = smoothstep(thickness, thickness * 0.45, depth_diff);
            let edge_dist = min(min(sample_uv.x, 1.0 - sample_uv.x), min(sample_uv.y, 1.0 - sample_uv.y));
            let edge_fade = smoothstep(0.0, 0.05, edge_dist);
            max_occlusion = max(max_occlusion, ray_fade * thick_fade * edge_fade);
            if max_occlusion >= 0.99 {
                break;
            }
        }
    }

    return 1.0 - max_occlusion * dist_fade * grazing_fade;
}

// openlands patch (own, PA-7: specular anti-aliasing)
/// `perceptual_roughness`, wider where the shading normal turns within the pixel: Tokuyoshi and Kaplanyan 2021, "Stable
/// Geometric Specular Antialiasing with Projected-Space NDF Filtering" (JCGT 10/2), Listing 5. As the view's
/// `SpecularAntialiasing` has it; off (0) it is the material's own, bit for bit.
///
/// Not in the deferred lighting pass (one triangle over all: the neighbour pixel may be another thing), nor for a material
/// that filters its own (`OWN_SPECULAR_AA`: water).
@if(!PREPASS_FRAGMENT)
fn specular_antialiased_roughness(perceptual_roughness: f32, N: vec3<f32>) -> f32 {
@if(!DEFERRED_LIGHTING_PIPELINE && !OWN_SPECULAR_AA) {
    let specular_aa = view_bindings::view.specular_aa;
    if (specular_aa.x > 0.0) {
        let dndu = dpdx(N);
        let dndv = dpdy(N);
        let kernel = 2.0 * specular_aa.x * (dot(dndu, dndu) + dot(dndv, dndv));
        // Perceptual roughness to the fourth is alpha squared.
        let square = perceptual_roughness * perceptual_roughness;
        return pow(saturate(square * square + min(kernel, specular_aa.y)), 0.25);
    }
}
    return perceptual_roughness;
}

// openlands patch (own, BG-675: shade bounce; shade-bounce.md "Design"): the factor on light `sky` of the sky's
// map where part of the sky is hidden. `bounce`: `surface_sky_bounce`. The floor keeps the brightness of
// `sky` in the colour of the ground's light `below`; the sun thrown back is a share of `below` itself.
fn shade_bounce(sky: vec3<f32>, below: vec3<f32>, bounce: vec4<f32>, visibility: f32) -> vec3<f32> {
    let weights = vec3(0.2126, 0.7152, 0.0722);
    let of_sky = dot(sky, weights);
    let of_below = dot(below, weights);
    if (of_sky <= 0.0 || of_below <= 0.0) {
        return vec3(visibility);
    }
    return bounce.x + below * (bounce.y * of_sky / of_below + bounce.z) / max(sky, vec3(1.0e-3 * of_sky));
}

// openlands patch (own, lighting-v2 Stage 2a): shared sky-visibility lookup so every material
// (PBR, terrain sand, water, shore foam, particles) applies the exact same occlusion rule.
fn indirect_sky_visibility(frag_coord: vec2<f32>, frag_depth: f32, alpha_mode: u32) -> f32 {
    var sky_vis = 1.0;
    @if(SURFACE_WEATHER) {
        let sky_view_z = view_bindings::view.clip_from_view[3][2] / frag_depth;
        if alpha_mode == pbr_types::STANDARD_MATERIAL_FLAGS_ALPHA_MODE_OPAQUE
            || alpha_mode == pbr_types::STANDARD_MATERIAL_FLAGS_ALPHA_MODE_MASK
            || alpha_mode == pbr_types::STANDARD_MATERIAL_FLAGS_ALPHA_MODE_ALPHA_TO_COVERAGE {
            sky_vis = surface_sky_visibility(frag_coord, view_bindings::view.main_pass_viewport, sky_view_z);
        } else {
            sky_vis = surface_sky_visibility_through(frag_coord, view_bindings::view.main_pass_viewport, sky_view_z);
        }
    }
    return sky_vis;
}

// openlands patch (own, lighting-v2 Stage 2a): shared specular sky factor for `apply_pbr_lighting`
// and custom shaders that subtract or mirror it (e.g. water SSPR). Uses DDGI probe sky-hit
// visibility when covered by GI probes, else surface-weather sky visibility (+ shade bounce).
fn indirect_sky_specular_factor(
    world_position: vec3<f32>,
    N: vec3<f32>,
    V: vec3<f32>,
    frag_coord: vec2<f32>,
    frag_depth: f32,
    alpha_mode: u32,
    env_radiance: vec3<f32>,
) -> vec3<f32> {
    @if(GI_PROBES) {
        if (gi_probes::gi_probe_sky_occlusion_enabled()) {
            let gi = gi_probes::gi_probe_sample(world_position, N, V);
            if (gi.valid) {
                return vec3(gi.sky_visibility);
            }
        }
    }
    let sky_vis = indirect_sky_visibility(frag_coord, frag_depth, alpha_mode);
    @if(SURFACE_WEATHER && ENVIRONMENT_MAP) {
        let bounce = surface_sky_bounce(sky_vis);
        if (bounce.w > 0.0 && bounce.x < 1.0) {
            let below = environment_map::view_map_from_below();
            return shade_bounce(env_radiance, below, bounce, sky_vis);
        }
    }
    return vec3(sky_vis);
}

@if(!PREPASS_FRAGMENT)
fn apply_pbr_lighting(
    in: pbr_types::PbrInput,
) -> vec4<f32> {
    var output_color: vec4<f32> = in.material.base_color;

    let emissive = in.material.emissive;

    // calculate non-linear roughness from linear perceptualRoughness
    let metallic = in.material.metallic;
    let perceptual_roughness = specular_antialiased_roughness(in.material.perceptual_roughness, in.N); // openlands patch (own, PA-7)
    let roughness = lighting::perceptualRoughnessToRoughness(perceptual_roughness);
    let ior = in.material.ior;
    let thickness = in.material.thickness;
    let reflectance = in.material.reflectance;
    let diffuse_transmission = in.material.diffuse_transmission;
    let specular_transmission = in.material.specular_transmission;

    let specular_transmissive_color = specular_transmission * in.material.base_color.rgb;

    let diffuse_occlusion = in.diffuse_occlusion;
    let specular_occlusion = in.specular_occlusion;

    // Neubelt and Pettineo 2013, "Crafting a Next-gen Material Pipeline for The Order: 1886"
    let NdotV = max(dot(in.N, in.V), 0.0001);
    let R = reflect(-in.V, in.N);

    // Do the above calculations again for the clearcoat layer. Remember that
    // the clearcoat can have its own roughness and its own normal.
    @if(STANDARD_MATERIAL_CLEARCOAT)
    let clearcoat = in.material.clearcoat;
    @if(STANDARD_MATERIAL_CLEARCOAT)
    let clearcoat_perceptual_roughness = in.material.clearcoat_perceptual_roughness;
    @if(STANDARD_MATERIAL_CLEARCOAT)
    let clearcoat_roughness = lighting::perceptualRoughnessToRoughness(clearcoat_perceptual_roughness);
    @if(STANDARD_MATERIAL_CLEARCOAT)
    let clearcoat_N = in.clearcoat_N;
    @if(STANDARD_MATERIAL_CLEARCOAT)
    let clearcoat_NdotV = max(dot(clearcoat_N, in.V), 0.0001);
    @if(STANDARD_MATERIAL_CLEARCOAT)
    let clearcoat_R = reflect(-in.V, clearcoat_N);

    var diffuse_color = calculate_diffuse_color( // openlands patch (own, PA-13: sheen): `var`
        output_color.rgb,
        metallic,
        specular_transmission,
        diffuse_transmission
    );

    // Diffuse transmissive strength is inversely related to metallicity and specular transmission, but directly related to diffuse transmission
    let diffuse_transmissive_color = output_color.rgb * (1.0 - metallic) * (1.0 - specular_transmission) * diffuse_transmission;

    // Calculate the world position of the second Lambertian lobe used for diffuse transmission, by subtracting material thickness
    let diffuse_transmissive_lobe_world_position = in.world_position - vec4<f32>(in.world_normal, 0.0) * thickness;

    let F0 = calculate_F0(output_color.rgb, metallic, reflectance);
    let F_ab = lighting::F_AB(perceptual_roughness, NdotV);

    var direct_light: vec3<f32> = vec3<f32>(0.0);

    // Transmitted Light (Specular and Diffuse)
    var transmitted_light: vec3<f32> = vec3<f32>(0.0);

    // Pack all the values into a structure.
    var lighting_input: lighting::LightingInput;
    lighting_input.layers[LAYER_BASE].NdotV = NdotV;
    lighting_input.layers[LAYER_BASE].N = in.N;
    lighting_input.layers[LAYER_BASE].R = R;
    lighting_input.layers[LAYER_BASE].perceptual_roughness = perceptual_roughness;
    lighting_input.layers[LAYER_BASE].roughness = roughness;
    lighting_input.P = in.world_position.xyz;
    lighting_input.V = in.V;
    lighting_input.diffuse_color = diffuse_color;
    lighting_input.metallic = metallic;
    lighting_input.F0_dielectric = calculate_F0_dielectric(reflectance);
    lighting_input.F0_metallic = output_color.rgb;
    lighting_input.F_ab = F_ab;
    // openlands patch (own, PA-13: sheen)
    @if(STANDARD_MATERIAL_SHEEN)
    lighting_input.sheen = vec4(in.material.sheen_color * sheen_albedo(NdotV, in.material.sheen_roughness), in.material.sheen_roughness);
@if(STANDARD_MATERIAL_CLEARCOAT) {
    lighting_input.layers[LAYER_CLEARCOAT].NdotV = clearcoat_NdotV;
    lighting_input.layers[LAYER_CLEARCOAT].N = clearcoat_N;
    lighting_input.layers[LAYER_CLEARCOAT].R = clearcoat_R;
    lighting_input.layers[LAYER_CLEARCOAT].perceptual_roughness = clearcoat_perceptual_roughness;
    lighting_input.layers[LAYER_CLEARCOAT].roughness = clearcoat_roughness;
    lighting_input.clearcoat_strength = clearcoat;
}
@if(STANDARD_MATERIAL_ANISOTROPY) {
    lighting_input.anisotropy = in.anisotropy_strength;
    lighting_input.Ta = in.anisotropy_T;
    lighting_input.Ba = in.anisotropy_B;
}

    // And do the same for transmissive if we need to.
    @if(STANDARD_MATERIAL_DIFFUSE_TRANSMISSION)
    var transmissive_lighting_input: lighting::LightingInput;
@if(STANDARD_MATERIAL_DIFFUSE_TRANSMISSION) {
    transmissive_lighting_input.layers[LAYER_BASE].NdotV = 1.0;
    transmissive_lighting_input.layers[LAYER_BASE].N = -in.N;
    transmissive_lighting_input.layers[LAYER_BASE].R = vec3(0.0);
    transmissive_lighting_input.layers[LAYER_BASE].perceptual_roughness = 1.0;
    transmissive_lighting_input.layers[LAYER_BASE].roughness = 1.0;
    transmissive_lighting_input.P = diffuse_transmissive_lobe_world_position.xyz;
    transmissive_lighting_input.V = -in.V;
    transmissive_lighting_input.diffuse_color = diffuse_transmissive_color;
    transmissive_lighting_input.metallic = 0.0;
    transmissive_lighting_input.F0_dielectric = vec3(0.0);
    transmissive_lighting_input.F0_metallic = vec3(0.0);
    transmissive_lighting_input.F_ab = vec2(0.1);
    // openlands patch (own, PA-13: sheen): none on the light that comes through.
    @if(STANDARD_MATERIAL_SHEEN)
    transmissive_lighting_input.sheen = vec4(0.0);
    // openlands patch (own, BG-634: light seen through): a part of it straight on, a part in a glow. The light
    // from all round comes out the same whatever way it took.
@if(STANDARD_MATERIAL_LIGHT_THROUGH) {
    transmissive_lighting_input.through = light_through(
        output_color.rgb * (1.0 - metallic) * (1.0 - specular_transmission),
        diffuse_transmission,
        in.material.through_gaps,
        in.material.through_glow,
        in.material.through_sharpness,
    );
    transmissive_lighting_input.diffuse_color = diffuse_transmissive_color
        * evenly_through(diffuse_transmission, in.material.through_gaps, in.material.through_glow);
}
@if(STANDARD_MATERIAL_CLEARCOAT) {
    transmissive_lighting_input.layers[LAYER_CLEARCOAT].NdotV = 0.0;
    transmissive_lighting_input.layers[LAYER_CLEARCOAT].N = vec3(0.0);
    transmissive_lighting_input.layers[LAYER_CLEARCOAT].R = vec3(0.0);
    transmissive_lighting_input.layers[LAYER_CLEARCOAT].perceptual_roughness = 0.0;
    transmissive_lighting_input.layers[LAYER_CLEARCOAT].roughness = 0.0;
    transmissive_lighting_input.clearcoat_strength = 0.0;
}
@if(STANDARD_MATERIAL_ANISOTROPY) {
    transmissive_lighting_input.anisotropy = in.anisotropy_strength;
    transmissive_lighting_input.Ta = in.anisotropy_T;
    transmissive_lighting_input.Ba = in.anisotropy_B;
}
}

    let view_z = dot(vec4<f32>(
        view_bindings::view.view_from_world[0].z,
        view_bindings::view.view_from_world[1].z,
        view_bindings::view.view_from_world[2].z,
        view_bindings::view.view_from_world[3].z
    ), in.world_position);
    let cluster_index = clustering::view_fragment_cluster_index(in.frag_coord.xy, view_z, in.is_orthographic);
    var clusterable_object_index_ranges =
        clustering::unpack_clusterable_object_index_ranges(cluster_index);

    @if(CONTACT_SHADOWS)
    let contact_shadow_steps = view_bindings::contact_shadows_settings.linear_steps;
    @if(CONTACT_SHADOWS)
    let contact_shadow_enabled = contact_shadow_steps > 0u;

    // Point lights (direct)
    for (var i: u32 = clusterable_object_index_ranges.first_point_light_index_offset;
            i < clusterable_object_index_ranges.first_spot_light_index_offset;
            i = i + 1u) {
        let light_id = clustering::get_clusterable_object_id(i);

        // If we're lightmapped, disable diffuse contribution from the light if
        // requested, to avoid double-counting light.
        @if(LIGHTMAP)
        let enable_diffuse =
            (view_bindings::clustered_lights.data[light_id].flags &
                mesh_view_types::POINT_LIGHT_FLAGS_AFFECTS_LIGHTMAPPED_MESH_DIFFUSE_BIT) != 0u;
        @else   // LIGHTMAP
        let enable_diffuse = true;

        // openlands patch (own: shadow early-out): light first, then fetch the shadow only where
        // it isn't multiplied by zero (out of range, facing away). Exact: no visible change.
        let light_contrib = lighting::point_light(light_id, &lighting_input, enable_diffuse, true);
        var shadow: f32 = 1.0;
        let lit = any(light_contrib != vec3(0.0));
        if (lit && (in.flags & MESH_FLAGS_SHADOW_RECEIVER_BIT) != 0u
                && (view_bindings::clustered_lights.data[light_id].flags & mesh_view_types::POINT_LIGHT_FLAGS_SHADOWS_ENABLED_BIT) != 0u) {
            shadow = shadows::fetch_point_shadow(light_id, in.world_position, in.world_normal, in.frag_coord.xy);
        }

        @if(CONTACT_SHADOWS && DEPTH_PREPASS)
        if contact_shadow_enabled && lit && (in.flags & MESH_FLAGS_SHADOW_RECEIVER_BIT) != 0u && shadow > 0.0 && // openlands patch (own: shadow early-out): `lit`
                (view_bindings::clustered_lights.data[light_id].flags &
                    mesh_view_types::POINT_LIGHT_FLAGS_CONTACT_SHADOWS_ENABLED_BIT) != 0u {
            let to_light = view_bindings::clustered_lights.data[light_id].position_radius.xyz - in.world_position.xyz;
            let light_dist = length(to_light);
            let L = to_light / max(light_dist, 1e-5);
            shadow *= calculate_contact_shadow(
                in.world_position.xyz,
                in.world_normal,
                in.frag_coord.xy,
                L,
                view_z,
                light_dist * 0.5,
                28.0,
                contact_shadow_steps,
            );
        }

        direct_light += light_contrib * shadow;

@if(STANDARD_MATERIAL_DIFFUSE_TRANSMISSION) {
        // NOTE: We use the diffuse transmissive color, the second Lambertian lobe's calculated
        // world position, inverted normal and view vectors, and the following simplified
        // values for a fully diffuse transmitted light contribution approximation:
        //
        // roughness = 1.0;
        // NdotV = 1.0;
        // R = vec3<f32>(0.0) // doesn't really matter
        // F_ab = vec2<f32>(0.1)
        // F0 = vec3<f32>(0.0)
        var transmitted_shadow: f32 = 1.0;
        if ((in.flags & (MESH_FLAGS_SHADOW_RECEIVER_BIT | MESH_FLAGS_TRANSMITTED_SHADOW_RECEIVER_BIT)) == (MESH_FLAGS_SHADOW_RECEIVER_BIT | MESH_FLAGS_TRANSMITTED_SHADOW_RECEIVER_BIT)
                && (view_bindings::clustered_lights.data[light_id].flags & mesh_view_types::POINT_LIGHT_FLAGS_SHADOWS_ENABLED_BIT) != 0u) {
            transmitted_shadow = shadows::fetch_point_shadow(light_id, diffuse_transmissive_lobe_world_position, -in.world_normal, in.frag_coord.xy);
        }

        let transmitted_light_contrib =
            lighting::point_light(light_id, &transmissive_lighting_input, enable_diffuse, true);
        transmitted_light += transmitted_light_contrib * transmitted_shadow;
}
    }

    // Spot lights (direct)
    for (var i: u32 = clusterable_object_index_ranges.first_spot_light_index_offset;
            i < clusterable_object_index_ranges.first_rect_light_index_offset;
            i = i + 1u) {
        let light_id = clustering::get_clusterable_object_id(i);

        // If we're lightmapped, disable diffuse contribution from the light if
        // requested, to avoid double-counting light.
        @if(LIGHTMAP)
        let enable_diffuse =
            (view_bindings::clustered_lights.data[light_id].flags &
                mesh_view_types::POINT_LIGHT_FLAGS_AFFECTS_LIGHTMAPPED_MESH_DIFFUSE_BIT) != 0u;
        @else   // LIGHTMAP
        let enable_diffuse = true;

        // openlands patch (own: shadow early-out): as for point lights (also outside the cone).
        let light_contrib = lighting::spot_light(light_id, &lighting_input, enable_diffuse);
        var shadow: f32 = 1.0;
        let lit = any(light_contrib != vec3(0.0));
        if (lit && (in.flags & MESH_FLAGS_SHADOW_RECEIVER_BIT) != 0u
                && (view_bindings::clustered_lights.data[light_id].flags &
                    mesh_view_types::POINT_LIGHT_FLAGS_SHADOWS_ENABLED_BIT) != 0u) {
            shadow = shadows::fetch_spot_shadow(
                light_id,
                in.world_position,
                in.world_normal,
                view_bindings::clustered_lights.data[light_id].shadow_map_near_z,
                in.frag_coord.xy,
            );
        }

        @if(CONTACT_SHADOWS && DEPTH_PREPASS)
        if contact_shadow_enabled && lit && (in.flags & MESH_FLAGS_SHADOW_RECEIVER_BIT) != 0u && shadow > 0.0 && // openlands patch (own: shadow early-out): `lit`
                (view_bindings::clustered_lights.data[light_id].flags &
                    mesh_view_types::POINT_LIGHT_FLAGS_CONTACT_SHADOWS_ENABLED_BIT) != 0u {
            let to_light = view_bindings::clustered_lights.data[light_id].position_radius.xyz - in.world_position.xyz;
            let light_dist = length(to_light);
            let L = to_light / max(light_dist, 1e-5);
            shadow *= calculate_contact_shadow(
                in.world_position.xyz,
                in.world_normal,
                in.frag_coord.xy,
                L,
                view_z,
                light_dist * 0.5,
                28.0,
                contact_shadow_steps,
            );
        }

        direct_light += light_contrib * shadow;

@if(STANDARD_MATERIAL_DIFFUSE_TRANSMISSION) {
        // NOTE: We use the diffuse transmissive color, the second Lambertian lobe's calculated
        // world position, inverted normal and view vectors, and the following simplified
        // values for a fully diffuse transmitted light contribution approximation:
        //
        // roughness = 1.0;
        // NdotV = 1.0;
        // R = vec3<f32>(0.0) // doesn't really matter
        // F_ab = vec2<f32>(0.1)
        // F0 = vec3<f32>(0.0)
        var transmitted_shadow: f32 = 1.0;
        if ((in.flags & (MESH_FLAGS_SHADOW_RECEIVER_BIT | MESH_FLAGS_TRANSMITTED_SHADOW_RECEIVER_BIT)) == (MESH_FLAGS_SHADOW_RECEIVER_BIT | MESH_FLAGS_TRANSMITTED_SHADOW_RECEIVER_BIT)
                && (view_bindings::clustered_lights.data[light_id].flags & mesh_view_types::POINT_LIGHT_FLAGS_SHADOWS_ENABLED_BIT) != 0u) {
            transmitted_shadow = shadows::fetch_spot_shadow(
                light_id,
                diffuse_transmissive_lobe_world_position,
                -in.world_normal,
                view_bindings::clustered_lights.data[light_id].shadow_map_near_z,
                in.frag_coord.xy,
            );
        }

        let transmitted_light_contrib =
            lighting::spot_light(light_id, &transmissive_lighting_input, enable_diffuse);
        transmitted_light += transmitted_light_contrib * transmitted_shadow;
}
    }

    // directional lights (direct)
    let n_directional_lights = view_bindings::lights.n_directional_lights;
    for (var i: u32 = 0u; i < n_directional_lights; i = i + 1u) {
        // check if this light should be skipped, which occurs if this light does not intersect with the view
        // note point and spot lights aren't skippable, as the relevant lights are filtered in `assign_lights_to_clusters`
        let light = &view_bindings::lights.directional_lights[i];

        // If we're lightmapped, disable diffuse contribution from the light if
        // requested, to avoid double-counting light.
        @if(LIGHTMAP)
        let enable_diffuse =
            ((*light).flags &
                mesh_view_types::DIRECTIONAL_LIGHT_FLAGS_AFFECTS_LIGHTMAPPED_MESH_DIFFUSE_BIT) !=
                0u;
        @else   // LIGHTMAP
        let enable_diffuse = true;

        // openlands patch (own: sun shadow early-out): light first (N·L and the atmosphere
        // transmittance are exactly 0 on back faces and with the sun below the horizon), then fetch the
        // cascades and march the contact shadow only where the result isn't multiplied by zero. `lit` is
        // taken after the cascade debug overlay, which is never 0, so that view still fetches everywhere.
        var light_contrib = lighting::directional_light(i, &lighting_input, enable_diffuse);

        @if(DIRECTIONAL_LIGHT_SHADOW_MAP_DEBUG_CASCADES)
        light_contrib = shadows::cascade_debug_visualization(light_contrib, i, view_z);

        var shadow: f32 = 1.0;
        let lit = any(light_contrib != vec3(0.0));
        if (lit && (in.flags & MESH_FLAGS_SHADOW_RECEIVER_BIT) != 0u
                && (view_bindings::lights.directional_lights[i].flags & mesh_view_types::DIRECTIONAL_LIGHT_FLAGS_SHADOWS_ENABLED_BIT) != 0u) {
            shadow = shadows::fetch_directional_shadow(i, in.world_position, in.world_normal, view_z, in.frag_coord.xy);
            // openlands patch (own, CW-8: directional shadow fade): the material's own term
            // (terrain far shadows) fades with the light's cascades (`fetch_directional_shadow`).
            shadow *= mix(1.0, in.directional_shadow_factor, view_bindings::lights.directional_lights[i].shadow_fade);
        }

        @if(CONTACT_SHADOWS && DEPTH_PREPASS)
        if contact_shadow_enabled && lit && (in.flags & MESH_FLAGS_SHADOW_RECEIVER_BIT) != 0u && shadow > 0.0 && // openlands patch (own: sun shadow early-out): `lit`
                view_bindings::lights.directional_lights[i].shadow_fade > 0.0 && // openlands patch (own, CW-8: directional shadow fade)
                (view_bindings::lights.directional_lights[i].flags &
                    mesh_view_types::DIRECTIONAL_LIGHT_FLAGS_CONTACT_SHADOWS_ENABLED_BIT) != 0u {
            let L = view_bindings::lights.directional_lights[i].direction_to_light;
            // openlands patch (own, CW-8: directional shadow fade)
            shadow *= mix(
                1.0,
                calculate_contact_shadow(
                    in.world_position.xyz,
                    in.world_normal,
                    in.frag_coord.xy,
                    L,
                    view_z,
                    view_bindings::contact_shadows_settings.length,
                    60.0,
                    contact_shadow_steps,
                ),
                view_bindings::lights.directional_lights[i].shadow_fade,
            );
        }

        direct_light += light_contrib * shadow;

@if(STANDARD_MATERIAL_DIFFUSE_TRANSMISSION) {
        // NOTE: We use the diffuse transmissive color, the second Lambertian lobe's calculated
        // world position, inverted normal and view vectors, and the following simplified
        // values for a fully diffuse transmitted light contribution approximation:
        //
        // roughness = 1.0;
        // NdotV = 1.0;
        // R = vec3<f32>(0.0) // doesn't really matter
        // F_ab = vec2<f32>(0.1)
        // F0 = vec3<f32>(0.0)
        // openlands patch (own: sun shadow early-out): the transmitted lobe shades with -N, so it
        // gets its own gate (a leaf's sunlit side skips it, its shaded side fetches it).
        let transmitted_light_contrib =
            lighting::directional_light(i, &transmissive_lighting_input, enable_diffuse);
        // openlands patch (ported from Oxide `foliage_light.wesl` @ 0f3f098, MIT/Apache-2.0):
        // Forward+ foliage backlit Mie lobe (gated off for cloth `through_sharpness > 0`),
        // fading smoothly to 0 at the last CSM cascade's far bound so distant trees never glow
        // inside mountain shadows.
        var is_cloth_through = false;
        @if(STANDARD_MATERIAL_LIGHT_THROUGH)
        is_cloth_through = in.material.through_sharpness > 0.0;
        var cascade_fade = 1.0;
        let num_cascades = (*light).num_cascades;
        if (num_cascades > 0u) {
            let far = (*light).cascades[num_cascades - 1u].far_bound;
            cascade_fade = 1.0 - smoothstep(far * 0.7, far, -view_z);
        }
        var backlit_contrib = vec3<f32>(0.0);
        if (!is_cloth_through && enable_diffuse && diffuse_transmission > 0.0 && cascade_fade > 0.0) {
            let leaf_tint = lighting::foliage_leaf_tint(output_color.rgb, metallic)
                * (1.0 - specular_transmission) * diffuse_transmission;
            backlit_contrib = lighting::directional_foliage_backlit(
                i,
                in.world_position.xyz,
                in.N,
                in.V,
                leaf_tint,
            ) * cascade_fade;
        }
        var transmitted_shadow: f32 = 1.0;
        let transmitted_lit = any((transmitted_light_contrib + backlit_contrib) != vec3(0.0));
        if (transmitted_lit && (in.flags & (MESH_FLAGS_SHADOW_RECEIVER_BIT | MESH_FLAGS_TRANSMITTED_SHADOW_RECEIVER_BIT)) == (MESH_FLAGS_SHADOW_RECEIVER_BIT | MESH_FLAGS_TRANSMITTED_SHADOW_RECEIVER_BIT)
                && (view_bindings::lights.directional_lights[i].flags & mesh_view_types::DIRECTIONAL_LIGHT_FLAGS_SHADOWS_ENABLED_BIT) != 0u) {
            let L = (*light).direction_to_light.xyz;
            let shadow_pos = select(
                diffuse_transmissive_lobe_world_position + vec4<f32>(L * 0.05, 0.0),
                diffuse_transmissive_lobe_world_position,
                is_cloth_through,
            );
            transmitted_shadow = shadows::fetch_directional_shadow(i, shadow_pos, -in.world_normal, view_z, in.frag_coord.xy);
            // openlands patch (own, CW-8: directional shadow fade): the material's own term shades the light through
            // it too (tree pictures).
            transmitted_shadow *= mix(1.0, in.directional_shadow_factor, view_bindings::lights.directional_lights[i].shadow_fade);
        }

        transmitted_light += (transmitted_light_contrib + backlit_contrib) * transmitted_shadow;
}
    }

@if(AREA_LIGHT_LUTS) {
    // openlands patch (own, BG-634: light seen through): no glow of these, all of it evenly.
    @if(STANDARD_MATERIAL_DIFFUSE_TRANSMISSION && STANDARD_MATERIAL_LIGHT_THROUGH)
    transmissive_lighting_input.diffuse_color = diffuse_transmissive_color;

    // Rect lights
    // This combines a clustered path if AVAILABLE_STORAGE_BUFFER_BINDINGS >= 3
    // and a non-clustered fallback for WebGL2.
@if(AVAILABLE_STORAGE_BUFFER_BINDINGS__GE_3)
    let rect_light_start = clusterable_object_index_ranges.first_rect_light_index_offset;
@if(AVAILABLE_STORAGE_BUFFER_BINDINGS__GE_3)
    let rect_light_end = clusterable_object_index_ranges.first_reflection_probe_index_offset;
@if(!AVAILABLE_STORAGE_BUFFER_BINDINGS__GE_3)
    let rect_light_start = 0u;
@if(!AVAILABLE_STORAGE_BUFFER_BINDINGS__GE_3)
    let rect_light_end = view_bindings::lights.n_rect_lights;
    for (var i: u32 = rect_light_start; i < rect_light_end; i = i + 1u) {
@if(AVAILABLE_STORAGE_BUFFER_BINDINGS__GE_3)
        var light = lighting::unpack_clustered_rect_light(clustering::get_clusterable_object_id(i));
@if(!AVAILABLE_STORAGE_BUFFER_BINDINGS__GE_3)
        var light = view_bindings::lights.rect_lights[i];
        let enable_diffuse = true;
        let light_contrib = lighting::rect_light(&light, &lighting_input, enable_diffuse);
        direct_light += light_contrib;

    @if(STANDARD_MATERIAL_DIFFUSE_TRANSMISSION) {
        let transmitted_light_contrib =
            lighting::rect_light(&light, &transmissive_lighting_input, enable_diffuse);
        transmitted_light += transmitted_light_contrib;
    }
    }
}

    // openlands patch (own, PA-13: sheen): under the light from all round the fuzz is one more matt
    // colour, over what it leaves of the cloth's. The lights above have had theirs, by its own lobe.
@if(STANDARD_MATERIAL_SHEEN) {
    diffuse_color = diffuse_color * (1.0 - sheen_cover(lighting_input.sheen.rgb)) + lighting_input.sheen.rgb;
    lighting_input.diffuse_color = diffuse_color;
}

    // openlands patch (own, lighting-v2 Stage 2a): unified sky-visibility lookup (shared with
    // water, terrain sand, foam and particles).
    let sky_alpha_mode = in.material.flags & pbr_types::STANDARD_MATERIAL_FLAGS_ALPHA_MODE_RESERVED_BITS;
    var sky_visibility = indirect_sky_visibility(in.frag_coord.xy, in.frag_coord.z, sky_alpha_mode);

    // Diffuse indirect lighting can come from a variety of sources. The
    // priority goes like this:
    //
    // 1. Lightmap (highest)
    // 2. Irradiance volume
    // 3. Environment map (lowest)
    //
    // When we find a source of diffuse indirect lighting, we stop accumulating
    // any more diffuse indirect light. This avoids double-counting if, for
    // example, both lightmaps and irradiance volumes are present.

    var indirect_light = vec3(0.0f);
    var found_diffuse_indirect = false;

@if(LIGHTMAP) {
    indirect_light += in.lightmap_light * diffuse_color;
    found_diffuse_indirect = true;
}

    // openlands patch (own, GI / lighting-v2 Stage 2a/3a): DDGI probes replace the irradiance
    // volume and the environment map's diffuse inside their box. When exterior sky-occlusion is
    // enabled (`GiCascades`, not separate-interior `GiVolume`), their sky-hit visibility also
    // occludes env-map specular and transmission from the exact same probe fetch.
    var ambient_scale = 1.0;
    var gi_sky_occluded = false;
    var gi_sky_vis = 1.0;
    var gi_debug_irr = vec3(0.0);
    var gi_debug_sky = 1.0;
    var gi_debug_ao = diffuse_occlusion;
    var gi_debug_valid = false;
    @if(GI_PROBES)
    if (!found_diffuse_indirect) {
        // Opaque surfaces take the final gather while it runs (gi-final-gather.md); the rest, the probes.
        var gi = gi_probes::GiProbeSample(vec3(0.0), 1.0, false);
        var gi_from_gather = false;
        if (sky_alpha_mode == pbr_types::STANDARD_MATERIAL_FLAGS_ALPHA_MODE_OPAQUE
            || sky_alpha_mode == pbr_types::STANDARD_MATERIAL_FLAGS_ALPHA_MODE_MASK
            || sky_alpha_mode == pbr_types::STANDARD_MATERIAL_FLAGS_ALPHA_MODE_ALPHA_TO_COVERAGE) {
            gi = gi_probes::gi_gather_sample(in.frag_coord.xy - view_bindings::view.main_pass_viewport.xy, in.N, normalize(in.world_normal));
            gi_from_gather = gi.valid;
        }
        if (!gi.valid) {
            gi = gi_probes::gi_probe_sample_geo(in.world_position.xyz, in.N, normalize(in.world_normal), in.V);
        }
        if (gi.valid) {
            gi_debug_irr = gi.irradiance;
            gi_debug_sky = gi.sky_visibility;
            gi_debug_valid = true;
            // Final gather traces true per-pixel hemisphere occlusion directly; attenuate screen-space
            // diffuse GTAO on the gather term to 20% micro-crevice detail so corners aren't double-darkened
            // or injected with GTAO shimmer (specular occlusion and probe path stay untouched).
            let gi_ao = select(diffuse_occlusion, mix(vec3(1.0), diffuse_occlusion, 0.2), gi_from_gather);
            gi_debug_ao = gi_ao;
            indirect_light += gi.irradiance * diffuse_color * gi_ao;
            found_diffuse_indirect = true;
            ambient_scale = gi_probes::gi_probe_ambient_scale();
            if (gi_probes::gi_probe_sky_occlusion_enabled()) {
                gi_sky_vis = gi.sky_visibility;
                gi_sky_occluded = true;
            }
        }
    }
    let effective_sky_vis = select(sky_visibility, gi_sky_vis, gi_sky_occluded);

    var found_transmitted_diffuse_indirect = false;
    var back_ambient_scale = 1.0;
    var back_effective_sky_vis = sky_visibility;
    @if(STANDARD_MATERIAL_DIFFUSE_OR_SPECULAR_TRANSMISSION) {
        @if(GI_PROBES) {
            let gi_back = gi_probes::gi_probe_sample_geo(
                diffuse_transmissive_lobe_world_position.xyz,
                -in.N,
                -normalize(in.world_normal),
                -in.V,
            );
            if (gi_back.valid) {
                @if(STANDARD_MATERIAL_DIFFUSE_TRANSMISSION) {
                    transmitted_light += gi_back.irradiance * diffuse_transmissive_color;
                }
                found_transmitted_diffuse_indirect = true;
                back_ambient_scale = gi_probes::gi_probe_ambient_scale();
                if (gi_probes::gi_probe_sky_occlusion_enabled()) {
                    back_effective_sky_vis = gi_back.sky_visibility;
                }
            }
        }
    }

    @if(STANDARD_MATERIAL_DIFFUSE_TRANSMISSION)
    // NOTE: We use the diffuse transmissive color, the second Lambertian lobe's calculated
    // world position, inverted normal and view vectors, and the following simplified
    // values for a fully diffuse transmitted light contribution approximation:
    //
    // perceptual_roughness = 1.0;
    // NdotV = 1.0;
    // F0 = vec3<f32>(0.0)
    // diffuse_occlusion = vec3<f32>(1.0)
    transmitted_light += ambient::ambient_light(diffuse_transmissive_lobe_world_position, -in.N, -in.V, 1.0, diffuse_transmissive_color, vec3<f32>(0.0), 1.0, vec3<f32>(1.0))
        * back_ambient_scale * select(sky_visibility, 1.0, found_transmitted_diffuse_indirect);

    @if(IRRADIANCE_VOLUME)
    // Irradiance volume light (indirect)
    if (!found_diffuse_indirect) {
        let irradiance_volume_light = irradiance_volume::irradiance_volume_light(
            in.world_position.xyz,
            in.N,
            &clusterable_object_index_ranges,
        );
        indirect_light += irradiance_volume_light * diffuse_color * diffuse_occlusion;
        found_diffuse_indirect = true;
    }

    // Environment map light (indirect) + forward glossy reflections (openlands patch)
    var spec_indirect = vec3<f32>(0.0);
    var use_ssr = false;
@if(ENVIRONMENT_MAP) {
    // If screen space reflections are going to be used for this material, only
    // accumulate the diffuse part of the environment map light. The SSR shader
    // will accumulate the specular part (including the environment map fallback
    // if SSR misses).
    @if(SCREEN_SPACE_REFLECTIONS)
    // openlands patch (own, PA-7): the material's own roughness, as the reflection pass reads it.
    use_ssr = in.material.perceptual_roughness <= view_bindings::ssr_settings.max_perceptual_roughness
        && in.material.perceptual_roughness >= view_bindings::ssr_settings.min_perceptual_roughness;

    @if(STANDARD_MATERIAL_ANISOTROPY)
    var bent_normal_lighting_input = lighting_input;
    @if(STANDARD_MATERIAL_ANISOTROPY)
    bend_normal_for_anisotropy(&bent_normal_lighting_input);
    @if(STANDARD_MATERIAL_ANISOTROPY)
    let environment_map_lighting_input = &bent_normal_lighting_input;
    @else   // STANDARD_MATERIAL_ANISOTROPY
    let environment_map_lighting_input = &lighting_input;

    let environment_light = environment_map::environment_map_light(
        environment_map_lighting_input,
        &clusterable_object_index_ranges,
        found_diffuse_indirect,
    );

    // openlands patch (own, lighting-v2 Stage 2a / BG-675 / local LightProbe indoor protection):
    // sky visibility occludes only the view's fallback sky cubemap (`view_sky_share`), so local
    // interior `LightProbe` cubemaps shine at full strength even where `effective_sky_vis == 0`.
    let spec_sky_vis = mix(1.0, effective_sky_vis, environment_light.view_sky_share);
    var sky_diffuse = vec3(spec_sky_vis);
    var sky_specular = vec3(spec_sky_vis);
    @if(SURFACE_WEATHER) {
        if (!gi_sky_occluded) {
            let bounce = surface_sky_bounce(sky_visibility);
            if (bounce.w > 0.0 && bounce.x < 1.0) {
                let below = environment_map::view_map_from_below();
                sky_diffuse = mix(vec3(1.0), shade_bounce(environment_light.irradiance, below, bounce, sky_visibility), environment_light.view_sky_share);
                sky_specular = mix(vec3(1.0), shade_bounce(environment_light.radiance, below, bounce, sky_visibility), environment_light.view_sky_share);
            }
        }
    }

    indirect_light += environment_light.diffuse * diffuse_occlusion * sky_diffuse;
    if (!use_ssr) {
        spec_indirect = environment_light.specular * specular_occlusion * sky_specular;
    }
}

    // openlands patch (own, GI glossy reflections): energy-conserving blend of pre-pass screen/RT
    // reflections (`@binding(63)`, gated by `counts.z` bit 4 / 16u) over cubemap/probe specular.
@if(GI_PROBES) {
    if (!use_ssr
        && (view_bindings::gi_probe_volume.counts.z & 16u) != 0u
        && (sky_alpha_mode == pbr_types::STANDARD_MATERIAL_FLAGS_ALPHA_MODE_OPAQUE
            || sky_alpha_mode == pbr_types::STANDARD_MATERIAL_FLAGS_ALPHA_MODE_MASK
            || sky_alpha_mode == pbr_types::STANDARD_MATERIAL_FLAGS_ALPHA_MODE_ALPHA_TO_COVERAGE)) {
        let refl_px = vec2<i32>(in.frag_coord.xy - view_bindings::view.main_pass_viewport.xy);
        let refl = textureLoad(view_bindings::gi_reflections, refl_px, 0);
        if (refl.a >= 0.0) {
            let fade = saturate((0.55 - perceptual_roughness) / 0.1);
            let cov = fade * saturate(refl.a);
            let refl_rad = max(refl.rgb, vec3(0.0)) / max(view_bindings::view.exposure, 1e-6);
            let fss_ess = (F0 * F_ab.x + F_ab.y) * saturate(dot(F0, vec3(50.0 * 0.33)));
            spec_indirect = mix(spec_indirect, fss_ess * refl_rad * specular_occlusion, cov);
        }
    }
}
    indirect_light += spec_indirect;

    // Ambient light (indirect)
    // If we are lightmapped, disable the ambient contribution if requested.
    // This is to avoid double-counting ambient light. (It might be part of the lightmap)
    @if(LIGHTMAP)
    let enable_ambient = (view_bindings::lights.ambient_light_flags & mesh_view_types::AMBIENT_LIGHT_FLAGS_AFFECTS_LIGHTMAPPED_MESHES_BIT) != 0u;
    @else   // LIGHTMAP
    let enable_ambient = true;
    if (enable_ambient) {
        // Exterior DDGI cascades set `ambient_scale = 0.0`; fixed separate-interior volumes keep
        // `INTERIOR_AMBIENT_SCALE = 0.1` without sky-visibility multiplication.
        let ambient_sky = select(sky_visibility, 1.0, found_diffuse_indirect);
        indirect_light += ambient::ambient_light(in.world_position, in.N, in.V, NdotV, diffuse_color, F0, perceptual_roughness, diffuse_occlusion)
            * ambient_scale * ambient_sky;
    }

    // we'll use the specular component of the transmitted environment
    // light in the call to `specular_transmissive_light()` below
    var specular_transmitted_environment_light = vec3<f32>(0.0);

@if(ENVIRONMENT_MAP) {

@if(STANDARD_MATERIAL_DIFFUSE_OR_SPECULAR_TRANSMISSION) {
    // NOTE: We use the diffuse transmissive color, inverted normal and view vectors,
    // and the following simplified values for the transmitted environment light contribution
    // approximation:
    //
    // diffuse_color = vec3<f32>(1.0) // later we use `diffuse_transmissive_color` and `specular_transmissive_color`
    // NdotV = 1.0;
    // R = T // see definition below
    // F0 = vec3<f32>(1.0) (using F0_dielectric = 1, F0_metallic = 0 and metallic = 0)
    // diffuse_occlusion = 1.0
    //
    // (This one is slightly different from the other light types above, because the environment
    // map light returns both diffuse and specular components separately, and we want to use both)

    let T = -normalize(
        in.V + // start with view vector at entry point
        refract(in.V, -in.N, 1.0 / ior) * thickness // add refracted vector scaled by thickness, towards exit point
    ); // normalize to find exit point view vector

    var transmissive_environment_light_input: lighting::LightingInput;
    transmissive_environment_light_input.diffuse_color = vec3(1.0);
    transmissive_environment_light_input.layers[LAYER_BASE].NdotV = 1.0;
    transmissive_environment_light_input.P = in.world_position.xyz;
    transmissive_environment_light_input.layers[LAYER_BASE].N = -in.N;
    transmissive_environment_light_input.V = in.V;
    transmissive_environment_light_input.layers[LAYER_BASE].R = T;
    transmissive_environment_light_input.layers[LAYER_BASE].perceptual_roughness = perceptual_roughness;
    transmissive_environment_light_input.layers[LAYER_BASE].roughness = roughness;
    transmissive_environment_light_input.metallic = 0.0;
    transmissive_environment_light_input.F0_dielectric = vec3<f32>(1.0);
    transmissive_environment_light_input.F0_metallic = vec3<f32>(0.0);
    transmissive_environment_light_input.F_ab = vec2(0.1);
@if(STANDARD_MATERIAL_CLEARCOAT) {
    // No clearcoat.
    transmissive_environment_light_input.clearcoat_strength = 0.0;
    transmissive_environment_light_input.layers[LAYER_CLEARCOAT].NdotV = 0.0;
    transmissive_environment_light_input.layers[LAYER_CLEARCOAT].N = in.N;
    transmissive_environment_light_input.layers[LAYER_CLEARCOAT].R = vec3(0.0);
    transmissive_environment_light_input.layers[LAYER_CLEARCOAT].perceptual_roughness = 0.0;
    transmissive_environment_light_input.layers[LAYER_CLEARCOAT].roughness = 0.0;
}

    let transmitted_environment_light = environment_map::environment_map_light(
        &transmissive_environment_light_input,
        &clusterable_object_index_ranges,
        found_transmitted_diffuse_indirect,
    );

    @if(STANDARD_MATERIAL_DIFFUSE_TRANSMISSION)
    if (!found_transmitted_diffuse_indirect) {
        transmitted_light += transmitted_environment_light.diffuse * diffuse_transmissive_color * back_effective_sky_vis;
    }
    @if(STANDARD_MATERIAL_SPECULAR_TRANSMISSION)
    specular_transmitted_environment_light = transmitted_environment_light.specular * specular_transmissive_color * back_effective_sky_vis;

}

}

    // openlands patch (bevyengine/bevy#26211): HDR ceiling, here and on the total below.
    // openlands patch (own: blend/add emissive alpha): only `Premultiplied` expects RGB to be
    // premultiplied by alpha here; `Blend` multiplies by alpha in hardware `ALPHA_BLENDING` (and
    // OIT) and `Add` multiplies in `premultiply_alpha`, so multiplying here squared alpha (`alpha²`).
    let emissive_alpha_mode =
        in.material.flags & pbr_types::STANDARD_MATERIAL_FLAGS_ALPHA_MODE_RESERVED_BITS;
    let emissive_alpha_scale = select(
        1.0,
        output_color.a,
        emissive_alpha_mode == pbr_types::STANDARD_MATERIAL_FLAGS_ALPHA_MODE_PREMULTIPLIED,
    );
    var emissive_light =
        apply_hdr_ceiling(emissive.rgb * mix(1.0, view_bindings::view.exposure, emissive.a))
        * emissive_alpha_scale;

    // "The clearcoat layer is on top of emission in the layering stack.
    // Consequently, the emission is darkened by the Fresnel term."
    //
    // <https://github.com/KhronosGroup/glTF/blob/main/extensions/2.0/Khronos/KHR_materials_clearcoat/README.md#emission>
    @if(STANDARD_MATERIAL_CLEARCOAT) {
    let clearcoat_fresnel = lighting::F_Schlick(0.04, 1.0, clearcoat_NdotV);
    emissive_light = emissive_light * (1.0 - clearcoat * clearcoat_fresnel);
    }

@if(STANDARD_MATERIAL_SPECULAR_TRANSMISSION) {
    transmitted_light += transmission::specular_transmissive_light(in.world_position, in.frag_coord.xyz, view_z, in.N, in.V, F0, ior, thickness, perceptual_roughness, specular_transmissive_color, specular_transmitted_environment_light).rgb;

    if (in.material.flags & pbr_types::STANDARD_MATERIAL_FLAGS_ATTENUATION_ENABLED_BIT) != 0u
        && in.material.attenuation_distance != 0.0 {
        // Compute light attenuation using Beer's law.
        let transmittance = pow(
            in.material.attenuation_color.rgb,
            vec3<f32>(thickness / in.material.attenuation_distance),
        );
        transmitted_light *= transmittance;
    }
}

    // Total light
    output_color = vec4<f32>(
        apply_hdr_ceiling(
            (view_bindings::view.exposure * (transmitted_light + direct_light + indirect_light)) + emissive_light
        ),
        output_color.a
    );

    // openlands patch (own, GI debug view): live console `gi.debug` override
    // (`irradiance` = pure GI on neutral 0.5 grey, `diffuse` = GI x albedo only, `sky_vis` = 0..1,
    // `history` = gather history heat map, `traced_mismatch` = RT vs depth prepass,
    // `reference` = progressive path-traced ground truth in `irradiance` units).
    @if(GI_PROBES) {
        let gi_debug_mode = gi_probes::gi_probe_debug_mode();
        if (gi_debug_mode == 1u || gi_debug_mode == 6u) {
            let raw = select(vec3(0.0), gi_debug_irr * 0.5, gi_debug_valid);
            output_color = vec4<f32>(apply_hdr_ceiling(view_bindings::view.exposure * raw), output_color.a);
        } else if (gi_debug_mode == 2u) {
            let raw = select(vec3(0.0), gi_debug_irr * diffuse_color * gi_debug_ao, gi_debug_valid);
            output_color = vec4<f32>(apply_hdr_ceiling(view_bindings::view.exposure * raw), output_color.a);
        } else if (gi_debug_mode == 3u) {
            let v = select(0.0, gi_debug_sky, gi_debug_valid);
            output_color = vec4<f32>(vec3(v), output_color.a);
        } else if (gi_debug_mode == 4u || gi_debug_mode == 5u) {
            let c = gi_probes::gi_gather_debug_color(in.frag_coord.xy - view_bindings::view.main_pass_viewport.xy);
            output_color = vec4<f32>(c, output_color.a);
        }
    }

    output_color = clustering::cluster_debug_visualization(
        output_color,
        view_z,
        in.is_orthographic,
        clusterable_object_index_ranges,
        cluster_index,
    );

    return output_color;
}

@if(DISTANCE_FOG)
fn apply_fog(
    fog_params: mesh_view_types::Fog,
    input_color: vec4<f32>,
    fragment_world_position: vec3<f32>,
    view_world_position: vec3<f32>,
    frag_coord_xy: vec2<f32>,
) -> vec4<f32> {
    let view_to_world = fragment_world_position.xyz - view_world_position.xyz;

    // `length()` is used here instead of just `view_to_world.z` since that produces more
    // high quality results, especially for denser/smaller fogs. we get a "curved"
    // fog shape that remains consistent with camera rotation, instead of a "linear"
    // fog shape that looks a bit fake
    let distance = length(view_to_world);

    // Calculate view_z for shadow cascade selection
    let view_pos = view_transformations::position_world_to_view(fragment_world_position);
    let view_z = view_pos.z;

    // Approximate surface normal using view direction for shadow sampling
    let view_direction_normal = normalize(-view_to_world);
    let fragment_world_position_vec4 = vec4<f32>(fragment_world_position, 1.0);

    var scattering = vec3<f32>(0.0);
    if fog_params.directional_light_color.a > 0.0 {
        let view_to_world_normalized = view_to_world / distance;
        let n_directional_lights = view_bindings::lights.n_directional_lights;
        for (var i: u32 = 0u; i < n_directional_lights; i = i + 1u) {
            let light = view_bindings::lights.directional_lights[i];
            let scattering_contribution = pow(
                max(
                    dot(view_to_world_normalized, light.direction_to_light),
                    0.0
                ),
                fog_params.directional_light_exponent
            ) * light.color.rgb * view_bindings::view.exposure;

            // Sample shadow map to attenuate inscattering in shadowed areas
            var shadow: f32 = 1.0;
            if ((light.flags & mesh_view_types::DIRECTIONAL_LIGHT_FLAGS_SHADOWS_ENABLED_BIT) != 0u) {
                shadow = shadows::fetch_directional_shadow(i, fragment_world_position_vec4, view_direction_normal, view_z, frag_coord_xy);
            }
            scattering += scattering_contribution * shadow;
        }
    }

    if fog_params.mode == mesh_view_types::FOG_MODE_LINEAR {
        return package::render::fog::linear_fog(fog_params, input_color, distance, scattering);
    } else if fog_params.mode == mesh_view_types::FOG_MODE_EXPONENTIAL {
        return package::render::fog::exponential_fog(fog_params, input_color, distance, scattering);
    } else if fog_params.mode == mesh_view_types::FOG_MODE_EXPONENTIAL_SQUARED {
        return package::render::fog::exponential_squared_fog(fog_params, input_color, distance, scattering);
    } else if fog_params.mode == mesh_view_types::FOG_MODE_ATMOSPHERIC {
        return package::render::fog::atmospheric_fog(fog_params, input_color, distance, scattering);
    } else {
        return input_color;
    }
}

@if(PREMULTIPLY_ALPHA)
fn premultiply_alpha(standard_material_flags: u32, color: vec4<f32>) -> vec4<f32> {
// `Blend`, `Premultiplied` and `Alpha` all share the same `BlendState`. Depending
// on the alpha mode, we premultiply the color channels by the alpha channel value,
// (and also optionally replace the alpha value with 0.0) so that the result produces
// the desired blend mode when sent to the blending operation.
@if(BLEND_PREMULTIPLIED_ALPHA) {
    // For `BlendState::PREMULTIPLIED_ALPHA_BLENDING` the blend function is:
    //
    //     result = 1 * src_color + (1 - src_alpha) * dst_color
    let alpha_mode = standard_material_flags & pbr_types::STANDARD_MATERIAL_FLAGS_ALPHA_MODE_RESERVED_BITS;
    if alpha_mode == pbr_types::STANDARD_MATERIAL_FLAGS_ALPHA_MODE_ADD {
        // Here, we premultiply `src_color` by `src_alpha`, and replace `src_alpha` with 0.0:
        //
        //     src_color *= src_alpha
        //     src_alpha = 0.0
        //
        // We end up with:
        //
        //     result = 1 * (src_alpha * src_color) + (1 - 0) * dst_color
        //     result = src_alpha * src_color + 1 * dst_color
        //
        // Which is the blend operation for additive blending
        return vec4<f32>(color.rgb * color.a, 0.0);
    } else {
        // Here, we don't do anything, so that we get premultiplied alpha blending. (As expected)
        return color.rgba;
    }
}
// `Multiply` uses its own `BlendState`, but we still need to premultiply here in the
// shader so that we get correct results as we tweak the alpha channel
@if(BLEND_MULTIPLY) {
    // The blend function is:
    //
    //     result = dst_color * src_color + (1 - src_alpha) * dst_color
    //
    // We premultiply `src_color` by `src_alpha`:
    //
    //     src_color *= src_alpha
    //
    // We end up with:
    //
    //     result = dst_color * (src_color * src_alpha) + (1 - src_alpha) * dst_color
    //     result = src_alpha * (src_color * dst_color) + (1 - src_alpha) * dst_color
    //
    // Which is the blend operation for multiplicative blending with arbitrary mixing
    // controlled by the source alpha channel
    return vec4<f32>(color.rgb * color.a, color.a);
}
}

/// fog, alpha premultiply
/// for non-hdr cameras, tonemapping and debanding
fn main_pass_post_lighting_processing(
    pbr_input: pbr_types::PbrInput,
    input_color: vec4<f32>,
) -> vec4<f32> {
    var output_color = input_color;

    @if(DISTANCE_FOG)
    // fog
    if ((pbr_input.material.flags & pbr_types::STANDARD_MATERIAL_FLAGS_FOG_ENABLED_BIT) != 0u) {
        output_color = apply_fog(
            view_bindings::fog,
            output_color,
            pbr_input.world_position.xyz,
            view_bindings::view.world_position.xyz,
            pbr_input.frag_coord.xy,
        );
        // openlands patch (bevyengine/bevy#26211)
        // Fog adds exposed light scattered from directional lights.
        output_color = vec4(apply_hdr_ceiling(output_color.rgb), output_color.a);
    }

@if(TONEMAP_IN_SHADER) {
    output_color = tone_mapping(output_color, view_bindings::view.color_grading);
@if(DEBAND_DITHER) {
    var output_rgb = output_color.rgb;
    output_rgb = powsafe(output_rgb, 1.0 / 2.2);
    output_rgb += screen_space_dither(pbr_input.frag_coord.xy);
    // This conversion back to linear space is required because our output texture format is
    // SRGB; the GPU will assume our output is linear and will apply an SRGB conversion.
    output_rgb = powsafe(output_rgb, 2.2);
    output_color = vec4(output_rgb, output_color.a);
}
}
    @if(PREMULTIPLY_ALPHA)
    output_color = premultiply_alpha(pbr_input.material.flags, output_color);
    return output_color;
}
