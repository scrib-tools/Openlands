// `ol_atmos_bevy::FroxelFogMaterial`: Bevy's StandardMaterial fragment
// (forward) fogged by the view medium (`view_fog`: underwater `TranslucentMedium`
// when submerged, else the translucent media volume; weather.md "Fog", F3 step 4,
// water-translucents.md).

import ol_render_order_bevy::translucent_fog::{view_fog, view_fog_apply, FOG_BLEND, FOG_PREMULTIPLIED, FOG_ADD, FOG_MULTIPLY};
import bevy_render::view::apply_hdr_ceiling;
import bevy_pbr::render::mesh_view_bindings::view;
import bevy_pbr::render::pbr_types::{
    STANDARD_MATERIAL_FLAGS_ALPHA_MODE_RESERVED_BITS, STANDARD_MATERIAL_FLAGS_ALPHA_MODE_PREMULTIPLIED,
    STANDARD_MATERIAL_FLAGS_ALPHA_MODE_ADD, STANDARD_MATERIAL_FLAGS_ALPHA_MODE_MULTIPLY,
    STANDARD_MATERIAL_FLAGS_UNLIT_BIT,
};
import bevy_pbr::render::{
    forward_io::{VertexOutput, FragmentOutput},
    pbr_fragment::pbr_input_from_standard_material,
    pbr_functions::{alpha_discard, apply_pbr_lighting, main_pass_post_lighting_processing, visibility_range_dither},
};

// (near, far, slices, enabled) of the volume.
@group(constants::MATERIAL_BIND_GROUP) @binding(110) var<uniform> fog_params: vec4<f32>;
@group(constants::MATERIAL_BIND_GROUP) @binding(111) var fog_volume: texture_3d<f32>;
@group(constants::MATERIAL_BIND_GROUP) @binding(112) var fog_sampler: sampler;
// `TranslucentMedium`: the medium the view is in (water-translucents.md; NONE = air fog volume).
@group(constants::MATERIAL_BIND_GROUP) @binding(114) var fog_medium: texture_2d<f32>;

@fragment
fn fragment(in: VertexOutput, @builtin(front_facing) is_front: bool) -> FragmentOutput {
@if(VISIBILITY_RANGE_DITHER) {
    visibility_range_dither(in.position, in.visibility_range_dither);
}
    var pbr = pbr_input_from_standard_material(in, is_front);
    pbr.material.base_color = alpha_discard(pbr.material.flags, pbr.material.alpha_cutoff, pbr.material.base_color);
    var out: FragmentOutput;
    if (pbr.material.flags & STANDARD_MATERIAL_FLAGS_UNLIT_BIT) == 0u {
        out.color = apply_pbr_lighting(pbr);
    } else {
        out.color = pbr.material.base_color;
    }

    let uv = (in.position.xy - view.main_pass_viewport.xy) / view.main_pass_viewport.zw;
    let fog = view_fog(fog_volume, fog_sampler, fog_params, fog_medium, view.world_from_clip, uv, view.world_position, in.world_position.xyz, view.exposure);
    let bits = pbr.material.flags & STANDARD_MATERIAL_FLAGS_ALPHA_MODE_RESERVED_BITS;
    var mode = FOG_BLEND;
    if bits == STANDARD_MATERIAL_FLAGS_ALPHA_MODE_PREMULTIPLIED {
        mode = FOG_PREMULTIPLIED;
    } else if bits == STANDARD_MATERIAL_FLAGS_ALPHA_MODE_ADD {
        mode = FOG_ADD;
    } else if bits == STANDARD_MATERIAL_FLAGS_ALPHA_MODE_MULTIPLY {
        mode = FOG_MULTIPLY;
    }
    out.color = view_fog_apply(out.color, fog, mode);
    out.color = vec4(apply_hdr_ceiling(out.color.rgb), out.color.a);
    out.color = main_pass_post_lighting_processing(pbr, out.color);
    return out;
}
