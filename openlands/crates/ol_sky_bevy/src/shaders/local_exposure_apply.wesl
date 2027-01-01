// Patry bilateral-grid Local Exposure — fullscreen apply pass
// (Patry, SIGGRAPH 2021, "Ghost of Tsushima"; exposure-tonemap.md Slice 3; lighting-v2.md Stage 4b).
// Mirrors `ol_sky::local_exposure::local_exposure_gain`.

import bevy_core_pipeline::fullscreen_vertex_shader::FullscreenVertexOutput;
import bevy_render::view::View;

struct LocalExposureUniform {
    // x: highlight_contrast, y: shadow_contrast, z: detail, w: log2(middle_grey).
    params0: vec4<f32>,
    // x: blend (0 bilateral .. 1 gaussian), y: log_min, z: inv_log_range, w: log_range.
    params1: vec4<f32>,
}

@group(0) @binding(0) var<uniform> le: LocalExposureUniform;
@group(0) @binding(1) var hdr_src: texture_2d<f32>;
@group(0) @binding(2) var bilateral_tex: texture_3d<f32>;
@group(0) @binding(3) var gaussian_tex: texture_2d<f32>;
@group(0) @binding(4) var linear_sampler: sampler;
@group(0) @binding(5) var<uniform> view: View;

// tunables: const (Rec. 709 luminance weights)
const REC709: vec3<f32> = vec3<f32>(0.2126, 0.7152, 0.0722);

fn local_exposure_gain(log_lum: f32, base_log_lum: f32) -> f32 {
    let mid = le.params0.w;
    let base_diff = base_log_lum - mid;
    let contrast = select(le.params0.y, le.params0.x, base_diff >= 0.0);
    let detail_diff = log_lum - base_log_lum;
    let target_log = mid + base_diff * contrast + detail_diff * le.params0.z;
    let delta_log = clamp(target_log - log_lum, -3.0, 3.0);
    return exp2(delta_log);
}

@fragment
fn fragment(in: FullscreenVertexOutput) -> @location(0) vec4<f32> {
    let src = textureSample(hdr_src, linear_sampler, in.uv);
    let lum = min(dot(max(src.rgb, vec3(0.0)), REC709), 65504.0);
    if !(lum > 1e-6) {
        return src;
    }
    // Include auto_exposure's GPU-written color_grading.exposure delta so both raster
    // (pre_exposure=true) and --rt (pre_exposure=false) center log_lum on middle_grey.
    let log_lum = log2(lum) + view.color_grading.exposure;
    let z = saturate((log_lum - le.params1.y) * le.params1.z);
    let base_b = textureSampleLevel(bilateral_tex, linear_sampler, vec3(in.uv, z), 0.0).r;
    let base_g = textureSampleLevel(gaussian_tex, linear_sampler, in.uv, 0.0).r;
    let base_log = mix(base_b, base_g, le.params1.x);
    let gain = local_exposure_gain(log_lum, base_log);
    return vec4(src.rgb * gain, src.a);
}
