// Copies a baked static sun shadow map into the live cascade depth slice, texel for texel,
// before dynamic movers are drawn over it.
//
// Ported from Renzora (`crates/renzora_lighting/src/baked/lay_down.wesl`, commit `0568699`, MIT).
// A fullscreen depth draw rather than a texture copy because the live shadow map is Bevy's and
// is not created with `COPY_DST`.

@group(0) @binding(0) var baked: texture_depth_2d;

@fragment
fn fragment(@builtin(position) position: vec4<f32>) -> @builtin(frag_depth) f32 {
    return textureLoad(baked, vec2<i32>(position.xy), 0);
}
