// Instanced screen-space glyphs sampled from a signed-distance-field atlas.
// The SDF keeps text crisp from 4 px to hundreds of pixels per glyph, which is
// the whole point of a zoomable editor.

struct Viewport {
    size: vec2<f32>,
    glyph_px: f32,
    glyph_spread: f32,
};

@group(0) @binding(0) var<uniform> vp: Viewport;
@group(0) @binding(1) var atlas: texture_2d<f32>;
@group(0) @binding(2) var atlas_sampler: sampler;

struct Instance {
    @location(0) rect: vec4<f32>,
    @location(1) uv: vec4<f32>,
    @location(2) color: u32,
    // Screen pixels per atlas pixel, times the SDF spread: converts a stored
    // distance into screen pixels in one multiply.
    @location(3) dist_scale: f32,
};

struct VsOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) color: vec4<f32>,
    @location(2) dist_scale: f32,
};

const CORNERS: array<vec2<f32>, 6> = array<vec2<f32>, 6>(
    vec2<f32>(0.0, 0.0),
    vec2<f32>(1.0, 0.0),
    vec2<f32>(0.0, 1.0),
    vec2<f32>(1.0, 0.0),
    vec2<f32>(1.0, 1.0),
    vec2<f32>(0.0, 1.0),
);

@vertex
fn vs_main(@builtin(vertex_index) vi: u32, inst: Instance) -> VsOut {
    let c = CORNERS[vi];
    let p = inst.rect.xy + inst.rect.zw * c;
    var out: VsOut;
    out.clip = vec4<f32>(
        p.x / vp.size.x * 2.0 - 1.0,
        1.0 - p.y / vp.size.y * 2.0,
        0.0,
        1.0,
    );
    out.uv = mix(inst.uv.xy, inst.uv.zw, c);
    out.color = unpack4x8unorm(inst.color);
    out.dist_scale = inst.dist_scale;
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let s = textureSample(atlas, atlas_sampler, in.uv).r;
    // 0.5 is the glyph outline and the stored distance is positive *outside*
    // the glyph, so coverage decreases as the distance grows.
    let dist_px = (s - 0.5) * in.dist_scale;
    let a = clamp(0.5 - dist_px, 0.0, 1.0);
    if (a <= 0.0) {
        discard;
    }
    return vec4<f32>(in.color.rgb, in.color.a * a);
}
