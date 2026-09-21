// Instanced screen-space quads: fills, rounded corners and inset borders.
// Positions arrive in physical pixels, y-down.

struct Viewport {
    size: vec2<f32>,
    glyph_px: f32,
    glyph_spread: f32,
};

@group(0) @binding(0) var<uniform> vp: Viewport;

struct Instance {
    // x, y, width, height in pixels (y grows downward).
    @location(0) rect: vec4<f32>,
    @location(1) color: u32,
    @location(2) border_color: u32,
    // Corner radius and border width, in quarter-pixels.
    @location(3) radius_q: u32,
    @location(4) border_q: u32,
};

struct VsOut {
    @builtin(position) clip: vec4<f32>,
    // Pixel offset within the rect.
    @location(0) local: vec2<f32>,
    @location(1) size: vec2<f32>,
    @location(2) fill: vec4<f32>,
    @location(3) stroke: vec4<f32>,
    @location(4) radius: f32,
    @location(5) border: f32,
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
    out.local = inst.rect.zw * c;
    out.size = inst.rect.zw;
    out.fill = unpack4x8unorm(inst.color);
    out.stroke = unpack4x8unorm(inst.border_color);
    out.radius = f32(inst.radius_q) * 0.25;
    out.border = f32(inst.border_q) * 0.25;
    return out;
}

// Signed distance to a rounded box centred on the origin.
fn sd_round_box(p: vec2<f32>, half: vec2<f32>, r: f32) -> f32 {
    let q = abs(p) - half + vec2<f32>(r, r);
    return length(max(q, vec2<f32>(0.0, 0.0))) + min(max(q.x, q.y), 0.0) - r;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let half = in.size * 0.5;
    let r = min(in.radius, min(half.x, half.y));
    let d = sd_round_box(in.local - half, half, r);
    // One pixel of coverage feathering, in screen pixels.
    let outer = clamp(0.5 - d, 0.0, 1.0);
    if (outer <= 0.0) {
        discard;
    }
    if (in.border <= 0.0) {
        return vec4<f32>(in.fill.rgb, in.fill.a * outer);
    }
    let inner = clamp(0.5 - (d + in.border), 0.0, 1.0);
    let stroke = max(outer - inner, 0.0);
    let rgb = (in.fill.rgb * inner + in.stroke.rgb * stroke) / max(outer, 1.0e-5);
    let a = (in.fill.a * inner + in.stroke.a * stroke) / max(outer, 1.0e-5);
    return vec4<f32>(rgb, a * outer);
}
