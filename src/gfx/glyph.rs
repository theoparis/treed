//! Signed-distance-field glyph atlas.
//!
//! Glyphs are rasterised once at [`ATLAS_PX`] into a coverage bitmap, converted
//! to a signed distance field with an exact Euclidean distance transform, and
//! packed into a single `R8Unorm` texture. The fragment shader turns the stored
//! distance into screen-space coverage, so a glyph stays crisp whether it is
//! drawn 4 px or 400 px tall — the property that makes text legible at every
//! zoom level of the treemap.

use std::path::Path;

/// Size every glyph is rasterised at.
pub const ATLAS_PX: f32 = 48.0;
/// Signed-distance range stored around the glyph outline, in atlas pixels.
pub const SPREAD: f32 = 4.0;

const PAD: u32 = 6;
const ATLAS_SIZE: u32 = 1024;
/// Printable ASCII, space included (its raster is empty, so it becomes a blank
/// slot that still advances the pen).
const ASCII_FIRST: u32 = 32;
const ASCII_LAST: u32 = 126;
const ASCII_SLOTS: usize = (ASCII_LAST - ASCII_FIRST + 1) as usize;
const SLOT_TAB: usize = ASCII_SLOTS;
const SLOT_MISSING: usize = ASCII_SLOTS + 1;
const SLOT_COUNT: usize = ASCII_SLOTS + 2;

fn slot_index(ch: char) -> usize {
    let c = ch as u32;
    if (ASCII_FIRST..=ASCII_LAST).contains(&c) {
        (c - ASCII_FIRST) as usize
    } else if ch == '\t' {
        SLOT_TAB
    } else {
        // Everything outside ASCII renders as one hollow box. Non-ASCII glyph
        // mapping is font dependent (Menlo's U+00B7 rasterises as a large
        // summation shape here), so the interface itself stays ASCII.
        SLOT_MISSING
    }
}

/// Placement of one glyph quad, expressed at a font size of 1 px.
#[derive(Clone, Copy, Debug, Default)]
pub struct GlyphSlot {
    /// `[u0, v0, u1, v1]` in atlas texture coordinates.
    pub uv: [f32; 4],
    /// Quad offset from the top-left of the character cell, per 1 px of font.
    pub off: [f32; 2],
    /// Quad size per 1 px of font.
    pub size: [f32; 2],
    /// True for space-like glyphs that produce no quad.
    pub blank: bool,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable, Debug)]
pub struct GlyphInstance {
    pub rect: [f32; 4],
    pub uv: [f32; 4],
    pub color: u32,
    /// Screen pixels per atlas pixel, pre-multiplied by [`SPREAD`].
    pub dist_scale: f32,
}

pub struct GlyphAtlas {
    pub view: wgpu::TextureView,
    pub sampler: wgpu::Sampler,
    slots: [GlyphSlot; SLOT_COUNT],
    /// Cell advance, line height and ascent per 1 px of font size.
    pub advance: f32,
    pub line_height: f32,
    pub ascent: f32,
    /// Which font file was used (for the HUD).
    pub font_name: String,
}

impl GlyphAtlas {
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        font_bytes: &[u8],
        collection_index: u32,
        font_name: impl Into<String>,
    ) -> anyhow::Result<Self> {
        let font_name = font_name.into();
        let settings = fontdue::FontSettings {
            collection_index,
            scale: ATLAS_PX,
            ..Default::default()
        };
        let font = fontdue::Font::from_bytes(font_bytes, settings)
            .map_err(|e| anyhow::anyhow!("cannot parse font {font_name}: {e}"))?;

        let line = font
            .horizontal_line_metrics(ATLAS_PX)
            .ok_or_else(|| anyhow::anyhow!("font {font_name} has no horizontal metrics"))?;
        // Monospace: one maximum advance for every cell keeps columns aligned
        // even if a face has slightly wider glyphs than the reference character.
        let advance_px = (ASCII_FIRST..=ASCII_LAST)
            .map(|c| {
                font.metrics(char::from_u32(c).unwrap(), ATLAS_PX)
                    .advance_width
            })
            .fold(0.0f32, f32::max);
        let ascent_px = line.ascent;

        let mut atlas = vec![0u8; (ATLAS_SIZE * ATLAS_SIZE) as usize];
        let mut slots = [GlyphSlot::default(); SLOT_COUNT];
        let mut pen_x = PAD;
        let mut pen_y = PAD;
        let mut row_h = 0u32;

        for ch in (ASCII_FIRST..=ASCII_LAST).map(|c| char::from_u32(c).unwrap()) {
            let slot = slot_index(ch);
            let (metrics, coverage) = font.rasterize(ch, ATLAS_PX);
            let raster = Raster {
                xmin: metrics.xmin,
                ymin: metrics.ymin,
                width: metrics.width as u32,
                height: metrics.height as u32,
                data: coverage,
            };
            blit_slot(
                &raster,
                &mut atlas,
                &mut slots[slot],
                &mut pen_x,
                &mut pen_y,
                &mut row_h,
                ascent_px,
            );
        }
        for (slot, raster) in [
            (SLOT_TAB, tab_raster(advance_px, line.ascent)),
            (SLOT_MISSING, missing_raster(advance_px, line.ascent)),
        ] {
            blit_slot(
                &raster,
                &mut atlas,
                &mut slots[slot],
                &mut pen_x,
                &mut pen_y,
                &mut row_h,
                ascent_px,
            );
        }
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("glyph-atlas"),
            size: wgpu::Extent3d {
                width: ATLAS_SIZE,
                height: ATLAS_SIZE,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &atlas,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(ATLAS_SIZE),
                rows_per_image: Some(ATLAS_SIZE),
            },
            wgpu::Extent3d {
                width: ATLAS_SIZE,
                height: ATLAS_SIZE,
                depth_or_array_layers: 1,
            },
        );

        Ok(Self {
            view: texture.create_view(&wgpu::TextureViewDescriptor::default()),
            sampler: device.create_sampler(&wgpu::SamplerDescriptor {
                label: Some("glyph-atlas"),
                address_mode_u: wgpu::AddressMode::ClampToEdge,
                address_mode_v: wgpu::AddressMode::ClampToEdge,
                address_mode_w: wgpu::AddressMode::ClampToEdge,
                mag_filter: wgpu::FilterMode::Linear,
                min_filter: wgpu::FilterMode::Linear,
                ..Default::default()
            }),
            slots,
            advance: adv_units(advance_px),
            line_height: line.new_line_size / ATLAS_PX,
            ascent: line.ascent / ATLAS_PX,
            font_name,
        })
    }

    pub fn slot(&self, ch: char) -> &GlyphSlot {
        &self.slots[slot_index(ch)]
    }

    pub fn advance_at(&self, font_px: f32) -> f32 {
        self.advance * font_px
    }

    pub fn line_height_at(&self, font_px: f32) -> f32 {
        self.line_height * font_px
    }

    /// Append a glyph quad for `ch` whose character cell starts at `(pen_x, pen_y)`.
    pub fn push(
        &self,
        out: &mut Vec<GlyphInstance>,
        ch: char,
        pen_x: f32,
        pen_y: f32,
        font_px: f32,
        color: u32,
    ) {
        let slot = self.slot(ch);
        if slot.blank || font_px <= 0.0 {
            return;
        }
        let x = pen_x + slot.off[0] * font_px;
        let y = pen_y + slot.off[1] * font_px;
        let w = slot.size[0] * font_px;
        let h = slot.size[1] * font_px;
        if !(x.is_finite() && y.is_finite() && w > 0.0 && h > 0.0) {
            return;
        }
        out.push(GlyphInstance {
            rect: [x, y, w, h],
            uv: slot.uv,
            color,
            dist_scale: (font_px / ATLAS_PX) * SPREAD,
        });
    }
}

fn adv_units(advance_px: f32) -> f32 {
    advance_px / ATLAS_PX
}

struct Raster {
    xmin: i32,
    ymin: i32,
    width: u32,
    height: u32,
    data: Vec<u8>,
}

#[allow(clippy::too_many_arguments)]
fn blit_slot(
    raster: &Raster,
    atlas: &mut [u8],
    slot: &mut GlyphSlot,
    pen_x: &mut u32,
    pen_y: &mut u32,
    row_h: &mut u32,
    ascent_px: f32,
) {
    let w = raster.width + 2 * PAD;
    let h = raster.height + 2 * PAD;
    if raster.width == 0 || raster.height == 0 {
        slot.blank = true;
        return;
    }
    if *pen_x + w + PAD > ATLAS_SIZE {
        *pen_x = PAD;
        *pen_y += *row_h + PAD;
        *row_h = 0;
    }
    assert!(
        *pen_y + h + PAD <= ATLAS_SIZE,
        "glyph atlas overflow: increase ATLAS_SIZE"
    );

    // Coverage in a padded box, then the exact signed distance to the outline.
    let mut coverage = vec![0u8; (w * h) as usize];
    for y in 0..raster.height {
        let src = (y * raster.width) as usize;
        let dst = ((y + PAD) * w + PAD) as usize;
        coverage[dst..dst + raster.width as usize]
            .copy_from_slice(&raster.data[src..src + raster.width as usize]);
    }
    let sdf = sdf_from_coverage(&coverage, w as usize, h as usize);
    for y in 0..h {
        let dst = ((*pen_y + y) * ATLAS_SIZE + *pen_x) as usize;
        let src = (y * w) as usize;
        atlas[dst..dst + w as usize].copy_from_slice(&sdf[src..src + w as usize]);
    }

    slot.uv = [
        *pen_x as f32 / ATLAS_SIZE as f32,
        *pen_y as f32 / ATLAS_SIZE as f32,
        (*pen_x + w) as f32 / ATLAS_SIZE as f32,
        (*pen_y + h) as f32 / ATLAS_SIZE as f32,
    ];
    // The quad covers the padded box; the ink sits `PAD` inside it. The
    // vertical offset measures from the top of the line box (ascent above the
    // baseline) down to the top of the bitmap.
    slot.off = [
        (raster.xmin - PAD as i32) as f32 / ATLAS_PX,
        (ascent_px - (raster.ymin + raster.height as i32) as f32 - PAD as f32) / ATLAS_PX,
    ];
    slot.size = [w as f32 / ATLAS_PX, h as f32 / ATLAS_PX];
    slot.blank = false;

    *pen_x += w + 1;
    *row_h = (*row_h).max(h);
}

/// Coverage bitmap -> signed distance field, encoded with 0.5 at the outline.
fn sdf_from_coverage(cov: &[u8], w: usize, h: usize) -> Vec<u8> {
    const INF: f64 = 1.0e20;
    let n = w * h;
    let inside: Vec<bool> = cov.iter().map(|&c| c >= 128).collect();
    let mut dist_out = vec![0.0f64; n];
    let mut dist_in = vec![0.0f64; n];
    for i in 0..n {
        dist_out[i] = if inside[i] { 0.0 } else { INF };
        dist_in[i] = if inside[i] { INF } else { 0.0 };
    }
    edt2d(&mut dist_out, w, h);
    edt2d(&mut dist_in, w, h);
    (0..n)
        .map(|i| {
            // Positive outside the glyph, negative inside. Distances are
            // measured between pixel centres, so half a pixel of each belongs
            // to the other side: pull the value towards the crossing by 0.5 on
            // whichever side of the outline this pixel sits.
            let raw = dist_out[i].sqrt() - dist_in[i].sqrt();
            let d = if raw >= 0.0 { raw - 0.5 } else { raw + 0.5 };
            let v = (0.5 + d as f32 / SPREAD).clamp(0.0, 1.0);
            (v * 255.0 + 0.5) as u8
        })
        .collect()
}

/// Exact squared Euclidean distance transform (Felzenszwalb & Huttenlocher).
fn edt2d(f: &mut [f64], w: usize, h: usize) {
    let mut col = vec![0.0f64; h];
    for x in 0..w {
        for y in 0..h {
            col[y] = f[y * w + x];
        }
        edt_1d(&mut col);
        for y in 0..h {
            f[y * w + x] = col[y];
        }
    }
    let mut row = vec![0.0f64; w];
    for y in 0..h {
        row.copy_from_slice(&f[y * w..(y + 1) * w]);
        edt_1d(&mut row);
        f[y * w..(y + 1) * w].copy_from_slice(&row);
    }
}

fn edt_1d(f: &mut [f64]) {
    let n = f.len();
    if n == 0 {
        return;
    }
    let mut out = vec![0.0f64; n];
    let mut v = vec![0usize; n];
    let mut z = vec![0.0f64; n + 1];
    let mut k = 0usize;
    v[0] = 0;
    z[0] = f64::NEG_INFINITY;
    z[1] = f64::INFINITY;
    for q in 1..n {
        let mut s = {
            let (p, qq) = (v[k], q);
            let fp = f[p] + (p * p) as f64;
            let fq = f[qq] + (qq * qq) as f64;
            (fq - fp) / (2.0 * (qq as f64 - p as f64))
        };
        while s <= z[k] {
            k -= 1;
            let (p, qq) = (v[k], q);
            let fp = f[p] + (p * p) as f64;
            let fq = f[qq] + (qq * qq) as f64;
            s = (fq - fp) / (2.0 * (qq as f64 - p as f64));
        }
        k += 1;
        v[k] = q;
        z[k] = s;
        z[k + 1] = f64::INFINITY;
    }
    let mut k = 0usize;
    for q in 0..n {
        while z[k + 1] < q as f64 {
            k += 1;
        }
        let d = q as f64 - v[k] as f64;
        out[q] = d * d + f[v[k]];
    }
    f.copy_from_slice(&out);
}

/// A right-pointing chevron for tab characters.
fn tab_raster(advance_px: f32, ascent: f32) -> Raster {
    let w = advance_px.round().max(4.0) as u32;
    let h = (ascent * 0.55).round().max(4.0) as u32;
    let mut data = vec![0u8; (w * h) as usize];
    let t = (h as f32 / 5.0).max(1.2);
    let x0 = 2.0f32;
    let x1 = (w as f32 * 0.6).max(x0 + 2.0);
    let mid = h as f32 * 0.5;
    draw_line(&mut data, w, h, x0, 2.0, x1, mid, t);
    draw_line(&mut data, w, h, x1, mid, x0, h as f32 - 2.0, t);
    Raster {
        xmin: 0,
        ymin: (ascent * 0.22).round() as i32,
        width: w,
        height: h,
        data,
    }
}

/// A hollow box for characters the font cannot draw.
fn missing_raster(advance_px: f32, ascent: f32) -> Raster {
    let w = (advance_px * 0.8).round().max(4.0) as u32;
    let h = (ascent * 0.6).round().max(4.0) as u32;
    let mut data = vec![0u8; (w * h) as usize];
    let t = (h as f32 / 6.0).max(1.2);
    let (x0, y0) = (1.5f32, 1.5f32);
    let (x1, y1) = (w as f32 - 2.5, h as f32 - 2.5);
    draw_line(&mut data, w, h, x0, y0, x1, y0, t);
    draw_line(&mut data, w, h, x1, y0, x1, y1, t);
    draw_line(&mut data, w, h, x1, y1, x0, y1, t);
    draw_line(&mut data, w, h, x0, y1, x0, y0, t);
    Raster {
        xmin: 0,
        ymin: (ascent * 0.2).round() as i32,
        width: w,
        height: h,
        data,
    }
}

/// Stamp a soft-edged line segment into a coverage bitmap.
fn draw_line(buf: &mut [u8], w: u32, h: u32, x0: f32, y0: f32, x1: f32, y1: f32, thickness: f32) {
    let len = ((x1 - x0).powi(2) + (y1 - y0).powi(2)).sqrt();
    let steps = (len * 2.0).ceil().max(1.0) as u32;
    let r = (thickness * 0.5).max(0.5);
    for s in 0..=steps {
        let t = s as f32 / steps as f32;
        let cx = x0 + (x1 - x0) * t;
        let cy = y0 + (y1 - y0) * t;
        let x_lo = ((cx - r - 1.0).floor().max(0.0)) as u32;
        let x_hi = ((cx + r + 1.0).ceil().min(w as f32 - 1.0)) as u32;
        let y_lo = ((cy - r - 1.0).floor().max(0.0)) as u32;
        let y_hi = ((cy + r + 1.0).ceil().min(h as f32 - 1.0)) as u32;
        for y in y_lo..=y_hi {
            for x in x_lo..=x_hi {
                let d = ((x as f32 + 0.5 - cx).powi(2) + (y as f32 + 0.5 - cy).powi(2)).sqrt();
                let cov = (r + 0.5 - d).clamp(0.0, 1.0);
                let px = &mut buf[(y * w + x) as usize];
                *px = (*px).max((cov * 255.0) as u8);
            }
        }
    }
}

/// Renders glyph quads from the atlas.
pub struct TextPipeline {
    pub pipeline: wgpu::RenderPipeline,
}

impl TextPipeline {
    pub fn new(
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
        layout: &wgpu::BindGroupLayout,
    ) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("text"),
            source: wgpu::ShaderSource::Wgsl(include_str!("text.wgsl").into()),
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("text"),
            bind_group_layouts: &[Some(layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("text"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<GlyphInstance>() as u64,
                    step_mode: wgpu::VertexStepMode::Instance,
                    attributes: &wgpu::vertex_attr_array![
                        0 => Float32x4,
                        1 => Float32x4,
                        2 => Uint32,
                        3 => Float32,
                    ],
                })],
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });
        Self { pipeline }
    }
}

/// Locate a monospace font: `TREED_FONT` wins, then the usual per-OS suspects.
pub fn load_font() -> anyhow::Result<(Vec<u8>, u32, String)> {
    if let Ok(p) = std::env::var("TREED_FONT") {
        let bytes = std::fs::read(&p)?;
        return Ok((bytes, 0, p));
    }
    let candidates: &[(&str, u32)] = &[
        ("/System/Library/Fonts/Menlo.ttc", 0),
        ("/System/Library/Fonts/Monaco.ttf", 0),
        ("/System/Library/Fonts/SFNSMono.ttf", 0),
        ("/System/Library/Fonts/Supplemental/Courier New.ttf", 0),
        ("/Library/Fonts/JetBrainsMono-Regular.ttf", 0),
        ("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", 0),
        (
            "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
            0,
        ),
        ("C:\\Windows\\Fonts\\consola.ttf", 0),
        ("C:\\Windows\\Fonts\\lucon.ttf", 0),
    ];
    for (path, index) in candidates {
        if Path::new(path).exists() {
            let bytes = std::fs::read(path)?;
            return Ok((bytes, *index, (*path).to_string()));
        }
    }
    anyhow::bail!("no monospace font found; set TREED_FONT=/path/to/font.ttf")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sdf_is_signed_around_a_filled_square() {
        // 40x40, filled 10..30.
        let (w, h) = (40usize, 40usize);
        let mut cov = vec![0u8; w * h];
        for y in 10..30 {
            for x in 10..30 {
                cov[y * w + x] = 255;
            }
        }
        let sdf = sdf_from_coverage(&cov, w, h);
        let at = |x: usize, y: usize| sdf[y * w + x] as f32 / 255.0;
        // Stored 0.5 is the outline; values saturate one SPREAD away from it,
        // which is what makes the shader's alpha exactly 0 or 1 in the interior.
        assert!(at(0, 0) > 0.9, "far outside saturates high: {}", at(0, 0));
        assert!(
            at(20, 20) < 0.1,
            "deep inside saturates low: {}",
            at(20, 20)
        );
        assert!(at(20, 20) <= at(15, 20), "deeper inside is more negative");
        // x = 10..30 is filled, so the outline sits between column 9 and 10.
        let (outside, inside) = (at(9, 20), at(10, 20));
        assert!(outside > 0.5, "just outside reads as outside: {outside}");
        assert!(inside < 0.5, "just inside reads as inside: {inside}");
        assert!(
            (outside - 0.5).abs() < 0.2 && (inside - 0.5).abs() < 0.2,
            "edge pixels straddle the crossing: {outside} / {inside}"
        );
        // Monotone along a horizontal ray leaving the square.
        for x in 20..39 {
            assert!(at(x, 20) <= at(x + 1, 20) + 1e-6);
        }
    }

    #[test]
    fn edt_matches_brute_force_on_a_small_grid() {
        let (w, h) = (9usize, 7usize);
        let mut f = vec![1000.0f64; w * h];
        for &(x, y) in &[(0usize, 0usize), (4, 3), (8, 6), (2, 5)] {
            f[y * w + x] = 0.0;
        }
        let mut got = f.clone();
        edt2d(&mut got, w, h);
        for y in 0..h {
            for x in 0..w {
                let best = (0..h)
                    .flat_map(|yy| (0..w).map(move |xx| (xx, yy)))
                    .map(|(xx, yy)| {
                        ((x as f64 - xx as f64).powi(2) + (y as f64 - yy as f64).powi(2))
                            + f[yy * w + xx]
                    })
                    .fold(f64::INFINITY, f64::min);
                assert!(
                    (got[y * w + x] - best).abs() < 1e-6,
                    "at {x},{y}: {} vs {best}",
                    got[y * w + x]
                );
            }
        }
    }

    #[test]
    fn slots_cover_ascii_tab_and_fallback() {
        assert_eq!(slot_index(' '), 0);
        assert_eq!(slot_index('!'), 1);
        assert_eq!(slot_index('~'), ASCII_SLOTS - 1);
        assert_eq!(slot_index('\t'), SLOT_TAB);
        assert_eq!(slot_index('\u{00b7}'), SLOT_MISSING);
        assert_eq!(slot_index('\u{4e2d}'), SLOT_MISSING);
        assert_eq!(SLOT_COUNT, ASCII_SLOTS + 2);
    }

    #[test]
    fn synthetic_glyphs_are_not_blank() {
        let tab = tab_raster(28.8, 38.0);
        assert!(tab.data.iter().any(|&b| b > 128));
        let missing = missing_raster(28.8, 38.0);
        assert!(missing.data.iter().any(|&b| b > 128));
        // The hollow box has an empty middle.
        let mid = (missing.height / 2 * missing.width + missing.width / 2) as usize;
        assert!(missing.data[mid] < 32);
    }
}
