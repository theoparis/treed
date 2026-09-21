//! Per-frame scene assembly: the treemap, the text layer that appears inside
//! large cells, and the editable overlay.
//!
//! # Zoom levels
//!
//! One traversal of the layout tree produces everything. A node contributes:
//!
//! * a filled quad when it covers less than [`MIN_FILL_PX`] on screen — the
//!   zoomed-out mip level, so the map stays dense instead of developing holes;
//! * otherwise an outline plus a name label in its top-left corner, sized in
//!   logical pixels so labels stay readable at every zoom;
//! * **exact source text**, once its glyphs would be at least
//!   [`MIN_READABLE_FONT_PX`] logical pixels tall;
//! * a focused-file **code overview** below that threshold: evenly sampled source
//!   rows at a compact, fixed type size. It gives the viewer recognisable code at
//!   a file-fit zoom while retaining exact line positions for the readable/editor
//!   LOD.
//!
//! Traversal stops descending as soon as a subtree covers less than a pixel, so
//! zoomed-in frames touch only the nodes on screen: the corpus can be arbitrarily
//! large without changing the per-frame cost.

use std::time::Instant;

use crate::camera::{Camera, ScreenRect};
use crate::color::{Colors, Space, binary_color, editor_fill, ext_hash_of, file_color};
use crate::corpus::lines::{FileText, LineSource, TextCache};
use crate::corpus::{Corpus, NodeId};
use crate::gfx::glyph::{ATLAS_PX, GlyphAtlas, GlyphInstance, SPREAD, TextPipeline};
use crate::gfx::quad::{QuadInstance, QuadPipeline, push_outline};
use crate::gfx::{VIEWPORT_UNIFORM_BYTES, ViewportUniform};
use crate::hud::Hud;
use crate::layout::Rect;
use crate::text::EditBuffer;

/// Exact source is only drawn once its glyphs are at least this tall in
/// *logical* pixels. The same threshold gates editing: if you can read a
/// source line at its true position, you can put a caret in it.
pub const MIN_READABLE_FONT_PX: f32 = 11.0;
/// Compact type size for the focused-file overview LOD. These rows are sampled,
/// not positionally exact, so they are informational only and never editable.
const PREVIEW_FONT_PX: f32 = 10.0;
/// An overview needs enough rows to read as code rather than a lone label.
const MIN_PREVIEW_ROWS: usize = 6;
/// Bound preview work independently of a giant focused cell.
const MAX_PREVIEW_ROWS: usize = 96;
/// Fraction of a line band taken by the glyph itself (the rest is leading).
pub const TEXT_FILL_RATIO: f32 = 0.82;

/// Line band (in target pixels) at which a file's code becomes readable, i.e.
/// the zoom a "open this file" gesture should land on.
pub fn readable_band_px(ui_scale: f32) -> f64 {
    (MIN_READABLE_FONT_PX * ui_scale / TEXT_FILL_RATIO) as f64
}

/// Safety valve for pathological frames (every pixel covered in tiny text).
const MAX_GLYPHS: usize = 300_000;
/// Cells narrower than this are not worth descending into.
const MIN_CELL_PX: f64 = 0.4;
/// Sub-pixel cells are drawn at least this thick.
const HAIRLINE: f32 = 0.7;
/// Below this on-screen size a cell is drawn as a filled dot (the zoomed-out
/// mip); larger cells are drawn as an outline so their label reads clearly.
const MIN_FILL_PX: f32 = 3.0;
/// A subtree whose children average fewer than this many square pixels is drawn
/// as one aggregate cell instead of being subdivided, and individual children
/// below half of it are merged into a single washed cell. This bounds a frame's
/// cost by the screen rather than by the corpus: Chromium's 464k nodes at the
/// zoomed-out view cost ~13k instances and 4.5 ms instead of 380k instances and
/// 45 ms, and zooming in reveals whatever was aggregated away.
///
/// It is scaled by target area so a 4K display does not pay three times the walk
/// for detail that is below the label size anyway.
const MIN_SUBDIVIDE_AREA: f64 = 96.0;
const REFERENCE_PIXELS: f64 = 2560.0 * 1440.0;
/// Label type size in logical pixels; labels keep a fixed screen size so they
/// stay readable at any zoom, like map labels.
const LABEL_FONT_PX: f32 = 11.0;
/// A cell must be at least this big (logical px) before it gets a label.
const MIN_LABEL_W: f32 = 30.0;
const MIN_LABEL_H: f32 = 13.0;
/// Safety valve for pathological frames.
const MAX_LABELS: usize = 3000;
/// Occupancy grid cell used to keep labels from overlapping, in pixels.
const LABEL_GRID_PX: f32 = 24.0;

#[derive(Default, Clone, Copy, Debug)]
pub struct FrameStats {
    pub tree_quads: u32,
    pub text_cells: u32,
    pub labels: u32,
    /// Temporary instrumentation: nodes visited and children iterated.
    pub visits: u32,
    pub child_iters: u32,
    pub merged_cells: u32,
    /// Microseconds spent walking the layout tree.
    pub walk_us: f32,
    /// Microseconds spent placing labels.
    pub labels_us: f32,
    pub glyphs: u32,
    /// Microseconds spent building the scene.
    pub build_us: f32,
    /// Microseconds spent uploading the instance buffers.
    pub upload_us: f32,
}

/// Where a focused file's text sits on screen, in pixels.
///
/// Cached from the last frame so the input layer can turn a click into a
/// `(line, column)` without duplicating the layout maths.
#[derive(Clone, Copy, Debug)]
pub struct TextGeom {
    /// Screen x of character column 0.
    pub x0: f32,
    /// Screen y of the top of line 0.
    pub y0: f32,
    /// Distance between consecutive line tops.
    pub band_px: f32,
    /// Character advance.
    pub adv: f32,
    pub font_px: f32,
    /// Screen rect the text is clipped to.
    pub clip: ScreenRect,
    /// Target pixels per logical pixel, so thresholds stay display independent.
    pub ui_scale: f32,
}

impl TextGeom {
    /// Fractional line index under a screen y.
    pub fn line_at(&self, y: f32) -> f64 {
        (y - self.y0) as f64 / self.band_px.max(0.001) as f64
    }

    /// Fractional column under a screen x.
    pub fn col_at(&self, x: f32) -> f64 {
        (x - self.x0) as f64 / self.adv.max(0.001) as f64
    }

    /// True when glyphs are large enough (in logical pixels) to place a caret.
    pub fn is_editable(&self) -> bool {
        self.font_px >= MIN_READABLE_FONT_PX * self.ui_scale
    }
}

/// One contiguous run of glyph instances sharing a scissor rectangle.
#[derive(Clone, Copy, Debug)]
pub struct GlyphBatch {
    pub start: u32,
    pub count: u32,
    /// `x, y, w, h` in pixels, always inside the target.
    pub scissor: [u32; 4],
}

pub struct EditorView<'a> {
    pub node: NodeId,
    pub buffer: &'a EditBuffer,
    pub caret_visible: bool,
}

pub struct Scene<'a> {
    pub corpus: &'a Corpus,
    pub rects: &'a [Rect],
    pub camera: Camera,
    pub texts: &'a mut TextCache,
    pub focus: Option<NodeId>,
    pub hover: Option<NodeId>,
    pub editor: Option<EditorView<'a>>,
}

pub struct Renderer {
    quad_pipeline: QuadPipeline,
    text_pipeline: TextPipeline,
    uniform: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    atlas: GlyphAtlas,
    pub colors: Colors,
    space: Space,
    quads: Vec<QuadInstance>,
    glyphs: Vec<GlyphInstance>,
    quad_buffer: wgpu::Buffer,
    glyph_buffer: wgpu::Buffer,
    batches: Vec<GlyphBatch>,
    /// Quad ranges in draw order: scene (tree + selection), then chrome + HUD.
    q_scene_end: u32,
    q_chrome_end: u32,
    q_total: u32,
    /// Glyph index where the HUD batches start.
    batched_glyphs_end: u32,
    pub stats: FrameStats,
    pub text_geom: Option<TextGeom>,
    /// Palette key per node, computed on first use. Recomputing it per frame
    /// means a hash plus a `String` per file, which dominates the build cost of
    /// a zoomed-out frame; names never change, so it is cached forever.
    ext_keys: Vec<u32>,
    /// Fill colour per aggregated subtree, cached like `ext_keys`: resolving a
    /// subtree's dominant leaf walks the tree, and a zoomed-out frame draws tens
    /// of thousands of aggregates.
    agg_colors: Vec<u32>,
    /// Target pixels per logical pixel (Retina renders 2x), used to keep the
    /// HUD legible and the edit threshold display independent.
    ui_scale: f32,
    vw: u32,
    vh: u32,
}

impl Renderer {
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        format: wgpu::TextureFormat,
        ui_scale: f32,
    ) -> anyhow::Result<Self> {
        let (font_bytes, index, font_name) = crate::gfx::glyph::load_font()?;
        let atlas = GlyphAtlas::new(device, queue, &font_bytes, index, font_name)?;
        let uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("viewport"),
            size: VIEWPORT_UNIFORM_BYTES,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let (bind_group_layout, bind_group) =
            crate::gfx::Gpu::viewport_bind_group(device, &uniform, &atlas);
        let quad_buffer = crate::gfx::Gpu::instance_buffer("quads", 1 << 16, device);
        let glyph_buffer = crate::gfx::Gpu::instance_buffer(
            "glyphs",
            (std::mem::size_of::<GlyphInstance>() * 4096) as u64,
            device,
        );
        Ok(Self {
            quad_pipeline: QuadPipeline::new(device, format, &bind_group_layout),
            text_pipeline: TextPipeline::new(device, format, &bind_group_layout),
            uniform,
            bind_group,
            atlas,
            colors: Colors::new(Space::of(format)),
            space: Space::of(format),
            quads: Vec::new(),
            glyphs: Vec::new(),
            quad_buffer,
            glyph_buffer,
            batches: Vec::new(),
            q_scene_end: 0,
            q_chrome_end: 0,
            q_total: 0,
            batched_glyphs_end: 0,
            stats: FrameStats::default(),
            text_geom: None,
            ext_keys: vec![u32::MAX; 1],
            agg_colors: vec![u32::MAX; 1],
            ui_scale: ui_scale.max(0.5),
            vw: 1,
            vh: 1,
        })
    }

    pub fn font_name(&self) -> &str {
        &self.atlas.font_name
    }

    /// Build every instance for this frame and upload them.
    pub fn build(&mut self, queue: &wgpu::Queue, scene: &mut Scene<'_>) {
        let t0 = Instant::now();
        self.vw = scene.camera.vw.max(1.0) as u32;
        self.vh = scene.camera.vh.max(1.0) as u32;
        self.quads.clear();
        self.glyphs.clear();
        self.batches.clear();
        self.stats = FrameStats::default();
        self.text_geom = None;

        let uniform = ViewportUniform {
            size: [self.vw as f32, self.vh as f32],
            glyph_px: ATLAS_PX,
            glyph_spread: SPREAD,
        };
        queue.write_buffer(&self.uniform, 0, bytemuck::bytes_of(&uniform));

        // 1. Treemap + text layer, in one traversal. The palette-key cache is
        // sized before the traversal borrows it.
        if self.ext_keys.len() < scene.corpus.len() {
            self.ext_keys.resize(scene.corpus.len(), u32::MAX);
            self.agg_colors.resize(scene.corpus.len(), u32::MAX);
        }
        let mut build = SceneBuild {
            corpus: scene.corpus,
            rects: scene.rects,
            cam: scene.camera,
            colors: &self.colors,
            space: self.space,
            atlas: &self.atlas,
            ext_keys: &mut self.ext_keys,
            agg_colors: &mut self.agg_colors,
            labels: Vec::new(),
            label_count: 0,
            min_cell_area: scale_cell_area(self.vw as f64 * self.vh as f64),
            child_merge_world_area: scale_cell_area(self.vw as f64 * self.vh as f64) * 0.5
                / (scene.camera.zoom * scene.camera.zoom),
            ui_scale: self.ui_scale,
            texts: scene.texts,
            focus: scene.focus,
            hover: scene.hover,
            editor: scene.editor.as_ref(),
            editor_geom: None,
            quads: &mut self.quads,
            glyphs: &mut self.glyphs,
            batches: &mut self.batches,
            stats: &mut self.stats,
            vw: self.vw,
            vh: self.vh,
        };
        let t_walk = Instant::now();
        build.walk_subtree(scene.corpus.root);
        let walk_us = t_walk.elapsed().as_secs_f32() * 1e6;
        let t_labels = Instant::now();
        build.push_labels();
        let labels_us = t_labels.elapsed().as_secs_f32() * 1e6;
        let geom = build.editor_geom;
        self.stats.labels = build.label_count;

        // 2. Selection highlight sits under the text, caret and chrome above it.
        if let (Some(editor), Some(geom)) = (scene.editor.as_ref(), geom.as_ref()) {
            push_selection(&mut self.quads, &self.colors, editor, geom);
        }
        self.q_scene_end = self.quads.len() as u32;
        self.batched_glyphs_end = self.glyphs.len() as u32;

        // 3. Caret and focus ring, on top of the scene.
        if let (Some(editor), Some(geom)) = (scene.editor.as_ref(), geom.as_ref()) {
            if editor.caret_visible {
                push_caret(&mut self.quads, &self.colors, editor, geom);
            }
        }
        if let Some(geom) = geom.as_ref() {
            push_focus_ring(&mut self.quads, &self.colors, geom);
        }
        self.q_chrome_end = self.quads.len() as u32;
        self.q_total = self.q_chrome_end;
        self.text_geom = geom;
        self.stats.tree_quads = self.q_scene_end;
        self.stats.glyphs = self.batched_glyphs_end;
        self.stats.walk_us = walk_us;
        self.stats.labels_us = labels_us;
        self.stats.build_us = t0.elapsed().as_secs_f32() * 1e6;
    }

    /// Push the instance buffers to the GPU. Must run after every `build` /
    /// `add_hud` pair and before [`Renderer::draw`].
    pub fn upload(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        let t0 = Instant::now();
        if !self.quads.is_empty() {
            let bytes: &[u8] = bytemuck::cast_slice(&self.quads);
            grow_buffer(device, &mut self.quad_buffer, bytes.len() as u64, "quads");
            queue.write_buffer(&self.quad_buffer, 0, bytes);
        }
        if !self.glyphs.is_empty() {
            let bytes: &[u8] = bytemuck::cast_slice(&self.glyphs);
            grow_buffer(device, &mut self.glyph_buffer, bytes.len() as u64, "glyphs");
            queue.write_buffer(&self.glyph_buffer, 0, bytes);
        }
        self.stats.upload_us = t0.elapsed().as_secs_f32() * 1e6;
    }

    /// Append the HUD, after [`Renderer::build`] so the panels can show this
    /// frame's statistics instead of lagging a frame behind.
    pub fn add_hud(&mut self, hud: &Hud) {
        let q_start = self.quads.len() as u32;
        let g_start = self.glyphs.len() as u32;
        hud.draw(
            &mut self.quads,
            &mut self.glyphs,
            &self.atlas,
            crate::hud::FONT_PX * self.ui_scale,
            self.vw as f32,
            self.vh as f32,
        );
        if self.glyphs.len() as u32 > g_start {
            self.batches.push(GlyphBatch {
                start: g_start,
                count: self.glyphs.len() as u32 - g_start,
                scissor: [0, 0, self.vw, self.vh],
            });
        }
        self.q_total = self.quads.len() as u32;
        debug_assert!(self.q_total >= q_start);
    }

    /// Record the draw calls into `pass`.
    pub fn draw(&self, pass: &mut wgpu::RenderPass<'_>) {
        if self.q_total == 0 && self.glyphs.is_empty() {
            return;
        }
        pass.set_bind_group(0, &self.bind_group, &[]);
        // 1. Treemap fills, directory outlines, selection highlight.
        pass.set_pipeline(&self.quad_pipeline.pipeline);
        pass.set_vertex_buffer(0, self.quad_buffer.slice(..));
        pass.draw(0..6, 0..self.q_scene_end);

        // 2. Source text, each file clipped to its own cell.
        self.draw_glyph_batches(pass, 0, self.batched_glyphs_end);

        // 3. Caret, focus ring, HUD panels, then the HUD text.
        pass.set_pipeline(&self.quad_pipeline.pipeline);
        pass.set_vertex_buffer(0, self.quad_buffer.slice(..));
        pass.draw(0..6, self.q_scene_end..self.q_total);
        self.draw_glyph_batches(pass, self.batched_glyphs_end, u32::MAX);
    }

    /// Draw the glyph batches whose first instance falls in `[from, to)`.
    fn draw_glyph_batches(&self, pass: &mut wgpu::RenderPass<'_>, from: u32, to: u32) {
        if self.glyphs.is_empty() {
            return;
        }
        pass.set_pipeline(&self.text_pipeline.pipeline);
        pass.set_vertex_buffer(0, self.glyph_buffer.slice(..));
        for batch in &self.batches {
            if batch.start < from || batch.start >= to {
                continue;
            }
            let [x, y, w, h] = batch.scissor;
            if w == 0 || h == 0 {
                continue;
            }
            pass.set_scissor_rect(x, y, w, h);
            pass.draw(0..6, batch.start..batch.start + batch.count);
        }
        pass.set_scissor_rect(0, 0, self.vw.max(1), self.vh.max(1));
    }

    /// Screen-space geometry of the focused file's text from the last frame.
    pub fn text_geom(&self) -> Option<TextGeom> {
        self.text_geom
    }
}

/// Subdivision threshold for a target of `pixels` pixels, kept in proportion so
/// the number of visited nodes does not grow with display resolution.
fn scale_cell_area(pixels: f64) -> f64 {
    (MIN_SUBDIVIDE_AREA * pixels / REFERENCE_PIXELS)
        .clamp(MIN_SUBDIVIDE_AREA * 0.5, MIN_SUBDIVIDE_AREA * 4.0)
}

fn grow_buffer(device: &wgpu::Device, buffer: &mut wgpu::Buffer, needed: u64, label: &str) {
    if buffer.size() >= needed {
        return;
    }
    let size = (buffer.size() * 2).max(needed);
    *buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size,
        usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
}

struct SceneBuild<'a> {
    corpus: &'a Corpus,
    rects: &'a [Rect],
    cam: Camera,
    colors: &'a Colors,
    space: Space,
    atlas: &'a GlyphAtlas,
    ext_keys: &'a mut Vec<u32>,
    agg_colors: &'a mut Vec<u32>,
    /// Cells big enough to carry a name label, collected during the walk and
    /// emitted afterwards so every label lands in one glyph batch.
    labels: Vec<(NodeId, ScreenRect)>,
    label_count: u32,
    ui_scale: f32,
    texts: &'a mut TextCache,
    focus: Option<NodeId>,
    hover: Option<NodeId>,
    editor: Option<&'a EditorView<'a>>,
    editor_geom: Option<TextGeom>,
    quads: &'a mut Vec<QuadInstance>,
    glyphs: &'a mut Vec<GlyphInstance>,
    batches: &'a mut Vec<GlyphBatch>,
    stats: &'a mut FrameStats,
    vw: u32,
    vh: u32,
    /// Screen area below which a subtree is aggregated or a child merged.
    min_cell_area: f64,
    /// [`SceneBuild::min_cell_area`] resolved in world units, so the child loop
    /// never pays for a screen transform it is going to discard.
    child_merge_world_area: f64,
}

impl SceneBuild<'_> {
    /// Enter a node from its parent: resolve its rect, then hand the screen rect
    /// to `walk` so it is only ever computed once per node.
    fn walk_subtree(&mut self, n: NodeId) {
        let r = self.rects[n as usize];
        if r.w <= 0.0 || r.h <= 0.0 || !r.x.is_finite() {
            return;
        }
        let sr = self.cam.screen_rect(&r);
        self.walk(n, sr);
    }

    fn walk(&mut self, n: NodeId, sr: ScreenRect) {
        let r = self.rects[n as usize];
        if sr.right() <= 0.0 || sr.bottom() <= 0.0 || sr.x >= self.cam.vw || sr.y >= self.cam.vh {
            return;
        }
        let sub_pixel = sr.w < 1.0 && sr.h < 1.0;
        let corpus = self.corpus;
        if corpus.is_file(n) {
            self.push_file(n, &r, &sr, sub_pixel);
            return;
        }
        let children = corpus.children_of(n);
        // A directory with nothing visible inside collapses to one cell: that is
        // the zoomed-out mip level of a whole subtree, coloured by its dominant
        // descendant so the map keeps reading as a language map.
        if children.is_empty()
            || sub_pixel
            || sr.w < MIN_CELL_PX
            || sr.h < MIN_CELL_PX
            || (sr.area() / children.len() as f64) < self.min_cell_area
        {
            let color = self.aggregate_color(n);
            self.quads.push(QuadInstance::fill(
                sr.x as f32,
                sr.y as f32,
                sr.w.max(HAIRLINE as f64) as f32,
                sr.h.max(HAIRLINE as f64) as f32,
                color,
            ));
            return;
        }
        // Small cells stay filled dots so a zoomed-out map reads as a map;
        // from a couple of pixels up they become outlines, which is what makes
        // the names legible and shows the nesting.
        if sr.w < MIN_FILL_PX as f64 || sr.h < MIN_FILL_PX as f64 {
            self.quads.push(QuadInstance::fill(
                sr.x as f32,
                sr.y as f32,
                sr.w.max(HAIRLINE as f64) as f32,
                sr.h.max(HAIRLINE as f64) as f32,
                self.colors.dir_fill,
            ));
            return;
        }
        push_outline(
            self.quads,
            [sr.x as f32, sr.y as f32, sr.w as f32, sr.h as f32],
            self.colors.dir_edge,
            1.0,
        );
        self.consider_label(n, &sr);
        // Mixed directories still exist (one huge file among thousands of tiny
        // ones): anything individually too small to read is collected into one
        // washed cell rather than paying for an instance each.
        let mut merged: Option<(Rect, NodeId)> = None;
        for &c in children {
            let cr = self.rects[c as usize];
            if cr.w <= 0.0 || cr.h <= 0.0 || !cr.x.is_finite() {
                continue;
            }
            if cr.area() < self.child_merge_world_area {
                merged = Some(match merged {
                    Some((acc, sample)) => (acc.union(&cr), sample),
                    None => (cr, c),
                });
                continue;
            }
            let csr = self.cam.screen_rect(&cr);
            if csr.right() <= 0.0
                || csr.bottom() <= 0.0
                || csr.x >= self.cam.vw
                || csr.y >= self.cam.vh
            {
                continue;
            }
            self.walk(c, csr);
        }
        if let Some((acc, sample)) = merged {
            let color = self.aggregate_color(sample);
            let msr = self.cam.screen_rect(&acc);
            self.quads.push(QuadInstance::fill(
                msr.x as f32,
                msr.y as f32,
                msr.w.max(HAIRLINE as f64) as f32,
                msr.h.max(HAIRLINE as f64) as f32,
                color,
            ));
        }
    }

    fn push_file(&mut self, n: NodeId, r: &Rect, sr: &ScreenRect, sub_pixel: bool) {
        let lines = self.line_count(n).max(1) as f64;
        let band_world = r.h / lines;
        let band_px = band_world * self.cam.zoom;
        let ext = self.ext_key(n);
        let shade = (self.corpus.node(n).depth as f32 / 9.0).clamp(0.0, 1.0);
        let is_focused = self.focus == Some(n);
        // Text first: whether it is drawn decides the cell's paint, and glyphs
        // live in a different buffer, so the draw order is unaffected.
        let text_cell = self.corpus.is_text(n)
            && !sub_pixel
            && self.glyphs.len() < MAX_GLYPHS
            && (self.emit_lines(n, r, sr, band_world, band_px)
                || (is_focused && self.emit_preview(n, r, sr, band_world)));
        let edge = if !self.corpus.is_text(n) {
            binary_color(shade * 0.5, 1.0, self.space)
        } else {
            file_color(ext, shade * 0.5, 1.0, self.space)
        };
        // Reading a file needs a dark backing; everything else is an outline so
        // the label stays legible over the dark background.
        let paint =
            text_cell || is_focused || sr.w < MIN_FILL_PX as f64 || sr.h < MIN_FILL_PX as f64;
        let fill = if !self.corpus.is_text(n) {
            binary_color(shade, 1.0, self.space)
        } else if text_cell || is_focused {
            editor_fill(ext, is_focused, self.space)
        } else {
            edge
        };
        if paint {
            self.quads.push(QuadInstance::fill(
                sr.x as f32,
                sr.y as f32,
                sr.w.max(HAIRLINE as f64) as f32,
                sr.h.max(HAIRLINE as f64) as f32,
                fill,
            ));
        } else {
            push_outline(
                self.quads,
                [sr.x as f32, sr.y as f32, sr.w as f32, sr.h as f32],
                edge,
                1.0,
            );
            self.consider_label(n, sr);
        }
        if self.hover == Some(n) && sr.w > 2.0 && sr.h > 2.0 {
            push_outline(
                self.quads,
                [sr.x as f32, sr.y as f32, sr.w as f32, sr.h as f32],
                self.colors.text_accent,
                1.0,
            );
        }
    }

    /// Remember a cell for labelling if it is big enough and its corner is on
    /// screen (a label pinned to an off-screen corner is wasted work).
    fn consider_label(&mut self, n: NodeId, sr: &ScreenRect) {
        if self.labels.len() >= MAX_LABELS {
            return;
        }
        let min_w = (MIN_LABEL_W * self.ui_scale) as f64;
        let min_h = (MIN_LABEL_H * self.ui_scale) as f64;
        if sr.w < min_w || sr.h < min_h {
            return;
        }
        if sr.x < -2.0 || sr.y < -2.0 || sr.x > self.cam.vw || sr.y > self.cam.vh {
            return;
        }
        self.labels.push((n, *sr));
    }

    /// Emit one name label per labelled cell, all in a single glyph batch.
    ///
    /// Cells nest, so a parent's label would otherwise print on top of its
    /// children's: labels are placed biggest cell first, and any label that
    /// would overlap one already placed is dropped. What survives is the
    /// visually coherent set — big wrappers keep their names, and a small cell
    /// only gets one where there is room.
    fn push_labels(&mut self) {
        if self.labels.is_empty() {
            return;
        }
        let font_px = LABEL_FONT_PX * self.ui_scale;
        let adv = self.atlas.advance_at(font_px);
        let line_h = self.atlas.line_height_at(font_px);
        if adv <= 0.0 {
            return;
        }
        let mut labels = std::mem::take(&mut self.labels);
        labels.sort_unstable_by(|a, b| {
            b.1.area()
                .partial_cmp(&a.1.area())
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        let gw = (self.vw as f32 / LABEL_GRID_PX).ceil().max(1.0) as usize + 1;
        let gh = (self.vh as f32 / LABEL_GRID_PX).ceil().max(1.0) as usize + 1;
        let mut occupied = vec![false; gw * gh];
        let start = self.glyphs.len() as u32;
        for (n, sr) in labels {
            if sr.h < line_h as f64 + 2.0 * self.ui_scale as f64 {
                continue;
            }
            let available = ((sr.w - 6.0) / adv as f64).floor().max(0.0) as usize;
            if available < 3 {
                continue;
            }
            let text = crate::hud::truncate(self.corpus.name(n), available);
            let pen_y = sr.y as f32 + 1.0;
            let pen_x = sr.x as f32 + 3.0;
            let width = text.chars().count() as f32 * adv;
            if !claim(
                &mut occupied,
                gw,
                gh,
                [
                    pen_x - 1.0,
                    pen_y - 1.0,
                    pen_x + width + 2.0,
                    pen_y + line_h + 2.0,
                ],
            ) {
                continue;
            }
            let color = if self.focus == Some(n) {
                self.colors.caret
            } else if self.corpus.is_file(n) {
                self.colors.text
            } else {
                self.colors.text_accent
            };
            let mut x = pen_x;
            for ch in text.chars() {
                self.atlas.push(self.glyphs, ch, x, pen_y, font_px, color);
                x += adv;
            }
            self.label_count += 1;
        }
        if self.glyphs.len() as u32 > start {
            self.batches.push(GlyphBatch {
                start,
                count: self.glyphs.len() as u32 - start,
                scissor: [0, 0, self.vw, self.vh],
            });
        }
    }

    /// Draw the visible source lines of one cell.
    ///
    /// The glyph size is the smaller of what the line band allows (so a file's
    /// lines fill its cell vertically) and what the usable width allows for the
    /// longest visible line (so a narrow cell shows whole lines rather than
    /// clipping them). Returns false when even that is below the readable
    /// threshold, in which case the caller leaves the cell a labelled rectangle.
    fn emit_lines(
        &mut self,
        n: NodeId,
        r: &Rect,
        sr: &ScreenRect,
        band_world: f64,
        band_px: f64,
    ) -> bool {
        let lines = self.line_count(n);
        if lines == 0 {
            return false;
        }
        // Cheap gate: reject cells whose band is nowhere near readable before
        // touching the file system at all.
        if (band_px as f32) * TEXT_FILL_RATIO < MIN_READABLE_FONT_PX * self.ui_scale * 0.75 {
            return false;
        }
        let view = self.cam.view_rect();
        let first = ((view.y - r.y) / band_world).floor().max(0.0) as usize;
        let last = (((view.bottom() - r.y) / band_world).ceil().max(0.0) as usize).min(lines);
        let first = first.min(lines);
        if first >= last {
            return false;
        }
        // A small gutter keeps the first column off the cell edge. When the cell
        // is wider than the viewport its own left edge is off-screen, so the
        // origin pins just inside the screen: otherwise zooming into a large
        // file would scroll column 0 out of view and show nothing.
        let gutter = 2.0 / self.cam.zoom;
        let text_x = (r.x + r.w * 0.012).max(view.x + gutter).min(r.right());
        let pen0 = self.cam.sx(text_x) as f32;
        let avail_w = sr.right().min(self.cam.vw) as f32 - pen0 - gutter as f32;
        if avail_w < MIN_READABLE_FONT_PX * self.ui_scale {
            return false;
        }
        let adv_ratio = self.atlas.advance.max(1e-3);

        let is_focused = self.editor.map(|e| e.node) == Some(n);
        // Resolve the line source once: an edit buffer when this cell is being
        // edited, otherwise the memory-mapped file.
        let edit_buf: Option<&EditBuffer> = if is_focused {
            self.editor.map(|e| e.buffer)
        } else {
            None
        };
        let corpus = self.corpus;
        let mapped: Option<&FileText> = if edit_buf.is_some() {
            None
        } else {
            let path = corpus.abs_path_of(n);
            self.texts.get(n, &path)
        };
        let line_at = |i: usize| -> std::borrow::Cow<'_, str> {
            match (edit_buf, mapped) {
                (Some(buf), _) => LineSource::line(buf, i),
                (None, Some(map)) => map.line(i),
                (None, None) => std::borrow::Cow::Borrowed(""),
            }
        };

        // The widest visible line decides how far the font must shrink to fit.
        let mut widest = 1usize;
        for li in first..last {
            let len = line_at(li).chars().count();
            if len > widest {
                widest = len;
            }
        }
        let font_from_height = (band_px as f32) * TEXT_FILL_RATIO;
        let font_from_width = avail_w / (widest as f32 * adv_ratio);
        // Continuous: the SDF keeps any size crisp, and an exact size keeps the
        // readability threshold meaningful.
        let font_px = font_from_height.min(font_from_width);
        if font_px < MIN_READABLE_FONT_PX * self.ui_scale {
            return false;
        }
        let adv = self.atlas.advance_at(font_px);
        let line_h = self.atlas.line_height_at(font_px);
        if adv <= 0.0 {
            return false;
        }
        let adv_world = adv as f64 / self.cam.zoom;
        let first_ch = (((view.x - text_x) / adv_world).floor().max(0.0)) as usize;
        let take = (((view.right() - text_x) / adv_world).ceil().max(1.0) as usize) + 1;
        let color = if self.focus == Some(n) {
            self.colors.text
        } else {
            self.colors.text_dim
        };
        let start = self.glyphs.len() as u32;
        let atlas = self.atlas;
        let glyphs: &mut Vec<GlyphInstance> = &mut *self.glyphs;
        let vw = self.cam.vw as f32;
        for li in first..last {
            let top = r.y + band_world * li as f64;
            let pen_y = self.cam.sy(top) as f32;
            if pen_y > self.cam.vh as f32 {
                break;
            }
            if pen_y + line_h < 0.0 {
                continue;
            }
            let text = line_at(li);
            for (i, ch) in text.chars().enumerate().skip(first_ch).take(take) {
                let pen_x = pen0 + i as f32 * adv;
                if pen_x > vw {
                    break;
                }
                if pen_x + adv < 0.0 {
                    continue;
                }
                atlas.push(glyphs, ch, pen_x, pen_y, font_px, color);
            }
            if glyphs.len() >= MAX_GLYPHS {
                break;
            }
        }
        let count = self.glyphs.len() as u32 - start;
        if count == 0 {
            return false;
        }
        self.batches.push(GlyphBatch {
            start,
            count,
            scissor: scissor_of(sr, self.vw, self.vh),
        });
        self.stats.text_cells += 1;
        if is_focused {
            self.editor_geom = Some(TextGeom {
                x0: pen0,
                y0: self.cam.sy(r.y) as f32,
                band_px: band_px as f32,
                adv,
                font_px,
                clip: *sr,
                ui_scale: self.ui_scale,
            });
        }
        true
    }

    /// Draw a focused file's compact overview before its real source-line bands
    /// become large enough to read. It samples the visible source span into
    /// evenly-spaced preview rows, rather than stacking thousands of glyphs at
    /// sub-pixel y positions. The preview is intentionally not assigned a
    /// [`TextGeom`], so caret placement remains reserved for exact text.
    fn emit_preview(&mut self, n: NodeId, r: &Rect, sr: &ScreenRect, band_world: f64) -> bool {
        let lines = self.line_count(n);
        if lines == 0 {
            return false;
        }
        let font_px = PREVIEW_FONT_PX * self.ui_scale;
        let band_px = font_px / TEXT_FILL_RATIO;
        let clip_top = sr.y.max(0.0) + self.ui_scale as f64;
        let clip_bottom = sr.bottom().min(self.cam.vh) - self.ui_scale as f64;
        let rows = ((clip_bottom - clip_top) / band_px as f64).floor().max(0.0) as usize;
        let rows = rows.min(MAX_PREVIEW_ROWS);
        if rows < MIN_PREVIEW_ROWS || sr.w < (font_px * 4.0) as f64 {
            return false;
        }
        let view = self.cam.view_rect();
        let first = ((view.y - r.y) / band_world).floor().max(0.0) as usize;
        let last = (((view.bottom() - r.y) / band_world).ceil().max(0.0) as usize).min(lines);
        let first = first.min(lines);
        if first >= last {
            return false;
        }
        let gutter = 2.0 / self.cam.zoom;
        let text_x = (r.x + r.w * 0.012).max(view.x + gutter).min(r.right());
        let pen0 = self.cam.sx(text_x) as f32;
        let avail_w = sr.right().min(self.cam.vw) as f32 - pen0 - gutter as f32;
        let adv = self.atlas.advance_at(font_px);
        if adv <= 0.0 || avail_w < adv * 4.0 {
            return false;
        }
        let take = (avail_w / adv).floor().max(1.0) as usize;
        let is_focused = self.editor.map(|e| e.node) == Some(n);
        let edit_buf = if is_focused {
            self.editor.map(|e| e.buffer)
        } else {
            None
        };
        let mapped = if edit_buf.is_some() {
            None
        } else {
            self.texts.get(n, &self.corpus.abs_path_of(n))
        };
        let source_step = (last - first).div_ceil(rows).max(1);
        let start = self.glyphs.len() as u32;
        let color = self.colors.text;
        for row in 0..rows {
            let line = first + row * source_step;
            if line >= last || self.glyphs.len() >= MAX_GLYPHS {
                break;
            }
            let text = match (edit_buf, mapped) {
                (Some(buf), _) => LineSource::line(buf, line),
                (None, Some(map)) => map.line(line),
                (None, None) => std::borrow::Cow::Borrowed(""),
            };
            let pen_y = clip_top as f32 + row as f32 * band_px;
            let mut pen_x = pen0;
            for ch in text.chars().take(take) {
                self.atlas
                    .push(self.glyphs, ch, pen_x, pen_y, font_px, color);
                pen_x += adv;
            }
        }
        let count = self.glyphs.len() as u32 - start;
        if count == 0 {
            return false;
        }
        self.batches.push(GlyphBatch {
            start,
            count,
            scissor: scissor_of(sr, self.vw, self.vh),
        });
        self.stats.text_cells += 1;
        true
    }

    /// Colour for an aggregated subtree: its dominant descendant's language
    /// colour. Children are sorted by descending size by the scan, so following
    /// the largest child is enough to find a representative leaf.
    fn aggregate_color(&mut self, n: NodeId) -> u32 {
        if self.agg_colors[n as usize] != u32::MAX {
            return self.agg_colors[n as usize];
        }
        let corpus = self.corpus;
        let mut cur = n;
        while !corpus.is_file(cur) {
            match corpus.children_of(cur).first() {
                Some(&next) => cur = next,
                None => break,
            }
        }
        let color = if !corpus.is_file(cur) {
            self.colors.dir_fill
        } else {
            let shade = (corpus.node(cur).depth as f32 / 9.0).clamp(0.0, 1.0) * 0.5;
            if corpus.is_text(cur) {
                let ext = self.ext_key(cur);
                file_color(ext, shade, 1.0, self.space)
            } else {
                binary_color(shade, 1.0, self.space)
            }
        };
        self.agg_colors[n as usize] = color;
        color
    }

    /// Palette key for a node, computed once and remembered.
    fn ext_key(&mut self, n: NodeId) -> u32 {
        let slot = &mut self.ext_keys[n as usize];
        if *slot == u32::MAX {
            *slot = ext_hash_of(self.corpus.name(n));
        }
        *slot
    }

    /// Editor buffers win over the on-disk view so edits show up immediately.
    fn line_count(&self, n: NodeId) -> usize {
        if let Some(e) = self.editor {
            if e.node == n {
                return e.buffer.line_count();
            }
        }
        self.corpus.lines(n) as usize
    }
}

/// The focused file's text, clipped to its cell (or to the screen once the cell
/// fills it, so zooming into a file eventually gives it the whole viewport).
fn scissor_of(sr: &ScreenRect, vw: u32, vh: u32) -> [u32; 4] {
    if sr.x <= 0.0 && sr.y <= 0.0 && sr.right() >= vw as f64 && sr.bottom() >= vh as f64 {
        return [0, 0, vw, vh];
    }
    let x0 = sr.x.max(0.0).floor() as i64;
    let y0 = sr.y.max(0.0).floor() as i64;
    let x1 = sr.right().min(vw as f64).ceil() as i64;
    let y1 = sr.bottom().min(vh as f64).ceil() as i64;
    let (w, h) = ((x1 - x0).max(0), (y1 - y0).max(0));
    [x0 as u32, y0 as u32, w as u32, h as u32]
}

fn push_selection(
    quads: &mut Vec<QuadInstance>,
    colors: &Colors,
    editor: &EditorView<'_>,
    geom: &TextGeom,
) {
    let Some((a, b)) = editor.buffer.selection_chars() else {
        return;
    };
    for li in 0..editor.buffer.line_count() {
        let start = editor.buffer.line_start_char(li);
        let end = editor.buffer.line_end_char(li);
        let lo = a.max(start);
        let hi = b.min(end);
        if lo >= hi {
            continue;
        }
        let x = geom.x0 + (lo - start) as f32 * geom.adv;
        let w = (hi - lo) as f32 * geom.adv;
        let y = geom.y0 + li as f32 * geom.band_px;
        let rect = clip_rect([x, y, w, geom.band_px.max(1.0)], &geom.clip);
        if let Some(rect) = rect {
            quads.push(QuadInstance::fill(
                rect[0],
                rect[1],
                rect[2],
                rect[3],
                colors.selection,
            ));
        }
    }
}

fn push_caret(
    quads: &mut Vec<QuadInstance>,
    colors: &Colors,
    editor: &EditorView<'_>,
    geom: &TextGeom,
) {
    let caret = editor.buffer.caret();
    let x = geom.x0 + caret.col as f32 * geom.adv;
    let y = geom.y0 + caret.line as f32 * geom.band_px;
    let w = (geom.adv * 0.14).max(1.5);
    if let Some(rect) = clip_rect([x, y, w, geom.band_px.max(1.0)], &geom.clip) {
        quads.push(QuadInstance::fill(
            rect[0],
            rect[1],
            rect[2],
            rect[3],
            colors.caret,
        ));
    }
}

fn push_focus_ring(quads: &mut Vec<QuadInstance>, colors: &Colors, geom: &TextGeom) {
    if !geom.is_editable() {
        return;
    }
    let sr = &geom.clip;
    if sr.w <= 2.0 || sr.h <= 2.0 {
        return;
    }
    push_outline(
        quads,
        [sr.x as f32, sr.y as f32, sr.w as f32, sr.h as f32],
        colors.focus_edge,
        2.0,
    );
}

/// Mark the grid cells a label would occupy; false if any is already taken.
fn claim(occupied: &mut [bool], gw: usize, gh: usize, rect: [f32; 4]) -> bool {
    let gx0 = (rect[0] / LABEL_GRID_PX).floor().max(0.0) as usize;
    let gy0 = (rect[1] / LABEL_GRID_PX).floor().max(0.0) as usize;
    let gx1 = ((rect[2] / LABEL_GRID_PX).ceil().max(0.0) as usize).min(gw - 1);
    let gy1 = ((rect[3] / LABEL_GRID_PX).ceil().max(0.0) as usize).min(gh - 1);
    if gx1 < gx0 || gy1 < gy0 {
        return false;
    }
    for gy in gy0..=gy1 {
        for gx in gx0..=gx1 {
            if occupied[gy * gw + gx] {
                return false;
            }
        }
    }
    for gy in gy0..=gy1 {
        for gx in gx0..=gx1 {
            occupied[gy * gw + gx] = true;
        }
    }
    true
}

fn clip_rect(r: [f32; 4], clip: &ScreenRect) -> Option<[f32; 4]> {
    let x0 = r[0].max(clip.x as f32);
    let y0 = r[1].max(clip.y as f32);
    let x1 = (r[0] + r[2]).min(clip.right() as f32);
    let y1 = (r[1] + r[3]).min(clip.bottom() as f32);
    if x1 <= x0 || y1 <= y0 {
        return None;
    }
    Some([x0, y0, x1 - x0, y1 - y0])
}

/// Deepest node whose rect contains the given screen point.
pub fn hit_test(corpus: &Corpus, rects: &[Rect], cam: &Camera, px: f64, py: f64) -> Option<NodeId> {
    let world = cam.to_world(px, py);
    let inside =
        |r: &Rect| world.0 >= r.x && world.0 < r.right() && world.1 >= r.y && world.1 < r.bottom();
    let root = corpus.root;
    if !inside(&rects[root as usize]) {
        return None;
    }
    let mut cur = root;
    loop {
        if corpus.is_file(cur) {
            return Some(cur);
        }
        let mut next = None;
        for &c in corpus.children_of(cur) {
            let r = &rects[c as usize];
            // Sub-pixel children are still hit-testable: the user may click a
            // dense region on purpose, and zooming in afterwards resolves it.
            if r.w > 0.0 && r.h > 0.0 && inside(r) {
                next = Some(c);
                break;
            }
        }
        match next {
            Some(c) => cur = c,
            None => return Some(cur),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layout::Rect;

    fn corpus_with_tree() -> (Corpus, Vec<Rect>) {
        let dir = std::env::temp_dir().join(format!("treed-render-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("a/b")).unwrap();
        std::fs::write(dir.join("a/b/deep.cc"), "x\n".repeat(400)).unwrap();
        std::fs::write(dir.join("a/mid.h"), "y\n".repeat(200)).unwrap();
        std::fs::write(dir.join("top.cc"), "z\n".repeat(10)).unwrap();
        let corpus = crate::corpus::index::scan(&dir, &Default::default()).unwrap();
        let rects =
            crate::layout::layout_tree(&corpus, Rect::new(0.0, 0.0, 1.0, 1.0), Default::default());
        (corpus, rects)
    }

    #[test]
    fn hit_test_finds_the_deepest_file() {
        let (corpus, rects) = corpus_with_tree();
        let cam = Camera {
            cx: 0.5,
            cy: 0.5,
            zoom: 1000.0,
            vw: 1000.0,
            vh: 1000.0,
        };
        // Every file must be reachable by clicking its own centre.
        for &f in &corpus.files {
            let r = rects[f as usize];
            let (cx, cy) = r.center();
            let (px, py) = cam.to_screen((cx, cy));
            let hit = hit_test(&corpus, &rects, &cam, px, py).unwrap();
            assert_eq!(hit, f, "clicking {}", corpus.path_of(f));
        }
        // A point outside the map hits nothing.
        assert!(hit_test(&corpus, &rects, &cam, 10.0, -500.0).is_none());
        let _ = std::fs::remove_dir_all(&corpus.root_path);
    }

    #[test]
    fn scissor_clamps_to_the_target_and_expands_when_the_cell_covers_it() {
        let inside = ScreenRect {
            x: 10.0,
            y: 20.0,
            w: 30.0,
            h: 40.0,
        };
        assert_eq!(scissor_of(&inside, 100, 100), [10, 20, 30, 40]);
        let spilling = ScreenRect {
            x: -50.0,
            y: -50.0,
            w: 80.0,
            h: 80.0,
        };
        assert_eq!(scissor_of(&spilling, 100, 100), [0, 0, 30, 30]);
        let covering = ScreenRect {
            x: -1.0,
            y: -1.0,
            w: 200.0,
            h: 200.0,
        };
        assert_eq!(scissor_of(&covering, 100, 100), [0, 0, 100, 100]);
        let far = ScreenRect {
            x: 200.0,
            y: 200.0,
            w: 10.0,
            h: 10.0,
        };
        assert_eq!(scissor_of(&far, 100, 100)[2], 0);
    }

    #[test]
    fn text_geom_maps_clicks_to_lines_and_columns() {
        let geom = TextGeom {
            x0: 100.0,
            y0: 50.0,
            band_px: 12.0,
            adv: 7.2,
            font_px: 12.0,
            clip: ScreenRect {
                x: 0.0,
                y: 0.0,
                w: 1000.0,
                h: 1000.0,
            },
            ui_scale: 1.0,
        };
        assert_eq!(geom.line_at(50.0).floor(), 0.0);
        assert_eq!(geom.line_at(62.5).floor(), 1.0);
        assert_eq!(geom.col_at(100.0).floor(), 0.0);
        assert_eq!(geom.col_at(100.0 + 7.2 * 3.5).floor(), 3.0);
        assert_eq!(geom.col_at(100.0 + 7.2 * 3.0 - 0.5).floor(), 2.0);
        assert!(geom.is_editable());
        let small = TextGeom {
            font_px: 6.0,
            ..geom
        };
        assert!(!small.is_editable());
        // On a Retina target a physical font size is half as large logically,
        // so the same 12 px glyphs are no longer editable there.
        let retina = TextGeom {
            ui_scale: 2.0,
            ..geom
        };
        assert!(!retina.is_editable());
        let retina_big = TextGeom {
            font_px: 24.0,
            ui_scale: 2.0,
            ..geom
        };
        assert!(retina_big.is_editable());
    }
}
