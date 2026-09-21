//! Interactive application: window, input, camera control and the edit mode.
//!
//! Editing is deliberately two-step: clicking a cell focuses it and animates the
//! camera into it, and keystrokes only reach a buffer once the focused file is
//! zoomed far enough that its lines are at least [`MIN_EDIT_FONT_PX`] tall and
//! the user has armed editing with Enter or `E`. Nothing is written to disk
//! except by an explicit save, so navigating a huge tree cannot corrupt it.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::{ElementState, MouseButton, MouseScrollDelta, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{Key, ModifiersState, NamedKey};
use winit::window::{Window, WindowId};

use crate::camera::{Camera, MAX_ZOOM, MIN_ZOOM};
use crate::corpus::lines::TextCache;
use crate::corpus::{Corpus, NodeId};
use crate::gfx::Gpu;
use crate::hud::{Hud, HudData, RssProbe, build_hud, fmt_bytes, fmt_count};
use crate::layout::{Rect, layout_tree};
use crate::render::{EditorView, Renderer, Scene, hit_test, readable_band_px};
use crate::text::{Caret, EditBuffer};

pub struct AppConfig {
    pub root_path: PathBuf,
    /// Render this many frames through the real window and surface, then report
    /// and exit. Used to smoke-test the interactive path without a human.
    pub exit_after: Option<u32>,
    /// `x, y, dx, dy`: drive one press/drag/release through the real input
    /// handlers at the given point, report what it did, then exit. Verifies that
    /// dragging over a cell pans instead of focusing it.
    pub drag_probe: Option<[f64; 4]>,
}

/// Camera animation between two views. Zoom interpolates geometrically so the
/// motion looks linear across many orders of magnitude.
struct CamAnim {
    from: (f64, f64, f64),
    to: (f64, f64, f64),
    start: Instant,
    dur: Duration,
}

fn smoothstep(t: f32) -> f32 {
    let t = t.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

impl CamAnim {
    /// Returns true when the animation has finished.
    fn apply(&self, cam: &mut Camera) -> bool {
        let t = smoothstep(self.start.elapsed().as_secs_f32() / self.dur.as_secs_f32().max(1e-6));
        cam.cx = self.from.0 + (self.to.0 - self.from.0) * t as f64;
        cam.cy = self.from.1 + (self.to.1 - self.from.1) * t as f64;
        cam.zoom = (self.from.2.ln() + (self.to.2.ln() - self.from.2.ln()) * t as f64).exp();
        t >= 1.0
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Drag {
    None,
    /// Button is down but nothing has moved yet: it is not yet a pan and not
    /// yet a click. Whichever happens first wins, so dragging a cell pans
    /// instead of selecting it.
    Armed,
    Pan,
    Select,
}

/// Which caret movement a key press means.
#[derive(Clone, Copy)]
enum Step {
    Char,
    Word,
    Line,
}

struct State {
    gpu: Gpu,
    surface: wgpu::Surface<'static>,
    config: wgpu::SurfaceConfiguration,
    renderer: Renderer,
    window: Arc<Window>,
}

pub struct App {
    cfg: AppConfig,
    state: Option<State>,
    corpus: Corpus,
    rects: Vec<Rect>,
    layout_ms: f32,
    camera: Camera,
    anim: Option<CamAnim>,
    hud: Hud,
    rss: RssProbe,
    texts: TextCache,

    cursor: (f64, f64),
    drag: Drag,
    drag_last: (f64, f64),
    /// Where the button went down, and what was under it.
    press_at: (f64, f64),
    press_hit: Option<NodeId>,
    modifiers: ModifiersState,
    hover: Option<NodeId>,

    focus: Option<NodeId>,
    /// The single edit session: a node plus its in-memory buffer. It survives
    /// focus changes so unsaved work is never silently dropped.
    editor: Option<(NodeId, EditBuffer)>,
    edit_armed: bool,
    caret_blink: Instant,

    last_frame: Instant,
    frame_times: Vec<f32>,
    layout_rect: Rect,
    /// Physical pixels per logical pixel (2 on Retina).
    ui_scale: f32,
    frames_drawn: u32,
    exit_now: bool,
    /// 0 = not started, 1 = set up and waiting for the camera, 2 = reported.
    probe_stage: u8,
    probe_wait_until: u32,
    toast: Option<(String, Instant)>,
}

impl App {
    pub fn new(corpus: Corpus, rects: Vec<Rect>, layout_ms: f32, cfg: AppConfig) -> Self {
        Self {
            cfg,
            state: None,
            corpus,
            rects,
            layout_ms,
            camera: Camera::default(),
            anim: None,
            hud: Hud::new(),
            rss: RssProbe::new(),
            texts: TextCache::new(512 << 20),
            cursor: (0.0, 0.0),
            drag: Drag::None,
            drag_last: (0.0, 0.0),
            press_at: (0.0, 0.0),
            press_hit: None,
            modifiers: ModifiersState::empty(),
            hover: None,
            focus: None,
            editor: None,
            edit_armed: false,
            caret_blink: Instant::now(),
            last_frame: Instant::now(),
            frame_times: Vec::with_capacity(120),
            layout_rect: Rect::new(0.0, 0.0, 1.0, 1.0),
            ui_scale: 1.0,
            frames_drawn: 0,
            exit_now: false,
            probe_stage: 0,
            probe_wait_until: 0,
            toast: None,
        }
    }

    pub fn run(mut self) -> anyhow::Result<()> {
        let event_loop = EventLoop::new()?;
        event_loop.set_control_flow(ControlFlow::Poll);
        event_loop.run_app(&mut self)?;
        Ok(())
    }

    fn message(&mut self, text: impl Into<String>) {
        self.toast = Some((text.into(), Instant::now()));
    }

    // ---- camera ---------------------------------------------------------

    fn view_for_fit(&self, r: &Rect, pad: f64) -> (f64, f64, f64) {
        let zx = self.camera.vw / (r.w * (1.0 + pad));
        let zy = self.camera.vh / (r.h * (1.0 + pad));
        (
            r.x + r.w * 0.5,
            r.y + r.h * 0.5,
            zx.min(zy).clamp(MIN_ZOOM, MAX_ZOOM),
        )
    }

    /// Zoom until a file's lines are `band_px` tall, keeping the current view
    /// centre inside the cell so panning inside a file is stable.
    fn view_for_lines(&self, n: NodeId, band_px: f64) -> (f64, f64, f64) {
        let r = self.rects[n as usize];
        let lines = self.corpus.lines(n).max(1) as f64;
        let zoom = (band_px * lines / r.h).clamp(MIN_ZOOM, MAX_ZOOM);
        let cx = self.camera.cx.clamp(r.x, r.right());
        let cy = self.camera.cy.clamp(r.y, r.bottom());
        (cx, cy, zoom)
    }

    fn animate_to(&mut self, to: (f64, f64, f64), ms: u64) {
        if ms == 0 {
            self.camera.cx = to.0;
            self.camera.cy = to.1;
            self.camera.zoom = to.2;
            self.anim = None;
            return;
        }
        if (self.camera.cx, self.camera.cy, self.camera.zoom) == to {
            return;
        }
        self.anim = Some(CamAnim {
            from: (self.camera.cx, self.camera.cy, self.camera.zoom),
            to,
            start: Instant::now(),
            dur: Duration::from_millis(ms),
        });
    }

    fn focus_node(&mut self, n: NodeId, deep: bool) {
        self.focus = Some(n);
        let to = if deep && self.corpus.is_text(n) {
            self.view_for_lines(n, self.edit_band_px())
        } else {
            let r = self.rects[n as usize];
            self.view_for_fit(&r, 0.04)
        };
        self.animate_to(to, 260);
    }

    /// Zoom a file until its own lines are readable, i.e. open it for reading
    /// and editing without having to wheel-zoom through orders of magnitude.
    fn open_file(&mut self, n: NodeId) {
        if !self.corpus.is_text(n) {
            self.focus_node(n, false);
            return;
        }
        self.focus = Some(n);
        let to = self.view_for_lines(n, self.edit_band_px());
        self.animate_to(to, 300);
        if !self.edit_armed {
            self.message(format!("{} · Enter to edit", self.corpus.path_of(n)));
        }
    }

    /// Re-fit the whole map; used at startup and by "F".
    fn fit_all(&mut self) {
        let root = self.rects[self.corpus.root as usize];
        let to = self.view_for_fit(&root, 0.04);
        self.animate_to(to, 260);
    }

    // ---- editing --------------------------------------------------------

    fn buffer(&self) -> Option<&EditBuffer> {
        self.editor.as_ref().map(|(_, b)| b)
    }

    fn dirty(&self) -> bool {
        self.buffer().map(EditBuffer::is_dirty).unwrap_or(false)
    }

    /// Arm editing for the focused file, zooming in until its lines are large
    /// enough to read and place a caret in.
    fn arm_edit(&mut self) {
        let Some(node) = self.focus else {
            self.message("click a file first");
            return;
        };
        if !self.corpus.is_text(node) {
            self.message("not a text file");
            return;
        }
        match &self.editor {
            Some((n, _)) if *n == node => {}
            Some((other, buf)) if buf.is_dirty() => {
                self.message(format!(
                    "unsaved edits in {} · Ctrl-S to save before editing another file",
                    self.corpus.path_of(*other)
                ));
                return;
            }
            _ => {
                let path = self.corpus.abs_path_of(node);
                match EditBuffer::open(&path) {
                    Ok(buf) => {
                        self.editor = Some((node, buf));
                        self.message(format!("editing {}", self.corpus.path_of(node)));
                    }
                    Err(err) => {
                        self.message(format!("cannot open {}: {err}", self.corpus.path_of(node)));
                        return;
                    }
                }
            }
        }
        self.edit_armed = true;
        self.caret_blink = Instant::now();
        let editable = self.text_is_editable();
        if !editable {
            let to = self.view_for_lines(node, self.edit_band_px());
            self.animate_to(to, 220);
        }
    }

    /// Line band at which a file's code becomes readable, in target pixels.
    fn edit_band_px(&self) -> f64 {
        readable_band_px(self.ui_scale) * 1.06
    }

    fn text_is_editable(&self) -> bool {
        self.state
            .as_ref()
            .and_then(|s| s.renderer.text_geom())
            .map(|g| g.is_editable())
            .unwrap_or(false)
    }

    /// Escape: leave edit mode, else zoom out one level.
    fn escape(&mut self) {
        if self.edit_armed {
            self.edit_armed = false;
            if self.dirty() {
                self.message("edit mode off · buffer stays modified until Ctrl-S");
            }
            return;
        }
        match self.focus {
            Some(n) => {
                let parent = self.corpus.dir_of(n);
                if parent != n {
                    self.focus_node(parent, false);
                } else {
                    self.focus = None;
                    self.fit_all();
                }
            }
            None => self.fit_all(),
        }
    }

    fn save(&mut self) {
        let Some((node, buf)) = self.editor.as_mut() else {
            self.message("nothing to save");
            return;
        };
        let node = *node;
        match buf.save() {
            Ok(()) => {
                let bytes = buf.byte_len() as u64;
                let lines = buf.line_count() as u64;
                self.corpus.set_file_stats(node, bytes, lines);
                self.texts.invalidate(node);
                let t0 = Instant::now();
                self.rects = layout_tree(&self.corpus, self.layout_rect, Default::default());
                self.layout_ms = t0.elapsed().as_secs_f32() * 1000.0;
                self.message(format!(
                    "saved {} · {} · {} lines · relayout {:.0} ms",
                    self.corpus.path_of(node),
                    fmt_bytes(bytes),
                    fmt_count(lines),
                    self.layout_ms
                ));
            }
            Err(err) => self.message(format!("save failed: {err}")),
        }
    }

    fn place_caret(&mut self, x: f64, y: f64, extend: bool) {
        let Some(geom) = self.state.as_ref().and_then(|s| s.renderer.text_geom()) else {
            return;
        };
        let Some(tuple) = self.editor.as_mut() else {
            return;
        };
        let buf = &mut tuple.1;
        let lines = buf.line_count();
        if lines == 0 {
            return;
        }
        let line = geom
            .line_at(y as f32)
            .floor()
            .clamp(0.0, (lines - 1) as f64) as usize;
        let col = (geom.col_at(x as f32).round().max(0.0) as usize).min(buf.line_chars(line));
        let caret = Caret { line, col };
        if extend {
            buf.select_to(caret);
        } else {
            // A plain click must drop the selection, not extend it.
            buf.set_caret_line_col(line, col);
        }
    }

    // ---- per-frame ------------------------------------------------------

    fn update(&mut self) {
        if let Some(anim) = &self.anim {
            let mut cam = self.camera;
            if anim.apply(&mut cam) {
                self.anim = None;
            }
            self.camera = cam;
        }
        if let Some((_, at)) = &self.toast {
            if at.elapsed() > Duration::from_secs(5) {
                self.toast = None;
            }
        }
    }

    fn redraw(&mut self) {
        self.update();
        let now = Instant::now();
        let dt = now.duration_since(self.last_frame).as_secs_f32() * 1000.0;
        self.last_frame = now;
        if dt > 0.0 && dt < 1000.0 {
            self.frame_times.push(dt);
            if self.frame_times.len() > 120 {
                self.frame_times.remove(0);
            }
        }
        let frame_ms = if self.frame_times.is_empty() {
            0.0
        } else {
            self.frame_times.iter().sum::<f32>() / self.frame_times.len() as f32
        };

        // Read the editor state before the mutable GPU borrow; the caret shown
        // in the HUD is this frame's, since edits are applied before redraw.
        let caret = self.editor.as_ref().map(|(_, b)| {
            let c = b.caret();
            (c.line, c.col, b.is_dirty())
        });
        let caret_editable = self.text_is_editable();
        let Some(state) = self.state.as_mut() else {
            return;
        };

        // --- scene -------------------------------------------------------
        let caret_on = self.edit_armed
            && caret_editable
            && self.caret_blink.elapsed().as_millis() % 1060 < 620;
        let editor_view = match (&self.editor, self.focus, caret_on) {
            (Some((node, buf)), Some(focused), visible) if *node == focused => Some(EditorView {
                node: *node,
                buffer: buf,
                caret_visible: visible,
            }),
            _ => None,
        };
        {
            let App {
                corpus,
                rects,
                texts,
                camera,
                focus,
                hover,
                ..
            } = self;
            let mut scene = Scene {
                corpus,
                rects,
                camera: *camera,
                texts,
                focus: *focus,
                hover: *hover,
                editor: editor_view,
            };
            state.renderer.build(&state.gpu.queue, &mut scene);
        }

        // --- HUD, with this frame's statistics ---------------------------
        let stats = state.renderer.stats;
        let geom = state.renderer.text_geom();
        let root_label = self.corpus.root_path.to_string_lossy().to_string();
        let focus_label = self.focus.map(|n| {
            let p = self.corpus.path_of(n);
            if p.is_empty() { root_label.clone() } else { p }
        });
        let hover_label = self.hover.map(|n| {
            format!(
                "{} · {} · {} lines",
                self.corpus.path_of(n),
                fmt_bytes(self.corpus.bytes(n)),
                fmt_count(self.corpus.lines(n))
            )
        });
        let exact_text = geom.map(|g| g.is_editable()).unwrap_or(false);
        let mode = if self.edit_armed && exact_text {
            "EDIT"
        } else if self.edit_armed {
            "opening editor…"
        } else if exact_text {
            "text · Enter to edit"
        } else if self.focus.is_some() && stats.text_cells > 0 {
            "code overview · Enter to edit"
        } else {
            "browse"
        };
        let adapter = state.gpu.info.clone();
        let font = state.renderer.font_name().to_string();
        let colors = state.renderer.colors;
        self.hud.clear();
        build_hud(
            &mut self.hud,
            &HudData {
                root: &root_label,
                files: self.corpus.files.len() as u64,
                dirs: self.corpus.dir_count,
                lines: self.corpus.total_lines,
                bytes: self.corpus.total_bytes,
                scan_ms: self.corpus.scan_ms as f32,
                layout_ms: self.layout_ms,
                fps: if frame_ms > 0.0 {
                    1000.0 / frame_ms
                } else {
                    0.0
                },
                frame_ms,
                zoom: self.camera.zoom,
                quads: stats.tree_quads,
                glyphs: stats.glyphs,
                text_cells: stats.text_cells,
                labels: stats.labels,
                mapped_mb: self.texts.cached_bytes() as f32 / 1e6,
                rss_mb: self.rss.mb(),
                adapter: &adapter,
                font: &font,
                mode,
                pixels_per_line: geom.map(|g| g.band_px),
                focus: focus_label.or(hover_label),
                caret,
                toast: self.toast.as_ref().map(|(t, _)| t.clone()),
            },
            &colors,
        );
        state.renderer.add_hud(&self.hud);
        state.renderer.upload(&state.gpu.device, &state.gpu.queue);

        // --- present -----------------------------------------------------
        let device = &state.gpu.device;
        let queue = &state.gpu.queue;
        let (frame, suboptimal) = match state.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(f) => (f, false),
            wgpu::CurrentSurfaceTexture::Suboptimal(f) => (f, true),
            wgpu::CurrentSurfaceTexture::Outdated | wgpu::CurrentSurfaceTexture::Lost => {
                state.surface.configure(device, &state.config);
                return;
            }
            // Timeout / Occluded / Validation: skip this frame, try again next.
            _ => return,
        };
        let view = frame
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("frame"),
        });
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("frame"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(colors.background_clear),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                ..Default::default()
            });
            state.renderer.draw(&mut pass);
        }
        queue.submit(Some(encoder.finish()));
        queue.present(frame);
        if suboptimal {
            state.surface.configure(device, &state.config);
        }

        self.frames_drawn += 1;
        if let Some(limit) = self.cfg.exit_after {
            if self.frames_drawn >= limit {
                self.exit_now = true;
            }
        }
    }

    fn resize(&mut self, width: u32, height: u32) {
        let Some(state) = self.state.as_mut() else {
            return;
        };
        if width == 0 || height == 0 {
            return;
        }
        state.config.width = width;
        state.config.height = height;
        state.surface.configure(&state.gpu.device, &state.config);
        self.camera.set_viewport(width as f64, height as f64);
    }

    // ---- input ----------------------------------------------------------

    /// Button down: remember what is under the cursor and arm, without moving
    /// the camera. Dragging then pans; releasing without moving acts as a click.
    fn press(&mut self, x: f64, y: f64) {
        self.press_at = (x, y);
        let hit = hit_test(&self.corpus, &self.rects, &self.camera, x, y);
        self.press_hit = hit;
        // Clicking inside the file being edited is a text selection, and that
        // has to start on press so the caret tracks the drag.
        let editing_this = self
            .editor
            .as_ref()
            .map(|(n, _)| self.focus == Some(*n))
            .unwrap_or(false);
        if editing_this && self.edit_armed {
            if let Some(focused) = self.focus {
                let inside = hit == Some(focused)
                    || hit.map(|n| self.is_ancestor(focused, n)).unwrap_or(false);
                if inside {
                    self.drag = Drag::Select;
                    self.hover = hit;
                    self.place_caret(x, y, false);
                    return;
                }
            }
        }
        self.drag = Drag::Armed;
    }

    /// Button up: if nothing moved, treat it as a click on whatever was pressed.
    fn release(&mut self) {
        let was = self.drag;
        self.drag = Drag::None;
        if was != Drag::Armed {
            return;
        }
        match self.press_hit {
            // Clicking the file you are already on opens it: the camera jumps to
            // the zoom where its code is readable (and editable), which is the
            // gesture that makes deep zoom practical for large files.
            Some(n) if self.corpus.is_file(n) && self.focus == Some(n) => self.open_file(n),
            Some(n) => self.focus_node(n, false),
            // Empty space: drop the focus, but never throw away an armed editor.
            None if !self.edit_armed => {
                self.focus = None;
                self.editor = None;
            }
            None => {}
        }
    }

    fn is_ancestor(&self, ancestor: NodeId, node: NodeId) -> bool {
        let mut cur = node;
        loop {
            if cur == ancestor {
                return true;
            }
            let parent = self.corpus.parent(cur);
            if parent == cur {
                return false;
            }
            cur = parent;
        }
    }

    fn wheel(&mut self, delta: f64, lines: bool) {
        self.anim = None;
        // A full trackpad swipe is only a couple of hundred points, so the
        // per-point rate has to be generous for deep zoom to be reachable; a
        // wheel notch is one line delta.
        let factor = if lines {
            1.4f64.powf(delta)
        } else {
            (delta * 0.009).exp()
        };
        self.camera.zoom_at(factor, self.cursor.0, self.cursor.1);
    }

    fn key(&mut self, event: &winit::event::KeyEvent) {
        if event.state != ElementState::Pressed {
            return;
        }
        let cmd = self.modifiers.super_key() || self.modifiers.control_key();
        let shift = self.modifiers.shift_key();
        let alt = self.modifiers.alt_key();
        self.caret_blink = Instant::now();
        let editing = self.edit_armed && self.text_is_editable();

        if cmd {
            match event.logical_key.as_ref() {
                Key::Character(c) if c.eq_ignore_ascii_case("s") => {
                    self.save();
                    return;
                }
                Key::Character(c) if c.eq_ignore_ascii_case("z") && editing => {
                    let node = self.editor.as_ref().map(|(n, _)| *n);
                    let (changed, label) = match (node, self.editor.as_mut()) {
                        (Some(_), Some((_, buf))) => {
                            let changed = if shift { buf.redo() } else { buf.undo() };
                            (changed, if shift { "redo" } else { "undo" })
                        }
                        _ => (false, "undo"),
                    };
                    self.message(if changed {
                        label.to_string()
                    } else {
                        format!("nothing to {label}")
                    });
                    return;
                }
                Key::Character(c) if c.eq_ignore_ascii_case("a") && editing => {
                    if let Some((_, buf)) = self.editor.as_mut() {
                        buf.select_all();
                    }
                    return;
                }
                _ => {}
            }
        }

        match event.logical_key.as_ref() {
            Key::Named(NamedKey::Escape) => self.escape(),
            Key::Named(NamedKey::Enter) => {
                if editing {
                    if let Some((_, buf)) = self.editor.as_mut() {
                        buf.insert_newline();
                    }
                } else if let Some(n) = self.focus {
                    // Open the file first when its code is still too small to
                    // read, so one key press gets you from map to editor.
                    if !self.text_is_editable() && self.corpus.is_text(n) {
                        self.open_file(n);
                    }
                    self.arm_edit();
                } else {
                    self.message("click a file first");
                }
            }
            Key::Named(NamedKey::Tab) if editing => {
                if let Some((_, buf)) = self.editor.as_mut() {
                    buf.insert_char('\t');
                }
            }
            Key::Named(NamedKey::Backspace) if editing => {
                if let Some((_, buf)) = self.editor.as_mut() {
                    buf.backspace();
                }
            }
            Key::Named(NamedKey::Delete) if editing => {
                if let Some((_, buf)) = self.editor.as_mut() {
                    buf.delete_forward();
                }
            }
            Key::Named(NamedKey::ArrowLeft) if editing => {
                self.step(if alt { Step::Word } else { Step::Char }, -1, shift)
            }
            Key::Named(NamedKey::ArrowRight) if editing => {
                self.step(if alt { Step::Word } else { Step::Char }, 1, shift)
            }
            Key::Named(NamedKey::ArrowUp) if editing => self.step(Step::Line, -1, shift),
            Key::Named(NamedKey::ArrowDown) if editing => self.step(Step::Line, 1, shift),
            Key::Named(NamedKey::Home) if editing => {
                if let Some((_, buf)) = self.editor.as_mut() {
                    if cmd {
                        buf.move_doc_edge(false, shift);
                    } else {
                        buf.move_line_edge(false, shift);
                    }
                }
            }
            Key::Named(NamedKey::End) if editing => {
                if let Some((_, buf)) = self.editor.as_mut() {
                    if cmd {
                        buf.move_doc_edge(true, shift);
                    } else {
                        buf.move_line_edge(true, shift);
                    }
                }
            }
            Key::Named(NamedKey::PageUp) if editing => {
                let rows = self.visible_rows();
                if let Some((_, buf)) = self.editor.as_mut() {
                    buf.move_page(-rows, shift);
                }
            }
            Key::Named(NamedKey::PageDown) if editing => {
                let rows = self.visible_rows();
                if let Some((_, buf)) = self.editor.as_mut() {
                    buf.move_page(rows, shift);
                }
            }
            Key::Named(NamedKey::ArrowLeft) => self.pan_key(-1.0, 0.0),
            Key::Named(NamedKey::ArrowRight) => self.pan_key(1.0, 0.0),
            Key::Named(NamedKey::ArrowUp) => self.pan_key(0.0, -1.0),
            Key::Named(NamedKey::ArrowDown) => self.pan_key(0.0, 1.0),
            Key::Named(NamedKey::Space) => self.fit_all(),
            Key::Character(_) if editing && !cmd => {
                if let Some(text) = &event.text {
                    let clean: String = text.chars().filter(|ch| !ch.is_control()).collect();
                    if !clean.is_empty() {
                        if let Some((_, buf)) = self.editor.as_mut() {
                            buf.insert_str(&clean);
                        }
                    }
                }
            }
            Key::Character(c) if !cmd && !editing => match c.to_lowercase().as_str() {
                "f" => self.fit_all(),
                "e" => self.arm_edit(),
                "g" => {
                    if let Some(n) = self.focus {
                        let dir = self.corpus.dir_of(n);
                        self.focus_node(dir, false);
                    }
                }
                "+" | "=" => {
                    self.anim = None;
                    let (cx, cy) = (self.camera.vw * 0.5, self.camera.vh * 0.5);
                    self.camera.zoom_at(1.3, cx, cy);
                }
                "-" => {
                    self.anim = None;
                    let (cx, cy) = (self.camera.vw * 0.5, self.camera.vh * 0.5);
                    self.camera.zoom_at(1.0 / 1.3, cx, cy);
                }
                _ => {}
            },
            _ => {}
        }
    }

    fn step(&mut self, kind: Step, dir: i64, extend: bool) {
        let Some((_, buf)) = self.editor.as_mut() else {
            return;
        };
        match kind {
            Step::Char => buf.move_horizontal(dir, extend),
            Step::Word => buf.move_word(dir, extend),
            Step::Line => buf.move_vertical(dir, extend),
        }
    }

    fn visible_rows(&self) -> i64 {
        let band = self
            .state
            .as_ref()
            .and_then(|s| s.renderer.text_geom())
            .map(|g| g.band_px)
            .unwrap_or(16.0);
        (self.camera.vh as f32 / band.max(1.0)).max(1.0) as i64
    }

    fn pan_key(&mut self, dx: f64, dy: f64) {
        self.anim = None;
        let step = self.camera.vw.min(self.camera.vh) * 0.15;
        self.camera.pan_px(-dx * step, -dy * step);
    }
    fn cursor_moved(&mut self, x: f64, y: f64) {
        self.cursor = (x, y);
        {
            match self.drag {
                Drag::Pan => {
                    let (lx, ly) = self.drag_last;
                    self.camera.pan_px(self.cursor.0 - lx, self.cursor.1 - ly);
                    self.drag_last = self.cursor;
                    self.anim = None;
                }
                Drag::Select => {
                    let (x, y) = self.cursor;
                    self.place_caret(x, y, true);
                }
                Drag::Armed => {
                    // Past the slop radius this is a drag, not a click: pan
                    // from where the button went down so the map follows the
                    // cursor exactly.
                    let slop = 4.0 * self.ui_scale as f64;
                    let (dx, dy) = (
                        self.cursor.0 - self.press_at.0,
                        self.cursor.1 - self.press_at.1,
                    );
                    if dx * dx + dy * dy > slop * slop {
                        self.drag = Drag::Pan;
                        self.drag_last = self.press_at;
                        self.camera.pan_px(
                            self.cursor.0 - self.drag_last.0,
                            self.cursor.1 - self.drag_last.1,
                        );
                        self.drag_last = self.cursor;
                        self.anim = None;
                    } else {
                        self.hover = hit_test(
                            &self.corpus,
                            &self.rects,
                            &self.camera,
                            self.cursor.0,
                            self.cursor.1,
                        );
                    }
                }
                Drag::None => {
                    self.hover = hit_test(
                        &self.corpus,
                        &self.rects,
                        &self.camera,
                        self.cursor.0,
                        self.cursor.1,
                    );
                }
            }
        }
    }
}
impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.state.is_some() {
            return;
        }
        let attrs = Window::default_attributes()
            .with_title("treed — spatial text editor")
            .with_inner_size(LogicalSize::new(1680.0, 1050.0));
        let window = match event_loop.create_window(attrs) {
            Ok(w) => Arc::new(w),
            Err(err) => {
                eprintln!("cannot create window: {err}");
                event_loop.exit();
                return;
            }
        };
        match Gpu::windowed(window.clone()) {
            Ok((gpu, surface, config)) => {
                self.ui_scale = window.scale_factor() as f32;
                let renderer =
                    match Renderer::new(&gpu.device, &gpu.queue, config.format, self.ui_scale) {
                        Ok(r) => r,
                        Err(err) => {
                            eprintln!("renderer init failed: {err:#}");
                            event_loop.exit();
                            return;
                        }
                    };
                self.camera
                    .set_viewport(config.width as f64, config.height as f64);
                let root = self.rects[self.corpus.root as usize];
                let to = self.view_for_fit(&root, 0.04);
                self.camera.cx = to.0;
                self.camera.cy = to.1;
                self.camera.zoom = to.2;
                window.set_title(&format!(
                    "treed — {} · {} lines · {}",
                    self.cfg.root_path.display(),
                    fmt_count(self.corpus.total_lines),
                    fmt_bytes(self.corpus.total_bytes)
                ));
                self.state = Some(State {
                    gpu,
                    surface,
                    config,
                    renderer,
                    window,
                });
            }
            Err(err) => {
                eprintln!("GPU init failed: {err:#}");
                event_loop.exit();
            }
        }
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(size) => {
                self.resize(size.width, size.height);
                if let Some(s) = &self.state {
                    s.window.request_redraw();
                }
            }
            WindowEvent::ScaleFactorChanged { .. } => {
                if let Some(s) = &self.state {
                    let size = s.window.inner_size();
                    self.resize(size.width, size.height);
                }
            }
            WindowEvent::RedrawRequested => self.redraw(),
            WindowEvent::CursorMoved { position, .. } => {
                self.cursor_moved(position.x, position.y);
            }
            WindowEvent::MouseInput { state, button, .. } => match (button, state) {
                (MouseButton::Left, ElementState::Pressed) => {
                    let (x, y) = self.cursor;
                    self.press(x, y);
                }
                (MouseButton::Left, ElementState::Released) => self.release(),
                (MouseButton::Right | MouseButton::Middle, ElementState::Pressed) => {
                    self.drag = Drag::Pan;
                    self.drag_last = self.cursor;
                }
                (MouseButton::Right | MouseButton::Middle, ElementState::Released) => {
                    self.drag = Drag::None
                }
                _ => {}
            },
            WindowEvent::MouseWheel { delta, .. } => match delta {
                MouseScrollDelta::LineDelta(_, y) => self.wheel(y as f64, true),
                MouseScrollDelta::PixelDelta(p) => self.wheel(p.y, false),
            },
            WindowEvent::PinchGesture { delta, .. } => {
                self.anim = None;
                // Pinch deltas are fractions of the current scale.
                self.camera.zoom_at(
                    (1.0 + delta as f64 * 2.0).max(0.2),
                    self.cursor.0,
                    self.cursor.1,
                );
            }
            WindowEvent::ModifiersChanged(m) => self.modifiers = m.state(),
            WindowEvent::KeyboardInput { event, .. } => self.key(&event),
            WindowEvent::CursorLeft { .. } => self.hover = None,
            _ => {}
        }
    }

    fn about_to_wait(&mut self, event_loop: &ActiveEventLoop) {
        if let Some([x, y, dx, dy]) = self.cfg.drag_probe {
            // A negative dy opens the file under the press point first and waits
            // for the camera to settle, so the drag lands inside an open file
            // (the text-selection path) instead of on the map.
            let open_first = dy < 0.0;
            let dy = dy.abs();
            if self.probe_stage == 0 && self.frames_drawn >= 2 {
                self.probe_stage = 1;
                self.probe_wait_until = self.frames_drawn;
                if open_first {
                    if let Some(n) = hit_test(&self.corpus, &self.rects, &self.camera, x, y) {
                        self.focus = Some(n);
                        self.open_file(n);
                        self.arm_edit();
                        // The camera flight takes ~300 ms; wait it out so the
                        // file's text is actually on screen when we press.
                        self.probe_wait_until = self.frames_drawn + 60;
                    }
                }
            }
            if self.probe_stage == 1 && self.frames_drawn >= self.probe_wait_until {
                self.probe_stage = 2;
                let zoom_before = self.camera.zoom;
                let center_before = (self.camera.cx, self.camera.cy);
                let focus_before = self.focus.map(|n| self.corpus.path_of(n));
                let geom = self.state.as_ref().and_then(|s| s.renderer.text_geom());
                self.press(x, y);
                let mut armed_to_pan = false;
                for i in 1..=8 {
                    let t = i as f64 / 8.0;
                    self.cursor_moved(x + dx * t, y + dy * t);
                    armed_to_pan |= self.drag == Drag::Pan;
                }
                self.release();
                let moved = (self.camera.cx - center_before.0).abs()
                    + (self.camera.cy - center_before.1).abs()
                    > 1e-12;
                let selection = self
                    .editor
                    .as_ref()
                    .and_then(|(_, b)| b.selection_chars())
                    .map(|(a, b)| format!("chars {a}..{b}"))
                    .unwrap_or_else(|| "none".to_string());
                println!(
                    "input probe: press ({x:.0},{y:.0}) drag ({dx:.0},{dy:.0}) open_first {open_first}\n  \
                     file open and readable: {}\n  became pan: {armed_to_pan}\n  centre moved: {moved}\n  \
                     zoom {zoom_before:.3} -> {:.3}\n  focus {:?} -> {:?}\n  \
                     text selection: {selection}\n  camera animation queued: {}",
                    geom.map(|g| g.is_editable()).unwrap_or(false),
                    self.camera.zoom,
                    focus_before,
                    self.focus.map(|n| self.corpus.path_of(n)),
                    self.anim.is_some(),
                );
                event_loop.exit();
                return;
            }
        }
        if self.exit_now {
            let mean = if self.frame_times.is_empty() {
                0.0
            } else {
                self.frame_times.iter().sum::<f32>() / self.frame_times.len() as f32
            };
            if let Some(state) = &self.state {
                let size = state.window.inner_size();
                println!(
                    "windowed smoke test: {} frames | {}x{} @ {}x | {:.1} fps ({:.2} ms mean) |                      {} quads, {} glyphs, {} text cells | {:.0} MB mapped",
                    self.frames_drawn,
                    size.width,
                    size.height,
                    self.ui_scale,
                    if mean > 0.0 { 1000.0 / mean } else { 0.0 },
                    mean,
                    state.renderer.stats.tree_quads,
                    state.renderer.stats.glyphs,
                    state.renderer.stats.text_cells,
                    self.texts.cached_bytes() as f32 / 1e6,
                );
            }
            event_loop.exit();
            return;
        }
        if let Some(state) = &self.state {
            state.window.request_redraw();
        }
    }
}
