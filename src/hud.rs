//! Heads-up display: translucent panels of monospace text drawn with the same
//! quad and glyph pipelines as the map, so there is no second text renderer.

use crate::color::Colors;
use crate::gfx::glyph::{GlyphAtlas, GlyphInstance};
use crate::gfx::quad::QuadInstance;

/// Interface font size in *logical* pixels; the renderer scales it by the
/// window's scale factor so the HUD is the same physical size on every display.
pub const FONT_PX: f32 = 13.0;
const PAD: f32 = 10.0;
const MARGIN: f32 = 14.0;
const LINE_GAP: f32 = 4.0;
const RADIUS: f32 = 7.0;
/// Panels wider than this get their lines truncated.
const MAX_PANEL_W: f32 = 640.0;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Anchor {
    TopLeft,
    TopCenter,
    BottomLeft,
    BottomRight,
}

pub struct Panel {
    pub anchor: Anchor,
    pub lines: Vec<(String, u32)>,
    pub bg: u32,
    pub edge: u32,
}

#[derive(Clone, Copy, Debug)]
pub struct Metrics {
    pub adv: f32,
    pub line_h: f32,
    /// Panel width cap, in target pixels.
    pub max_width: f32,
}

#[derive(Default)]
pub struct Hud {
    pub panels: Vec<Panel>,
}

impl Hud {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn clear(&mut self) {
        self.panels.clear();
    }

    /// Start a new panel; subsequent [`Hud::line`] calls append to it.
    pub fn begin(&mut self, anchor: Anchor, bg: u32, edge: u32) {
        self.panels.push(Panel {
            anchor,
            lines: Vec::new(),
            bg,
            edge,
        });
    }

    pub fn line(&mut self, text: impl Into<String>, color: u32) {
        if let Some(panel) = self.panels.last_mut() {
            panel.lines.push((text.into(), color));
        }
    }

    /// Emit panel quads followed by their glyphs.
    pub fn draw(
        &self,
        quads: &mut Vec<QuadInstance>,
        glyphs: &mut Vec<GlyphInstance>,
        atlas: &GlyphAtlas,
        font_px: f32,
        vw: f32,
        vh: f32,
    ) {
        let metrics = Metrics {
            adv: atlas.advance_at(font_px),
            line_h: atlas.line_height_at(font_px) + LINE_GAP * (font_px / FONT_PX),
            max_width: MAX_PANEL_W * (font_px / FONT_PX),
        };
        for panel in layout_panels(&self.panels, metrics, vw, vh) {
            quads.push(
                QuadInstance::fill(panel.x, panel.y, panel.w, panel.h, panel.bg)
                    .with_radius(RADIUS * (font_px / FONT_PX))
                    .bordered(panel.edge, (font_px / FONT_PX).max(1.0)),
            );
            let mut pen_y = panel.y + PAD;
            for (text, color) in &panel.lines {
                let mut pen_x = panel.x + PAD;
                for ch in text.chars() {
                    atlas.push(glyphs, ch, pen_x, pen_y, font_px, *color);
                    pen_x += metrics.adv;
                }
                pen_y += metrics.line_h;
            }
        }
    }
}

/// A panel's pixel rect and its (possibly truncated) lines.
#[derive(Clone, Debug)]
pub struct PanelLayout {
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
    pub lines: Vec<(String, u32)>,
    pub bg: u32,
    pub edge: u32,
}

/// Compute each panel's pixel rect and its (possibly truncated) lines.
///
/// Truncation happens before sizing so a runaway path cannot push a panel off
/// screen; the panel is then clamped into the viewport.
pub fn layout_panels(panels: &[Panel], m: Metrics, vw: f32, vh: f32) -> Vec<PanelLayout> {
    let max_chars = (((m.max_width - 2.0 * PAD) / m.adv.max(0.1)).floor() as usize).max(8);
    let mut out = Vec::with_capacity(panels.len());
    for panel in panels {
        if panel.lines.is_empty() {
            continue;
        }
        let lines: Vec<(String, u32)> = panel
            .lines
            .iter()
            .map(|(t, c)| (truncate(t, max_chars), *c))
            .collect();
        let widest = lines
            .iter()
            .map(|(t, _)| t.chars().count())
            .max()
            .unwrap_or(0);
        let w = (widest as f32 * m.adv + 2.0 * PAD).min(vw.max(32.0));
        let h = lines.len() as f32 * m.line_h + 2.0 * PAD - LINE_GAP;
        let (x, y) = match panel.anchor {
            Anchor::TopLeft => (MARGIN, MARGIN),
            Anchor::TopCenter => ((vw - w) * 0.5, MARGIN),
            Anchor::BottomLeft => (MARGIN, vh - h - MARGIN),
            Anchor::BottomRight => (vw - w - MARGIN, vh - h - MARGIN),
        };
        out.push(PanelLayout {
            x: x.clamp(0.0, (vw - w).max(0.0)),
            y: y.clamp(0.0, (vh - h).max(0.0)),
            w,
            h,
            lines,
            bg: panel.bg,
            edge: panel.edge,
        });
    }
    out
}

/// Everything the HUD shows. Gathered by the interactive app and by the
/// headless benchmark so both print identical telemetry.
pub struct HudData<'a> {
    pub root: &'a str,
    pub files: u64,
    pub dirs: u64,
    pub lines: u64,
    pub bytes: u64,
    pub scan_ms: f32,
    pub layout_ms: f32,
    pub fps: f32,
    pub frame_ms: f32,
    pub zoom: f64,
    pub quads: u32,
    pub glyphs: u32,
    pub text_cells: u32,
    pub labels: u32,
    pub mapped_mb: f32,
    pub rss_mb: Option<f32>,
    pub adapter: &'a str,
    pub font: &'a str,
    pub mode: &'a str,
    pub pixels_per_line: Option<f32>,
    pub focus: Option<String>,
    pub caret: Option<(usize, usize, bool)>,
    pub toast: Option<String>,
}

pub fn build_hud(hud: &mut Hud, d: &HudData<'_>, colors: &Colors) {
    hud.clear();
    hud.begin(Anchor::TopLeft, colors.panel, colors.panel_edge);
    hud.line(format!("treed | {}", d.root), colors.text_accent);
    hud.line(
        format!(
            "{} lines | {} files | {} dirs | {}",
            fmt_count(d.lines),
            fmt_count(d.files),
            fmt_count(d.dirs),
            fmt_bytes(d.bytes)
        ),
        colors.text,
    );
    hud.line(
        format!(
            "scan {} | layout {} | {:.0} fps ({})",
            fmt_ms(d.scan_ms),
            fmt_ms(d.layout_ms),
            d.fps,
            fmt_ms(d.frame_ms)
        ),
        colors.text,
    );
    hud.line(
        format!(
            "zoom {:.2e} | {} quads | {} glyphs | {} text cells | {} labels",
            d.zoom,
            fmt_count(d.quads as u64),
            fmt_count(d.glyphs as u64),
            d.text_cells,
            fmt_count(d.labels as u64)
        ),
        colors.text,
    );
    let mem = match d.rss_mb {
        Some(mb) => format!("{mb:.0} MB rss"),
        None => "rss n/a".to_string(),
    };
    hud.line(
        format!(
            "{mem} | {:.0} MB mapped | {} | {}",
            d.mapped_mb, d.adapter, d.font
        ),
        colors.text_dim,
    );

    hud.begin(Anchor::BottomLeft, colors.panel, colors.panel_edge);
    hud.line(
        "wheel zoom | drag pan | click focus | Enter edit | Ctrl-S save | Ctrl-Z undo | F fit | Esc up",
        colors.text_dim,
    );

    hud.begin(Anchor::BottomRight, colors.panel, colors.panel_edge);
    match (&d.focus, d.caret) {
        (Some(path), Some((line, col, dirty))) => {
            hud.line(
                format!("{path}  [{}]", if dirty { "modified" } else { "saved" }),
                colors.text,
            );
            hud.line(
                format!("line {} col {} | {}", line + 1, col + 1, d.mode),
                colors.text_dim,
            );
        }
        (Some(path), None) => {
            hud.line(path.clone(), colors.text);
            hud.line(
                format!(
                    "{} | {}",
                    d.mode,
                    match d.pixels_per_line {
                        Some(px) => format!("{px:.1} px per line"),
                        None => "no text at this zoom".to_string(),
                    }
                ),
                colors.text_dim,
            );
        }
        (None, _) => {
            hud.line(d.root.to_string(), colors.text);
            hud.line(format!("{} | hover a cell", d.mode), colors.text_dim);
        }
    }

    if let Some(toast) = &d.toast {
        hud.begin(Anchor::TopCenter, colors.panel, colors.panel_edge);
        hud.line(toast.clone(), colors.text_accent);
    }
}

/// Resident set size sampled off the render thread, so the HUD never blocks on
/// process introspection (the number is what the tweet's memory claim is about).
pub struct RssProbe {
    rx: std::sync::mpsc::Receiver<f32>,
    last: Option<f32>,
}

impl Default for RssProbe {
    fn default() -> Self {
        Self::new()
    }
}

impl RssProbe {
    pub fn new() -> Self {
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let pid = std::process::id().to_string();
            loop {
                if let Ok(out) = std::process::Command::new("ps")
                    .args(["-o", "rss=", "-p", &pid])
                    .output()
                {
                    if let Ok(text) = String::from_utf8(out.stdout) {
                        if let Ok(kb) = text.trim().parse::<f32>() {
                            if tx.send(kb / 1024.0).is_err() {
                                return;
                            }
                        }
                    }
                }
                std::thread::sleep(std::time::Duration::from_millis(1500));
            }
        });
        Self { rx, last: None }
    }

    pub fn mb(&mut self) -> Option<f32> {
        while let Ok(v) = self.rx.try_recv() {
            self.last = Some(v);
        }
        self.last
    }
}

/// Cut a line to `max_chars`, marking the cut with an ellipsis.
pub fn truncate(text: &str, max_chars: usize) -> String {
    if text.chars().count() <= max_chars {
        return text.to_string();
    }
    let keep = max_chars.saturating_sub(3);
    let mut out: String = text.chars().take(keep).collect();
    out.push_str("...");
    out
}

/// `51.2M`-style counts.
pub fn fmt_count(n: u64) -> String {
    const SUF: [&str; 5] = ["", "K", "M", "G", "T"];
    let mut v = n as f64;
    let mut i = 0;
    while v >= 1000.0 && i + 1 < SUF.len() {
        v /= 1000.0;
        i += 1;
    }
    if i == 0 {
        return n.to_string();
    }
    if v < 10.0 {
        format!("{v:.2}{}", SUF[i])
    } else if v < 100.0 {
        format!("{v:.1}{}", SUF[i])
    } else {
        format!("{v:.0}{}", SUF[i])
    }
}

/// `2.31 GB`-style byte counts (powers of 1000).
pub fn fmt_bytes(n: u64) -> String {
    const SUF: [&str; 5] = ["B", "KB", "MB", "GB", "TB"];
    let mut v = n as f64;
    let mut i = 0;
    while v >= 1000.0 && i + 1 < SUF.len() {
        v /= 1000.0;
        i += 1;
    }
    match i {
        0 => format!("{n} B"),
        1 => format!("{v:.0} KB"),
        2 => format!("{v:.1} MB"),
        _ => format!("{v:.2} {}", SUF[i]),
    }
}

/// Milliseconds, switching to seconds past one second.
pub fn fmt_ms(ms: f32) -> String {
    if ms >= 1000.0 {
        format!("{:.2} s", ms / 1000.0)
    } else if ms >= 10.0 {
        format!("{ms:.0} ms")
    } else {
        format!("{ms:.2} ms")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn panel(lines: &[&str]) -> Panel {
        Panel {
            anchor: Anchor::TopLeft,
            lines: lines.iter().map(|s| (s.to_string(), 0)).collect(),
            bg: 7,
            edge: 9,
        }
    }

    const M: Metrics = Metrics {
        adv: 7.0,
        line_h: 18.0,
        max_width: MAX_PANEL_W,
    };

    fn max_chars() -> usize {
        (((MAX_PANEL_W - 2.0 * PAD) / M.adv) as usize).max(8)
    }

    #[test]
    fn counts_and_bytes_use_si_style_suffixes() {
        assert_eq!(fmt_count(0), "0");
        assert_eq!(fmt_count(999), "999");
        assert_eq!(fmt_count(1_000), "1.00K");
        assert_eq!(fmt_count(12_345), "12.3K");
        assert_eq!(fmt_count(51_200_000), "51.2M");
        assert_eq!(fmt_bytes(0), "0 B");
        assert_eq!(fmt_bytes(512), "512 B");
        assert_eq!(fmt_bytes(2_310_000_000), "2.31 GB");
        assert_eq!(fmt_ms(0.42), "0.42 ms");
        assert_eq!(fmt_ms(812.0), "812 ms");
        assert_eq!(fmt_ms(1500.0), "1.50 s");
    }

    #[test]
    fn panels_size_to_their_widest_line_and_honour_anchors() {
        let out = layout_panels(&[panel(&["ab", "abcdef"])], M, 1000.0, 800.0);
        let p = &out[0];
        assert_eq!(p.x, MARGIN);
        assert_eq!(p.y, MARGIN);
        assert_eq!(p.w, 6.0 * M.adv + 2.0 * PAD);
        assert_eq!(p.h, 2.0 * M.line_h + 2.0 * PAD - LINE_GAP);
        assert_eq!(p.lines.len(), 2);
        assert_eq!(p.bg, 7);
        assert_eq!(p.edge, 9);

        let bottom_right = vec![Panel {
            anchor: Anchor::BottomRight,
            ..panel(&["ab"])
        }];
        let out = layout_panels(&bottom_right, M, 1000.0, 800.0);
        let p = &out[0];
        assert_eq!(p.x + p.w, 1000.0 - MARGIN);
        assert_eq!(p.y + p.h, 800.0 - MARGIN);
    }

    #[test]
    fn long_lines_are_truncated_to_the_panel_cap() {
        let long = "x".repeat(5000);
        let out = layout_panels(&[panel(&[&long])], M, 2000.0, 800.0);
        let p = &out[0];
        assert!(p.w <= MAX_PANEL_W + 1.0, "panel width {}", p.w);
        let text = &p.lines[0].0;
        assert!(text.ends_with("..."));
        assert_eq!(text.chars().count(), max_chars());
        assert_eq!(p.w, max_chars() as f32 * M.adv + 2.0 * PAD);
    }

    #[test]
    fn truncate_leaves_short_text_alone() {
        assert_eq!(truncate("abc", 5), "abc");
        assert_eq!(truncate("abcdef", 6), "abcdef");
        assert_eq!(truncate("abcdefg", 6), "abc...");
        assert_eq!(truncate("h\u{e9}llo w\u{f6}rld", 5), "h\u{e9}...");
    }

    #[test]
    fn empty_panels_are_skipped_and_windows_are_clamped() {
        let empty = vec![Panel {
            anchor: Anchor::TopLeft,
            lines: vec![],
            bg: 0,
            edge: 0,
        }];
        assert!(layout_panels(&empty, M, 1000.0, 800.0).is_empty());

        // A viewport narrower than the panel: the panel is clamped so its top
        // left corner and its whole width stay on screen (a single line can
        // still be taller than a very short window, which the target clips).
        let out = layout_panels(&[panel(&["aaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"])], M, 40.0, 30.0);
        let p = &out[0];
        assert!(p.x >= 0.0 && p.y >= 0.0, "{p:?}");
        assert!(p.w <= 40.0 && p.x + p.w <= 40.0, "{p:?}");
        assert!(p.y < 30.0, "{p:?}");
    }
}
