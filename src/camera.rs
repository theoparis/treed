//! 2D camera: `f64` world space `[0,1]²` <-> screen pixels.

use crate::layout::Rect;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Camera {
    /// World point at the centre of the viewport.
    pub cx: f64,
    pub cy: f64,
    /// Screen pixels per world unit.
    pub zoom: f64,
    /// Viewport size in physical pixels.
    pub vw: f64,
    pub vh: f64,
}

impl Default for Camera {
    fn default() -> Self {
        Self {
            cx: 0.5,
            cy: 0.5,
            zoom: 1.0,
            vw: 1.0,
            vh: 1.0,
        }
    }
}

impl Camera {
    pub fn new(vw: f64, vh: f64) -> Self {
        Self {
            cx: 0.5,
            cy: 0.5,
            zoom: 1.0,
            vw,
            vh,
        }
    }

    pub fn sx(&self, x: f64) -> f64 {
        (x - self.cx) * self.zoom + self.vw * 0.5
    }

    pub fn sy(&self, y: f64) -> f64 {
        (y - self.cy) * self.zoom + self.vh * 0.5
    }

    pub fn to_screen(&self, p: (f64, f64)) -> (f64, f64) {
        (self.sx(p.0), self.sy(p.1))
    }

    pub fn to_world(&self, sx: f64, sy: f64) -> (f64, f64) {
        (
            (sx - self.vw * 0.5) / self.zoom + self.cx,
            (sy - self.vh * 0.5) / self.zoom + self.cy,
        )
    }

    pub fn pan_px(&mut self, dx: f64, dy: f64) {
        self.cx -= dx / self.zoom;
        self.cy -= dy / self.zoom;
    }

    /// Zoom by `factor`, keeping the world point under `(sx, sy)` fixed.
    pub fn zoom_at(&mut self, factor: f64, sx: f64, sy: f64) {
        let before = self.to_world(sx, sy);
        self.zoom = (self.zoom * factor).clamp(MIN_ZOOM, MAX_ZOOM);
        let after = self.to_world(sx, sy);
        self.cx += before.0 - after.0;
        self.cy += before.1 - after.1;
    }

    /// World-space rectangle currently visible.
    pub fn view_rect(&self) -> Rect {
        Rect {
            x: self.cx - self.vw * 0.5 / self.zoom,
            y: self.cy - self.vh * 0.5 / self.zoom,
            w: self.vw / self.zoom,
            h: self.vh / self.zoom,
        }
    }

    /// Screen-space rectangle of a world rect.
    pub fn screen_rect(&self, r: &Rect) -> ScreenRect {
        ScreenRect {
            x: self.sx(r.x),
            y: self.sy(r.y),
            w: r.w * self.zoom,
            h: r.h * self.zoom,
        }
    }

    /// Frame `r` in the viewport with `pad` fraction of margin.
    pub fn fit(&mut self, r: &Rect, pad: f64) {
        if r.w <= 0.0 || r.h <= 0.0 {
            return;
        }
        let zx = self.vw / (r.w * (1.0 + pad));
        let zy = self.vh / (r.h * (1.0 + pad));
        self.zoom = zx.min(zy).clamp(MIN_ZOOM, MAX_ZOOM);
        self.cx = r.x + r.w * 0.5;
        self.cy = r.y + r.h * 0.5;
    }

    pub fn set_viewport(&mut self, vw: f64, vh: f64) {
        self.vw = vw.max(1.0);
        self.vh = vh.max(1.0);
    }
}

/// Deepest useful zoom: at this point the whole `f64` world is ~1e6 px wide.
pub const MAX_ZOOM: f64 = 1.0e16;
pub const MIN_ZOOM: f64 = 1.0e-1;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScreenRect {
    pub x: f64,
    pub y: f64,
    pub w: f64,
    pub h: f64,
}

impl ScreenRect {
    pub fn right(&self) -> f64 {
        self.x + self.w
    }
    pub fn bottom(&self) -> f64 {
        self.y + self.h
    }
    pub fn is_empty(&self) -> bool {
        self.w <= 0.0 || self.h <= 0.0
    }
    pub fn area(&self) -> f64 {
        self.w * self.h
    }
    pub fn contains_px(&self, px: f64, py: f64) -> bool {
        px >= self.x && px < self.right() && py >= self.y && py < self.bottom()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zoom_at_keeps_point_fixed() {
        let mut c = Camera::new(1600.0, 1000.0);
        c.zoom = 1000.0;
        c.cx = 0.25;
        c.cy = 0.75;
        let before = c.to_world(300.0, 900.0);
        c.zoom_at(3.5, 300.0, 900.0);
        let after = c.to_world(300.0, 900.0);
        assert!((before.0 - after.0).abs() < 1e-15, "{before:?} {after:?}");
        assert!((before.1 - after.1).abs() < 1e-15);
    }

    #[test]
    fn deep_zoom_roundtrips_sub_pixel_world_coordinates() {
        // A character cell of a deep file is ~1e-10 of the world, and the
        // camera can sit ~1e13x deeper than the whole corpus. The round trip
        // must come back within a thousandth of a pixel.
        let mut c = Camera::new(3840.0, 2160.0);
        c.zoom = 1.0e13;
        let x = 0.7000000000001234;
        let y = 0.2000000000000456;
        let (sx, sy) = c.to_screen((x, y));
        let (wx, wy) = c.to_world(sx, sy);
        let err_px = ((wx - x).abs().max((wy - y).abs()) * c.zoom) as f32;
        assert!(err_px < 1e-3, "round trip error {err_px} px");
    }
}
