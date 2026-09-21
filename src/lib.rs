//! treed — a spatial text editor.
//!
//! The whole corpus is laid out once as a squarified treemap in a normalized
//! `f64` world space (`[0,1]²`). Every renderable item (file rect, directory
//! rect, source line, glyph, HUD element) is transformed from world space to
//! screen space on the CPU in `f64` and uploaded as screen-space quads, so
//! precision never degrades no matter how deep the camera zooms: a single
//! character of a 51M-line corpus spans ~1e-10 of the world, and `f64` still
//! resolves it to a millionth of a pixel.

pub mod app;
pub mod camera;
pub mod color;
pub mod corpus;
pub mod gfx;
pub mod hud;
pub mod layout;
pub mod render;
pub mod text;
