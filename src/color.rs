//! Colour constants and the file-type palette.
//!
//! The pipeline writes 8-bit unorm colours. When the render target format is
//! sRGB, values written by the shader are interpreted as *linear* and encoded on
//! store, so every constant goes through [`Space::encode`] once here.

/// Whether the target format applies an sRGB transfer function on store.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Space {
    Srgb,
    Linear,
}

impl Space {
    pub fn of(format: wgpu::TextureFormat) -> Self {
        if format.is_srgb() {
            Space::Srgb
        } else {
            Space::Linear
        }
    }

    /// Pack an sRGB colour for the target. The sRGB transfer function is applied
    /// through a byte table: colours are evaluated once per cell per frame, and
    /// a `powf` there costs more than the rest of the cell's geometry.
    pub fn encode(self, c: [f32; 4]) -> u32 {
        let q = |x: f32| (x.clamp(0.0, 1.0) * 255.0 + 0.5) as usize;
        let (r, g, b, a) = (q(c[0]), q(c[1]), q(c[2]), q(c[3]));
        let lut = &*SRGB_TO_LINEAR;
        let (r, g, b) = match self {
            // The target converts linear -> sRGB, so pre-linearise our literals.
            Space::Srgb => (lut[r] as u32, lut[g] as u32, lut[b] as u32),
            Space::Linear => (r as u32, g as u32, b as u32),
        };
        r | (g << 8) | (b << 16) | ((a as u32) << 24)
    }
}

/// sRGB byte -> linear byte, built once on first use.
static SRGB_TO_LINEAR: std::sync::LazyLock<[u8; 256]> = std::sync::LazyLock::new(|| {
    let mut table = [0u8; 256];
    for (i, entry) in table.iter_mut().enumerate() {
        *entry = (srgb_to_linear(i as f32 / 255.0) * 255.0 + 0.5) as u8;
    }
    table
});

fn srgb_to_linear(x: f32) -> f32 {
    if x <= 0.04045 {
        x / 12.92
    } else {
        ((x + 0.055) / 1.055).powf(2.4)
    }
}

/// Fixed interface colours.
#[derive(Clone, Copy, Debug)]
pub struct Colors {
    pub background: u32,
    /// Same colour as `background`, as a linear clear value for the render pass.
    pub background_clear: wgpu::Color,
    pub dir_fill: u32,
    pub dir_edge: u32,
    pub selection: u32,
    pub caret: u32,
    pub focus_edge: u32,
    pub text: u32,
    pub text_dim: u32,
    pub text_accent: u32,
    pub panel: u32,
    pub panel_edge: u32,
    pub hazard: u32,
}

impl Colors {
    pub fn new(space: Space) -> Self {
        let e = |c: [f32; 4]| space.encode(c);
        let bg = [0.043f32, 0.047, 0.055, 1.0];
        Self {
            background: e(bg),
            // wgpu interprets clear values as linear for sRGB targets.
            background_clear: wgpu::Color {
                r: srgb_to_linear(bg[0]) as f64,
                g: srgb_to_linear(bg[1]) as f64,
                b: srgb_to_linear(bg[2]) as f64,
                a: 1.0,
            },
            dir_fill: e([0.10, 0.11, 0.13, 1.0]),
            dir_edge: e([0.30, 0.34, 0.40, 0.55]),
            selection: e([0.24, 0.50, 0.95, 0.30]),
            caret: e([1.0, 0.86, 0.32, 1.0]),
            focus_edge: e([1.0, 0.86, 0.32, 0.85]),
            text: e([0.86, 0.89, 0.94, 1.0]),
            text_dim: e([0.60, 0.65, 0.72, 1.0]),
            text_accent: e([0.55, 0.80, 1.0, 1.0]),
            panel: e([0.06, 0.07, 0.09, 0.94]),
            panel_edge: e([0.30, 0.34, 0.40, 0.60]),
            hazard: e([0.95, 0.45, 0.35, 1.0]),
        }
    }
}

/// Language palette. Indexed by a hash of the file extension so the same kind of
/// file is always the same colour at every zoom level.
const FILE_PALETTE: [[f32; 3]; 16] = [
    [0.36, 0.62, 0.86], // blue
    [0.44, 0.78, 0.55], // green
    [0.86, 0.62, 0.36], // amber
    [0.72, 0.50, 0.84], // violet
    [0.40, 0.78, 0.78], // teal
    [0.86, 0.48, 0.55], // rose
    [0.62, 0.72, 0.36], // olive
    [0.50, 0.58, 0.86], // indigo
    [0.80, 0.72, 0.44], // sand
    [0.48, 0.66, 0.62], // sage
    [0.78, 0.56, 0.72], // orchid
    [0.56, 0.70, 0.90], // sky
    [0.70, 0.50, 0.40], // rust
    [0.44, 0.60, 0.52], // moss
    [0.66, 0.66, 0.72], // slate
    [0.58, 0.78, 0.70], // mint
];

/// FNV-1a over the extension, so a file's colour is stable across runs.
pub fn hash_ext(ext: &str) -> u32 {
    let mut h: u32 = 0x811c_9dc5;
    for b in ext.as_bytes() {
        h ^= *b as u32;
        h = h.wrapping_mul(0x0100_0193);
    }
    h
}

/// Palette key for a file name: its lowercased extension, or the whole name when
/// there is none (so `Makefile` and `.gitignore` still get a stable colour).
/// Allocation-free: the renderer calls this once per palette lookup.
pub fn ext_hash_of(name: &str) -> u32 {
    let ext = match name.rsplit_once('.') {
        Some((stem, ext)) if !stem.is_empty() && !ext.is_empty() => ext,
        _ => name,
    };
    let mut h: u32 = 0x811c_9dc5;
    for b in ext.as_bytes() {
        h ^= (*b as char).to_ascii_lowercase() as u32;
        h = h.wrapping_mul(0x0100_0193);
    }
    h
}

/// Colour for a text file. `depth_shade` in `[0,1]` darkens deeper nodes so the
/// treemap still reads as a hierarchy when every leaf has a bright hue.
pub fn file_color(ext_hash: u32, depth_shade: f32, alpha: f32, space: Space) -> u32 {
    let base = FILE_PALETTE[(ext_hash % FILE_PALETTE.len() as u32) as usize];
    let k = 0.55 + 0.45 * (1.0 - depth_shade.clamp(0.0, 1.0));
    space.encode([base[0] * k, base[1] * k, base[2] * k, alpha])
}

/// Binary and unreadable files get a flat grey so they read as "not code".
pub fn binary_color(depth_shade: f32, alpha: f32, space: Space) -> u32 {
    let k = 0.34 * (1.0 - 0.5 * depth_shade.clamp(0.0, 1.0));
    space.encode([k, k * 1.02, k * 1.08, alpha])
}

/// Fill for a cell that is showing its source text: near-black, tinted with the
/// language colour so the map keeps its identity while the code stays readable.
pub fn editor_fill(ext_hash: u32, focused: bool, space: Space) -> u32 {
    let base = FILE_PALETTE[(ext_hash % FILE_PALETTE.len() as u32) as usize];
    let k = if focused { 0.16 } else { 0.11 };
    space.encode([
        base[0] * k + 0.02,
        base[1] * k + 0.02,
        base[2] * k + 0.03,
        1.0,
    ])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extension_hash_is_stable_and_case_insensitive_for_names() {
        assert_eq!(hash_ext("rs"), hash_ext("rs"));
        assert_eq!(ext_hash_of("main.rs"), ext_hash_of("other.RS"));
        assert_ne!(ext_hash_of("main.rs"), ext_hash_of("main.cc"));
        // No extension: the whole name keys the colour.
        assert_ne!(ext_hash_of("Makefile"), ext_hash_of("Cargo.toml"));
        assert_eq!(ext_hash_of(".gitignore"), ext_hash_of(".GITIGNORE"));
        assert_eq!(ext_hash_of("a/b/c.rs"), ext_hash_of("z.rs"));
    }

    #[test]
    fn srgb_space_linearises_constants() {
        let dark = Space::Srgb.encode([1.0, 1.0, 1.0, 1.0]);
        assert_eq!(dark & 0xff, 255);
        // Mid grey 0.5 sRGB is ~0.214 linear, i.e. ~55/255.
        let mid = Space::Srgb.encode([0.5, 0.5, 0.5, 1.0]);
        assert_eq!(mid & 0xff, 55);
        assert_eq!(Space::Linear.encode([0.5, 0.5, 0.5, 1.0]) & 0xff, 128);
        // The table must agree with the transfer function it replaces.
        for i in 0..=255u32 {
            let x = i as f32 / 255.0;
            let expected = if x <= 0.04045 {
                x / 12.92
            } else {
                ((x + 0.055) / 1.055).powf(2.4)
            };
            let got = Space::Srgb.encode([x, 0.0, 0.0, 1.0]) & 0xff;
            assert!(
                (got as i32 - (expected * 255.0 + 0.5) as i32).abs() <= 1,
                "i={i}"
            );
        }
    }
}
