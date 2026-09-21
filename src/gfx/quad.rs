//! Instanced screen-space quad pipeline.

/// One filled (optionally rounded, optionally stroked) rectangle in pixels.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable, Debug)]
pub struct QuadInstance {
    pub rect: [f32; 4],
    pub color: u32,
    pub border_color: u32,
    pub radius_q: u32,
    pub border_q: u32,
}

impl QuadInstance {
    pub fn fill(x: f32, y: f32, w: f32, h: f32, color: u32) -> Self {
        Self {
            rect: [x, y, w, h],
            color,
            border_color: 0,
            radius_q: 0,
            border_q: 0,
        }
    }

    pub fn stroked(rect: [f32; 4], fill: u32, border_color: u32, border: f32) -> Self {
        Self {
            rect,
            color: fill,
            border_color,
            radius_q: (border * 0.5 * 4.0) as u32,
            border_q: (border * 4.0).round() as u32,
        }
    }

    pub fn with_radius(mut self, radius: f32) -> Self {
        self.radius_q = (radius * 4.0).round() as u32;
        self
    }

    pub fn bordered(mut self, color: u32, width: f32) -> Self {
        self.border_color = color;
        self.border_q = (width * 4.0).round() as u32;
        self
    }
}

/// Append a rectangular outline as four thin quads.
///
/// A stroked full-area quad shades one fragment per pixel of the *interior*,
/// and nested treemap outlines cover the same region once per level: with a
/// dozen levels that is tens of millions of shaded pixels per frame. Four edge
/// strips cost only the perimeter, which is three orders of magnitude less.
pub fn push_outline(quads: &mut Vec<QuadInstance>, rect: [f32; 4], color: u32, thickness: f32) {
    let [x, y, w, h] = rect;
    if w <= 0.0 || h <= 0.0 {
        return;
    }
    let t = thickness.max(0.5).min(w * 0.5).min(h * 0.5);
    // A small cell is cheaper as one stroked quad (its interior is only a few
    // fragments); a large one would shade its whole area for a 1 px edge.
    if w * h <= 512.0 {
        quads.push(QuadInstance::stroked([x, y, w, h], 0, color, t));
        return;
    }
    quads.push(QuadInstance::fill(x, y, w, t, color));
    quads.push(QuadInstance::fill(x, y + h - t, w, t, color));
    let side = (h - 2.0 * t).max(0.0);
    if side > 0.0 {
        quads.push(QuadInstance::fill(x, y + t, t, side, color));
        quads.push(QuadInstance::fill(x + w - t, y + t, t, side, color));
    }
}

pub struct QuadPipeline {
    pub pipeline: wgpu::RenderPipeline,
}

impl QuadPipeline {
    pub fn new(
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
        layout: &wgpu::BindGroupLayout,
    ) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("quad"),
            source: wgpu::ShaderSource::Wgsl(include_str!("quad.wgsl").into()),
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("quad"),
            bind_group_layouts: &[Some(layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("quad"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<QuadInstance>() as u64,
                    step_mode: wgpu::VertexStepMode::Instance,
                    attributes: &wgpu::vertex_attr_array![
                        0 => Float32x4,
                        1 => Uint32,
                        2 => Uint32,
                        3 => Uint32,
                        4 => Uint32,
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn outline_covers_the_perimeter_and_leaves_the_interior_empty() {
        let mut quads = Vec::new();
        push_outline(&mut quads, [10.0, 20.0, 100.0, 60.0], 7, 1.0);
        assert_eq!(quads.len(), 4);
        let covers = |px: f32, py: f32| {
            quads.iter().any(|q| {
                let inside = px >= q.rect[0]
                    && px < q.rect[0] + q.rect[2]
                    && py >= q.rect[1]
                    && py < q.rect[1] + q.rect[3];
                // Small cells use the stroked form, whose interior is empty.
                inside && !(q.border_q > 0 && q.color == 0)
            })
        };
        assert!(covers(10.5, 20.5), "top edge");
        assert!(covers(10.5, 79.5), "bottom edge");
        assert!(covers(10.5, 50.0), "left edge");
        assert!(covers(109.5, 50.0), "right edge");
        assert!(!covers(60.0, 50.0), "interior stays empty");
        // A small cell takes the single-stroked-quad path.
        let mut small = Vec::new();
        push_outline(&mut small, [0.0, 0.0, 20.0, 20.0], 7, 1.0);
        assert_eq!(small.len(), 1);
        assert_eq!(small[0].color, 0);
        assert!(small[0].border_q > 0);

        // A degenerate rect must not emit inverted strips.
        let mut tiny = Vec::new();
        push_outline(&mut tiny, [0.0, 0.0, 0.4, 0.4], 7, 2.0);
        assert!(tiny.iter().all(|q| q.rect[2] >= 0.0 && q.rect[3] >= 0.0));
        let mut empty = Vec::new();
        push_outline(&mut empty, [0.0, 0.0, 0.0, 5.0], 7, 1.0);
        assert!(empty.is_empty());
    }

    #[test]
    fn instance_layout_matches_shader_locations() {
        // 4 f32 rect + 3 u32 + 1 u32 = 32 bytes; the WGSL struct must line up.
        assert_eq!(std::mem::size_of::<QuadInstance>(), 32);
    }
}
