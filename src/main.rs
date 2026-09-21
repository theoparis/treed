//! treed — a spatial text editor.
//!
//! ```text
//! treed [ROOT]                     open the spatial editor on ROOT
//! treed --gen LINES ROOT           generate a synthetic corpus, then exit
//! treed --bench [FRAMES] ROOT      headless frame-time benchmark
//! treed --shot DIR ROOT            render PNGs of scripted views into DIR
//! ```
//!
//! The headless modes exist so the tool can be measured and verified without a
//! human at the keyboard: `--shot` writes real frames from the real pipeline.

use std::path::PathBuf;
use std::time::Instant;

use anyhow::{Context, bail};
use treed::app::{App, AppConfig};
use treed::camera::{Camera, MAX_ZOOM, MIN_ZOOM};
use treed::corpus::synth::GenSpec;
use treed::corpus::{Corpus, NodeId};
use treed::gfx::{Gpu, Offscreen};
use treed::hud::{Hud, HudData};
use treed::layout::{Rect, layout_tree};
use treed::render::{EditorView, Renderer, Scene};
use treed::text::EditBuffer;

const DEFAULT_SIZE: (u32, u32) = (2560, 1440);
const WORLD: Rect = Rect::new(0.0, 0.0, 1.0, 1.0);

#[derive(Debug)]
struct Args {
    root: PathBuf,
    gen_lines: Option<u64>,
    gen_files: usize,
    gen_dirs: usize,
    seed: u64,
    bench_frames: Option<u32>,
    shot_dir: Option<PathBuf>,
    views: Vec<String>,
    edit: Option<String>,
    size: (u32, u32),
    mapped_mb: usize,
    ui_scale: f32,
    window_frames: Option<u32>,
    drag_probe: Option<[f64; 4]>,
}

impl Default for Args {
    fn default() -> Self {
        Self {
            root: std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")),
            gen_lines: None,
            gen_files: 40_000,
            gen_dirs: 6_000,
            seed: 0x5EED_1234_ABCD_0001,
            bench_frames: None,
            shot_dir: None,
            views: Vec::new(),
            edit: None,
            size: DEFAULT_SIZE,
            mapped_mb: 512,
            ui_scale: 1.0,
            window_frames: None,
            drag_probe: None,
        }
    }
}

fn usage() -> &'static str {
    "\
treed — spatial text editor

USAGE:
  treed [OPTIONS] [ROOT]

MODES:
  (default)           open the interactive spatial editor
  --gen LINES         generate a synthetic corpus of LINES source lines into ROOT, then exit
  --bench [FRAMES]    headless benchmark: render FRAMES scripted frames (default 600) and report timings
  --shot DIR          render PNG screenshots of the requested views into DIR

OPTIONS:
  --files N           file count for --gen (default 40000)
  --dirs N            directory count for --gen (default 6000)
  --seed S            generator seed (default 0x5EED1234ABCD0001)
  --views LIST        ';' separated views for --shot:
                        root                     fit the whole map
                        x,y,zoom                 explicit world centre and zoom
                        file:IDX[,BAND]          centre file IDX (into files list),
                                                 optionally at BAND pixels per source line
                        top:N[,BAND]             same, for the Nth largest file by size
                        path:REL[,BAND]          same, selected by path relative to ROOT
  --edit REL          open REL in the editor (shows caret + selection) for --shot/--bench
  --size WxH          render target size for headless modes (default 2560x1440)
  --mapped MB         text cache cap in MiB (default 512)
  --window-frames N   render N frames in the real window, print a summary, then exit
  --drag-probe SPEC   x,y,dx,dy: press at x,y, drag by dx,dy, report, exit
  --ui-scale S        target pixels per logical pixel for headless modes (default 1.0;
                      2.0 reproduces what a Retina window shows)
  -h, --help          show this help
"
}

fn parse(mut argv: Vec<String>) -> anyhow::Result<Option<Args>> {
    let mut args = Args::default();
    let mut positional: Vec<String> = Vec::new();
    while let Some(arg) = argv.first().cloned() {
        argv.remove(0);
        let mut next = |name: &str| -> anyhow::Result<String> {
            if argv.is_empty() {
                bail!("{name} needs a value");
            }
            Ok(argv.remove(0))
        };
        match arg.as_str() {
            "-h" | "--help" => return Ok(None),
            "--gen" => args.gen_lines = Some(next("--gen")?.parse()?),
            "--bench" => {
                let n = if argv
                    .first()
                    .is_some_and(|a| a.chars().all(|c| c.is_ascii_digit()))
                {
                    argv.remove(0).parse().unwrap_or(600)
                } else {
                    600
                };
                args.bench_frames = Some(n);
            }
            "--shot" => args.shot_dir = Some(PathBuf::from(next("--shot")?)),
            "--views" => {
                args.views = next("--views")?
                    .split(';')
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
                    .collect()
            }
            "--edit" => args.edit = Some(next("--edit")?),
            "--files" => args.gen_files = next("--files")?.parse()?,
            "--dirs" => args.gen_dirs = next("--dirs")?.parse()?,
            "--seed" => args.seed = next("--seed")?.parse()?,
            "--size" => {
                let v = next("--size")?;
                let (w, h) = v
                    .split_once(['x', 'X'])
                    .with_context(|| format!("--size wants WxH, got {v}"))?;
                args.size = (w.parse()?, h.parse()?);
            }
            "--mapped" => args.mapped_mb = next("--mapped")?.parse()?,
            "--ui-scale" => args.ui_scale = next("--ui-scale")?.parse()?,
            "--window-frames" => args.window_frames = Some(next("--window-frames")?.parse()?),
            "--drag-probe" => {
                let v = next("--drag-probe")?;
                let parts: Vec<f64> = v
                    .split(',')
                    .map(|p| p.trim().parse().unwrap_or(0.0))
                    .collect();
                if parts.len() != 4 {
                    bail!("--drag-probe wants x,y,dx,dy");
                }
                args.drag_probe = Some([parts[0], parts[1], parts[2], parts[3]]);
            }
            other if other.starts_with("--") => bail!("unknown option {other}"),
            other => positional.push(other.to_string()),
        }
    }
    if let Some(p) = positional.first() {
        args.root = PathBuf::from(p);
    }
    Ok(Some(args))
}

fn main() -> anyhow::Result<()> {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("warn")).init();
    let args = match parse(std::env::args().skip(1).collect())? {
        Some(a) => a,
        None => {
            print!("{}", usage());
            return Ok(());
        }
    };
    let root = args.root.canonicalize().unwrap_or(args.root.clone());

    if let Some(lines) = args.gen_lines {
        let spec = GenSpec {
            root: root.clone(),
            target_lines: lines,
            files: args.gen_files,
            dirs: args.gen_dirs,
            seed: args.seed,
        };
        eprintln!(
            "generating {} lines into {} ({} files, {} dirs)…",
            lines,
            root.display(),
            args.gen_files,
            args.gen_dirs
        );
        let stats = treed::corpus::synth::generate(&spec)?;
        println!(
            "generated {} files, {} dirs, {} lines, {} in {:.0} ms",
            stats.files,
            stats.dirs,
            stats.lines,
            treed::hud::fmt_bytes(stats.bytes),
            stats.ms
        );
        return Ok(());
    }

    let corpus = scan_corpus(&root)?;
    let (rects, layout_ms) = layout(&corpus);

    if let Some(frames) = args.bench_frames {
        return bench(&corpus, &rects, layout_ms, &args, frames);
    }
    if let Some(dir) = args.shot_dir.clone() {
        return shots(&corpus, &rects, layout_ms, &args, &dir);
    }

    let app = App::new(
        corpus,
        rects,
        layout_ms,
        AppConfig {
            root_path: root,
            exit_after: args.window_frames,
            drag_probe: args.drag_probe,
        },
    );
    app.run()
}

fn scan_corpus(root: &std::path::Path) -> anyhow::Result<Corpus> {
    let t0 = Instant::now();
    let corpus = treed::corpus::index::scan(root, &Default::default())?;
    eprintln!(
        "scanned {} files + {} dirs · {} lines · {} in {:.0} ms",
        corpus.files.len(),
        corpus.dir_count,
        corpus.total_lines,
        treed::hud::fmt_bytes(corpus.total_bytes),
        t0.elapsed().as_secs_f64() * 1000.0
    );
    Ok(corpus)
}

fn layout(corpus: &Corpus) -> (Vec<Rect>, f32) {
    let t0 = Instant::now();
    let rects = layout_tree(corpus, WORLD, Default::default());
    let ms = t0.elapsed().as_secs_f64() as f32 * 1000.0;
    eprintln!("laid out {} nodes in {ms:.0} ms", corpus.len());
    (rects, ms)
}

// ---------------------------------------------------------------- benchmark

struct Frame {
    /// Wall time for the whole frame, including waiting for the GPU.
    ms: f32,
    /// CPU time from the start of the scene build to the end of submission.
    cpu_us: f32,
    /// Time spent blocked in `poll` waiting for the GPU to finish.
    sync_us: f32,
    build_us: f32,
    upload_us: f32,
    quads: u32,
    glyphs: u32,
    text_cells: u32,
    walk_us: f32,
    labels_us: f32,
}

/// A scripted camera path that exercises every zoom level: the whole map (every
/// instance visible), a continuous zoom into a file, text-scale panning, a
/// mid-level view, and the way back out.
fn bench_camera(phase: usize, t: f32, target: &Rect, deep_zoom: f64, cam: &mut Camera) {
    let root_fit = (0.5, 0.5, (cam.vw.min(cam.vh) * 0.96).max(1.0));
    let (tx, ty) = target.center();
    match phase {
        0 => {
            cam.cx = root_fit.0;
            cam.cy = root_fit.1;
            cam.zoom = root_fit.2;
        }
        1 => {
            let z = lerp_log(root_fit.2, deep_zoom, t);
            cam.zoom = z;
            cam.cx = lerp(root_fit.0, tx, t);
            cam.cy = lerp(root_fit.1, ty, t);
        }
        2 => {
            cam.zoom = deep_zoom;
            cam.cx = tx + (t as f64 - 0.5) * target.w * 0.15;
            cam.cy = ty + (t as f64 - 0.5) * target.h * 6.0;
        }
        3 => {
            let z = lerp_log(deep_zoom, (deep_zoom / 1.0e3).max(root_fit.2), t);
            cam.zoom = z;
        }
        _ => {
            let z = lerp_log(cam.zoom.max(root_fit.2), root_fit.2, t);
            cam.zoom = z;
            cam.cx = lerp(cam.cx, root_fit.0, t);
            cam.cy = lerp(cam.cy, root_fit.1, t);
        }
    }
}

fn lerp(a: f64, b: f64, t: f32) -> f64 {
    a + (b - a) * t as f64
}

fn lerp_log(a: f64, b: f64, t: f32) -> f64 {
    (a.ln() + (b.ln() - a.ln()) * t as f64).exp()
}

fn bench(
    corpus: &Corpus,
    rects: &[Rect],
    layout_ms: f32,
    args: &Args,
    frames: u32,
) -> anyhow::Result<()> {
    let gpu = Gpu::headless()?;
    let (w, h) = args.size;
    let target = Offscreen::new(&gpu.device, w, h);
    let mut renderer = Renderer::new(&gpu.device, &gpu.queue, Offscreen::FORMAT, args.ui_scale)?;
    let mut texts = treed::corpus::lines::TextCache::new(args.mapped_mb << 20);
    let mut hud = Hud::new();
    let mut rss = treed::hud::RssProbe::new();

    // The biggest text file is the deepest target of the zoom script.
    let deepest = corpus
        .files
        .iter()
        .copied()
        .filter(|&f| corpus.is_text(f))
        .max_by_key(|&f| corpus.bytes(f))
        .context("corpus has no text files")?;
    let target_rect = rects[deepest as usize];
    let deep_zoom = 16.0 * corpus.lines(deepest).max(1) as f64 / target_rect.h;

    let mut editor: Option<EditBuffer> = None;
    let mut editor_node: Option<NodeId> = None;
    if let Some(rel) = &args.edit {
        if let Some(node) = corpus.find(rel) {
            let mut buf = EditBuffer::open(&corpus.abs_path_of(node))?;
            let line = (buf.line_count() / 3).max(1);
            buf.set_caret_line_col(line, 4);
            buf.select_to(treed::text::Caret {
                line: line + 2,
                col: 12,
            });
            editor = Some(buf);
            editor_node = Some(node);
        }
    }

    let phases = 5usize;
    let per_phase = (frames as usize / phases).max(1);
    // Two passes over the identical path: the first pays for mapping files and
    // faulting in the page cache, the second is the steady state a running
    // viewer actually sees.
    let mut passes: Vec<(Vec<Frame>, Vec<(usize, f32)>)> = Vec::new();
    let mut cam = Camera::new(w as f64, h as f64);
    for _pass in 0..2 {
        let mut log: Vec<Frame> = Vec::with_capacity(frames as usize);
        let mut phase_log: Vec<(usize, f32)> = Vec::with_capacity(frames as usize);
        for i in 0..frames as usize {
            let phase = (i / per_phase).min(phases - 1);
            let t = ((i % per_phase) as f32 + 1.0) / per_phase as f32;
            bench_camera(phase, t, &target_rect, deep_zoom, &mut cam);

            let t_frame = Instant::now();
            let editor_view = editor
                .as_ref()
                .zip(editor_node)
                .map(|(buf, node)| EditorView {
                    node,
                    buffer: buf,
                    caret_visible: i % 40 < 24,
                });
            renderer.build(
                &gpu.queue,
                &mut Scene {
                    corpus,
                    rects,
                    camera: cam,
                    texts: &mut texts,
                    focus: editor_node,
                    hover: None,
                    editor: editor_view,
                },
            );
            let stats = renderer.stats;
            hud.clear();
            treed::hud::build_hud(
                &mut hud,
                &HudData {
                    root: &corpus.root_path.to_string_lossy(),
                    files: corpus.files.len() as u64,
                    dirs: corpus.dir_count,
                    lines: corpus.total_lines,
                    bytes: corpus.total_bytes,
                    scan_ms: corpus.scan_ms as f32,
                    layout_ms,
                    fps: 0.0,
                    frame_ms: 0.0,
                    zoom: cam.zoom,
                    quads: stats.tree_quads,
                    glyphs: stats.glyphs,
                    text_cells: stats.text_cells,
                    labels: stats.labels,
                    mapped_mb: texts.cached_bytes() as f32 / 1e6,
                    rss_mb: rss.mb(),
                    adapter: &gpu.info,
                    font: renderer.font_name(),
                    mode: "bench",
                    pixels_per_line: None,
                    focus: None,
                    caret: None,
                    toast: None,
                },
                &renderer.colors,
            );
            renderer.add_hud(&hud);
            renderer.upload(&gpu.device, &gpu.queue);
            let upload_us = renderer.stats.upload_us;

            let mut encoder = gpu
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("bench"),
                });
            {
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("bench"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &target.view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(renderer.colors.background_clear),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    ..Default::default()
                });
                renderer.draw(&mut pass);
            }
            gpu.queue.submit(Some(encoder.finish()));
            let cpu_us = t_frame.elapsed().as_secs_f32() * 1e6;
            // Force the GPU to finish so the measurement includes real GPU work.
            gpu.device.poll(wgpu::PollType::wait_indefinitely())?;
            let ms = t_frame.elapsed().as_secs_f32() * 1000.0;
            log.push(Frame {
                ms,
                cpu_us,
                sync_us: ms * 1000.0 - cpu_us,
                build_us: stats.build_us,
                upload_us,
                quads: stats.tree_quads,
                glyphs: stats.glyphs,
                text_cells: stats.text_cells,
                walk_us: stats.walk_us,
                labels_us: stats.labels_us,
            });
            phase_log.push((phase, ms));
        }
        passes.push((log, phase_log));
    }
    println!("\ntreed benchmark");
    println!(
        "  corpus      {} files | {} dirs | {} lines | {}",
        treed::hud::fmt_count(corpus.files.len() as u64),
        treed::hud::fmt_count(corpus.dir_count),
        treed::hud::fmt_count(corpus.total_lines),
        treed::hud::fmt_bytes(corpus.total_bytes)
    );
    println!(
        "  index       scan {} | layout {:.0} ms",
        treed::hud::fmt_ms(corpus.scan_ms as f32),
        layout_ms
    );
    println!(
        "  target      {}x{} | {} | font {}",
        w,
        h,
        gpu.info,
        renderer.font_name()
    );
    let phase_names = [
        "root view",
        "zoom in",
        "pan at text scale",
        "mid level",
        "zoom out",
    ];
    for (pass, (log, phase_log)) in passes.iter().enumerate() {
        let cold = pass == 0;
        let mut times: Vec<f32> = log.iter().map(|f| f.ms).collect();
        times.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let pct = |q: f32| times[((times.len() as f32 - 1.0) * q) as usize];
        let mean = times.iter().sum::<f32>() / times.len() as f32;
        let mut builds: Vec<f32> = log.iter().map(|f| f.build_us).collect();
        builds.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let mut cpus: Vec<f32> = log.iter().map(|f| f.cpu_us).collect();
        cpus.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let mut syncs: Vec<f32> = log.iter().map(|f| f.sync_us).collect();
        syncs.sort_by(|a, b| a.partial_cmp(b).unwrap());
        println!(
            "\n  {:<16} frame ms mean {mean:.2} | p50 {:.2} | p95 {:.2} | p99 {:.2} | max {:.2}",
            if cold { "COLD pass" } else { "WARM pass" },
            pct(0.50),
            pct(0.95),
            pct(0.99),
            pct(1.0)
        );
        println!(
            "  {:<16} budget {:.0}% of the 8.33 ms frame at 120 Hz (p99, mean implies {:.0} fps)",
            "",
            pct(0.99) / 8.333 * 100.0,
            if mean > 0.0 { 1000.0 / mean } else { 0.0 }
        );
        println!(
            "  {:<16} build p50 {:.0} us | p99 {:.0} us | submit p50 {:.0}/{:.0} us | gpu wait p50 {:.0}/{:.0} us",
            "",
            builds[builds.len() / 2],
            builds[(builds.len() as f32 * 0.99) as usize],
            cpus[cpus.len() / 2],
            cpus[(cpus.len() as f32 * 0.99) as usize],
            syncs[syncs.len() / 2],
            syncs[(syncs.len() as f32 * 0.99) as usize],
        );
        let peak = |f: fn(&Frame) -> u32| log.iter().map(f).max().unwrap_or(0);
        let peakf = |f: fn(&Frame) -> f32| log.iter().map(f).fold(0.0f32, f32::max);
        println!(
            "  {:<16} slowest frame: walk {:.1} ms | labels {:.1} ms | build {:.1} ms | upload {:.1} ms",
            "",
            peakf(|f| f.walk_us) / 1000.0,
            peakf(|f| f.labels_us) / 1000.0,
            peakf(|f| f.build_us) / 1000.0,
            peakf(|f| f.upload_us) / 1000.0,
        );
        println!(
            "  {:<16} peak quads {} | glyphs {} | text cells {}",
            "",
            treed::hud::fmt_count(peak(|f| f.quads) as u64),
            treed::hud::fmt_count(peak(|f| f.glyphs) as u64),
            peak(|f| f.text_cells),
        );
        for (i, name) in phase_names.iter().enumerate() {
            let mut v: Vec<f32> = phase_log
                .iter()
                .filter(|(p, _)| *p == i)
                .map(|(_, ms)| *ms)
                .collect();
            if v.is_empty() {
                continue;
            }
            v.sort_by(|a, b| a.partial_cmp(b).unwrap());
            println!(
                "  {:<16} {name:<19} mean {:.2} ms | p99 {:.2} ms | max {:.2} ms",
                "",
                v.iter().sum::<f32>() / v.len() as f32,
                v[((v.len() as f32 - 1.0) * 0.99) as usize],
                v[v.len() - 1]
            );
        }
    }
    println!(
        "\n  text cache   {:.0} MB mapped for {} files",
        texts.cached_bytes() as f32 / 1e6,
        texts.cached_files()
    );
    // RSS is sampled every 1.5 s by a helper thread; spin briefly for a value.
    std::thread::sleep(std::time::Duration::from_millis(1700));
    match rss.mb() {
        Some(mb) => println!("  memory       {mb:.0} MB resident"),
        None => println!("  memory       unavailable"),
    }
    Ok(())
}

// ------------------------------------------------------------------ screenshots

struct ViewSpec {
    cx: f64,
    cy: f64,
    zoom: f64,
    label: String,
}

fn resolve_views(corpus: &Corpus, rects: &[Rect], args: &Args) -> Vec<ViewSpec> {
    let size = args.size;
    let mut specs = Vec::new();
    let mut given = args.views.clone();
    if given.is_empty() {
        given.push("root".to_string());
        if let Some(rel) = &args.edit {
            given.push(format!("path:{rel},16"));
        } else if let Some(&big) = corpus
            .files
            .iter()
            .filter(|&&f| corpus.is_text(f))
            .max_by_key(|&&f| corpus.bytes(f))
        {
            given.push(format!("file:{big},16"));
        }
    }
    for spec in given {
        let (kind, rest) = match spec.split_once(':') {
            Some((k, r)) => (k, r),
            None => (spec.as_str(), ""),
        };
        let parsed = match kind {
            "root" => Some((0.5, 0.5, size.0.min(size.1) as f64 * 0.96)),
            "file" | "path" | "top" => {
                let (key, band) = match rest.split_once(',') {
                    Some((k, b)) => (k, b.trim().parse::<f64>().ok()),
                    None => (rest, None),
                };
                let node = match kind {
                    "file" => key
                        .parse::<usize>()
                        .ok()
                        .and_then(|i| corpus.files.get(i).copied()),
                    "top" => {
                        let rank = key.trim().parse::<usize>().unwrap_or(0);
                        let mut files: Vec<NodeId> = corpus.files.clone();
                        files.sort_by_key(|&f| std::cmp::Reverse(corpus.bytes(f)));
                        files.get(rank).copied()
                    }
                    _ => corpus.find(key.trim()),
                };
                node.map(|n| {
                    let r = rects[n as usize];
                    let (cx, cy) = r.center();
                    let zoom = match band {
                        Some(b) => {
                            (b * corpus.lines(n).max(1) as f64 / r.h).clamp(MIN_ZOOM, MAX_ZOOM)
                        }
                        None => (size.0 as f64 / r.w).min(size.1 as f64 / r.h) * 0.96,
                    };
                    (cx, cy, zoom)
                })
            }
            _ => {
                let parts: Vec<&str> = spec.split(',').map(str::trim).collect();
                if parts.len() == 3 {
                    match (
                        parts[0].parse::<f64>(),
                        parts[1].parse::<f64>(),
                        parts[2].parse::<f64>(),
                    ) {
                        (Ok(x), Ok(y), Ok(z)) => Some((x, y, z)),
                        _ => None,
                    }
                } else {
                    None
                }
            }
        };
        match parsed {
            Some((cx, cy, zoom)) => specs.push(ViewSpec {
                cx,
                cy,
                zoom,
                label: spec.clone(),
            }),
            None => eprintln!("warning: cannot parse view {spec:?}"),
        }
    }
    specs
}

fn shots(
    corpus: &Corpus,
    rects: &[Rect],
    layout_ms: f32,
    args: &Args,
    dir: &std::path::Path,
) -> anyhow::Result<()> {
    std::fs::create_dir_all(dir)?;
    let gpu = Gpu::headless()?;
    let (w, h) = args.size;
    let target = Offscreen::new(&gpu.device, w, h);
    let mut renderer = Renderer::new(&gpu.device, &gpu.queue, Offscreen::FORMAT, args.ui_scale)?;
    let mut texts = treed::corpus::lines::TextCache::new(args.mapped_mb << 20);
    let mut hud = Hud::new();
    let mut rss = treed::hud::RssProbe::new();

    let mut editor = None;
    let mut editor_node = None;
    if let Some(rel) = &args.edit {
        let node = corpus
            .find(rel)
            .with_context(|| format!("--edit path not found in corpus: {rel}"))?;
        let mut buf = EditBuffer::open(&corpus.abs_path_of(node))?;
        let line = (buf.line_count() / 5).max(1);
        buf.set_caret_line_col(line, 6);
        buf.select_to(treed::text::Caret {
            line: line + 1,
            col: 14,
        });
        editor = Some(buf);
        editor_node = Some(node);
    }

    let specs = resolve_views(corpus, rects, args);
    for (i, spec) in specs.iter().enumerate() {
        let cam = Camera {
            cx: spec.cx,
            cy: spec.cy,
            zoom: spec.zoom,
            vw: w as f64,
            vh: h as f64,
        };
        // Frame 0 warms the caches; frame 1 places the caret on the line the
        // camera is looking at (the same way a click would); frame 2 is saved,
        // so the screenshot shows the editor chrome where a user would see it.
        for frame in 0..3 {
            if frame == 1 {
                if let (Some(buf), Some(geom)) = (editor.as_mut(), renderer.text_geom()) {
                    let lines = buf.line_count();
                    if lines > 0 {
                        let line = (geom.line_at(cam.vh as f32 * 0.5).floor().max(0.0) as usize)
                            .min(lines - 1);
                        buf.set_caret_line_col(line, 4);
                        buf.select_to(treed::text::Caret {
                            line: (line + 2).min(lines - 1),
                            col: 26,
                        });
                    }
                }
            }
            let editor_view = editor
                .as_ref()
                .zip(editor_node)
                .map(|(buf, node)| EditorView {
                    node,
                    buffer: buf,
                    caret_visible: true,
                });
            renderer.build(
                &gpu.queue,
                &mut Scene {
                    corpus,
                    rects,
                    camera: cam,
                    texts: &mut texts,
                    focus: editor_node,
                    hover: None,
                    editor: editor_view,
                },
            );
            let stats = renderer.stats;
            hud.clear();
            treed::hud::build_hud(
                &mut hud,
                &HudData {
                    root: &corpus.root_path.to_string_lossy(),
                    files: corpus.files.len() as u64,
                    dirs: corpus.dir_count,
                    lines: corpus.total_lines,
                    bytes: corpus.total_bytes,
                    scan_ms: corpus.scan_ms as f32,
                    layout_ms,
                    fps: 120.0,
                    frame_ms: 8.33,
                    zoom: cam.zoom,
                    quads: stats.tree_quads,
                    glyphs: stats.glyphs,
                    text_cells: stats.text_cells,
                    labels: stats.labels,
                    mapped_mb: texts.cached_bytes() as f32 / 1e6,
                    rss_mb: rss.mb(),
                    adapter: &gpu.info,
                    font: renderer.font_name(),
                    mode: match (
                        editor_node.is_some(),
                        renderer
                            .text_geom()
                            .map(|g| g.is_editable())
                            .unwrap_or(false),
                    ) {
                        (true, true) => "EDIT",
                        (true, false) => "code overview · zoom to edit",
                        (false, _) => "browse",
                    },
                    pixels_per_line: renderer.text_geom().map(|g| g.band_px),
                    focus: editor_node.map(|n| corpus.path_of(n)),
                    caret: editor.as_ref().map(|b| {
                        let c = b.caret();
                        (c.line, c.col, b.is_dirty())
                    }),
                    toast: None,
                },
                &renderer.colors,
            );
            renderer.add_hud(&hud);
            renderer.upload(&gpu.device, &gpu.queue);
            let mut encoder = gpu
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("shot"),
                });
            {
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("shot"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &target.view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(renderer.colors.background_clear),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    ..Default::default()
                });
                renderer.draw(&mut pass);
            }
            gpu.queue.submit(Some(encoder.finish()));
            if frame == 2 {
                let rgba = target.read_rgba(&gpu.device, &gpu.queue)?;
                let name = format!("{:02}-{}.png", i, spec.label.replace(['/', ':', ','], "_"));
                let path = dir.join(name);
                let buf =
                    image::RgbaImage::from_raw(w, h, rgba).context("readback size mismatch")?;
                buf.save(&path)?;
                println!(
                    "wrote {} (zoom {:.3e}, {} quads, {} glyphs, {} text cells)",
                    path.display(),
                    spec.zoom,
                    renderer.stats.tree_quads,
                    renderer.stats.glyphs,
                    renderer.stats.text_cells
                );
            }
        }
    }
    Ok(())
}
