//! Synthetic corpus generator (`synth` — `gen` is a reserved keyword), used to measure the tool at Chromium scale
//! without checking out Chromium.

use std::cell::RefCell;
use std::fs::File;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use rayon::prelude::*;

use crate::corpus::index::count_lines;

#[derive(Clone, Debug)]
pub struct GenSpec {
    pub root: PathBuf,
    /// Total number of source lines to write (plus or minus a few percent).
    pub target_lines: u64,
    pub files: usize,
    pub dirs: usize,
    pub seed: u64,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct GenStats {
    pub files: usize,
    pub dirs: usize,
    pub bytes: u64,
    pub lines: u64,
    pub ms: f64,
}

impl GenSpec {
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self {
            root: root.into(),
            target_lines: 51_000_000,
            files: 40_000,
            dirs: 6_000,
            seed: 0x5EED_1234_ABCD_0001,
        }
    }
}

/// Content is handed to the kernel once the buffer passes this size, so a
/// 100k-line file costs one `write_all` per megabyte rather than per line.
const FLUSH: usize = 1 << 20;

/// Deepest synthetic directory. Real trees do not nest much past this and the
/// generator should not produce paths the filesystem rejects.
const MAX_DEPTH: u32 = 12;

/// Spread of the log-normal file-size distribution. Large enough that a
/// 40k-file corpus gets a real tail (files ~100x the median), small enough that
/// the median file is still plausible source.
const SIGMA: f64 = 1.3;

/// A giant file is this many times the average file, before the target cap.
const GIANT_FACTOR: u64 = 120;

const WORDS: &[&str] = &[
    "value", "index", "buffer", "node", "count", "render", "camera", "layout", "text", "input",
    "window", "frame", "queue", "cache", "slice", "offset", "token", "glyph", "shader", "vertex",
    "pipeline", "surface", "device", "sample", "target", "source", "range", "limit", "width",
    "height", "color", "depth", "order", "state", "event", "timer", "clock", "path", "name",
    "root",
];

const DIR_WORDS: &[&str] = &[
    "src",
    "base",
    "core",
    "ui",
    "net",
    "gpu",
    "test",
    "core",
    "content",
    "media",
    "platform",
    "tools",
    "third_party",
    "services",
    "components",
];

const EXTENSIONS: &[&str] = &["rs", "c", "cc", "h", "py", "js", "ts", "go", "java"];

/// Deterministic xorshift64*. The generator must reproduce byte for byte for a
/// given seed, so randomness may not depend on scheduling (or on a hash seed
/// the platform picks at startup).
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        // Zero is a fixed point of xorshift.
        Self(seed | 1)
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    /// Uniform in `0..n` (`n > 0`). The modulo bias is invisible at these sizes
    /// and buys a branch-free, allocation-free draw.
    fn below(&mut self, n: u64) -> u64 {
        self.next_u64() % n
    }

    /// Uniform in `[0, 1)`.
    fn unit(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }

    /// Uniform in `(0, 1)`, safe to take a logarithm of.
    fn unit_open(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }
}

thread_local! {
    /// Reused per worker thread: generation writes tens of thousands of files
    /// and allocates one content buffer per thread, never one per file or line.
    static GEN_BUF: RefCell<Vec<u8>> = RefCell::new(Vec::with_capacity(FLUSH + 4096));
}

/// Create a source-tree-shaped corpus under `spec.root`.
///
/// Requirements:
/// * `dirs` nested directories, realistic depth distribution (most directories
///   near the top, a long tail of deep ones).
/// * `files` files whose line counts sum to `spec.target_lines` (±2%), drawn
///   from a log-normal-ish distribution so there is a realistic spread of file
///   sizes, including a handful of very large (100k+ line) files.
/// * Content is ASCII source-like text: identifiers, punctuation, indentation,
///   occasional very long lines. Deterministic for a given `seed`.
/// * No trailing-newline surprises: every line ends with `\n`.
/// * Writes must be parallel (rayon) and must stream through a reusable buffer;
///   the generator itself must not allocate per line.
/// * `GenStats.lines` must be the exact number of `\n` bytes written.
pub fn generate(spec: &GenSpec) -> anyhow::Result<GenStats> {
    let started = Instant::now();
    reset_dir(&spec.root)?;

    // The whole plan is drawn up front, on one thread, from one seed: the shape
    // of the corpus and every file's line count are decided before any write
    // starts, so nothing depends on how rayon schedules the work.
    let mut rng = Rng::new(spec.seed);
    let dirs = plan_dirs(spec, &mut rng);
    let line_plan = plan_lines(spec.files, spec.target_lines, &mut rng);
    let mut jobs = plan_files(spec, &dirs, &line_plan, &mut rng);
    // Largest first: the long writes start immediately and rayon steals the
    // short ones, instead of one worker grinding through a giant file last.
    jobs.sort_by(|a, b| b.lines.cmp(&a.lines));

    for dir in &dirs {
        std::fs::create_dir_all(dir)?;
    }

    let written: Vec<(u64, u64)> = jobs
        .par_iter()
        .map(|job| write_source(&job.path, job.lines, job.seed))
        .collect::<io::Result<Vec<_>>>()?;

    let mut stats = GenStats {
        files: jobs.len(),
        dirs: dirs.len(),
        ..GenStats::default()
    };
    for (bytes, lines) in written {
        stats.bytes += bytes;
        stats.lines += lines;
    }
    stats.ms = started.elapsed().as_secs_f64() * 1000.0;
    Ok(stats)
}

/// Delete `root` recursively if it exists, then create it.
pub fn reset_dir(root: &std::path::Path) -> anyhow::Result<()> {
    if root.exists() {
        std::fs::remove_dir_all(root)?;
    }
    std::fs::create_dir_all(root)?;
    Ok(())
}

/// One file still to write.
struct FileJob {
    path: PathBuf,
    lines: u64,
    /// Per-file content seed, derived from the spec seed and the file index so
    /// two files never share a stream and the whole run stays reproducible.
    seed: u64,
}

/// Paths of the directories to create, shallowest first; `[0]` is the root.
/// `spec.dirs` counts the root, so `GenStats.dirs` equals a scan's `dir_count`.
///
/// Depth is drawn geometrically (each level half as likely as the one above),
/// which puts most directories near the top and leaves a long tail of deep
/// ones, capped at [`MAX_DEPTH`]. A draw deeper than the tree currently reaches
/// falls back to the deepest level that exists, so the tree is always valid.
fn plan_dirs(spec: &GenSpec, rng: &mut Rng) -> Vec<PathBuf> {
    let total = spec.dirs.max(1);
    // Directory indices bucketed by depth; a new child attaches to a directory
    // one level above the depth it drew.
    let mut by_depth: Vec<Vec<usize>> = vec![Vec::new(); MAX_DEPTH as usize + 1];
    let mut dirs = Vec::with_capacity(total);
    dirs.push(spec.root.clone());
    by_depth[0].push(0);

    for index in 1..total {
        let want = 1 + rng.next_u64().trailing_zeros().min(MAX_DEPTH - 1);
        let mut depth = want as usize;
        while depth > 1 && by_depth[depth - 1].is_empty() {
            depth -= 1; // deeper than the tree goes so far
        }
        let level = &by_depth[depth - 1];
        let parent = level[rng.below(level.len() as u64) as usize];
        // A word plus a global index: unique among siblings, and stable.
        let name = format!("{}{}", DIR_WORDS[index % DIR_WORDS.len()], index);
        by_depth[depth].push(dirs.len());
        dirs.push(dirs[parent].join(&name));
    }
    dirs
}

/// Lines for every file: a handful of giants plus a log-normal spread over the
/// rest, scaled so the total lands within a couple of percent of `target`.
///
/// Giants only reach their 100k+ line size when the target supports it: a
/// five-thousand-line corpus gets a proportionally large file instead of an
/// impossible one.
fn plan_lines(files: usize, target: u64, rng: &mut Rng) -> Vec<u64> {
    let mut plan = vec![0u64; files];
    if files == 0 {
        return plan;
    }
    let average = (target / files as u64).max(1);
    let giants = (files / 10_000).max(1).min((files / 4).max(1));
    let followers = files - giants;
    // Giants normally take a quarter of the corpus between them; with no
    // followers to absorb the rest they have to be the whole corpus.
    let giant_cap = if followers == 0 { target } else { target / 4 };
    let giant_lines = (average * GIANT_FACTOR)
        .min(giant_cap / giants as u64)
        .max(1);
    let remaining = target.saturating_sub(giant_lines * giants as u64);

    // Draw the spread first, then scale it onto what the giants left behind.
    // The weights are all strictly positive, so the sum is too.
    let weights: Vec<f64> = (0..followers).map(|_| lognormal(rng)).collect();
    let sum: f64 = weights.iter().sum();
    for (slot, weight) in weights.iter().enumerate() {
        // At least one line each, so the corpus contains no empty files.
        plan[giants + slot] = ((weight / sum) * remaining as f64).round().max(1.0) as u64;
    }
    plan[..giants].fill(giant_lines);
    plan
}

/// Log-normal-ish weight with mean 1: a long tail of large files, never zero.
fn lognormal(rng: &mut Rng) -> f64 {
    // Box-Muller from two uniforms; `unit_open` keeps `ln` away from -inf.
    let u1 = rng.unit_open();
    let u2 = rng.unit();
    let z = (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos();
    (SIGMA * z - 0.5 * SIGMA * SIGMA).exp()
}

/// Pair every planned line count with a directory and a name.
fn plan_files(spec: &GenSpec, dirs: &[PathBuf], lines: &[u64], rng: &mut Rng) -> Vec<FileJob> {
    lines
        .iter()
        .enumerate()
        .map(|(index, &lines)| {
            let dir = &dirs[rng.below(dirs.len() as u64) as usize];
            let extension = EXTENSIONS[rng.below(EXTENSIONS.len() as u64) as usize];
            let name = format!("{}_{}.{}", WORDS[index % WORDS.len()], index, extension);
            FileJob {
                path: dir.join(name),
                lines,
                seed: spec.seed ^ (index as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15),
            }
        })
        .collect()
}

/// Write one generated file through the worker's reused buffer.
///
/// Returns `(bytes, lines)` as actually written, so [`GenStats`] reports what is
/// on disk rather than what the plan intended.
fn write_source(path: &Path, lines: u64, seed: u64) -> io::Result<(u64, u64)> {
    let mut rng = Rng::new(seed);
    let mut file = File::create(path)?;
    let mut written = (0u64, 0u64);
    GEN_BUF.with(|cell| -> io::Result<()> {
        let mut buf = cell.borrow_mut();
        for _ in 0..lines {
            emit_line(&mut buf, &mut rng);
            if buf.len() >= FLUSH {
                written = flush(&mut file, &mut buf, written)?;
            }
        }
        written = flush(&mut file, &mut buf, written)?;
        Ok(())
    })?;
    Ok(written)
}

/// Count the lines in `buf`, write it, and clear it. Chunks are handed over
/// only on a line boundary, so their line count is exactly their newline count,
/// which is exactly what reaches the disk.
fn flush(file: &mut File, buf: &mut Vec<u8>, mut written: (u64, u64)) -> io::Result<(u64, u64)> {
    if buf.is_empty() {
        return Ok(written);
    }
    written.0 += buf.len() as u64;
    written.1 += count_lines(buf);
    file.write_all(buf)?;
    buf.clear();
    Ok(written)
}

/// Append one source-like ASCII line, `'\n'` included.
///
/// Every branch writes into `buf` directly — no `format!`, no `String` — so a
/// 51M-line corpus never allocates inside this loop.
fn emit_line(buf: &mut Vec<u8>, rng: &mut Rng) {
    let indent = rng.below(4) as usize * 2;
    buf.resize(buf.len() + indent, b' ');
    if rng.below(200) == 0 {
        // Occasional very long line (always well over 200 chars, whatever words
        // are drawn), which exercises horizontal scrolling and long glyph runs.
        buf.extend_from_slice(b"let line = ");
        for term in 0..40 + rng.below(24) {
            if term > 0 {
                buf.extend_from_slice(b" + ");
            }
            buf.extend_from_slice(word(rng).as_bytes());
        }
        buf.extend_from_slice(b";\n");
        return;
    }

    let a = word(rng);
    let b = word(rng);
    match rng.below(8) {
        0 => {
            buf.extend_from_slice(b"// ");
            buf.extend_from_slice(a.as_bytes());
            buf.extend_from_slice(b" keeps ");
            buf.extend_from_slice(b.as_bytes());
            buf.extend_from_slice(b" in sync\n");
        }
        1 => {
            buf.extend_from_slice(b"let ");
            buf.extend_from_slice(a.as_bytes());
            buf.extend_from_slice(b" = ");
            buf.extend_from_slice(b.as_bytes());
            buf.extend_from_slice(b";\n");
        }
        2 => {
            buf.extend_from_slice(a.as_bytes());
            buf.extend_from_slice(b"->");
            buf.extend_from_slice(b.as_bytes());
            buf.extend_from_slice(b"(argv[i], state);\n");
        }
        3 => {
            buf.extend_from_slice(b"if ");
            buf.extend_from_slice(a.as_bytes());
            buf.extend_from_slice(b" != nullptr) { return ");
            buf.extend_from_slice(b.as_bytes());
            buf.extend_from_slice(b"; }\n");
        }
        4 => {
            buf.extend_from_slice(b"fn ");
            buf.extend_from_slice(a.as_bytes());
            buf.extend_from_slice(b"(&mut self, ");
            buf.extend_from_slice(b.as_bytes());
            buf.extend_from_slice(b": usize) -> Result<(), Error> {\n");
        }
        5 => {
            buf.extend_from_slice(b"} else if ");
            buf.extend_from_slice(a.as_bytes());
            buf.extend_from_slice(b" < self.");
            buf.extend_from_slice(b.as_bytes());
            buf.extend_from_slice(b".len() {\n");
        }
        6 => {
            buf.extend_from_slice(b"self.");
            buf.extend_from_slice(a.as_bytes());
            buf.extend_from_slice(b"_");
            buf.extend_from_slice(b.as_bytes());
            buf.extend_from_slice(b" = cell(&mut self.");
            buf.extend_from_slice(a.as_bytes());
            buf.extend_from_slice(b")?;\n");
        }
        _ => {
            buf.extend_from_slice(b"pub const ");
            buf.extend_from_slice(a.as_bytes());
            buf.extend_from_slice(b" = ");
            buf.extend_from_slice(b.as_bytes());
            buf.extend_from_slice(b"::DEFAULT;\n");
        }
    }
}

fn word(rng: &mut Rng) -> &'static str {
    WORDS[rng.below(WORDS.len() as u64) as usize]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::corpus::index::testutil::TempDir;
    use crate::corpus::index::{ScanOptions, scan};

    /// A corpus small enough to write and scan inside a test, but with the same
    /// shape as the 51M-line default.
    fn small_spec(root: PathBuf) -> GenSpec {
        GenSpec {
            root,
            target_lines: 5_000,
            files: 40,
            dirs: 25,
            seed: 0x5EED_1234_ABCD_0001,
        }
    }

    /// Relative path and byte size of every file under `root`, sorted.
    fn sizes(root: &Path) -> Vec<(String, u64)> {
        let mut out = Vec::new();
        let mut stack = vec![root.to_path_buf()];
        while let Some(dir) = stack.pop() {
            for entry in std::fs::read_dir(&dir).unwrap().flatten() {
                let path = entry.path();
                let md = entry.metadata().unwrap();
                if md.is_dir() {
                    stack.push(path);
                } else {
                    let rel = path.strip_prefix(root).unwrap().to_string_lossy();
                    out.push((rel.into_owned(), md.len()));
                }
            }
        }
        out.sort();
        out
    }

    #[test]
    fn gen_then_scan_matches() {
        let tmp = TempDir::new("synth-scan");
        let spec = small_spec(tmp.path().join("corpus"));
        let stats = generate(&spec).unwrap();

        assert_eq!(stats.files, spec.files);
        assert_eq!(stats.dirs, spec.dirs);
        let target = spec.target_lines as f64;
        assert!(
            (stats.lines as f64 - target).abs() <= 0.02 * target,
            "{} lines for a target of {}",
            stats.lines,
            spec.target_lines
        );

        // What the generator reports is exactly what a scan of its output finds.
        let corpus = scan(&spec.root, &ScanOptions::default()).unwrap();
        assert_eq!(corpus.total_lines, stats.lines);
        assert_eq!(corpus.total_bytes, stats.bytes);
        assert_eq!(corpus.files.len(), stats.files);
        assert_eq!(corpus.dir_count, stats.dirs as u64);
        // Generated content is always text, and no single file is a surprise.
        assert!(corpus.files.iter().all(|&f| corpus.is_text(f)));
        let biggest = corpus.files.iter().map(|&f| corpus.bytes(f)).max().unwrap();
        assert!(biggest < 1 << 20, "largest file is {biggest} bytes");
    }

    #[test]
    fn synth_is_deterministic() {
        let tmp = TempDir::new("synth-deterministic");
        let a = small_spec(tmp.path().join("a"));
        let b = small_spec(tmp.path().join("b"));
        assert_eq!(a.seed, b.seed);

        let sa = generate(&a).unwrap();
        let sb = generate(&b).unwrap();
        assert_eq!(
            (sa.files, sa.dirs, sa.bytes, sa.lines),
            (sb.files, sb.dirs, sb.bytes, sb.lines)
        );
        assert_eq!(sizes(&a.root), sizes(&b.root));
    }

    #[test]
    fn synth_content_is_ascii() {
        let tmp = TempDir::new("synth-ascii");
        let spec = small_spec(tmp.path().join("corpus"));
        let stats = generate(&spec).unwrap();

        let mut total_lines = 0;
        let mut longest = 0;
        let mut files = 0;
        let mut stack = vec![spec.root.clone()];
        while let Some(dir) = stack.pop() {
            for entry in std::fs::read_dir(&dir).unwrap().flatten() {
                let path = entry.path();
                if entry.metadata().unwrap().is_dir() {
                    stack.push(path);
                    continue;
                }
                let bytes = std::fs::read(&path).unwrap();
                assert!(bytes.is_ascii(), "{path:?} is not ASCII");
                assert!(std::str::from_utf8(&bytes).is_ok(), "{path:?} is not UTF-8");
                assert!(!bytes.is_empty(), "{path:?} is empty");
                assert!(bytes.ends_with(b"\n"), "{path:?} lacks a final newline");
                longest = longest.max(bytes.split(|&b| b == b'\n').map(<[u8]>::len).max().unwrap());
                total_lines += count_lines(&bytes);
                files += 1;
            }
        }
        assert_eq!(files, stats.files);
        assert_eq!(total_lines, stats.lines);
        // Indentation and the occasional very long line are part of the shape.
        assert!(longest > 200, "longest line is only {longest} bytes");
    }

    /// The default spec is Chromium scale, so check its *plan* rather than
    /// writing tens of gigabytes of source into a temp dir.
    #[test]
    fn plan_matches_chromium_scale_shape() {
        let spec = GenSpec::new("/dev/null/shape");
        let mut rng = Rng::new(spec.seed);

        let dirs = plan_dirs(&spec, &mut rng);
        assert_eq!(dirs.len(), spec.dirs);
        let depths: Vec<usize> = dirs
            .iter()
            .map(|path| path.strip_prefix(&spec.root).unwrap().components().count())
            .collect();
        assert_eq!(depths[0], 0);
        assert!(
            depths[1..]
                .iter()
                .all(|&d| (1..=MAX_DEPTH as usize).contains(&d))
        );
        let shallow = depths.iter().filter(|&&d| d == 1).count();
        assert!(
            shallow * 4 > dirs.len(),
            "only {shallow} shallow directories"
        );
        assert!(depths.iter().any(|&d| d >= 6), "no deep directories");

        let lines = plan_lines(spec.files, spec.target_lines, &mut rng);
        assert_eq!(lines.len(), spec.files);
        let giants = lines.iter().filter(|&&l| l >= 100_000).count();
        assert!(giants >= 2, "only {giants} huge files");
        assert!(lines.iter().all(|&l| l >= 1));
        let total: u64 = lines.iter().sum();
        let target = spec.target_lines as f64;
        assert!(
            (total as f64 - target).abs() <= 0.02 * target,
            "{total} lines for a target of {}",
            spec.target_lines
        );
    }
}
