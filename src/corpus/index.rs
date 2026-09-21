//! Parallel corpus scan.
//!
//! The walk itself is serial — directory reads are cheap, and the resulting tree
//! must not depend on how a thread pool happened to schedule the traversal — but
//! the disk-bound half, counting lines in every file, runs on the rayon pool.
//! Nothing here recurses: directories still to visit live in an explicit stack,
//! so a pathologically deep tree cannot overflow the Rust stack.

use std::cell::RefCell;
use std::fs::File;
use std::io::{self, Read};
use std::path::{Path, PathBuf};
use std::time::Instant;

use rayon::prelude::*;

use crate::corpus::{Corpus, Node, NodeId, NodeKind};

/// Streaming read size. A 4 GB generated file costs one buffer reused chunk by
/// chunk, never one allocation per file (and certainly not one per line).
const CHUNK: usize = 1 << 20;

/// How much of a file's head decides whether it is text.
const TEXT_SAMPLE: usize = 8 * 1024;

/// Tunables for [`scan`].
#[derive(Clone, Debug)]
pub struct ScanOptions {
    /// Directory names to skip at any depth.
    pub exclude_dirs: Vec<String>,
    /// Skip files larger than this (0 = no limit).
    pub max_file_bytes: u64,
    pub count_lines: bool,
}

impl Default for ScanOptions {
    fn default() -> Self {
        Self {
            exclude_dirs: crate::corpus::DEFAULT_EXCLUDES
                .iter()
                .map(|s| s.to_string())
                .collect(),
            max_file_bytes: 0,
            count_lines: true,
        }
    }
}

thread_local! {
    /// One streaming buffer per worker thread: a scan reads tens of thousands of
    /// files in parallel and reuses the same buffer for every one of them.
    static READ_BUF: RefCell<Vec<u8>> = RefCell::new(vec![0; CHUNK]);
}

/// Walk `root`, returning a fully populated [`Corpus`].
///
/// * The root node is a `Dir` whose name is the last component of `root`
///   (`/` when `root` is the filesystem root).
/// * Children of every directory are sorted by descending byte size, which
///   makes the layout deterministic and independent of filesystem ordering.
/// * `bytes`/`lines` are subtree sums; `lines` counts `'\n'` separators, with a
///   final unterminated line counted as one line.
/// * Files are marked `text = false` when they contain a NUL byte in the first
///   8 KiB or are not valid UTF-8 at the sampled positions; those get
///   `lines = 0`.
/// * Symlinks are never followed.
/// * Must not recurse on the Rust stack: process an explicit work stack.
pub fn scan(root: &Path, opts: &ScanOptions) -> anyhow::Result<Corpus> {
    let started = Instant::now();
    // The root is node 0 and is its own parent.
    let root_id: NodeId = 0;
    let mut corpus = Corpus::empty(root.to_path_buf(), root_id);
    push_node(
        &mut corpus,
        root_id,
        NodeKind::Dir,
        root_name(root).as_bytes(),
        0,
        0,
    );

    // Explicit work stack of directories still to visit.
    let mut pending: Vec<(NodeId, PathBuf, bool)> = vec![(root_id, root.to_path_buf(), true)];
    // Files whose heads (and line counts) still have to be read.
    let mut todo: Vec<(NodeId, PathBuf)> = Vec::new();

    while let Some((dir, dir_path, is_root)) = pending.pop() {
        let entries = match std::fs::read_dir(&dir_path) {
            Ok(entries) => entries,
            // Only the root's own failure is fatal: a subdirectory that cannot
            // be read (permissions, or it vanished mid-scan) is simply empty.
            Err(e) if is_root => return Err(e.into()),
            Err(_) => continue,
        };
        // A directory's children are appended to `corpus.children` in the same
        // order their nodes are created, so this range is theirs and stays
        // valid no matter which directories are visited afterwards.
        let first = corpus.children.len() as u32;
        let depth = corpus.nodes[dir as usize].depth + 1;

        for entry in entries.flatten() {
            let file_type = match entry.file_type() {
                Ok(kind) => kind,
                Err(_) => continue,
            };
            // Symlinks are never followed, so a link loop cannot hang the walk
            // and a link into a huge tree cannot inflate the corpus.
            if file_type.is_symlink() {
                continue;
            }
            let name = entry.file_name();
            let lossy = name.to_string_lossy();

            if file_type.is_dir() {
                if opts.exclude_dirs.iter().any(|skip| skip == lossy.as_ref()) {
                    continue;
                }
                let child = push_node(&mut corpus, dir, NodeKind::Dir, lossy.as_bytes(), depth, 0);
                corpus.children.push(child);
                pending.push((child, dir_path.join(&name), false));
            } else if file_type.is_file() {
                let bytes = match entry.metadata() {
                    Ok(md) => md.len(),
                    Err(_) => continue,
                };
                // Oversized files are not part of the corpus at all.
                if opts.max_file_bytes != 0 && bytes > opts.max_file_bytes {
                    continue;
                }
                let child = push_node(
                    &mut corpus,
                    dir,
                    NodeKind::File,
                    lossy.as_bytes(),
                    depth,
                    bytes,
                );
                corpus.children.push(child);
                todo.push((child, dir_path.join(&name)));
            }
        }
        corpus.nodes[dir as usize].children = first..corpus.children.len() as u32;
    }

    // Line counting is the disk-bound half of a scan, so it is the parallel one.
    // `count_lines: false` still samples each head so `text` stays accurate.
    let want_lines = opts.count_lines;
    let stats: Vec<FileStat> = todo
        .par_iter()
        .map(|(_, path)| count_file(path, want_lines))
        .collect();
    for (&(id, _), stat) in todo.iter().zip(stats) {
        let node = &mut corpus.nodes[id as usize];
        node.lines = stat.lines;
        node.text = stat.text;
    }

    // Subtree sums. Every child is created after its parent, so ids run
    // topologically and a single reverse sweep replaces recursion.
    for id in (0..corpus.nodes.len() as u32).rev() {
        let node = &corpus.nodes[id as usize];
        if node.parent == id {
            continue; // the root, which ends up with the corpus totals
        }
        let (bytes, lines, parent) = (node.bytes, node.lines, node.parent);
        let parent = &mut corpus.nodes[parent as usize];
        parent.bytes += bytes;
        parent.lines += lines;
    }

    // Sort each directory's children by descending subtree size (name breaks
    // ties) so layout order does not depend on the filesystem's ordering.
    let Corpus {
        nodes,
        children,
        names,
        ..
    } = &mut corpus;
    for id in 0..nodes.len() {
        let (kind, range) = {
            let node = &nodes[id];
            (node.kind, node.children.clone())
        };
        if kind != NodeKind::Dir || range.is_empty() {
            continue;
        }
        let kids = &mut children[range.start as usize..range.end as usize];
        kids.sort_by(|a, b| {
            let (na, nb) = (&nodes[*a as usize], &nodes[*b as usize]);
            nb.bytes.cmp(&na.bytes).then_with(|| {
                names[na.name.start as usize..na.name.end as usize]
                    .cmp(&names[nb.name.start as usize..nb.name.end as usize])
            })
        });
    }

    // Every file node in depth-first order over the sorted tree: the order a
    // depth-first renderer walks, and stable for a given corpus.
    let mut stack = vec![corpus.root];
    while let Some(id) = stack.pop() {
        if corpus.is_file(id) {
            corpus.files.push(id);
        } else {
            stack.extend(corpus.children_of(id).iter().rev().copied());
        }
    }

    let root = corpus.root as usize;
    corpus.dir_count = corpus
        .nodes
        .iter()
        .filter(|n| n.kind == NodeKind::Dir)
        .count() as u64;
    corpus.total_bytes = corpus.nodes[root].bytes;
    corpus.total_lines = corpus.nodes[root].lines;
    corpus.scan_ms = started.elapsed().as_secs_f64() * 1000.0;
    Ok(corpus)
}

/// Lines in `bytes`: the number of `'\n'` separators, plus one for a non-empty
/// final line that is not newline-terminated (`""` is 0 lines, `"a"` is 1).
///
/// This is the only definition of the rule: streaming readers call it per chunk
/// and correct the count at chunk boundaries.
pub fn count_lines(bytes: &[u8]) -> u64 {
    let newlines = bytes.iter().filter(|&&b| b == b'\n').count() as u64;
    if bytes.is_empty() || bytes[bytes.len() - 1] == b'\n' {
        newlines
    } else {
        newlines + 1
    }
}

/// What a streamed read of one file tells us.
struct FileStat {
    lines: u64,
    text: bool,
}

/// Count the lines of `path`, classifying it as text or binary as a side effect.
///
/// A file that cannot be read keeps its byte count (taken from the directory
/// entry) but gets no text: it cannot be decoded, and one unreadable file must
/// not fail a whole scan.
fn count_file(path: &Path, want_lines: bool) -> FileStat {
    stream_file(path, want_lines).unwrap_or(FileStat {
        lines: 0,
        text: false,
    })
}

fn stream_file(path: &Path, want_lines: bool) -> io::Result<FileStat> {
    let mut file = File::open(path)?;
    let mut stat = FileStat {
        lines: 0,
        text: true,
    };
    // Without line counting only the head that decides `text` has to be read.
    let read_len = if want_lines { CHUNK } else { TEXT_SAMPLE };
    let mut seen = false;
    // Whether everything read so far ends on a line boundary.
    let mut terminated = true;
    READ_BUF.with(|cell| -> io::Result<()> {
        let mut buf = cell.borrow_mut();
        loop {
            let n = fill(&mut file, &mut buf[..read_len])?;
            if n == 0 {
                break;
            }
            let chunk = &buf[..n];
            if !seen {
                stat.text = head_is_text(&chunk[..n.min(TEXT_SAMPLE)]);
                if !stat.text {
                    return Ok(()); // binary files contribute bytes only
                }
                seen = true;
                if !want_lines {
                    break;
                }
            } else if !terminated {
                // The previous chunk counted its last line because it looked
                // unterminated; this chunk shows that line was not over yet.
                stat.lines -= 1;
            }
            stat.lines += count_lines(chunk);
            terminated = chunk[n - 1] == b'\n';
        }
        Ok(())
    })?;
    Ok(stat)
}

/// Whether a file head looks like text: no NUL byte, and decodable UTF-8.
///
/// `error_len() == None` means the sample ended in the middle of a codepoint.
/// That is a truncated sample rather than evidence of a binary file, so only a
/// real error *inside* the sample counts against it.
fn head_is_text(head: &[u8]) -> bool {
    if head.contains(&0) {
        return false;
    }
    match std::str::from_utf8(head) {
        Ok(_) => true,
        Err(e) => e.error_len().is_none(),
    }
}

/// Read until `buf` is full or the file ends; returns the byte count. A short
/// result only ever means end of file, which keeps chunk boundaries meaningful.
fn fill(file: &mut File, buf: &mut [u8]) -> io::Result<usize> {
    let mut filled = 0;
    while filled < buf.len() {
        match file.read(&mut buf[filled..]) {
            Ok(0) => break,
            Ok(n) => filled += n,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(filled)
}

/// Append a node, copying `name` into the corpus name blob; returns the new id.
fn push_node(
    corpus: &mut Corpus,
    parent: NodeId,
    kind: NodeKind,
    name: &[u8],
    depth: u32,
    bytes: u64,
) -> NodeId {
    let start = corpus.names.len() as u32;
    corpus.names.extend_from_slice(name);
    let id = corpus.nodes.len() as NodeId;
    corpus.nodes.push(Node {
        parent,
        kind,
        name: start..corpus.names.len() as u32,
        children: 0..0,
        bytes,
        lines: 0,
        text: false,
        depth,
    });
    id
}

/// Display name of the scan root: its last component, or the path itself when
/// that is the filesystem root (`/`).
fn root_name(root: &Path) -> String {
    match root.file_name() {
        Some(name) => name.to_string_lossy().into_owned(),
        None => root.to_string_lossy().into_owned(),
    }
}

/// Scratch directories for the corpus tests, shared by [`scan`] and the
/// generator, and removed on drop so a panicking test still cleans up.
#[cfg(test)]
pub(crate) mod testutil {
    use std::path::{Path, PathBuf};

    /// A uniquely named directory under the system temp dir.
    pub struct TempDir {
        path: PathBuf,
    }

    impl TempDir {
        /// Unique per test *and* per process, so the corpus tests can run in
        /// parallel with each other and with another checkout's tests.
        pub fn new(test: &str) -> Self {
            let path = std::env::temp_dir().join(format!("treed-{}-{}", test, std::process::id()));
            let _ = std::fs::remove_dir_all(&path);
            std::fs::create_dir_all(&path).expect("create scratch dir");
            Self { path }
        }

        pub fn path(&self) -> &Path {
            &self.path
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.path);
        }
    }

    /// Write a file, creating its parent directories.
    pub fn write(path: &Path, contents: impl AsRef<[u8]>) {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).expect("create parent dir");
        }
        std::fs::write(path, contents).expect("write file");
    }
}

#[cfg(test)]
mod tests {
    use super::testutil::{TempDir, write};
    use super::*;

    /// A tree with a known shape, used by several tests:
    ///
    /// ```text
    /// tree/
    ///   big.bin               99 'x' + NUL     100 bytes, no lines, not text
    ///   empty.md              0 bytes
    ///   notes.md              "hello world\n"   12 bytes
    ///   aa/, bb/              empty dirs (equal size, so name breaks the tie)
    ///   src/
    ///     big.rs              "a\n" x 300       600 bytes
    ///     small.rs            "let a = 1;\n"    11 bytes
    ///   deep/nested/leaf.txt  "x"               1 byte
    /// ```
    fn fixture(test: &str) -> (TempDir, PathBuf) {
        let tmp = TempDir::new(test);
        let root = tmp.path().join("tree");
        write(&root.join("big.bin"), [vec![b'x'; 99], vec![0]].concat());
        write(&root.join("empty.md"), b"");
        write(&root.join("notes.md"), b"hello world\n");
        write(&root.join("src/big.rs"), "a\n".repeat(300));
        write(&root.join("src/small.rs"), b"let a = 1;\n");
        write(&root.join("deep/nested/leaf.txt"), b"x");
        std::fs::create_dir_all(root.join("aa")).unwrap();
        std::fs::create_dir_all(root.join("bb")).unwrap();
        (tmp, root)
    }

    #[test]
    fn scan_builds_exact_node_layout() {
        let (_tmp, root) = fixture("scan-layout");
        let corpus = scan(&root, &ScanOptions::default()).unwrap();

        assert_eq!(corpus.root_path, root);
        assert_eq!(corpus.root, 0);
        assert_eq!(corpus.name(corpus.root), "tree");
        assert!(corpus.is_root(corpus.root));
        assert!(!corpus.is_empty());
        assert_eq!(corpus.len(), 12);
        assert_eq!(corpus.dir_count, 6);
        assert_eq!(corpus.total_bytes, 724);
        assert_eq!(corpus.total_lines, 303);
        assert!(corpus.scan_ms >= 0.0);

        // (path, kind, bytes, lines, depth, text)
        let expected: &[(&str, NodeKind, u64, u64, u32, bool)] = &[
            ("", NodeKind::Dir, 724, 303, 0, false),
            ("src", NodeKind::Dir, 611, 301, 1, false),
            ("src/big.rs", NodeKind::File, 600, 300, 2, true),
            ("src/small.rs", NodeKind::File, 11, 1, 2, true),
            ("big.bin", NodeKind::File, 100, 0, 1, false),
            ("notes.md", NodeKind::File, 12, 1, 1, true),
            ("deep", NodeKind::Dir, 1, 1, 1, false),
            ("deep/nested", NodeKind::Dir, 1, 1, 2, false),
            ("deep/nested/leaf.txt", NodeKind::File, 1, 1, 3, true),
            ("aa", NodeKind::Dir, 0, 0, 1, false),
            ("bb", NodeKind::Dir, 0, 0, 1, false),
            ("empty.md", NodeKind::File, 0, 0, 1, true),
        ];
        for &(path, kind, bytes, lines, depth, text) in expected {
            let id = corpus
                .find(path)
                .unwrap_or_else(|| panic!("missing {path:?}"));
            assert_eq!(corpus.kind(id), kind, "{path}");
            assert_eq!(corpus.bytes(id), bytes, "{path}");
            assert_eq!(corpus.lines(id), lines, "{path}");
            assert_eq!(corpus.node(id).depth, depth, "{path}");
            assert_eq!(corpus.is_text(id), text, "{path}");
            // `find` and `path_of` are inverses.
            assert_eq!(corpus.path_of(id), path, "{path}");
            assert_eq!(corpus.find(&corpus.path_of(id)), Some(id), "{path}");
        }

        // Children are sorted by descending subtree size; equal sizes fall back
        // to the name.
        let root_children: Vec<&str> = corpus
            .children_of(corpus.root)
            .iter()
            .map(|&id| corpus.name(id))
            .collect();
        assert_eq!(
            root_children,
            ["src", "big.bin", "notes.md", "deep", "aa", "bb", "empty.md"]
        );
        let src = corpus.find("src").unwrap();
        let src_children: Vec<&str> = corpus
            .children_of(src)
            .iter()
            .map(|&id| corpus.name(id))
            .collect();
        assert_eq!(src_children, ["big.rs", "small.rs"]);
        assert!(
            corpus
                .children_of(corpus.find("big.bin").unwrap())
                .is_empty()
        );

        // Every file node, in depth-first order over the sorted tree.
        let files: Vec<String> = corpus.files.iter().map(|&id| corpus.path_of(id)).collect();
        assert_eq!(
            files,
            [
                "src/big.rs",
                "src/small.rs",
                "big.bin",
                "notes.md",
                "deep/nested/leaf.txt",
                "empty.md"
            ]
        );
        assert!(corpus.files.iter().all(|&id| corpus.is_file(id)));

        // Absolute paths resolve too, and directories have a path of their own.
        let leaf = corpus.find("deep/nested/leaf.txt").unwrap();
        assert_eq!(corpus.abs_path_of(leaf), root.join("deep/nested/leaf.txt"));
        assert_eq!(
            corpus.find(&corpus.abs_path_of(leaf).to_string_lossy()),
            Some(leaf)
        );

        assert_eq!(corpus.find("nope"), None);
        assert_eq!(corpus.find("src/nope"), None);
        assert_eq!(corpus.find("big.rs"), None);
    }

    #[test]
    fn root_name_is_last_component() {
        let tmp = TempDir::new("scan-root-name");
        let root = tmp.path().join("project");
        write(&root.join("sub/f.txt"), b"");

        // A trailing separator must not become part of the name.
        let trailing = PathBuf::from(format!("{}/", root.display()));
        assert!(trailing.as_os_str().len() > root.as_os_str().len());
        for path in [root.clone(), trailing] {
            let corpus = scan(&path, &ScanOptions::default()).unwrap();
            assert_eq!(corpus.name(corpus.root), "project");
            assert_eq!(corpus.total_bytes, 0);
            assert_eq!(corpus.dir_count, 2);
        }
        assert_eq!(root_name(Path::new("/")), "/");
    }

    #[test]
    fn count_lines_follows_the_newline_rule() {
        assert_eq!(count_lines(b""), 0);
        assert_eq!(count_lines(b"a"), 1);
        assert_eq!(count_lines(b"a\n"), 1);
        assert_eq!(count_lines(b"a\nb"), 2);
        assert_eq!(count_lines(b"a\nb\n"), 2);
        assert_eq!(count_lines(b"\n"), 1);
        assert_eq!(count_lines(b"a\r\nb"), 2);
        assert_eq!(count_lines(b"\n\n\n"), 3);
        assert_eq!(count_lines("héllo\n".as_bytes()), 1);
    }

    #[test]
    fn line_counting_survives_chunk_boundaries() {
        let tmp = TempDir::new("scan-chunks");
        let root = tmp.path().join("tree");
        // A file whose length is an exact multiple of the read size, ending on a
        // non-newline: the closing chunk arrives empty, and the final partial
        // line must still be counted once.
        write(&root.join("unterminated.txt"), vec![b'a'; 2 * CHUNK]);
        // Length an exact multiple of the read size, ending *with* a newline.
        let mut full = vec![b'a'; CHUNK - 1];
        full.push(b'\n');
        write(&root.join("terminated.txt"), &full);
        write(&root.join("many.txt"), "a\n".repeat(CHUNK / 2));
        // A line split across the boundary: the first chunk's provisional final
        // line is continued (and terminated) by the second chunk.
        let mut split = vec![b'a'; CHUNK];
        split.extend_from_slice(b"\nb\n");
        write(&root.join("split.txt"), &split);

        let corpus = scan(&root, &ScanOptions::default()).unwrap();
        let lines = |path: &str| corpus.lines(corpus.find(path).unwrap());
        assert_eq!(lines("unterminated.txt"), 1);
        assert_eq!(lines("terminated.txt"), 1);
        assert_eq!(lines("many.txt"), (CHUNK / 2) as u64);
        assert_eq!(lines("split.txt"), 2);
        assert_eq!(corpus.total_lines, (CHUNK / 2 + 4) as u64);
        // 2*CHUNK a's, CHUNK bytes, CHUNK bytes, and CHUNK a's plus "\nb\n".
        assert_eq!(corpus.total_bytes, (4 * CHUNK + CHUNK + 3) as u64);
    }

    #[test]
    fn text_detection_uses_the_first_sample() {
        let tmp = TempDir::new("scan-text");
        let root = tmp.path().join("tree");
        let mut binary = b"abc".to_vec();
        binary.push(0);
        binary.extend_from_slice(b"def\n");
        write(&root.join("bin.dat"), &binary);
        write(&root.join("bad-utf8.txt"), b"\xff\xfe\xfd");
        // NUL *after* the sample: the head still looks like text.
        write(
            &root.join("late-nul.txt"),
            [vec![b'a'; TEXT_SAMPLE + 1000], vec![0]].concat(),
        );
        // The sample cuts a two-byte codepoint in half: truncated, not binary.
        let mut cut = vec![b'a'; TEXT_SAMPLE - 1];
        cut.extend_from_slice("é".as_bytes());
        cut.push(b'\n');
        write(&root.join("cut.txt"), &cut);
        write(&root.join("ok.txt"), b"fine\n");

        let corpus = scan(&root, &ScanOptions::default()).unwrap();
        let node = |path: &str| corpus.find(path).unwrap();

        assert!(!corpus.is_text(node("bin.dat")));
        assert_eq!(corpus.lines(node("bin.dat")), 0);
        assert_eq!(corpus.bytes(node("bin.dat")), binary.len() as u64);
        assert!(!corpus.is_text(node("bad-utf8.txt")));
        assert_eq!(corpus.lines(node("bad-utf8.txt")), 0);
        assert!(corpus.is_text(node("late-nul.txt")));
        assert_eq!(corpus.lines(node("late-nul.txt")), 1);
        assert!(corpus.is_text(node("cut.txt")));
        assert_eq!(corpus.lines(node("cut.txt")), 1);
        assert_eq!(corpus.lines(node("ok.txt")), 1);
        assert_eq!(corpus.total_lines, 3);
    }

    #[test]
    fn excluded_dirs_are_skipped_at_any_depth() {
        let tmp = TempDir::new("scan-excludes");
        let root = tmp.path().join("tree");
        write(&root.join(".git/objects/blob"), b"object\n");
        write(&root.join("node_modules/pkg/index.js"), b"module\n");
        write(&root.join("build/out.o"), b"binary\n");
        write(&root.join("nested/build/deep.o"), b"deep\n");
        write(&root.join("keep.txt"), b"keep\n");

        let corpus = scan(&root, &ScanOptions::default()).unwrap();
        assert_eq!(corpus.files.len(), 1);
        assert_eq!(corpus.name(corpus.files[0]), "keep.txt");
        assert_eq!(corpus.total_bytes, 5);
        assert_eq!(corpus.dir_count, 2); // the root and `nested`

        // An explicit empty exclude list walks everything.
        let opts = ScanOptions {
            exclude_dirs: Vec::new(),
            ..ScanOptions::default()
        };
        assert_eq!(scan(&root, &opts).unwrap().files.len(), 5);
    }

    #[test]
    fn symlinks_are_not_followed() {
        let tmp = TempDir::new("scan-symlinks");
        let root = tmp.path().join("tree");
        write(&root.join("real/f.txt"), b"hello\n");
        write(&root.join("other.txt"), b"x\n");

        #[cfg(unix)]
        let linked = std::os::unix::fs::symlink(root.join("real"), root.join("link")).is_ok()
            & std::os::unix::fs::symlink(root.join("real/f.txt"), root.join("alias.txt")).is_ok();
        #[cfg(not(unix))]
        let linked = false;

        let corpus = scan(&root, &ScanOptions::default()).unwrap();
        // Only the real files are counted, whether or not the links exist.
        assert_eq!(corpus.total_bytes, 8);
        assert_eq!(corpus.files.len(), 2);
        assert_eq!(corpus.dir_count, 2);
        if linked {
            // Neither the directory link nor the file link became a node.
            assert_eq!(corpus.find("link"), None);
            assert_eq!(corpus.find("alias.txt"), None);
        }
    }

    #[test]
    fn max_file_bytes_excludes_oversized_files() {
        let tmp = TempDir::new("scan-max-bytes");
        let root = tmp.path().join("tree");
        write(&root.join("at.txt"), vec![b'a'; 8]);
        write(&root.join("over.txt"), vec![b'a'; 9]);
        write(&root.join("empty.txt"), b"");

        let opts = ScanOptions {
            max_file_bytes: 8,
            ..ScanOptions::default()
        };
        let corpus = scan(&root, &opts).unwrap();
        assert_eq!(corpus.files.len(), 2);
        assert_eq!(corpus.find("over.txt"), None);
        assert_eq!(corpus.total_bytes, 8);
        assert_eq!(corpus.total_lines, 1);
        assert_eq!(corpus.lines(corpus.find("empty.txt").unwrap()), 0);
    }

    #[test]
    fn count_lines_can_be_turned_off() {
        let (_tmp, root) = fixture("scan-no-lines");
        let opts = ScanOptions {
            count_lines: false,
            ..ScanOptions::default()
        };
        let corpus = scan(&root, &opts).unwrap();

        assert_eq!(corpus.total_lines, 0);
        assert!(corpus.nodes.iter().all(|n| n.lines == 0));
        // Bytes and the text/binary split are still measured.
        assert_eq!(corpus.total_bytes, 724);
        assert!(corpus.is_text(corpus.find("notes.md").unwrap()));
        assert!(!corpus.is_text(corpus.find("big.bin").unwrap()));
    }

    #[test]
    fn empty_dirs_and_an_empty_root() {
        let tmp = TempDir::new("scan-empty");
        let root = tmp.path().join("tree");
        std::fs::create_dir_all(root.join("only/dirs/here")).unwrap();

        let corpus = scan(&root, &ScanOptions::default()).unwrap();
        assert_eq!(corpus.dir_count, 4);
        assert_eq!(corpus.files.len(), 0);
        assert_eq!(corpus.total_bytes, 0);
        assert_eq!(corpus.total_lines, 0);
        assert_eq!(corpus.bytes(corpus.find("only/dirs/here").unwrap()), 0);
        assert!(
            corpus
                .children_of(corpus.find("only/dirs/here").unwrap())
                .is_empty()
        );

        assert!(scan(&tmp.path().join("missing"), &ScanOptions::default()).is_err());
    }
}
