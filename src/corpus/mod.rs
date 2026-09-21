//! Corpus: the scanned source tree plus lazily-mapped file text.
//!
//! Nodes live in a flat arena. Children of a node are a contiguous range of
//! `Corpus::children`, so a depth-first walk is linear in memory and the
//! treemap layout only ever touches one `&[NodeId]` at a time.

pub mod index;
pub mod lines;
pub mod synth;

use std::ops::Range;
use std::path::PathBuf;

use crate::layout::TreeSource;

pub type NodeId = u32;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum NodeKind {
    Dir,
    File,
}

#[derive(Clone, Debug)]
pub struct Node {
    /// Root is its own parent.
    pub parent: NodeId,
    pub kind: NodeKind,
    /// Byte range into [`Corpus::names`].
    pub name: Range<u32>,
    /// Range into [`Corpus::children`]; empty for files.
    pub children: Range<u32>,
    /// File length in bytes; for directories, the summed subtree size.
    pub bytes: u64,
    /// Line count; for directories, the summed subtree line count.
    pub lines: u64,
    /// `false` for files that are not text (binary or undecodable).
    pub text: bool,
    pub depth: u32,
}

pub struct Corpus {
    pub root_path: PathBuf,
    pub root: NodeId,
    pub nodes: Vec<Node>,
    pub children: Vec<NodeId>,
    /// Every file node id, in scan order (layout order is stable because
    /// directory children are sorted by descending byte size).
    pub files: Vec<NodeId>,
    names: Vec<u8>,
    pub total_bytes: u64,
    pub total_lines: u64,
    pub dir_count: u64,
    /// Wall time of the scan, milliseconds.
    pub scan_ms: f64,
}

impl Corpus {
    /// Create an empty corpus; `scan` fills it in.
    pub(crate) fn empty(root_path: PathBuf, root: NodeId) -> Self {
        Self {
            root_path,
            root,
            nodes: Vec::new(),
            children: Vec::new(),
            files: Vec::new(),
            names: Vec::new(),
            total_bytes: 0,
            total_lines: 0,
            dir_count: 0,
            scan_ms: 0.0,
        }
    }

    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    pub fn node(&self, n: NodeId) -> &Node {
        &self.nodes[n as usize]
    }

    pub fn name(&self, n: NodeId) -> &str {
        let r = &self.nodes[n as usize].name;
        std::str::from_utf8(&self.names[r.start as usize..r.end as usize]).unwrap_or("?")
    }

    pub fn is_file(&self, n: NodeId) -> bool {
        self.nodes[n as usize].kind == NodeKind::File
    }

    pub fn kind(&self, n: NodeId) -> NodeKind {
        self.nodes[n as usize].kind
    }

    pub fn is_root(&self, n: NodeId) -> bool {
        n == self.root
    }

    pub fn bytes(&self, n: NodeId) -> u64 {
        self.nodes[n as usize].bytes
    }

    pub fn lines(&self, n: NodeId) -> u64 {
        self.nodes[n as usize].lines
    }

    pub fn children_of(&self, n: NodeId) -> &[NodeId] {
        let r = self.nodes[n as usize].children.clone();
        &self.children[r.start as usize..r.end as usize]
    }

    pub fn parent(&self, n: NodeId) -> NodeId {
        self.nodes[n as usize].parent
    }

    /// Path relative to the scan root (`""` for the root itself), `/`-separated.
    pub fn path_of(&self, n: NodeId) -> String {
        let mut parts: Vec<&str> = Vec::new();
        let mut cur = n;
        while cur != self.root {
            parts.push(self.name(cur));
            cur = self.parent(cur);
        }
        parts.reverse();
        parts.join("/")
    }

    pub fn abs_path_of(&self, n: NodeId) -> PathBuf {
        let rel = self.path_of(n);
        if rel.is_empty() {
            self.root_path.clone()
        } else {
            self.root_path.join(rel)
        }
    }

    /// Resolve a `path_of`-style relative path (or an absolute path under the
    /// root) back to a node id.
    pub fn find(&self, path: &str) -> Option<NodeId> {
        let rel = path
            .strip_prefix(self.root_path.to_string_lossy().as_ref())
            .unwrap_or(path);
        let rel = rel.trim_start_matches('/');
        let mut cur = self.root;
        if rel.is_empty() {
            return Some(cur);
        }
        'outer: for part in rel.split('/') {
            if part.is_empty() || part == "." {
                continue;
            }
            for &c in self.children_of(cur) {
                if self.name(c) == part {
                    cur = c;
                    continue 'outer;
                }
            }
            return None;
        }
        Some(cur)
    }

    /// Nearest ancestor of `n` (inclusive) that is a directory.
    pub fn dir_of(&self, n: NodeId) -> NodeId {
        let mut cur = n;
        while self.is_file(cur) {
            cur = self.parent(cur);
        }
        cur
    }

    pub fn is_text(&self, n: NodeId) -> bool {
        let node = self.node(n);
        node.kind == NodeKind::File && node.text
    }

    /// Update a file's size/line count after it was written, propagating the
    /// delta up the ancestor chain so directory sums and totals stay exact.
    /// The caller is responsible for re-running layout afterwards.
    pub fn set_file_stats(&mut self, n: NodeId, bytes: u64, lines: u64) {
        let node = &mut self.nodes[n as usize];
        if node.kind != NodeKind::File {
            return;
        }
        let d_bytes = bytes as i64 - node.bytes as i64;
        let d_lines = lines as i64 - node.lines as i64;
        node.bytes = bytes;
        node.lines = lines;
        let mut cur = n;
        loop {
            let parent = self.nodes[cur as usize].parent;
            if parent == cur {
                break;
            }
            let p = &mut self.nodes[parent as usize];
            p.bytes = (p.bytes as i64 + d_bytes).max(0) as u64;
            p.lines = (p.lines as i64 + d_lines).max(0) as u64;
            cur = parent;
        }
        self.total_bytes = (self.total_bytes as i64 + d_bytes).max(0) as u64;
        self.total_lines = (self.total_lines as i64 + d_lines).max(0) as u64;
    }
}

impl TreeSource for Corpus {
    fn node_count(&self) -> usize {
        self.nodes.len()
    }

    fn root(&self) -> NodeId {
        self.root
    }

    fn children(&self, n: NodeId) -> &[NodeId] {
        self.children_of(n)
    }

    fn weight(&self, n: NodeId) -> f64 {
        // +1 so an empty file still gets a sliver of area and the layout stays
        // monotonic in `bytes`. Interior weights are ignored by the layout (a
        // directory's weight is its subtree sum), so an empty directory has no
        // area at all rather than showing up as an unclickable sliver.
        (self.bytes(n) + 1) as f64
    }

    fn is_leaf(&self, n: NodeId) -> bool {
        self.is_file(n)
    }
}

#[cfg(test)]
mod tests {
    use crate::layout::layout_tree;

    /// Build a small tree, scan it, then simulate the editor writing one of the
    /// files: the sizes must propagate to every ancestor and to the totals, and
    /// the treemap must give the grown file proportionally more area.
    #[test]
    fn writing_a_file_updates_ancestors_totals_and_layout() {
        let dir = std::env::temp_dir().join(format!("treed-stats-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("deep/nested")).unwrap();
        std::fs::write(dir.join("deep/nested/grow.cc"), "x\n".repeat(100)).unwrap();
        std::fs::write(dir.join("deep/keep.h"), "y\n".repeat(100)).unwrap();

        let mut corpus = crate::corpus::index::scan(&dir, &Default::default()).unwrap();
        let file = corpus.find("deep/nested/grow.cc").unwrap();
        let nested = corpus.find("deep/nested").unwrap();
        let deep = corpus.find("deep").unwrap();
        let root = corpus.root;

        let old = (corpus.bytes(file), corpus.lines(file));
        let totals = (corpus.total_bytes, corpus.total_lines);
        let ancestors: Vec<u64> = [nested, deep, root]
            .iter()
            .map(|&n| corpus.bytes(n))
            .collect();

        let (new_bytes, new_lines) = (old.0 * 3, old.1 * 3);
        corpus.set_file_stats(file, new_bytes, new_lines);

        assert_eq!(corpus.bytes(file), new_bytes);
        assert_eq!(corpus.lines(file), new_lines);
        let d_bytes = new_bytes - old.0;
        let d_lines = new_lines - old.1;
        for (node, before) in [nested, deep, root].iter().zip(ancestors) {
            assert_eq!(
                corpus.bytes(*node),
                before + d_bytes,
                "bytes of {:?}",
                corpus.path_of(*node)
            );
        }
        assert_eq!(corpus.total_bytes, totals.0 + d_bytes);
        assert_eq!(corpus.total_lines, totals.1 + d_lines);

        // The root's own children must not be touched by the propagation.
        assert_eq!(corpus.bytes(root), corpus.total_bytes);

        let before = layout_tree(
            &corpus,
            crate::layout::Rect::new(0.0, 0.0, 1.0, 1.0),
            Default::default(),
        );
        let keep = corpus.find("deep/keep.h").unwrap();
        // The grown file now outweighs its sibling 3:1 in bytes.
        let ratio = before[file as usize].area() / before[keep as usize].area();
        assert!(ratio > 2.0, "grown file area ratio {ratio}");
        assert!(before[root as usize].contains(&before[file as usize]));
        let _ = std::fs::remove_dir_all(&dir);
    }
}

/// Directory names skipped by default.
pub const DEFAULT_EXCLUDES: &[&str] = &[
    ".git",
    ".hg",
    ".svn",
    ".jj",
    "node_modules",
    ".cache",
    "target",
    ".venv",
    "build",
    "out",
];
