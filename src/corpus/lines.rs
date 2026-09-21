//! Lazy text access: memory-mapped files + line index, with an LRU cache.
//!
//! Nothing here reads a whole corpus: only files that the camera is actually
//! looking at deeply enough to draw glyphs get mapped, and each mapped file
//! keeps a `u64`-free `u32` line-start table (4 bytes per line).

use std::borrow::Cow;
use std::collections::HashMap;
use std::io;
use std::path::Path;

use crate::corpus::NodeId;

/// Anything the renderer can pull source lines out of.
pub trait LineSource {
    fn line_count(&self) -> usize;
    /// Line `i` without its terminator. Out-of-range yields `""`.
    fn line(&self, i: usize) -> Cow<'_, str>;
    /// Character count of line `i` without its terminator.
    fn line_chars(&self, i: usize) -> usize;
}

/// A mapped file plus the byte offset of every line start.
pub struct FileText {
    map: memmap2::Mmap,
    starts: Vec<u32>,
    len: u64,
}

impl FileText {
    pub fn open(path: &Path) -> io::Result<Self> {
        let file = std::fs::File::open(path)?;
        let map = unsafe { memmap2::Mmap::map(&file)? };
        let starts = line_starts(&map);
        Ok(Self {
            len: map.len() as u64,
            map,
            starts,
        })
    }

    pub fn byte_len(&self) -> u64 {
        self.len
    }
}

/// Byte offset of the start of every line, plus a sentinel one past the end.
pub fn line_starts(bytes: &[u8]) -> Vec<u32> {
    let mut starts = Vec::with_capacity(bytes.len() / 32 + 2);
    starts.push(0u32);
    for (i, &b) in bytes.iter().enumerate() {
        if b == b'\n' {
            starts.push(i as u32 + 1);
        }
    }
    // `starts` has one entry per line plus a sentinel; drop a trailing sentinel
    // that would describe an empty final line after a trailing newline.
    if starts.len() > 1 && *starts.last().unwrap() as usize == bytes.len() {
        starts.pop();
    }
    if bytes.is_empty() {
        starts.clear();
    }
    starts
}

impl LineSource for FileText {
    fn line_count(&self) -> usize {
        self.starts.len()
    }

    fn line(&self, i: usize) -> Cow<'_, str> {
        if i >= self.starts.len() {
            return Cow::Borrowed("");
        }
        let start = self.starts[i] as usize;
        let end = match self.starts.get(i + 1) {
            Some(&n) => n as usize,
            None => self.map.len(),
        };
        let end = end.min(self.map.len());
        let mut end = end.max(start);
        while end > start && (self.map[end - 1] == b'\n' || self.map[end - 1] == b'\r') {
            end -= 1;
        }
        String::from_utf8_lossy(&self.map[start..end])
    }

    fn line_chars(&self, i: usize) -> usize {
        self.line(i).chars().count()
    }
}

/// Bounded cache of mapped files keyed by node id.
pub struct TextCache {
    map: HashMap<NodeId, Option<FileText>>,
    order: Vec<NodeId>,
    bytes: usize,
    max_bytes: usize,
}

impl TextCache {
    pub fn new(max_bytes: usize) -> Self {
        Self {
            map: HashMap::new(),
            order: Vec::new(),
            bytes: 0,
            max_bytes,
        }
    }

    /// Map `path` if not already cached. `Ok(None)` means the file is not
    /// readable; failures are cached so we never retry in a hot loop.
    pub fn get(&mut self, id: NodeId, path: &Path) -> Option<&FileText> {
        if !self.map.contains_key(&id) {
            let text = FileText::open(path).ok();
            if let Some(t) = &text {
                self.bytes += t.byte_len() as usize;
            }
            self.map.insert(id, text);
            self.order.push(id);
            self.evict();
        } else if let Some(pos) = self.order.iter().position(|&k| k == id) {
            self.order.remove(pos);
            self.order.push(id);
        }
        self.map.get(&id).and_then(|v| v.as_ref())
    }

    fn evict(&mut self) {
        while self.bytes > self.max_bytes && self.order.len() > 1 {
            let victim = self.order.remove(0);
            if let Some(Some(t)) = self.map.remove(&victim) {
                self.bytes = self.bytes.saturating_sub(t.byte_len() as usize);
            }
        }
    }

    /// Forget a cached mapping. The editor calls this after writing a file, so
    /// later frames read the new contents instead of a stale mapping of the
    /// truncated inode.
    pub fn invalidate(&mut self, id: NodeId) {
        if let Some(Some(text)) = self.map.remove(&id) {
            self.bytes = self.bytes.saturating_sub(text.byte_len() as usize);
        }
        self.order.retain(|&k| k != id);
    }

    /// Number of files currently mapped.
    pub fn cached_files(&self) -> usize {
        self.map.len()
    }

    pub fn cached_bytes(&self) -> usize {
        self.bytes
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn line_starts_handles_trailing_newline_and_empty() {
        assert_eq!(line_starts(b""), Vec::<u32>::new());
        assert_eq!(line_starts(b"a"), vec![0]);
        assert_eq!(line_starts(b"a\nb"), vec![0, 2]);
        assert_eq!(line_starts(b"a\nb\n"), vec![0, 2]);
        assert_eq!(line_starts(b"a\n\nb\n"), vec![0, 2, 3]);
    }

    #[test]
    fn file_text_strips_crlf() {
        let dir = std::env::temp_dir().join(format!("treed-lines-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("x.txt");
        std::fs::write(&p, "one\r\ntwo\n\nfour").unwrap();
        let t = FileText::open(&p).unwrap();
        assert_eq!(t.line_count(), 4);
        assert_eq!(t.line(0), "one");
        assert_eq!(t.line(2), "");
        assert_eq!(t.line(3), "four");
        assert_eq!(t.line(9), "");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn invalidate_drops_a_stale_mapping() {
        let dir = std::env::temp_dir().join(format!("treed-cache-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("x.txt");
        std::fs::write(&p, "one\ntwo\n").unwrap();
        let mut cache = TextCache::new(1 << 20);
        let len = cache.get(7, &p).unwrap().byte_len();
        assert_eq!(len, 8);
        assert_eq!(cache.cached_bytes(), 8);

        // Rewriting in place keeps the same inode, so a stale mapping still
        // shows the old *length* (8 bytes) even though its pages changed: the
        // cache must be told to re-map before the renderer can trust it.
        std::fs::write(&p, "three\n").unwrap();
        assert_eq!(cache.get(7, &p).unwrap().byte_len(), len);

        cache.invalidate(7);
        assert_eq!(cache.cached_bytes(), 0);
        let fresh = cache.get(7, &p).unwrap();
        assert_eq!(fresh.byte_len(), 6);
        assert_eq!(fresh.line(0), "three");

        // A missing file is remembered as unusable rather than retried.
        cache.invalidate(7);
        assert!(cache.get(9, &dir.join("nope.txt")).is_none());
        assert!(cache.get(9, &dir.join("nope.txt")).is_none());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn utf8_lines_do_not_split_codepoints() {
        let dir = std::env::temp_dir().join(format!("treed-utf8-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("u.txt");
        std::fs::write(&p, "héllo\n→ ok\n").unwrap();
        let t = FileText::open(&p).unwrap();
        assert_eq!(t.line(0), "héllo");
        assert_eq!(t.line_chars(0), 5);
        assert_eq!(t.line(1), "→ ok");
        assert_eq!(t.line_chars(1), 4);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
