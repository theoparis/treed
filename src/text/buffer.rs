//! Rope-backed edit buffer for the file the camera is focused on.
//!
//! The focused file is edited through a `ropey::Rope` so that inserts on a
//! 100k-line file stay O(log n); every other file in the corpus is read through
//! `mmap` and never copied.

use std::borrow::Cow;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

use ropey::Rope;

/// Caret position: `line` is a 0-based line, `col` a 0-based **character**
/// count within that line (tabs count as one character).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub struct Caret {
    pub line: usize,
    pub col: usize,
}

/// An invertible edit, for undo/redo.
#[derive(Clone, Debug)]
pub struct Edit {
    /// Character index where the edit was applied.
    pub at: usize,
    pub removed: String,
    pub inserted: String,
}

/// A single-file text buffer with selection, undo/redo and dirty tracking.
pub struct EditBuffer {
    path: PathBuf,
    /// The file's contents, mutated in place; the file itself is never re-read.
    rope: Rope,
    caret: Caret,
    /// Where the selection started, if one is in progress.
    anchor: Option<Caret>,
    /// Column (in chars) the caret wants while it moves vertically, so crossing
    /// a short line does not lose the column the user was on.
    desired_col: usize,
    dirty: bool,
    undo: Vec<Edit>,
    redo: Vec<Edit>,
    /// `true` while the top of the undo stack is a run of typed characters the
    /// next keystroke may still extend into the same undo step.
    typing: bool,
}

impl EditBuffer {
    /// Read `path` into a rope. Non-UTF-8 bytes are replaced lossily.
    pub fn open(path: &Path) -> io::Result<Self> {
        let bytes = fs::read(path)?;
        let text = String::from_utf8_lossy(&bytes);
        Ok(Self::from_str(path.to_path_buf(), &text))
    }

    pub fn from_str(path: PathBuf, text: &str) -> Self {
        Self {
            path,
            rope: Rope::from_str(text),
            caret: Caret::default(),
            anchor: None,
            desired_col: 0,
            dirty: false,
            undo: Vec::new(),
            redo: Vec::new(),
            typing: false,
        }
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Number of lines. A trailing newline does not create an extra line.
    pub fn line_count(&self) -> usize {
        let lines = self.rope.len_lines();
        if self.rope.len_chars() == 0 {
            return 0;
        }
        // `ropey` always counts a final line, so text ending in '\n' would
        // report one line too many: that empty tail is not a line of the file.
        if self.line_width(lines - 1) == 0 {
            lines - 1
        } else {
            lines
        }
    }

    /// Line `i` without its terminator (allocation-free where the rope allows).
    pub fn line(&self, i: usize) -> String {
        if i >= self.line_count() {
            return String::new();
        }
        self.rope.line(i).slice(..self.line_width(i)).to_string()
    }

    /// Character count of line `i`, excluding the terminator.
    pub fn line_chars(&self, i: usize) -> usize {
        if i >= self.line_count() {
            return 0;
        }
        self.line_width(i)
    }

    /// Char index of the first char of line `i` (0 for out-of-range).
    pub fn line_start_char(&self, i: usize) -> usize {
        if i >= self.line_count() {
            return 0;
        }
        self.rope.line_to_char(i)
    }

    /// Char index one past the last char of line `i`, excluding the line
    /// terminator (== `line_start_char(i)` for an out-of-range line).
    pub fn line_end_char(&self, i: usize) -> usize {
        self.line_start_char(i) + self.line_chars(i)
    }

    pub fn char_len(&self) -> usize {
        self.rope.len_chars()
    }

    pub fn byte_len(&self) -> usize {
        self.rope.len_bytes()
    }

    pub fn is_dirty(&self) -> bool {
        self.dirty
    }

    pub fn caret(&self) -> Caret {
        self.caret
    }

    /// The selection anchor, or `None` when there is no selection: a zero-width
    /// selection reports `None`, exactly like `selection_chars`.
    pub fn anchor(&self) -> Option<Caret> {
        self.anchor
            .filter(|a| self.char_of(*a) != self.caret_char())
    }

    pub fn has_selection(&self) -> bool {
        self.selection_chars().is_some()
    }

    /// Selected character range `[start, end)`, ordered.
    pub fn selection_chars(&self) -> Option<(usize, usize)> {
        let anchor = self.char_of(self.anchor?);
        let caret = self.caret_char();
        match anchor.cmp(&caret) {
            std::cmp::Ordering::Equal => None,
            std::cmp::Ordering::Less => Some((anchor, caret)),
            std::cmp::Ordering::Greater => Some((caret, anchor)),
        }
    }

    /// Place the caret, leaving the selection anchor alone so a caller can keep
    /// re-anchoring a selection; `set_caret_line_col` is the click variant that
    /// drops it. The caret's column becomes the desired column.
    pub fn set_caret(&mut self, c: Caret) {
        self.place(c);
        self.typing = false;
    }

    /// Move the caret and drop any selection.
    pub fn set_caret_line_col(&mut self, line: usize, col: usize) {
        self.set_caret(Caret { line, col });
        self.anchor = None;
    }

    /// Move the caret while keeping/extending the selection anchor.
    pub fn select_to(&mut self, c: Caret) {
        if self.anchor.is_none() {
            self.anchor = Some(self.caret);
        }
        self.place(c);
        self.typing = false;
    }

    pub fn clear_selection(&mut self) {
        self.anchor = None;
    }

    /// Select every character in the buffer.
    pub fn select_all(&mut self) {
        self.anchor = Some(Caret::default());
        self.place(self.caret_from_char(self.char_len()));
        self.typing = false;
    }

    pub fn insert_char(&mut self, ch: char) {
        let mut buf = [0u8; 4];
        let (start, end) = self.edit_span();
        self.apply(start, end, ch.encode_utf8(&mut buf), true);
    }

    pub fn insert_str(&mut self, s: &str) {
        let (start, end) = self.edit_span();
        self.apply(start, end, s, false);
    }

    pub fn insert_newline(&mut self) {
        // A newline is its own undo step: only typing merges into a run.
        self.insert_str("\n");
    }

    /// Returns `true` if anything was deleted.
    pub fn backspace(&mut self) -> bool {
        if let Some((start, end)) = self.selection_chars() {
            self.apply(start, end, "", false);
            return true;
        }
        let at = self.caret_char();
        if at == 0 {
            return false;
        }
        self.apply(at - 1, at, "", false);
        true
    }

    pub fn delete_forward(&mut self) -> bool {
        if let Some((start, end)) = self.selection_chars() {
            self.apply(start, end, "", false);
            return true;
        }
        let at = self.caret_char();
        if at >= self.char_len() {
            return false;
        }
        self.apply(at, at + 1, "", false);
        true
    }

    pub fn move_horizontal(&mut self, delta: i64, extend: bool) {
        self.begin_move(extend);
        let line = self.caret.line.min(self.last_caret_line());
        let width = self.line_width(line) as i64;
        let col = (self.caret.col as i64 + delta).clamp(0, width) as usize;
        self.place(Caret { line, col });
    }

    pub fn move_vertical(&mut self, delta: i64, extend: bool) {
        self.move_lines(delta, extend);
    }

    /// `dir` is -1/+1; the caret lands on the start of the neighbouring word
    /// (runs of alphanumerics and `_`), crossing separators and line breaks.
    pub fn move_word(&mut self, dir: i64, extend: bool) {
        self.begin_move(extend);
        let at = self.caret_char();
        let target = if dir < 0 {
            self.word_start_before(at)
        } else {
            self.word_start_after(at)
        };
        self.place(self.caret_from_char(target));
    }

    /// `end = false` -> Home, `end = true` -> End.
    pub fn move_line_edge(&mut self, end: bool, extend: bool) {
        self.begin_move(extend);
        let line = self.caret.line.min(self.last_caret_line());
        let col = if end { self.line_width(line) } else { 0 };
        self.caret = Caret { line, col };
        self.desired_col = col;
    }

    pub fn move_doc_edge(&mut self, end: bool, extend: bool) {
        self.begin_move(extend);
        let target = if end {
            self.caret_from_char(self.char_len())
        } else {
            Caret::default()
        };
        self.caret = target;
        self.desired_col = target.col;
    }

    /// Page motion is line motion: the caller only decides how many rows a page
    /// is, the caret behaviour (column memory, clamping at the ends) is the
    /// same as `move_vertical`.
    pub fn move_page(&mut self, rows: i64, extend: bool) {
        self.move_lines(rows, extend);
    }

    pub fn undo(&mut self) -> bool {
        let Some(edit) = self.undo.pop() else {
            return false;
        };
        let at = edit.at;
        self.splice(at, edit.inserted.chars().count(), &edit.removed);
        self.redo.push(edit);
        self.after_history(at);
        true
    }

    pub fn redo(&mut self) -> bool {
        let Some(edit) = self.redo.pop() else {
            return false;
        };
        let at = edit.at;
        self.splice(at, edit.removed.chars().count(), &edit.inserted);
        self.undo.push(edit);
        self.after_history(at);
        true
    }

    /// Write the buffer back to disk, clearing the dirty flag.
    pub fn save(&mut self) -> io::Result<()> {
        fs::write(&self.path, self.rope.to_string())?;
        self.dirty = false;
        Ok(())
    }

    /// Character index of the caret.
    pub fn caret_char(&self) -> usize {
        self.char_of(self.caret)
    }

    /// Character index -> caret. The index may equal `len_chars`, which for text
    /// ending in a newline is the empty line after it.
    pub fn caret_from_char(&self, idx: usize) -> Caret {
        if self.rope.len_chars() == 0 {
            return Caret::default();
        }
        let idx = idx.min(self.rope.len_chars());
        let line = self.rope.char_to_line(idx);
        Caret {
            line,
            col: idx - self.rope.line_to_char(line),
        }
    }

    /// Full text; intended for tests and small buffers.
    pub fn text(&self) -> String {
        self.rope.to_string()
    }

    // -- internals ---------------------------------------------------------

    /// Character width of rope line `line` without its terminator. `ropey`
    /// breaks lines on '\n' only, so a `\r` of a CRLF pair stays an ordinary
    /// character of the line, both here and in `line`.
    fn line_width(&self, line: usize) -> usize {
        if line >= self.rope.len_lines() {
            return 0;
        }
        let slice = self.rope.line(line);
        let len = slice.len_chars();
        if len > 0 && slice.char(len - 1) == '\n' {
            len - 1
        } else {
            len
        }
    }

    /// Last line the caret may rest on. Text ending in a newline has one more
    /// rope line than `line_count` reports; the caret is allowed there so that
    /// it can still reach the very end of the buffer.
    fn last_caret_line(&self) -> usize {
        self.rope.len_lines().saturating_sub(1)
    }

    fn clamp_caret(&self, c: Caret) -> Caret {
        let line = c.line.min(self.last_caret_line());
        Caret {
            line,
            col: c.col.min(self.line_width(line)),
        }
    }

    /// Character index of an arbitrary caret position.
    fn char_of(&self, c: Caret) -> usize {
        if self.rope.len_chars() == 0 {
            return 0;
        }
        let line = c.line.min(self.last_caret_line());
        self.rope.line_to_char(line) + c.col.min(self.line_width(line))
    }

    /// Place the caret and let its column become the desired column.
    fn place(&mut self, c: Caret) {
        self.caret = self.clamp_caret(c);
        self.desired_col = self.caret.col;
    }

    /// Bookkeeping shared by every caret movement: extend or drop the selection
    /// and end the current typing run, so the next keystroke is a fresh step.
    fn begin_move(&mut self, extend: bool) {
        if extend {
            if self.anchor.is_none() {
                self.anchor = Some(self.caret);
            }
        } else {
            self.anchor = None;
        }
        self.typing = false;
    }

    /// Whole-line caret motion, keeping `desired_col` across the move: that is
    /// what makes moving down through a short line and back restore the column.
    fn move_lines(&mut self, delta: i64, extend: bool) {
        self.begin_move(extend);
        let last = self.last_caret_line() as i64;
        let line = (self.caret.line as i64 + delta).clamp(0, last) as usize;
        let col = self.desired_col.min(self.line_width(line));
        self.caret = Caret { line, col };
    }

    /// Word characters are alphanumerics and `_`, so punctuation separates words
    /// (`foo_bar.baz` is `foo_bar` then `baz`) and `move_word` lands on the
    /// identifier boundaries a reader expects.
    fn is_word_char(c: char) -> bool {
        c.is_alphanumeric() || c == '_'
    }

    /// Start of the next word, or the end of the buffer when only separators
    /// follow.
    fn word_start_after(&self, from: usize) -> usize {
        let len = self.rope.len_chars();
        let mut at = from;
        while at < len && Self::is_word_char(self.rope.char(at)) {
            at += 1;
        }
        while at < len && !Self::is_word_char(self.rope.char(at)) {
            at += 1;
        }
        at
    }

    /// Start of the previous word, or 0 when only separators precede.
    fn word_start_before(&self, from: usize) -> usize {
        let mut at = from;
        while at > 0 && !Self::is_word_char(self.rope.char(at - 1)) {
            at -= 1;
        }
        while at > 0 && Self::is_word_char(self.rope.char(at - 1)) {
            at -= 1;
        }
        at
    }

    /// Range the next insertion replaces: the selection if there is one, else
    /// the empty range at the caret.
    fn edit_span(&self) -> (usize, usize) {
        match self.selection_chars() {
            Some(range) => range,
            None => {
                let at = self.caret_char();
                (at, at)
            }
        }
    }

    /// Replace `remove` characters at `at` with `insert`.
    fn splice(&mut self, at: usize, remove: usize, insert: &str) {
        if remove > 0 {
            self.rope.remove(at..at + remove);
        }
        if !insert.is_empty() {
            self.rope.insert(at, insert);
        }
    }

    /// Replace `[start, end)` with `text` as one undo step. `typed` marks the
    /// keystroke path, which may merge into an open typing run.
    fn apply(&mut self, start: usize, end: usize, text: &str, typed: bool) -> bool {
        let len = self.rope.len_chars();
        let start = start.min(len);
        let end = end.clamp(start, len);
        let removed = if end > start {
            self.rope.slice(start..end).to_string()
        } else {
            String::new()
        };
        if removed.is_empty() && text.is_empty() {
            return false;
        }
        let added = text.chars().count();

        // Consecutive single typed characters stay one undo step, as long as the
        // caret never left the end of the run and nothing was removed.
        let merge = typed
            && added == 1
            && removed.is_empty()
            && self.typing
            && self.undo.last().is_some_and(|last| {
                last.removed.is_empty() && last.at + last.inserted.chars().count() == start
            });

        self.splice(start, end - start, text);
        if merge {
            if let Some(last) = self.undo.last_mut() {
                last.inserted.push_str(text);
            }
        } else {
            self.undo.push(Edit {
                at: start,
                removed,
                inserted: text.to_string(),
            });
        }
        self.typing = merge || (typed && added == 1 && end == start);

        self.redo.clear();
        self.dirty = true;
        self.anchor = None;
        self.caret = self.caret_from_char(start + added);
        self.desired_col = self.caret.col;
        true
    }

    /// Shared undo/redo bookkeeping: the caret lands at the edit, the selection
    /// is dropped and the typing run is broken.
    fn after_history(&mut self, at: usize) {
        self.caret = self.caret_from_char(at);
        self.desired_col = self.caret.col;
        self.anchor = None;
        self.typing = false;
        self.dirty = true;
    }
}

impl crate::corpus::lines::LineSource for EditBuffer {
    fn line_count(&self) -> usize {
        EditBuffer::line_count(self)
    }

    fn line(&self, i: usize) -> Cow<'_, str> {
        Cow::Owned(EditBuffer::line(self, i))
    }

    fn line_chars(&self, i: usize) -> usize {
        EditBuffer::line_chars(self, i)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::*;
    use crate::corpus::lines::LineSource;

    fn buf(text: &str) -> EditBuffer {
        EditBuffer::from_str(PathBuf::from("mem.txt"), text)
    }

    /// Type `s` one character at a time, the way a keyboard would.
    fn typed(b: &mut EditBuffer, s: &str) {
        for c in s.chars() {
            b.insert_char(c);
        }
    }

    /// Scratch path for save/open tests; tests run in parallel, so the name
    /// carries the process id and a counter.
    fn temp_path(tag: &str) -> PathBuf {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let n = NEXT.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!("treed-buffer-{}-{tag}-{n}.txt", std::process::id()))
    }

    #[test]
    fn line_count_ignores_a_trailing_newline() {
        for (text, lines) in [
            ("", 0),
            ("a", 1),
            ("a\n", 1),
            ("a\nb", 2),
            ("a\nb\n", 2),
            ("\n", 1),
            ("\n\n", 2),
            ("a\n\nb\n", 3),
        ] {
            assert_eq!(buf(text).line_count(), lines, "text {text:?}");
        }
    }

    #[test]
    fn crlf_keeps_its_carriage_return_in_the_line() {
        // ropey only breaks lines on '\n', so the '\r' is an ordinary character
        // of the line and counts towards its width.
        let b = buf("a\r\nb\r\n");
        assert_eq!(b.line_count(), 2);
        assert_eq!(b.line(0), "a\r");
        assert_eq!(b.line_chars(0), 2);
        assert_eq!(b.line(1), "b\r");
        assert_eq!(b.line(2), "");
        assert_eq!(b.line_chars(2), 0);
        assert_eq!(b.char_len(), 6);
    }

    #[test]
    fn line_out_of_range_is_empty() {
        let b = buf("a\nb");
        assert_eq!(b.line(2), "");
        assert_eq!(b.line_chars(2), 0);
        assert_eq!(LineSource::line(&b, 99), "");
    }

    #[test]
    fn an_empty_buffer_has_no_lines_and_a_usable_caret() {
        let mut b = buf("");
        assert_eq!(b.line_count(), 0);
        assert_eq!(b.line(0), "");
        assert_eq!(b.caret_char(), 0);
        assert!(!b.backspace());
        assert!(!b.delete_forward());
        b.select_all();
        assert_eq!(b.selection_chars(), None);
        b.insert_char('x');
        assert_eq!(b.text(), "x");
        assert_eq!(b.caret(), Caret { line: 0, col: 1 });
    }

    #[test]
    fn line_start_and_end_chars_tile_the_buffer() {
        let mut b = buf("héllo\n\nwörld\n日本語\n");
        check_lines(&b, 4);
        // The same invariants hold for an unsaved buffer being edited.
        b.set_caret_line_col(1, 0);
        b.insert_str("x日");
        assert!(b.is_dirty());
        assert_eq!(b.line_count(), 4);
        assert_eq!(b.line(1), "x日");
        check_lines(&b, 4);
    }

    /// `line_start_char`/`line_end_char` must tile the buffer exactly: one
    /// terminator between neighbouring lines, none inside a line.
    fn check_lines(b: &EditBuffer, lines: usize) {
        assert_eq!(b.line_start_char(0), 0);
        let mut expected = 0;
        for i in 0..lines {
            assert_eq!(b.line_start_char(i), expected, "start of line {i}");
            assert_eq!(
                b.line_end_char(i) - b.line_start_char(i),
                b.line_chars(i),
                "width of line {i}"
            );
            expected += b.line_chars(i) + 1;
        }
        let last = lines - 1;
        assert!(b.line_end_char(last) <= b.char_len());
        assert_eq!(b.line_end_char(last), b.char_len() - 1); // the trailing newline
        // Out of range: both ends collapse to the same (zero) index.
        assert_eq!(b.line_start_char(lines), 0);
        assert_eq!(b.line_end_char(lines), b.line_start_char(lines));
    }

    #[test]
    fn insert_char_at_start_middle_end() {
        let mut b = buf("ab\ncd");
        b.set_caret_line_col(0, 1);
        b.insert_char('X');
        assert_eq!(b.line(0), "aXb");
        b.set_caret_line_col(0, 3);
        b.insert_char('Y');
        assert_eq!(b.line(0), "aXbY");
        b.set_caret_line_col(0, 0);
        b.insert_char('Z');
        assert_eq!(b.text(), "ZaXbY\ncd");
        assert_eq!(b.caret(), Caret { line: 0, col: 1 });
    }

    #[test]
    fn insert_newline_splits_the_line() {
        let mut b = buf("abcd");
        b.set_caret_line_col(0, 2);
        b.insert_newline();
        assert_eq!(b.text(), "ab\ncd");
        assert_eq!(b.line_count(), 2);
        assert_eq!(b.caret(), Caret { line: 1, col: 0 });
        assert!(b.is_dirty());
    }

    #[test]
    fn backspace_at_line_start_joins_lines() {
        let mut b = buf("ab\ncd");
        b.set_caret_line_col(1, 0);
        assert!(b.backspace());
        assert_eq!(b.text(), "abcd");
        assert_eq!(b.caret(), Caret { line: 0, col: 2 });
        assert_eq!(b.line_count(), 1);
    }

    #[test]
    fn delete_forward_at_line_end_joins_lines() {
        let mut b = buf("ab\ncd");
        b.set_caret_line_col(0, 2);
        assert!(b.delete_forward());
        assert_eq!(b.text(), "abcd");
        assert_eq!(b.caret(), Caret { line: 0, col: 2 });
    }

    #[test]
    fn backspace_and_delete_forward_are_noops_at_the_buffer_ends() {
        let mut b = buf("ab");
        assert!(!b.backspace());
        b.set_caret_line_col(0, 2);
        assert!(!b.delete_forward());
        assert!(!b.is_dirty());
        assert_eq!(b.text(), "ab");
    }

    #[test]
    fn insert_replaces_the_selection_and_undo_restores_it() {
        let mut b = buf("hello world");
        b.set_caret_line_col(0, 6);
        b.select_to(Caret { line: 0, col: 11 });
        assert!(b.has_selection());
        assert_eq!(b.selection_chars(), Some((6, 11)));
        assert_eq!(b.anchor(), Some(Caret { line: 0, col: 6 }));
        b.insert_str("there");
        assert_eq!(b.text(), "hello there");
        assert_eq!(b.anchor(), None);
        assert_eq!(b.caret(), Caret { line: 0, col: 11 });
        assert!(b.undo());
        assert_eq!(b.text(), "hello world");
        assert_eq!(b.caret(), Caret { line: 0, col: 6 });
    }

    #[test]
    fn backspace_removes_the_selection() {
        let mut b = buf("one\ntwo");
        b.set_caret_line_col(0, 1);
        b.select_to(Caret { line: 1, col: 2 });
        assert_eq!(b.selection_chars(), Some((1, 6)));
        assert!(b.backspace());
        // "one\ntwo" minus chars 1..6 ("ne\ntw") is "oo".
        assert_eq!(b.text(), "oo");
        assert_eq!(b.anchor(), None);
        assert!(b.undo());
        assert_eq!(b.text(), "one\ntwo");
    }

    #[test]
    fn selection_is_reported_in_order_and_none_when_empty() {
        let mut b = buf("abcdef");
        b.set_caret_line_col(0, 4);
        b.select_to(Caret { line: 0, col: 1 });
        assert_eq!(b.selection_chars(), Some((1, 4)));
        assert_eq!(b.anchor(), Some(Caret { line: 0, col: 4 }));
        b.select_to(Caret { line: 0, col: 4 });
        assert_eq!(b.selection_chars(), None);
        assert_eq!(b.anchor(), None);
        assert!(!b.has_selection());
    }

    #[test]
    fn a_typing_run_is_a_single_undo_step() {
        let mut b = buf("");
        typed(&mut b, "hello");
        assert_eq!(b.text(), "hello");
        assert!(b.undo());
        assert_eq!(b.text(), "");
        assert_eq!(b.caret(), Caret { line: 0, col: 0 });
        assert!(b.redo());
        assert_eq!(b.text(), "hello");
        assert_eq!(b.caret(), Caret { line: 0, col: 0 });
    }

    #[test]
    fn a_caret_move_breaks_the_typing_run() {
        let mut b = buf("\n\n");
        typed(&mut b, "ab");
        b.move_vertical(1, false);
        typed(&mut b, "cd");
        assert_eq!(b.text(), "ab\ncd\n");
        assert!(b.undo());
        assert_eq!(b.text(), "ab\n\n");
        assert_eq!(b.caret(), Caret { line: 1, col: 0 });
        assert!(b.undo());
        assert_eq!(b.text(), "\n\n");
    }

    #[test]
    fn a_newline_is_its_own_undo_step() {
        let mut b = buf("");
        typed(&mut b, "ab");
        b.insert_newline();
        typed(&mut b, "cd");
        assert_eq!(b.text(), "ab\ncd");
        assert!(b.undo());
        assert_eq!(b.text(), "ab\n");
        assert!(b.undo());
        assert_eq!(b.text(), "ab");
        assert!(b.undo());
        assert_eq!(b.text(), "");
    }

    #[test]
    fn a_new_edit_clears_the_redo_stack() {
        let mut b = buf("");
        typed(&mut b, "a");
        assert!(b.undo());
        assert_eq!(b.text(), "");
        typed(&mut b, "b");
        assert!(!b.redo());
        assert_eq!(b.text(), "b");
    }

    #[test]
    fn undo_redo_round_trips_a_multiline_paste() {
        let mut b = buf("start\nend");
        let before = b.text();
        b.set_caret_line_col(0, 5);
        b.insert_str("a\nb\nc");
        let after = b.text();
        assert_eq!(after, "starta\nb\nc\nend");
        assert_eq!(b.line_count(), 4);
        assert!(b.undo());
        assert_eq!(b.text(), before);
        assert!(b.redo());
        assert_eq!(b.text(), after);
    }

    #[test]
    fn empty_stacks_report_no_change() {
        let mut b = buf("x");
        assert!(!b.undo());
        assert!(!b.redo());
    }

    #[test]
    fn vertical_movement_remembers_the_column() {
        let mut b = buf("0123456789ABC\nxyz\nlong enough line\nlast");
        b.set_caret(Caret { line: 0, col: 10 });
        b.move_vertical(1, false);
        assert_eq!(b.caret(), Caret { line: 1, col: 3 });
        b.move_vertical(1, false);
        assert_eq!(b.caret(), Caret { line: 2, col: 10 });
        b.move_vertical(-1, false);
        assert_eq!(b.caret(), Caret { line: 1, col: 3 });
        b.move_vertical(-1, false);
        assert_eq!(b.caret(), Caret { line: 0, col: 10 });
    }

    #[test]
    fn vertical_movement_clamps_at_the_buffer_ends() {
        let mut b = buf("ab\ncd\n");
        b.set_caret(Caret { line: 0, col: 1 });
        b.move_vertical(50, false);
        // The end of the buffer is the empty line after the trailing newline.
        assert_eq!(b.caret(), Caret { line: 2, col: 0 });
        assert_eq!(b.caret_char(), b.char_len());
        b.move_vertical(-50, false);
        assert_eq!(b.caret(), Caret { line: 0, col: 1 });
    }

    #[test]
    fn move_page_keeps_the_column_and_clamps() {
        let mut b = buf("first line\nsecond\nthird line\nfourth");
        b.set_caret(Caret { line: 0, col: 6 });
        b.move_page(2, false);
        assert_eq!(b.caret(), Caret { line: 2, col: 6 });
        b.move_page(100, false);
        assert_eq!(b.caret(), Caret { line: 3, col: 6 });
        b.move_page(-100, false);
        assert_eq!(b.caret(), Caret { line: 0, col: 6 });
    }

    #[test]
    fn move_line_edge_and_doc_edge_hit_the_ends() {
        let mut b = buf("hello\nworld");
        b.set_caret(Caret { line: 1, col: 3 });
        b.move_line_edge(false, false);
        assert_eq!(b.caret(), Caret { line: 1, col: 0 });
        b.move_line_edge(true, false);
        assert_eq!(b.caret(), Caret { line: 1, col: 5 });
        b.move_doc_edge(true, false);
        assert_eq!(b.caret(), Caret { line: 1, col: 5 });
        assert_eq!(b.caret_char(), b.char_len());
        b.move_doc_edge(false, false);
        assert_eq!(b.caret(), Caret { line: 0, col: 0 });

        let mut with_newline = buf("ab\ncd\n");
        with_newline.move_doc_edge(true, false);
        assert_eq!(with_newline.caret_char(), with_newline.char_len());
        assert_eq!(with_newline.caret(), Caret { line: 2, col: 0 });
    }

    #[test]
    fn move_horizontal_clamps_without_wrapping() {
        let mut b = buf("ab\ncd");
        b.move_horizontal(5, false);
        assert_eq!(b.caret(), Caret { line: 0, col: 2 });
        b.move_horizontal(-5, false);
        assert_eq!(b.caret(), Caret { line: 0, col: 0 });
        b.set_caret(Caret { line: 1, col: 2 });
        b.move_horizontal(1, false);
        assert_eq!(b.caret(), Caret { line: 1, col: 2 });
        b.move_horizontal(-1, false);
        assert_eq!(b.caret(), Caret { line: 1, col: 1 });
    }

    #[test]
    fn extend_moves_keep_the_anchor() {
        let mut b = buf("hello\nworld");
        b.set_caret(Caret { line: 0, col: 1 });
        b.move_horizontal(3, true);
        assert_eq!(b.anchor(), Some(Caret { line: 0, col: 1 }));
        assert_eq!(b.selection_chars(), Some((1, 4)));
        b.move_vertical(1, true);
        assert_eq!(b.anchor(), Some(Caret { line: 0, col: 1 }));
        assert_eq!(b.selection_chars(), Some((1, 10)));
        b.move_horizontal(-1, false);
        assert_eq!(b.anchor(), None);
        assert_eq!(b.caret(), Caret { line: 1, col: 3 });
    }

    #[test]
    fn word_movement_lands_on_identifier_boundaries() {
        let mut b = buf("foo_bar.baz(qux)");
        let mut forward = Vec::new();
        for _ in 0..5 {
            b.move_word(1, false);
            forward.push(b.caret_char());
        }
        assert_eq!(forward, [8, 12, 16, 16, 16]);
        let mut backward = Vec::new();
        for _ in 0..5 {
            b.move_word(-1, false);
            backward.push(b.caret_char());
        }
        assert_eq!(backward, [12, 8, 0, 0, 0]);
    }

    #[test]
    fn word_movement_crosses_whitespace_and_newlines() {
        let mut b = buf("alpha  beta\n  gamma");
        b.move_word(1, false);
        assert_eq!(b.caret(), Caret { line: 0, col: 7 });
        b.move_word(1, false);
        assert_eq!(b.caret(), Caret { line: 1, col: 2 });
        b.move_word(-1, false);
        assert_eq!(b.caret(), Caret { line: 0, col: 7 });
        b.move_word(-1, false);
        assert_eq!(b.caret(), Caret { line: 0, col: 0 });
    }

    #[test]
    fn caret_and_char_index_round_trip() {
        let mut b = buf("ab\ncd");
        for idx in 0..=b.char_len() {
            b.set_caret(b.caret_from_char(idx));
            assert_eq!(b.caret_char(), idx, "idx {idx}");
        }
    }

    #[test]
    fn select_all_covers_the_whole_buffer() {
        let mut b = buf("a\nb\n");
        b.select_all();
        assert_eq!(b.selection_chars(), Some((0, 4)));
        b.insert_str("z");
        assert_eq!(b.text(), "z");
        assert!(b.undo());
        assert_eq!(b.text(), "a\nb\n");
    }

    #[test]
    fn caret_columns_count_chars_not_bytes() {
        let mut b = buf("aé日x");
        assert_eq!(b.char_len(), 4);
        assert_eq!(b.byte_len(), 1 + 2 + 3 + 1);
        b.set_caret_line_col(0, 2);
        b.insert_char('!');
        assert_eq!(b.text(), "aé!日x");
        assert_eq!(b.caret(), Caret { line: 0, col: 3 });
        assert_eq!(b.caret_char(), 3);
        b.backspace();
        assert_eq!(b.text(), "aé日x");
        assert_eq!(b.caret_char(), 2);
        b.set_caret(Caret { line: 0, col: 2 });
        b.insert_char('-');
        assert_eq!(b.text(), "aé-日x");
        assert_eq!(b.line_chars(0), 5);
        assert_eq!(b.line(0), "aé-日x");
    }

    #[test]
    fn line_source_agrees_with_the_buffer() {
        let b = buf("héllo\nwörld\n\n日本語\n");
        let text = b.text();
        let mut split: Vec<&str> = text.split('\n').collect();
        split.pop(); // the empty tail after the final newline is not a line
        assert_eq!(b.line_count(), 4);
        assert_eq!(b.line_count(), split.len());
        for (i, want) in split.iter().enumerate() {
            assert_eq!(b.line(i), *want, "line {i}");
            assert_eq!(b.line_chars(i), want.chars().count(), "line {i} chars");
            assert_eq!(LineSource::line(&b, i).as_ref(), *want, "source line {i}");
            assert_eq!(
                LineSource::line_chars(&b, i),
                want.chars().count(),
                "source line {i} chars"
            );
        }
        assert_eq!(LineSource::line_count(&b), 4);
        assert_eq!(LineSource::line(&b, 4), "");
        assert_eq!(LineSource::line_chars(&b, 4), 0);
    }

    #[test]
    fn save_writes_the_bytes_and_clears_dirty() {
        let path = temp_path("save");
        fs::write(&path, "old\n").unwrap();
        let mut b = EditBuffer::open(&path).unwrap();
        assert_eq!(b.path(), path.as_path());
        assert_eq!(b.text(), "old\n");
        assert!(!b.is_dirty());
        b.insert_str("新");
        assert!(b.is_dirty());
        b.save().unwrap();
        assert!(!b.is_dirty());
        assert_eq!(fs::read_to_string(&path).unwrap(), "新old\n");
        // Saving again does not change the file.
        b.save().unwrap();
        assert_eq!(fs::read_to_string(&path).unwrap(), "新old\n");
        fs::remove_file(&path).unwrap();
    }

    #[test]
    fn save_reports_io_errors_and_stays_dirty() {
        let path = temp_path("missing").join("nothing-here.txt");
        let mut b = EditBuffer::from_str(path, "x");
        b.insert_char('y');
        assert!(b.save().is_err());
        assert!(b.is_dirty());
    }

    #[test]
    fn open_replaces_invalid_utf8_lossily() {
        let path = temp_path("lossy");
        fs::write(&path, [b'a', 0xff, b'b']).unwrap();
        let b = EditBuffer::open(&path).unwrap();
        assert_eq!(b.text(), "a\u{fffd}b");
        fs::remove_file(&path).unwrap();
    }
}
