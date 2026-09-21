//! Squarified treemap layout (Bruls, Huizing & van Wijk 2000).
//!
//! Layout runs **once** over the whole corpus and produces an `f64` rect for
//! every node in a normalized `[0,1]²` world. Because the world is static,
//! panning and zooming are pure camera transforms — no relayout per frame.
//! Rects are `f64` on purpose: a leaf of a 51M-line corpus can be ~1e-9 of the
//! world, and `f32` would destroy it as soon as it sits away from the origin.

use crate::corpus::NodeId;
use std::cmp::Ordering;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Rect {
    pub x: f64,
    pub y: f64,
    pub w: f64,
    pub h: f64,
}

impl Rect {
    pub const fn new(x: f64, y: f64, w: f64, h: f64) -> Self {
        Self { x, y, w, h }
    }

    pub fn right(&self) -> f64 {
        self.x + self.w
    }

    pub fn bottom(&self) -> f64 {
        self.y + self.h
    }

    pub fn area(&self) -> f64 {
        self.w * self.h
    }

    pub fn is_empty(&self) -> bool {
        self.w <= 0.0 || self.h <= 0.0
    }

    pub fn center(&self) -> (f64, f64) {
        (self.x + self.w * 0.5, self.y + self.h * 0.5)
    }

    /// True when `self` contains `other` up to a relative epsilon.
    pub fn contains(&self, other: &Rect) -> bool {
        let eps = (self.w.max(self.h)).max(other.w.max(other.h)) * 1e-12 + f64::MIN_POSITIVE;
        other.x >= self.x - eps
            && other.y >= self.y - eps
            && other.right() <= self.right() + eps
            && other.bottom() <= self.bottom() + eps
    }

    /// Intersection; empty (zero-sized) when disjoint.
    pub fn intersect(&self, other: &Rect) -> Rect {
        let x0 = self.x.max(other.x);
        let y0 = self.y.max(other.y);
        let x1 = self.right().min(other.right());
        let y1 = self.bottom().min(other.bottom());
        Rect::new(x0, y0, (x1 - x0).max(0.0), (y1 - y0).max(0.0))
    }

    pub fn union(&self, other: &Rect) -> Rect {
        let x0 = self.x.min(other.x);
        let y0 = self.y.min(other.y);
        let x1 = self.right().max(other.right());
        let y1 = self.bottom().max(other.bottom());
        Rect::new(x0, y0, x1 - x0, y1 - y0)
    }
}

/// Minimal view of the tree that layout needs.
pub trait TreeSource {
    fn node_count(&self) -> usize;
    fn root(&self) -> NodeId;
    /// Empty slice for leaves.
    fn children(&self, n: NodeId) -> &[NodeId];
    /// Positive weight for leaves; ignored for interior nodes (their weight is
    /// the sum of their subtree).
    fn weight(&self, n: NodeId) -> f64;
    fn is_leaf(&self, n: NodeId) -> bool;
}

#[derive(Clone, Copy, Debug)]
pub struct LayoutOptions {
    /// Nodes whose allotted area falls below this stop being subdivided; they
    /// and their descendants receive zero-area rects. Keeps pathological trees
    /// (millions of one-line files) from producing sub-`f64` slivers.
    pub min_area: f64,
}

impl Default for LayoutOptions {
    fn default() -> Self {
        Self { min_area: 1e-18 }
    }
}

/// Worst aspect ratio inside a candidate row.
///
/// Weights are consumed in descending order, so the heaviest item in the row is
/// its first and the lightest its last: those two extremes bound the ratio, and
/// the row's items all share its thickness. `short` is the container side the
/// row's items divide between them, `scale` is area per unit weight.
fn row_worst(sum: f64, w_heavy: f64, w_light: f64, short: f64, scale: f64) -> f64 {
    if !(short > 0.0) || !(sum > 0.0) || !(scale > 0.0) {
        return f64::INFINITY;
    }
    let thickness = sum * scale / short;
    if !(thickness > 0.0) {
        return f64::INFINITY;
    }
    let longest = w_heavy * scale / thickness;
    let shortest = w_light * scale / thickness;
    (thickness / shortest).max(longest / thickness)
}

/// Partition `rect` among `weights` using the squarified algorithm.
///
/// `result[i]` is the rect for `weights[i]` (input order preserved), all inside
/// `rect`. Areas are proportional to weights; a total weight of zero yields
/// zero-area rects at `rect.x, rect.y`.
pub fn squarify(weights: &[f64], rect: Rect) -> Vec<Rect> {
    let mut out = vec![Rect::default(); weights.len()];
    let mut order = Vec::new();
    squarify_into(weights, &mut out, &mut order, rect);
    out
}

/// [`squarify`] into caller-owned buffers.
///
/// Splitting this out lets [`layout_tree`] reuse one set of scratch buffers for
/// every interior node instead of allocating per node. `order` is scratch for
/// the descending-weight permutation; `out` is indexed like `weights`.
fn squarify_into(weights: &[f64], out: &mut [Rect], order: &mut Vec<u32>, rect: Rect) {
    debug_assert_eq!(weights.len(), out.len());
    debug_assert!(weights.len() <= u32::MAX as usize);
    // Everything not explicitly placed below — non-positive weights, and every
    // item of a degenerate container — is a zero-area rect at the origin.
    out.fill(Rect::new(rect.x, rect.y, 0.0, 0.0));
    let total: f64 = weights.iter().copied().filter(|w| *w > 0.0).sum();
    if !(total > 0.0) || !total.is_finite() || !(rect.w > 0.0) || !(rect.h > 0.0) {
        return;
    }
    let scale = rect.w * rect.h / total;
    if !(scale > 0.0) || !scale.is_finite() {
        return;
    }
    // Pack heaviest first: large items claim their rows early, which is what
    // keeps the rows — and the aspect ratios inside them — near square. The
    // sort is stable, so equal weights keep input order and two runs of the
    // same corpus produce bit-identical rects.
    order.clear();
    order.extend((0..weights.len() as u32).filter(|&i| weights[i as usize] > 0.0));
    order.sort_by(|&a, &b| {
        weights[b as usize]
            .partial_cmp(&weights[a as usize])
            .unwrap_or(Ordering::Equal)
    });

    let n = order.len();
    // Cursor plus leftover extents; everything is placed relative to what is
    // still unallocated, never rescaled against absolute positions, so no
    // rounding ever accumulates out of the container.
    let mut fx = rect.x;
    let mut fy = rect.y;
    let mut fw = rect.w;
    let mut fh = rect.h;
    let mut start = 0usize;
    while start < n {
        // The row runs along the shorter side and is as thick as the longer
        // side needs it to be, so `short` is what its items divide between them.
        let short = fw.min(fh);
        let long = fw.max(fh);
        if !(short > 0.0) {
            break;
        }
        // Extend the row while adding the next (lighter) item does not worsen
        // the worst aspect ratio in it: the classic squarify stopping rule.
        let heavy = weights[order[start] as usize];
        let mut sum = heavy;
        let mut count = 1usize;
        let mut best = row_worst(sum, heavy, heavy, short, scale);
        while start + count < n {
            let w = weights[order[start + count] as usize];
            let cand = row_worst(sum + w, heavy, w, short, scale);
            if cand > best {
                break;
            }
            best = cand;
            sum += w;
            count += 1;
        }
        // The last row holds every remaining item, and the remaining area is
        // exactly their area, so it takes the rest of the long axis outright
        // instead of leaving a rounding sliver unallocated.
        let last = start + count == n;
        let thickness = if last {
            long
        } else {
            (sum * scale / short).min(long)
        };
        let horizontal = fw >= fh;
        let mut cur = if horizontal { fy } else { fx };
        let mut rem = short;
        for k in start..start + count {
            let w = weights[order[k] as usize];
            // The row's final item takes the leftover length, so the row ends
            // exactly where it should; the `.min(rem)` clamp keeps rounding from
            // ever pushing an item past that end.
            let len = if k + 1 == start + count {
                rem
            } else {
                (w * scale / thickness).min(rem)
            };
            out[order[k] as usize] = if horizontal {
                Rect::new(fx, cur, thickness, len)
            } else {
                Rect::new(cur, fy, len, thickness)
            };
            cur += len;
            rem -= len;
        }
        if horizontal {
            fx += thickness;
            fw -= thickness;
        } else {
            fy += thickness;
            fh -= thickness;
        }
        start += count;
    }
}

/// Layout every node reachable from `src.root()` into `rect`.
///
/// The returned vec is indexed by `NodeId`, so `out[n]` is node `n`'s rect;
/// `out[src.root()] == rect`, every child rect is contained in its parent, and
/// siblings never overlap. Interior nodes use subtree-summed weights so a
/// directory's area equals the sum of its children's areas.
pub fn layout_tree<S: TreeSource + ?Sized>(src: &S, rect: Rect, opts: LayoutOptions) -> Vec<Rect> {
    let count = src.node_count();
    let mut out = vec![Rect::default(); count];
    let root = src.root();
    if root as usize >= count {
        return out;
    }
    // Subtree weights in one bottom-up pass, then a top-down pass that spends
    // them. Summing each subtree on demand instead would revisit every node
    // once per ancestor, which is quadratic on the deep chains this layout has
    // to survive; this buffer is one `f64` per node, allocated once.
    let mut sums = vec![0.0f64; count];
    subtree_sums(src, root, &mut sums);
    let mut scratch = Scratch::default();
    layout_node(src, root, rect, &opts, &sums, &mut out, &mut scratch);
    out
}

/// What a node contributes to its parent's share of the treemap.
///
/// A leaf weighs its own weight; an interior node weighs only what its children
/// contribute (the trait ignores its own weight), which is what makes a
/// directory's area exactly the sum of its children's areas.
fn own_weight<S: TreeSource + ?Sized>(src: &S, n: NodeId) -> f64 {
    if src.is_leaf(n) {
        src.weight(n).max(0.0)
    } else {
        0.0
    }
}

/// Fill `sums[n]` with subtree weights for every node reachable from `root`.
///
/// Iterative on purpose: an explicit stack keeps a 10k-deep chain of
/// single-child directories from overflowing the call stack.
fn subtree_sums<S: TreeSource + ?Sized>(src: &S, root: NodeId, sums: &mut [f64]) {
    let mut stack: Vec<(NodeId, u32)> = Vec::new();
    sums[root as usize] = own_weight(src, root);
    stack.push((root, 0));
    // Each frame is (node, index of its next unvisited child).
    while let Some(&(node, next)) = stack.last() {
        let children = src.children(node);
        if (next as usize) < children.len() {
            let child = children[next as usize];
            if let Some(top) = stack.last_mut() {
                top.1 = next + 1;
            }
            sums[child as usize] = own_weight(src, child);
            stack.push((child, 0));
        } else {
            stack.pop();
            if let Some(&(parent, _)) = stack.last() {
                let s = sums[node as usize];
                sums[parent as usize] += s;
            }
        }
    }
}

/// Buffers reused by every node the walk visits.
///
/// A node copies its children's allotments into `out` before they are queued,
/// so one set of buffers serves the entire traversal: the layout allocates a
/// bounded number of times — sized by the widest node, not by the tree —
/// instead of twice per interior node.
#[derive(Default)]
struct Scratch {
    weights: Vec<f64>,
    rects: Vec<Rect>,
    order: Vec<u32>,
}

/// Assign `rect` to node `n` and divide it among `n`'s children.
///
/// Iterative on purpose: pending subtrees live on the heap, so a chain of
/// single-child directories thousands deep cannot run the call stack out.
fn layout_node<S: TreeSource + ?Sized>(
    src: &S,
    root: NodeId,
    rect: Rect,
    opts: &LayoutOptions,
    sums: &[f64],
    out: &mut [Rect],
    scratch: &mut Scratch,
) {
    // A node is pushed once its rect is known, which its parent always is
    // first: order of traversal never affects the result.
    let mut pending: Vec<(NodeId, Rect)> = Vec::new();
    out[root as usize] = rect;
    pending.push((root, rect));
    while let Some((n, rect)) = pending.pop() {
        let children = src.children(n);
        if children.is_empty() {
            continue;
        }
        if rect.is_empty() {
            // No area to divide and nothing below can be drawn: the whole
            // subtree collapses onto this rect's origin, so every descendant
            // still gets its zero-area rect at its parent's origin.
            let collapsed = Rect::new(rect.x, rect.y, 0.0, 0.0);
            for &child in children {
                out[child as usize] = collapsed;
                pending.push((child, collapsed));
            }
            continue;
        }
        scratch.weights.clear();
        scratch
            .weights
            .extend(children.iter().map(|&c| sums[c as usize]));
        scratch.rects.resize(children.len(), Rect::default());
        squarify_into(
            &scratch.weights,
            &mut scratch.rects,
            &mut scratch.order,
            rect,
        );
        // A node whose allotment is too small is not subdivided: it and its
        // descendants collapse to zero-area rects at this node's origin, so a
        // pathological tree cannot produce slivers no one can ever zoom into.
        // The area it was allotted stays empty rather than being redistributed,
        // which is what keeps the cull cheap and deterministic.
        let collapsed = Rect::new(rect.x, rect.y, 0.0, 0.0);
        for (i, &child) in children.iter().enumerate() {
            let allotment = scratch.rects[i];
            let child_rect = if allotment.area() < opts.min_area || allotment.is_empty() {
                collapsed
            } else {
                allotment
            };
            out[child as usize] = child_rect;
            pending.push((child, child_rect));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The world the app lays out: a 2:3 container of unit area 1.5.
    const WORLD: Rect = Rect::new(0.0, 0.0, 1.0, 1.5);

    fn rel(a: f64, b: f64) -> f64 {
        (a - b).abs() / b.abs().max(f64::MIN_POSITIVE)
    }

    fn area_of(rects: &[Rect]) -> f64 {
        rects.iter().map(Rect::area).sum()
    }

    fn aspect(r: Rect) -> f64 {
        if r.w <= 0.0 || r.h <= 0.0 {
            f64::INFINITY
        } else {
            r.w.max(r.h) / r.w.min(r.h)
        }
    }

    /// Distinct weights, so an output rect can be tied back to its weight.
    fn varying(n: usize) -> Vec<f64> {
        (0..n).map(|i| 1.0 + ((i * 7) % 23) as f64).collect()
    }

    #[test]
    fn empty_input_gives_empty_output() {
        assert!(squarify(&[], WORLD).is_empty());
    }

    #[test]
    fn single_item_fills_the_container() {
        let out = squarify(&[42.0], WORLD);
        assert_eq!(out, vec![WORLD]);
    }

    #[test]
    fn non_positive_weights_get_zero_area() {
        let out = squarify(&[0.0, -3.0, 0.0], WORLD);
        for r in &out {
            assert_eq!(r.area(), 0.0);
            assert_eq!((r.x, r.y), (WORLD.x, WORLD.y));
        }
        // A zero-weight item among positive ones takes no area, and the rest
        // still tile the container between them.
        let out = squarify(&[5.0, 0.0, 3.0], WORLD);
        assert_eq!(out[1].area(), 0.0);
        assert!(rel(out[0].area(), WORLD.area() * 5.0 / 8.0) < 1e-9);
        assert!(rel(out[2].area(), WORLD.area() * 3.0 / 8.0) < 1e-9);
    }

    #[test]
    fn areas_conserve_and_stay_inside_the_container() {
        for &n in &[1usize, 2, 7, 100, 1000] {
            let out = squarify(&varying(n), WORLD);
            assert_eq!(out.len(), n);
            assert!(
                rel(area_of(&out), WORLD.area()) < 1e-9,
                "{n} items conserved {} vs {}",
                area_of(&out),
                WORLD.area()
            );
            for (i, r) in out.iter().enumerate() {
                assert!(r.area() > 0.0, "{n} items: item {i} has no area");
                assert!(WORLD.contains(r), "{n} items: item {i} escaped {r:?}");
            }
        }
    }

    #[test]
    fn siblings_never_overlap() {
        for &n in &[1usize, 2, 7, 100, 1000] {
            let out = squarify(&varying(n), WORLD);
            for i in 0..n {
                for j in i + 1..n {
                    let overlap = out[i].intersect(&out[j]).area();
                    assert!(overlap <= 1e-12, "{n} items: {i}/{j} overlap by {overlap}");
                }
            }
        }
    }

    #[test]
    fn area_follows_weight_through_an_input_permutation() {
        let mut weights: Vec<f64> = (1..=60).map(|i| i as f64).collect();
        // Deterministic shuffle: the packing order changes, the association
        // between an item and its weight must not.
        let mut state: u64 = 0x9E3779B97F4A7C15;
        for i in (1..weights.len()).rev() {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let j = (state >> 33) as usize % (i + 1);
            weights.swap(i, j);
        }
        let total: f64 = weights.iter().sum();
        let out = squarify(&weights, WORLD);
        for (i, w) in weights.iter().enumerate() {
            let expected = WORLD.area() * w / total;
            assert!(
                rel(out[i].area(), expected) < 1e-9,
                "item {i} weight {w}: {} vs {expected}",
                out[i].area()
            );
        }
    }

    #[test]
    fn equal_weights_stay_near_square() {
        let out = squarify(&[1.0; 100], WORLD);
        let ratios: Vec<f64> = out.iter().copied().map(aspect).collect();
        let worst = ratios.iter().copied().fold(0.0f64, f64::max);
        let mean = ratios.iter().sum::<f64>() / ratios.len() as f64;
        assert!(worst < 3.0, "worst aspect {worst}");
        assert!(mean < 1.6, "mean aspect {mean}");
    }

    // --- tree layout -------------------------------------------------------

    /// Arena tree for exercising `layout_tree` without a real corpus.
    #[derive(Default)]
    struct Synth {
        children: Vec<Vec<NodeId>>,
        weights: Vec<f64>,
        leaves: Vec<bool>,
        root: NodeId,
    }

    impl Synth {
        fn new() -> Self {
            let mut s = Self::default();
            s.weights.push(0.0);
            s.leaves.push(false);
            s.children.push(Vec::new());
            s.root = 0;
            s
        }

        fn dir(&mut self, parent: NodeId) -> NodeId {
            let id = self.push(0.0, false);
            self.children[parent as usize].push(id);
            id
        }

        fn file(&mut self, parent: NodeId, weight: f64) -> NodeId {
            let id = self.push(weight, true);
            self.children[parent as usize].push(id);
            id
        }

        fn push(&mut self, weight: f64, leaf: bool) -> NodeId {
            let id = self.children.len() as NodeId;
            self.children.push(Vec::new());
            self.weights.push(weight);
            self.leaves.push(leaf);
            id
        }

        fn all_nodes(&self) -> Vec<NodeId> {
            let mut seen = Vec::new();
            let mut stack = vec![self.root];
            while let Some(n) = stack.pop() {
                seen.push(n);
                stack.extend_from_slice(&self.children[n as usize]);
            }
            seen
        }

        fn leaves(&self) -> Vec<(NodeId, f64)> {
            self.all_nodes()
                .into_iter()
                .filter(|&n| self.leaves[n as usize])
                .map(|n| (n, self.weights[n as usize]))
                .collect()
        }
    }

    impl TreeSource for Synth {
        fn node_count(&self) -> usize {
            self.children.len()
        }

        fn root(&self) -> NodeId {
            self.root
        }

        fn children(&self, n: NodeId) -> &[NodeId] {
            &self.children[n as usize]
        }

        fn weight(&self, n: NodeId) -> f64 {
            self.weights[n as usize]
        }

        fn is_leaf(&self, n: NodeId) -> bool {
            self.leaves[n as usize]
        }
    }

    /// Dirs with file children: a 4-deep chain, a single-child dir, a dir with
    /// 200 children and an empty dir.
    fn hierarchy() -> Synth {
        let mut s = Synth::new();
        let root = s.root;
        let three = s.dir(root);
        s.file(three, 5.0);
        s.file(three, 3.0);
        s.file(three, 2.0);
        let lonely = s.dir(root);
        s.file(lonely, 7.0);
        let d2 = s.dir(root);
        let d3 = s.dir(d2);
        let d4 = s.dir(d3);
        s.file(d4, 4.0);
        let wide = s.dir(root);
        for i in 0..200 {
            s.file(wide, 1.0 + (i % 17) as f64);
        }
        s.dir(root); // empty directory: zero subtree weight
        s
    }

    #[test]
    fn hierarchy_nests_children_inside_parents() {
        let src = hierarchy();
        let out = layout_tree(&src, WORLD, LayoutOptions::default());
        assert_eq!(out.len(), src.node_count());
        assert_eq!(out[src.root() as usize], WORLD);
        for n in src.all_nodes() {
            let children = src.children(n);
            if children.is_empty() {
                continue;
            }
            let parent = out[n as usize];
            let mut summed = 0.0;
            for &c in children {
                let child = out[c as usize];
                assert!(parent.contains(&child), "child {c} escaped parent {n}");
                summed += child.area();
            }
            // A directory's area is the sum of its children's, within rounding.
            assert!(
                rel(summed, parent.area()) < 1e-9,
                "node {n}: children sum {summed} vs {}",
                parent.area()
            );
            for i in 0..children.len() {
                for j in i + 1..children.len() {
                    let overlap = out[children[i] as usize]
                        .intersect(&out[children[j] as usize])
                        .area();
                    assert!(overlap <= 1e-12, "siblings under {n} overlap by {overlap}");
                }
            }
        }
    }

    #[test]
    fn heavier_leaves_get_at_least_as_much_area() {
        let src = hierarchy();
        let out = layout_tree(&src, WORLD, LayoutOptions::default());
        let leaves = src.leaves();
        for &(heavy, hw) in &leaves {
            for &(light, lw) in &leaves {
                if hw <= lw {
                    continue;
                }
                let (ha, la) = (out[heavy as usize].area(), out[light as usize].area());
                assert!(
                    ha >= la * (1.0 - 1e-9),
                    "leaf {heavy} (w={hw}) got {ha} < leaf {light} (w={lw}) {la}"
                );
            }
        }
    }

    #[test]
    fn min_area_culls_deep_nodes_without_inflating_ancestors() {
        let mut src = Synth::new();
        let root = src.root;
        let big = src.dir(root);
        let small = src.dir(root);
        let heavy = src.file(big, 1000.0);
        let light = src.file(big, 1.0);
        // A deep chain under `small`, all of which must collapse to zero.
        let mut chain = vec![small];
        for _ in 0..5 {
            let next = src.dir(*chain.last().expect("non-empty"));
            chain.push(next);
        }
        let tiny = src.file(*chain.last().expect("non-empty"), 1.0);

        let rect = Rect::new(0.0, 0.0, 1.0, 1.0);
        let opts = LayoutOptions { min_area: 0.01 };
        let out = layout_tree(&src, rect, opts);
        assert_eq!(out[root as usize], rect);
        // `big` weighs its two files: 1001 out of the root's 1002.
        assert!(rel(out[big as usize].area(), 1001.0 / 1002.0) < 1e-9);
        // The tiny dir, everything under it, and the light file are below
        // `min_area` and are not drawn at all.
        for &n in chain.iter().chain(std::iter::once(&tiny)) {
            assert_eq!(out[n as usize].area(), 0.0, "node {n} was not culled");
        }
        assert_eq!(out[light as usize].area(), 0.0);
        assert!(out[heavy as usize].area() > 0.9);
        for n in src.all_nodes() {
            let children = src.children(n);
            if children.is_empty() {
                continue;
            }
            let summed: f64 = children.iter().map(|&c| out[c as usize].area()).sum();
            // Culled subtrees leave their allotted space empty; nothing is ever
            // handed more area than its parent owns.
            assert!(
                summed <= out[n as usize].area() * (1.0 + 1e-9),
                "node {n}: children sum {summed} exceeds {}",
                out[n as usize].area()
            );
            // Where nothing was culled underneath, the tiling is still exact.
            if children.iter().all(|&c| out[c as usize].area() > 0.0)
                && out[n as usize].area() > 0.0
            {
                assert!(rel(summed, out[n as usize].area()) < 1e-9, "node {n}");
            }
        }
    }

    #[test]
    fn layout_is_deterministic() {
        let src = hierarchy();
        let a = layout_tree(&src, WORLD, LayoutOptions::default());
        let b = layout_tree(&src, WORLD, LayoutOptions::default());
        let bits = |v: &[Rect]| {
            v.iter()
                .map(|r| (r.x.to_bits(), r.y.to_bits(), r.w.to_bits(), r.h.to_bits()))
                .collect::<Vec<_>>()
        };
        assert_eq!(bits(&a), bits(&b));
    }

    #[test]
    fn deep_chain_of_single_child_dirs_completes() {
        for depth in [1000usize, 10_000] {
            let mut src = Synth::new();
            let root = src.root;
            let mut cur = root;
            for _ in 0..depth {
                cur = src.dir(cur);
            }
            src.file(cur, 1.0);
            let out = layout_tree(&src, WORLD, LayoutOptions::default());
            assert_eq!(out.len(), src.node_count());
            // An only child inherits its parent's rect exactly.
            for n in src.all_nodes() {
                assert_eq!(out[n as usize], WORLD, "depth {depth}: node {n} drifted");
            }
        }
    }

    #[test]
    fn empty_tree_lays_out_nothing() {
        let src = Synth {
            children: Vec::new(),
            weights: Vec::new(),
            leaves: Vec::new(),
            root: 0,
        };
        assert!(layout_tree(&src, WORLD, LayoutOptions::default()).is_empty());
    }
}
