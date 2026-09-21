# treed — a spatial text editor

The whole codebase is laid out once as a squarified treemap and rendered on the
GPU. Zoom out and you see 109 million lines of Chromium as a labelled map; zoom
in far enough and the same rectangles become source code you can edit.

Built on `wgpu` 30 (Metal on macOS), `winit`, `fontdue`, `ropey`, `rayon`.

```
treed /path/to/chromium      # open the spatial editor
```

## Controls

| Input | Action |
| --- | --- |
| wheel / pinch / two-finger scroll | zoom about the cursor (continuous, no level snapping) |
| drag | pan — from anywhere, including on top of a cell (a drag is never a click) |
| drag inside an open file | select text |
| click a cell | focus it and fly the camera to fit the rectangle (the click is decided on release, so starting a drag on a cell pans instead of selecting it) |
| click the focused cell again, or `Enter` / `E` | **open** it: zoom straight to the scale where its code is readable, then edit |
| typing | edits the focused file (only once it is open) |
| `Ctrl`/`Cmd`-`S` | save (rewrites the file, updates its size, relayouts the map) |
| `Ctrl`/`Cmd`-`Z`, `Ctrl`/`Cmd`-`Shift`-`Z` | undo / redo (typing runs merge, like a normal editor) |
| `Ctrl`/`Cmd`-`A` | select all · arrows, `Alt`-arrows, Home/End, PageUp/Down, Backspace, Delete, Tab |
| `F` / `Space` | fit the whole corpus |
| `Esc` | leave edit mode, then zoom out one level |
| `G` | go to the containing directory · `+`/`-` zoom |

Nothing is written to disk without an explicit save, so navigating a 464k-node
tree can never corrupt it.

## Measured

Both corpora on an M2 Pro (10 cores, 16 GB), 2560x1440, 600 scripted frames
(wheel the whole map, zoom into the largest file, pan at text scale, mid level,
zoom back out); `--bench` reports a cold pass and a warm pass.

| | Chromium 153 checkout | synthetic corpus |
| --- | --- | --- |
| corpus | **424k files · 40.3k dirs · 109,193,246 lines · 5.48 GB** | 40k files · 6k dirs · 51,000,000 lines · 2.13 GB |
| index (scan + line count) | 8.9 s warm, 14.7 s cold | 0.5 s |
| treemap layout | 13 ms for 464k nodes | 1–2 ms |
| frame time, warm | mean **2.27 ms** · p99 **6.32 ms** (76% of the 120 Hz budget) | mean 1.27 ms · p99 3.79 ms |
| frame time, cold | mean 2.91 ms · p99 8.41 ms | mean 1.68 ms · p99 4.28 ms |
| fully zoomed-out view | 4.49 ms mean, p99 5.41 ms | 2.37 ms mean |
| peak instances | 13.6k quads + 20.4k glyphs | 7.2k quads |
| memory | **242 MB** resident | 70 MB resident |

The interactive window renders at a sustained, vsync-locked **120.0 fps** at
3024x1834 (Retina 2x) on this machine — `treed --window-frames 400 .` prints it.

Two honest caveats in those numbers:

* the cold pass contains one ~34 ms frame: first touch of the file pages, not
  steady-state cost (a warm pass of the identical camera path is in the same
  table);
* at the fully zoomed-out view the smallest *drawn* cell is ~10x10 px. Subtree
  aggregates below that are drawn as one cell coloured by their dominant
  descendant, which is what keeps a 464k-node frame at 4.5 ms. Zooming in
  resolves whatever was aggregated.

Scan time, for comparison with the tweet: that reference tool reportedly spent
~2 minutes indexing Chromium. This one spends 9–15 s because it does one
`readdir` walk plus a streaming newline count over 5.48 GB and nothing else —
no content hashing, no parsing, no git history. The line totals also differ
(109M here vs 51M there), most likely because this counts every non-binary file
while the reference probably excluded vendored third-party trees. Both numbers
are I/O bound; the difference is work done per file, not cleverness.

## Design

The hard requirement is that zoom spans ~10 orders of magnitude — from the whole
corpus down to a single character — without the renderer losing precision or
touching the corpus per frame.

**`f64` world space, screen-space instancing.** The treemap is laid out once in a
normalized `[0,1]²` `f64` world (`layout.rs`, squarified treemap). A leaf of a
464k-node corpus is ~1e-9 of that world, which `f32` cannot represent once it
sits away from the origin. So every frame the CPU transforms the *visible* set
from world space into screen-space pixel quads in `f64` and uploads those; the
shaders only ever work in pixels (`camera.rs`, `render.rs`). Precision therefore
never degrades, and culling is a plain AABB test.

**One traversal, four zoom behaviours** (`render.rs`):

* cell under ~10x10 px → one filled quad (aggregate mip, coloured by the subtree's
  dominant descendant so the map still reads as a language map);
* larger → outline + name label, with labels placed biggest-cell-first on an
  occupancy grid so nested cells never overprint each other;
* focused text file before exact reading scale → a compact, clipped **code
  overview**: up to 96 evenly sampled source rows at 10 logical px. It makes a
  file-fit view visibly code-like without placing thousands of source rows at
  sub-pixel positions;
* exact text — once glyphs would be ≥ 11 logical px tall. This preserves true
  source line positions and is the only LOD that accepts caret placement and
  edits.

**A line band is the cell's height divided by its line count**, so a file's lines
fill its rectangle exactly and the treemap's areas stay meaningful. When a cell
is wider than the viewport its text origin pins just inside the screen edge, so
zooming into a large file shows column 0 instead of scrolling it off.

**Glyphs** are rasterised once at 48 px into a signed-distance-field atlas
(exact Felzenszwalb Euclidean distance transform, `gfx/glyph.rs`), so text is
crisp from 11 px to hundreds of pixels tall off one 1 MB `R8Unorm` texture.

**Text is mapped lazily** (`corpus/lines.rs`): only files the camera is deep
enough to draw get `mmap`ed, each with a `u32` line-start table, behind an LRU
byte budget. That is why 109M lines cost 64 MB of mapped text and 242 MB total
instead of gigabytes.

**Colour never uses `powf` in the hot path** — the sRGB transfer function is a
256-entry table, and per-node palette keys and aggregate colours are cached
(`agg_colors`, `ext_keys`). The walk is memory-latency bound, so per-frame work
is minimised, not just per-node arithmetic.

## Commands

```
treed ROOT                            # the editor
treed --gen 51000000 /tmp/corpus      # synthetic corpus (--files, --dirs, --seed)
treed --bench 600 ROOT                # headless frame-time benchmark, cold+warm
treed --shot DIR --views "root;top:0,30" ROOT   # PNGs of scripted views
treed --window-frames 400 ROOT        # real window for 400 frames, then report
treed --drag-probe 1200,500,220,-90 ROOT         # scripted press/drag/release, reports what it did
```

`--drag-probe` drives the real input handlers (`x,y,dx,dy`; a negative `dy` first
opens the file under the press point), so click-vs-drag behaviour is verifiable
without a human. Verified: a 180 px drag over a cell pans, leaves focus alone and
queues no camera move; a zero-movement press focuses the cell and animates the
camera; the same drag inside an open file selects `chars 9425..9507` and does not
pan.

`--shot` views: `root`, `x,y,zoom`, `file:IDX[,BAND]`, `top:N[,BAND]` (Nth largest
file), `path:REL[,BAND]` (BAND = pixels per source line). `--ui-scale` sets target
pixels per logical pixel for headless runs (2.0 reproduces a Retina window);
`--edit REL` opens a file so screenshots include the caret and selection.

## Layout

```
src/camera.rs        f64 world <-> screen, zoom/pan/fit
src/layout.rs        squarified treemap over the corpus tree
src/corpus/          scan (+ line counting), generator, lazy mmap text
src/gfx/             device setup, quad pipeline, SDF glyph atlas
src/render.rs        per-frame scene assembly, LOD, labels, editor chrome
src/hud.rs           panels, telemetry, RSS probe
src/text/buffer.rs   rope-backed single-file buffer (selection, undo/redo, save)
src/app.rs           window, input, camera animation, edit mode
```

## Limitations

* Editing is armed, not implicit: keystrokes reach a buffer only after `Enter`,
  `E`, or a second click on the focused cell.
* One edit buffer at a time; focusing another *modified* file is refused until
  you save it.
* Saving recomputes the whole layout (13 ms for Chromium) and re-maps that file.
* Only ASCII is in the atlas: non-ASCII source characters render as a hollow box.
  Menlo maps some non-ASCII codepoints to surprising glyphs through `fontdue`, so
  the interface itself stays ASCII.
* Overlong lines are clipped at the cell edge unless the font can shrink to fit
  them; below the readable threshold the cell shows no text at all.
* The `--bench` cold pass is not steady state; use the warm pass to judge 120 Hz.
