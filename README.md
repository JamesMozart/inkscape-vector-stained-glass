# Inkscape Vector Stained Glass

![Example output](example/example_butterflies.png)

Turn a photo into a handmade stained-glass window: pick an image, choose
how it gets cut — organic shards, sharp triangles, knife slashes,
city-grid tiles, blooming petals, or river swirls — and watch it break
into panes of color outlined in dark lead, each tinted from the original
so the whole composition stays intact. Pure vector, infinitely scalable,
fully editable.

![Example output](example/example.png)
**Slash Dimension (knife cut)**
![Example output](example/example_slash.png)
**Bullet holes**
![Example output](example/example_bullet_hole.png)
**Flowers (larger number of seeds for better detail)**
![Example output](example/example_flower.png)
**Voronoi with River swirl distortion**
![Example output](example/example_river.png)
**Metro (rectangular tiling, delete some cells to open some windows on it)**
![Example output](example/example_metro.png)
**Splinters**
![Example output](example/example_splinters.png)
**Crystals (faceted shards radiating from focal points)**
![Example output](example/example_crystals.png)
**Poster wall**
![Example output](example/example_poster_wall.png)

## Features

- Varies cell shapes:
  - `voronoi` — organic polygonal cells from Poisson-disk / edge-weighted / brightness-weighted seeds
  - `triangles` — Delaunay-based triangular cells with snapped boundary points
  - `quads` — Delaunay triangulation followed by pairing adjacent triangles into
  quads
  - `knife_cut` — "Slash Dimension" style sparse perpendicular-bisector cuts between nearest same-color region centroids
  - `metro` — Metro-style rectangular tiles on an integer grid; tile sizes are modulated by image score (edges / brightness), filled greedily by area and hole-filled to cover the canvas
  - `flowers` — two-level radial Voronoi: first partition the image into
  several large regions, then place ring-shaped "petal" seeds
  inside each region (radius grows quadratically outward with angular
  jitter) and re-run Voronoi to get flower-like radial cells.
  - `splinters` — sequential "wood splinter" cut: seeds are generated
  (Poisson-disk or bias-weighted), then processed one by one; each seed
  splits the polygon that currently contains it with a random-angle line
  passing through the seed, keeping both halves. Later seeds land in
  smaller shards, producing thin, angular splinter-like panes.
  - `crystals` — "crystal / faceted glass" cut: a small number of
  *attractor* centers are placed, then a
  regular grid of seeds is pushed away from those centers. Voronoi on the displaced seeds
  produces elongated, radially-stretched shards that look like
  crystalline facets radiating from the attractors.
  - `poster_wall` — "poster wall / tiled collage" cut: Voronoi cells are
  each replaced by their axis-aligned bounding box (a rectangle), so the
  canvas is filled with stacked rectangular
  "posters" of varying sizes and aspect ratios, like pasted flyers on a
  wall.
  - `pebbles` — smooth, rounded pebble-like cells with soft, organic outlines
  - `awns` — spiky ear-like bursts radiating from focal points, with fine pointed tips
  - `crusaders` — bold cross-shaped cuts that split the canvas into strong geometric panes
  - `rampart` — fortress-like concentric bands and notched edges around selected centers
  - `bubbles` — soap-bubble style: circles grow step by step from seed points, packing the canvas with round, softly overlapping panes
  - `folding_fans` — sector-shaped cells grow outward from seed points, each sector split into thin radial ribs so the result looks like an opened folding fan
  - `maze` — a grid of cells is built with walls between every
  pair of neighbours; walls are then randomly knocked down only when the two
  cells are not yet connected, so the maze stays acyclic and
  fully connected. Remaining walls are drawn as thin rectangular panes.
  - `hearts` — heart-shaped cells packed across the canvas, each pane tinted from the photo underneath so the whole picture reads as a mosaic of little hearts
  - `butterflies` — butterfly-shaped cells packed across the canvas, each
  pane tinted from the photo underneath so the whole picture reads as a
  mosaic of fluttering butterflies
  - `shuriken` — shuriken-shaped cells (four-pointed throwing-star outlines) packed across the canvas, each pane tinted from the photo underneath so the whole picture reads as a mosaic of ninja stars.
  - `gears` — gear-shaped cells (toothed discs with slightly varying tooth counts and radii) packed across the canvas, each pane tinted from the photo underneath so the whole picture reads as a mosaic of interlocking gears.
  - `maples` — maple-leaf-shaped cells (palmate lobed outlines) packed across the canvas, each pane tinted from the photo underneath so the whole picture reads as a mosaic of maple leaves.
  - `biscuits` — biscuit-shaped cells with a gently rippled outline (an
  ellipse modulated by a low-frequency cosine plus a wavy edge term), packed
  across the canvas and tinted from the photo underneath for a warm
  cookie-mosaic look
  - `glass_facade` — the canvas is broken into long horizontal/vertical panes like the glass curtain wall of a skyscraper.
  - `bullet_hole` — bullet-impact glass: impact points each
  radiate a ring of random-angle cracks outward, slicing nearby panes
  into sharp wedge and triangular shards, giving a shattered-glass
  look with radiating fracture lines.
- Optional seed biasing:
  - `none` — uniform Poisson-disk sampling
  - `edges` — seeds concentrated on strong image edges
  - `brightness` — seeds biased toward darker areas; also boosts dark regions during cell selection
  - `saliency` — seeds concentrated on visually salient regions (high-contrast /
    attention-grabbing areas)

## Requirements

- Inkscape 1.x

## Install

1. Copy folder into your Inkscape extensions directory:
   - Linux: `~/.config/inkscape/extensions/`
   - macOS: `~/Library/Application Support/org.inkscape.Inkscape/config/inkscape/extensions/`
   - Windows: `%APPDATA%\inkscape\extensions\`
2. Restart Inkscape.

## Usage

Get the zip file from [lastest releases](releases), and unzip it.
Copy the folder of this extension into your Inkscape extensions directory:

- **Linux:** `~/.config/inkscape/extensions/`
- **Windows:** `%APPDATA%\inkscape\extensions\`
- **macOS:** `~/Library/Application Support/org.inkscape.Inkscape/config/inkscape/extensions/`

If you're updating from an older version of this extension, please delete the older version.

Restart Inkscape. Requires Inkscape 1.x (Python 3 + `inkex`).

Open **Extensions → Render → Vector Stained Glass**.

## Options

| Option         | Type   | Default   | Description                                                                                     |
| -------------- | ------ | --------- | ----------------------------------------------------------------------------------------------- |
| `cell_shape`   | choice | `voronoi` | see `Features` above |
| `n_colors`     | int    | `12`      | Palette size for color quantization (4–32).                                                     |
| `n_seeds`      | int    | `600`     | Number of cells (seeds / target triangles). Capped internally at `w*h/100`.                      |
| `stroke_width` | float  | `2.0`     | Outline stroke width between cells (0.5–10).                                                    |
| `bias_type`    | choice | `none`    | Seed biasing: `none` (uniform), `edges` (edge-aware), `brightness` (sparser in brighter areas).       |
| `random_seed`  | int    | `42`      | RNG seed for reproducible results.                                                              |
| `blur_size`    | int    | `0`       | Median pre-processing blur size in pixels (0 disables). Forced to odd values.                   |
| `max_dim`      | int    | `300`     | Max dimension (px) of the downscaled copy used for processing (16–1080).                        |
| `clip_to_image`      | bool    | `False`     | clip the whole result to the image bounds |
| `vertex_distortion`      | str    | `none`     | apply distortion to polygon after generation |
| `distortion_strength`      | float    | `1.0`     | strength of vertex distortion |
| `noise_scale`      | float    | `1.0`     | noise scale of vertex distortion, only for simplex, fbm, turbulence |

## License

MIT