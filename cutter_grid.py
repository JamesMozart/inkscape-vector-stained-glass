import numpy as np
import math

from seed_helper import generate_seeds
from geometry_helper import grid_mask_to_polygon
from seed_helper import seed_weights

# ---------- Metro tile cut ----------
def _metro_score_grid(img_small, rng, gw, gh, bias_type):
    """Build a (gh, gw) score map in [0, 1] used to scale tile sizes.

    - 'edges'      : gradient magnitude, strong edges -> high score -> bigger tiles
    - 'brightness' : brighter pixels -> high score -> bigger tiles
    - else         : random uniform score
    """
    weights = seed_weights(img_small, rng, bias_type)
    if weights is None:
        return rng.uniform(size=(gh, gw))
    weights /= weights.max()
    raw = 1.0 - weights

    # Downsample to grid resolution with block mean (crop to multiple of gw/gh)
    hh, ww = raw.shape
    ys = (np.arange(gh + 1) * hh / gh).astype(np.int64); ys[-1] = hh
    xs = (np.arange(gw + 1) * ww / gw).astype(np.int64); xs[-1] = ww
    sums = np.add.reduceat(np.add.reduceat(raw, ys[:-1], axis=0), xs[:-1], axis=1)
    counts = np.outer(np.diff(ys), np.diff(xs))
    scores = sums / np.maximum(counts, 1)
    # norm
    scores -= scores.min()
    scores /= scores.max() + 1e-12
    return scores

def metro_cut_cells(img_small, pal_indices, n_palette, palette, w, h, n_seeds, manual_seeds, rng,
                    bias_type):
    """Generate Metro-style rectangular tiles covering [0,w]x[0,h].

    Strategy:
      1. Estimate a low-res grid (gw, gh) from (w, h) aspect and n_seeds.
      2. Place max-size tiles at manual_seeds (pre-occupied).
      3. Fill the grid with Metro rectangles in integer grid units:
         batch candidates -> sort by area desc -> greedy vectorized placement
         -> integral-image hole fill.
      4. Scale grid rectangles back to (w, h) float coordinates.
    """
    w = float(w)
    h = float(h)
    if w < 1 or h < 1 or n_seeds < 1:
        return []

    # ---- 1. Low-res grid size from aspect ratio and n_seeds ----
    aspect = w / max(h, 1e-6)
    gw = max(2, int(round(math.sqrt(n_seeds * aspect))))
    gh = max(2, int(round(n_seeds / gw)))
    gw = max(2, min(gw, int(w)))
    gh = max(2, min(gh, int(h)))

    min_side = 1
    max_side = 3
    min_long = 1
    max_long = max_side
    min_short = 1
    max_short = max_side

    cand_tiles = np.column_stack([
        np.repeat(np.arange(min_long, max_long + 1), max_long - min_long + 1),
        np.tile(np.arange(min_short, max_short + 1), max_short - min_short + 1),
    ])
    areas = cand_tiles.prod(axis=1)
    cand_tiles = cand_tiles[np.argsort(areas)]

    occupied = np.zeros((gh, gw), dtype=bool)
    placed = []          # (x, y, rw, rh) in grid units
    occupied_area = 0

    # ---- 2. Pre-place max-size tiles at manual seeds ----
    if manual_seeds is not None and len(manual_seeds) > 0:
        seeds = np.asarray(manual_seeds, dtype=np.float64)
        # manual_seeds are in (w, h) float coordinates -> grid units
        g_seeds = np.clip(seeds * (gw / w, gh / h), (0, 0), (gw - 1, gh - 1)).astype(np.int64)

        # max-size tile: square max_side x max_side (clamped to grid)
        tw = min(max_side, gw)
        th = min(max_side, gh)

        for cx, cy in g_seeds:
            # center the tile on the seed where possible
            xi = int(cx - tw // 2)
            yi = int(cy - th // 2)
            xi = max(0, min(xi, gw - tw))
            yi = max(0, min(yi, gh - th))
            region = occupied[yi:yi + th, xi:xi + tw]
            if region.any():
                # try to slide to a free spot near the seed
                best = None
                best_d = None
                for dy in range(-th, th + 1):
                    for dx in range(-tw, tw + 1):
                        nx = xi + dx
                        ny = yi + dy
                        if nx < 0 or ny < 0 or nx + tw > gw or ny + th > gh:
                            continue
                        if occupied[ny:ny + th, nx:nx + tw].any():
                            continue
                        d = dx * dx + dy * dy
                        if best_d is None or d < best_d:
                            best_d = d
                            best = (nx, ny)
                if best is None:
                    continue
                xi, yi = best
            occupied[yi:yi + th, xi:xi + tw] = True
            occupied_area += tw * th
            placed.append((xi, yi, tw, th))

    total_area = gw * gh

    # ---- 3. Batch-generate integer-grid candidates ----
    n_cand = int(min(max(n_seeds * 12, 400), 200_000))
    horiz = rng.random(n_cand) < 0.5

    x = (rng.random(n_cand) * gw).astype(np.int64)
    y = (rng.random(n_cand) * gh).astype(np.int64)

    score_grid = _metro_score_grid(img_small, rng, gw, gh, bias_type)
    score = score_grid[y, x]
    # pick tiles by score
    tile = cand_tiles[np.floor(score * len(cand_tiles)).astype(np.int64)]
    long_side = tile[:,0]
    short_side = tile[:,1]

    rw = np.where(horiz, long_side, short_side)
    rh = np.where(horiz, short_side, long_side)

    rw = np.minimum(tile[:,0], gw)
    rh = np.minimum(tile[:,1], gh)
    
    # realign to center
    x -= rw // 2
    y -= rh // 2

    valid = (x >= 0) & (x + rw <= gw) & (y >= 0) & (y + rh <= gh)
    x, y, rw, rh = x[valid], y[valid], rw[valid], rh[valid]
    n_cand = len(rw)
    if n_cand == 0 and not placed:
        return []

    # ---- 4. Greedy placement on the low-res grid ----
    max_rects = max(n_seeds * 6, 200)

    for i in range(len(rw)):
        if len(placed) >= max_rects:
            break
        if occupied_area >= total_area * 0.985:
            break
        xi, yi, wi, hi = int(x[i]), int(y[i]), int(rw[i]), int(rh[i])
        region = occupied[yi:yi + hi, xi:xi + wi]
        if region.any():
            continue
        occupied[yi:yi + hi, xi:xi + wi] = True
        occupied_area += wi * hi
        placed.append((xi, yi, wi, hi))

    # ---- 5. Vectorized hole fill via integral image ----
    fill_size = max(1, min_side)
    if fill_size < gw and fill_size < gh:
        integral = np.zeros((gh + 1, gw + 1), dtype=np.int32)
        np.cumsum(occupied, axis=0, out=integral[1:, 1:])
        np.cumsum(integral[1:, 1:], axis=1, out=integral[1:, 1:])

        ys = np.arange(0, gh - fill_size + 1, fill_size)
        xs = np.arange(0, gw - fill_size + 1, fill_size)
        YY, XX = np.meshgrid(ys, xs, indexing="ij")
        Y2 = YY + fill_size
        X2 = XX + fill_size
        block_sum = (integral[Y2, X2] - integral[YY, X2]
                     - integral[Y2, XX] + integral[YY, XX])
        ey, ex = np.where(block_sum == 0)
        for k in range(len(ey)):
            yi = int(ys[ey[k]]); xi = int(xs[ex[k]])
            if occupied[yi:yi + fill_size, xi:xi + fill_size].any():
                continue
            occupied[yi:yi + fill_size, xi:xi + fill_size] = True
            placed.append((xi, yi, fill_size, fill_size))

    # ---- 6. Scale grid rects -> (w, h) float polygons ----
    if not placed:
        return []
    ratio = (w / gw, h / gh)
    polys = [
        np.array([
            [xi, yi],
            [xi + wi, yi],
            [xi + wi, yi + hi],
            [xi, yi + hi],
        ], dtype=np.float64) * ratio
        for (xi, yi, wi, hi) in placed
    ]
    
    return polys


# ---------- maze cut ----------
def tetris_cut_cells(img_small, pal_indices, n_palette, palette, w, h, n_seeds, manual_seeds, rng,
                   bias_type, seeds_per_block=5, wall_thickness_ratio=0.5, output_walls=False):
    if len(manual_seeds) > 0:
        centers = manual_seeds
    else:
        centers = generate_seeds(w, h, n_seeds // seeds_per_block, img_small, rng, bias_type)

    # ---- 1. Low-res grid from aspect ratio and n_seeds ----
    aspect = w / max(h, 1e-6)
    gw = max(2, int(round(math.sqrt(n_seeds * aspect))))
    gh = max(2, int(round(n_seeds / gw)))
    gw = max(2, min(gw, int(w)))
    gh = max(2, min(gh, int(h)))

    cell_w = w / gw
    cell_h = h / gh

    centers = np.unique((centers * (gw, gh) / (w, h)).astype(np.int64), axis=0)
    walls_x = np.ones((gw - 1, gh), dtype=bool)
    walls_y = np.ones((gw, gh - 1), dtype=bool)

    covered = np.full((gw, gh), -1) # -1 = uncovered, >= 0 are covered by centers[i]
    covered[centers[:,0], centers[:,1]] = np.arange(len(centers))

    paths = [[c] for c in centers]
    directions = np.asarray([
        [1,0],
        [0,1],
        [-1,0],
        [0,-1]
    ])

    has_new_covered = True
    while has_new_covered:
        has_new_covered = False
        for i, p in enumerate(paths):
            if len(p) > seeds_per_block:
                continue
            for k in reversed(range(len(p))):
                pos = p[k]
                cand = pos + directions
                cand_x = cand[:, 0]
                cand_y = cand[:, 1]
                inbound = (cand_x >= 0) & (cand_x < gw) & (cand_y >= 0) & (cand_y < gh)
                cand = cand[inbound]
                cand_x = cand_x[inbound]
                cand_y = cand_y[inbound]
                cand = cand[covered[cand_x, cand_y] == -1]
                if len(cand) == 0:
                    continue
                new_pos = rng.choice(cand)
                p.append(new_pos)
                covered[*new_pos] = i
                has_new_covered = True
                # break wall
                wall_i = np.minimum(pos, new_pos)
                if pos[0] != new_pos[0]:
                    walls_x[*wall_i] = False
                else:
                    walls_y[*wall_i] = False
                break

    paths = [np.asarray(p) for p in paths]

    gx, gy = np.nonzero(covered == -1)
    for x, y in zip(gx.ravel(), gy.ravel()):
        paths.append(np.asarray([[x, y]]))
    
    polygons = [grid_mask_to_polygon(p[:,0], p[:,1]) * (cell_w, cell_h) for p in paths]

    # output walls
    if output_walls:
        t = max(1.0, min(cell_w, cell_h) * wall_thickness_ratio)
        half = t * 0.5

        cx, cy = np.nonzero(walls_x)
        x = (cx + 1) * cell_w
        y = (cy + 1) * cell_h
        y0 = cy * cell_h
        y1 = (cy + 1) * cell_h
        xs = np.stack([x - half, x + half, x + half, x - half], axis=1)
        ys = np.stack([y0, y0, y1, y1], axis=1)

        polygons.extend(np.stack([xs, ys], axis=-1))

        cx, cy = np.nonzero(walls_y)
        x = (cx + 1) * cell_w
        y = (cy + 1) * cell_h
        x0 = cx * cell_w
        x1 = (cx + 1) * cell_w
        xs = np.stack([x0, x1, x1, x0], axis=1)
        ys = np.stack([y - half, y - half, y + half, y + half], axis=1)

        polygons.extend(np.stack([xs, ys], axis=-1))
    
    return polygons


# ----------- exports -------------
class CutterGrid:
    CELL_SHAPES = ["metro", "maze", "tetris"]

    @classmethod
    def cut(cls, cell_shape, img_small, pal_indices, n_palette, palette, w, h, n_seeds, manual_seeds, rng,
                bias_type):
        if cell_shape == "metro":
            polygons = metro_cut_cells(
                img_small, pal_indices, n_palette, palette, w, h, n_seeds, manual_seeds, rng,
                bias_type=bias_type
            )
        elif cell_shape == "maze":
            polygons = tetris_cut_cells(
                img_small, pal_indices, n_palette, palette, w, h, n_seeds, manual_seeds, rng,
                bias_type=bias_type, seeds_per_block=15, output_walls=True
            )
        elif cell_shape == "tetris":
            seeds_per_block = 4
            polygons = tetris_cut_cells(
                img_small, pal_indices, n_palette, palette, w, h, n_seeds * seeds_per_block, manual_seeds, rng,
                bias_type=bias_type, seeds_per_block=seeds_per_block
            )
        else:
            polygons = []

        return polygons