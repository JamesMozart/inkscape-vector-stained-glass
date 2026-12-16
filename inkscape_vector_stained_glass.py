#!/usr/bin/env python3
import inkex
import numpy as np
import math
import io
import base64
import os
from PIL import Image, ImageFilter

from inkex.units import convert_unit

from image_helper import pil_quantize_indices, same_color_components, component_representative_points_dt, simple_saliency, thread_pool
from geometry_helper import clip_polygon_halfplane_both_batch, clip_polygon_rect, solve_linear_abc, simplify_poly, snap_points_to_rect,\
    dedupe_points, ray_polygon_intersections, polygon_area_batch, polygon_centroid_batch, voronoi_batch, delaunay_triangulate,\
    grid_mask_to_polygon, UnionFind, clip_polygon_halfplane_crack_batch


def _boundary_points(w, h, spacing):
    """Add points along the four rectangle edges at the given spacing (including corners, no duplicates)."""
    if spacing <= 0:
        spacing = max(w, h) / 8.0

    def lin(a, b):
        n = max(1, int(np.ceil(abs(b - a) / spacing)))
        return np.linspace(a, b, n + 1)

    xs = lin(0.0, w)
    ys = lin(0.0, h)

    pts = np.concatenate([
        # Bottom edge y=0, top edge y=h
        np.column_stack([xs, np.zeros_like(xs)]),
        np.column_stack([xs, np.full_like(xs, h)]),
        # Left edge x=0, right edge x=w (corners will be duplicated, deduplicated later)
        np.column_stack([np.zeros_like(ys), ys]),
        np.column_stack([np.full_like(ys, w), ys])
    ])
    return pts

def triangle_cells(w, h, pts, snap_ratio=0.6, boundary_spacing=None):
    """Generate triangle cells covering [0,w]x[0,h].

    Strategy:
      1. Snap points within snap_ratio * grid_step of a boundary onto it.
      2. Add uniformly spaced boundary points to keep edges well-sampled.
      3. Delaunay + clip each triangle to the rectangle.

    Returns list of polygons.
    """
    n_seeds = len(pts)
    # if n_seeds < 4:
    #     n_seeds = 4

    # # Grid dimensions ~ sqrt(n_seeds), aspect-correct
    aspect = w / max(h, 1e-6)
    nx = max(2, int(round(np.sqrt(n_seeds * aspect))))
    ny = max(2, int(round(n_seeds / nx)))
    if nx * ny < n_seeds:
        ny = int(np.ceil(n_seeds / nx))

    step_x = w / nx
    step_y = h / ny

    # # Jittered grid points
    # gx = (np.arange(nx) + 0.5) * step_x
    # gy = (np.arange(ny) + 0.5) * step_y
    # GX, GY = np.meshgrid(gx, gy)
    # pts = np.column_stack([GX.ravel(), GY.ravel()])
    # dx = step_x * jitter
    # dy = step_y * jitter
    # pts[:, 0] += rng.uniform(-dx, dx, size=len(pts))
    # pts[:, 1] += rng.uniform(-dy, dy, size=len(pts))

    # --- NEW: snap near-boundary points onto the rectangle edges ---
    snap_dist = snap_ratio * min(step_x, step_y)
    pts = snap_points_to_rect(pts, w, h, snap_dist)

    # --- NEW: add uniformly spaced boundary points ---
    if boundary_spacing is None:
        boundary_spacing = min(step_x, step_y) * 0.9
    bpts = _boundary_points(w, h, boundary_spacing)

    # Remove boundary points that are too close to existing points in pts
    # (so the jittered grid keeps priority and boundary points only fill gaps)
    if len(bpts) > 0 and len(pts) > 0:
        min_sep = min(step_x, step_y) * 0.5
        min_sep_sq = min_sep * min_sep
        keep_mask = np.ones(len(bpts), dtype=bool)
        # Chunked distance check to avoid a huge (len(bpts) x len(pts)) matrix
        chunk = 2048
        for s in range(0, len(bpts), chunk):
            e = min(s + chunk, len(bpts))
            sub = bpts[s:e]
            d2 = ((sub[:, None, :] - pts[None, :, :]) ** 2).sum(axis=2)
            keep_mask[s:e] = d2.min(axis=1) >= min_sep_sq
        bpts = bpts[keep_mask]
    
    pts = np.vstack([pts, bpts])

    # Deduplicate (corners / snapped points may coincide with boundary points)
    pts = dedupe_points(pts, eps=1e-6)

    # Final safety clip
    pts = np.clip(pts, (0.0, 0.0), (w, h), out=pts)

    tris = delaunay_triangulate(pts)
    cells = []
    for (a, b, c) in tris:
        tri_pts = [tuple(pts[a]), tuple(pts[b]), tuple(pts[c])]
        clipped = clip_polygon_rect(tri_pts, w, h)
        clipped = simplify_poly(clipped)
        if len(clipped) >= 3:
            cells.append(clipped)
    return cells


# ---------- Seed generation (A1: grid-accelerated Poisson-disk) ----------

def grid_seeds(w, h, n_seeds, min_dist=None, rng=None):
    """Grid-accelerated Poisson-disk approximation."""
    if rng is None:
        rng = np.random.default_rng()

    if min_dist is None:
        min_dist = np.sqrt(w * h / max(n_seeds, 1)) * 0.65
    if min_dist <= 0:
        min_dist = 1e-6

    cell = min_dist
    gw = max(1, int(np.ceil(w / cell)))
    gh = max(1, int(np.ceil(h / cell)))
    grid = np.full((gh, gw), -1, dtype=np.int32)

    seeds = np.empty((n_seeds, 2), dtype=np.float64)
    n_found = 0
    min_dist_sq = min_dist * min_dist
    attempts = 0
    max_attempts = n_seeds * 40

    while n_found < n_seeds and attempts < max_attempts:
        x = rng.uniform(0.0, w)
        y = rng.uniform(0.0, h)
        attempts += 1

        gx = int(x / cell)
        gy = int(y / cell)
        if gx >= gw:
            gx = gw - 1
        if gy >= gh:
            gy = gh - 1

        ok = True
        y0 = max(0, gy - 1)
        y1 = min(gh, gy + 2)
        x0 = max(0, gx - 1)
        x1 = min(gw, gx + 2)
        for ny in range(y0, y1):
            for nx in range(x0, x1):
                j = grid[ny, nx]
                if j >= 0:
                    dx = seeds[j, 0] - x
                    dy = seeds[j, 1] - y
                    if dx * dx + dy * dy < min_dist_sq:
                        ok = False
                        break
            if not ok:
                break

        if ok:
            seeds[n_found, 0] = x
            seeds[n_found, 1] = y
            grid[gy, gx] = n_found
            n_found += 1

    if n_found == 0:
        return np.array([[w / 2.0, h / 2.0]], dtype=np.float64)
    return seeds[:n_found]


def _seed_weights(img_small, rng, bias_type):
    weights = None
    if bias_type == 'edges':
        gray = np.array(img_small.convert("L"), dtype=np.float64)
        edge_map = _edge_map(gray)
        weights = edge_map + edge_map.mean() * 0.5
    elif bias_type == 'brightness':
        gray = np.array(img_small.convert("L"), dtype=np.float64)
        weights = 256.0 - gray
    elif bias_type == 'saliency':
        weights = simple_saliency(img_small.convert("L"))

    return weights

def generate_seeds(w, h, n_seeds, img_small, rng, bias_type):
    weights = _seed_weights(img_small, rng, bias_type)

    if weights is not None:
        prob = weights.ravel()
        prob /= prob.sum()
        idx = rng.choice(w * h, n_seeds, replace=False, p=prob)
        return np.stack([idx % w, idx // w], axis=1).astype(np.float64)
    
    return grid_seeds(w, h, n_seeds, rng=rng)
    


def _edge_map(gray):
    """Sobel-ish gradient magnitude, normalized to [0, 1]."""
    gx = np.abs(np.diff(gray, axis=1, prepend=gray[:, :1]))
    gy = np.abs(np.diff(gray, axis=0, prepend=gray[:1, :]))
    e = gx + gy
    mx = e.max()
    return e / mx if mx > 0 else e


# ---------- Metro tile cut ----------
def _metro_score_grid(img_small, rng, gw, gh, bias_type):
    """Build a (gh, gw) score map in [0, 1] used to scale tile sizes.

    - 'edges'      : gradient magnitude, strong edges -> high score -> bigger tiles
    - 'brightness' : brighter pixels -> high score -> bigger tiles
    - else         : random uniform score
    """
    weights = _seed_weights(img_small, rng, bias_type)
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


# ---------- quad cut ----------
def _tri_edges(tris):
    """Yield (edge_key, tri_index, opposite_vertex) for every triangle edge."""
    for ti, (a, b, c) in enumerate(tris):
        yield (min(a, b), max(a, b)), ti, c
        yield (min(b, c), max(b, c)), ti, a
        yield (min(c, a), max(c, a)), ti, b


def merge_triangles_to_quads(points, tris, max_angle_deg=35.0, max_aspect=3.0,
                             absorb_leftovers=True):
    """Pair adjacent triangles into quads, then absorb leftover triangles
    into an adjacent quad (producing mostly quads, some pentagons) instead of
    emitting them as standalone triangles.

    points : (N,2) float array
    tris   : list of (i,j,k) index triples
    returns: list of polygons (each a list/array of 2D points)
    """
    pts = np.asarray(points, dtype=np.float64)
    n_tri = len(tris)
    if n_tri == 0:
        return []

    # edge -> list of (tri_index, opposite_vertex)
    edge_map = {}
    for key, ti, opp in _tri_edges(tris):
        edge_map.setdefault(key, []).append((ti, opp))
    edge_map = {key: lst for key, lst in edge_map.items() if len(lst) == 2}

    def _angle_at(p, q1, q2):
        v1 = q1 - p
        v2 = q2 - p
        c = (v1 * v2).sum(axis=-1) / (np.linalg.norm(v1, axis=-1) * np.linalg.norm(v2, axis=-1) + 1e-12)
        return np.degrees(np.acos(np.clip(c, -1.0, 1.0)))

    def _quad_score(quad):
        q = pts[quad]
        if len(q.shape) > 2:
            q = q.swapaxes(0, 1)
        ang0 = _angle_at(q[1], q[0], q[2])
        ang1 = _angle_at(q[3], q[0], q[2])
        planarity = np.abs((ang0 + ang1) - 180.0)
        d1 = np.linalg.norm(q[0] - q[2], axis=-1)
        d2 = np.linalg.norm(q[1] - q[3], axis=-1)
        aspect = np.maximum(d1, d2) / (np.minimum(d1, d2) + 1e-12)
        return planarity, aspect, planarity + (aspect - 1.0) * 10.0

    # ---- Pass 1: greedy triangle pairing into quads ----
    quads = []
    key = np.asarray(list(edge_map.keys()))
    lst = np.asarray(list(edge_map.values()))
    a, b = key[:,0], key[:,1]
    o0, o1 = lst[:,0,1], lst[:,1,1]
    quads = np.column_stack([a, o0, b, o1])
    planarity, aspect, score = _quad_score(quads)
    mask = (planarity < max_angle_deg) & (aspect < max_aspect)
    quads = quads[mask]
    score = score[mask]
    key = key[mask]
    lst = lst[mask]
    order = np.argsort(score)
    quads = quads[order]
    score = score[order]
    key = key[order]
    lst = lst[order]

    used = np.repeat(False, n_tri)
    # polys: list of dicts {verts: [...], score: float, quads: bool}
    polys = []

    for k, l, s, quad in zip(key, lst, score, quads):
        (t0, o0), (t1, o1) = l
        if used[[t0, t1]].any():
            continue
        used[[t0, t1]] = True
        pi = len(polys)
        polys.append({"verts": quad, "score": s})

    # ---- Pass 2: absorb leftover triangles into adjacent quads ----
    if absorb_leftovers:
        # Build vertex-index -> poly index for adjacency lookup on shared edges.
        # For a leftover triangle, look at each of its 3 edges; the neighboring
        # triangle on that edge is either (a) absorbed into a quad -> merge with it,
        # or (b) another leftover triangle -> defer (can't merge two leftovers
        # into a quad without producing a quad; we can pair them).
        leftover_polys = []  # poly index for each leftover triangle
        for ti in range(n_tri):
            if not used[ti]:
                leftover_polys.append(ti)

        # Map (tri_index) -> poly index for already-formed quads
        # (reuse tri_to_poly)
        # Process leftovers: for each, find best-scoring adjacent quad via edges.
        # Do it iteratively so that after absorbing, the poly's edge set updates.
        # We maintain poly edge -> poly index.
        def poly_edges(poly):
            v = poly["verts"]
            return [(min(v[k], v[(k+1) % len(v)]), max(v[k], v[(k+1) % len(v)]))
                    for k in range(len(v))]

        edge_to_poly = {}
        for pi, poly in enumerate(polys):
            for e in poly_edges(poly):
                edge_to_poly[e] = pi

        # Greedy: for each leftover triangle, try its 3 edges; if any edge
        # touches an existing poly, merge with the one giving the best
        # (smallest) quad score, i.e. the most "quad-like" neighbor.
        absorbed = [False] * n_tri
        for ti in leftover_polys:
            if absorbed[ti]:
                continue
            a, b, c = tris[ti]
            best = None  # (score, pi, shared_edge, tri_opposite_vertex)
            for e, opp in [((min(a, b), max(a, b)), c),
                         ((min(b, c), max(b, c)), a),
                         ((min(c, a), max(c, a)), b)]:
                pi = edge_to_poly.get(e, None)
                if pi is None:
                    continue
                # The leftover triangle shares edge e with poly pi.
                # Merge: walk poly verts, replace edge e with the detour
                # e -> opposite vertex of the triangle.
                # Opposite vertex = the tri vertex not in e.
                merged = _merge_tri_into_poly(polys[pi]["verts"], e, opp)
                if merged is None or len(merged) < 4:
                    continue
                s = _quad_score(merged)
                if best is None or s < best[0]:
                    best = (s, pi, e, opp, merged)
            if best is None:
                # No adjacent quad yet (neighbor also a leftover). Defer:
                # pair with another leftover triangle if possible later.
                continue
            s, pi, e, opp, merged = best
            # update poly
            old_edges = poly_edges(polys[pi])
            for oe in old_edges:
                if edge_to_poly.get(oe, None) == pi:
                    del edge_to_poly[oe]
            polys[pi]["verts"] = merged
            polys[pi]["score"] = s
            for ne in poly_edges(polys[pi]):
                edge_to_poly[ne] = pi
            absorbed[ti] = True

        # Any still-unabsorbed leftovers: pair them with each other into quads
        # (two leftover triangles sharing an edge -> quad), or emit as triangles.
        remaining = [ti for ti in leftover_polys if not absorbed[ti]]
        if remaining:
            # Build edge -> list of remaining tri indices
            rem_edge_map = {}
            for ti in remaining:
                a, b, c = tris[ti]
                for e, opp in (((min(a, b), max(a, b)), c),
                               ((min(b, c), max(b, c)), a),
                               ((min(c, a), max(c, a)), b)):
                    rem_edge_map.setdefault(e, []).append((ti, opp))
            rem_used = set()
            for ti in remaining:
                if ti in rem_used:
                    continue
                a, b, c = tris[ti]
                best = None
                for e, opp_ti in (((min(a, b), max(a, b)), c),
                                  ((min(b, c), max(b, c)), a),
                                  ((min(c, a), max(c, a)), b)):
                    for (tj, opp_tj) in rem_edge_map.get(e, []):
                        if tj == ti or tj in rem_used:
                            continue
                        # quad from two triangles sharing edge e
                        ea, eb = e
                        quad = [ea, opp_ti, eb, opp_tj]
                        s = _quad_score(quad)
                        if best is None or s < best[0]:
                            best = (s, tj, quad)
                if best is not None:
                    s, tj, quad = best
                    rem_used.add(ti); rem_used.add(tj)
                    polys.append({"verts": quad, "score": s})
                else:
                    rem_used.add(ti)
                    polys.append({"verts": [a, b, c], "score": 0.0})

    else:
        # original behavior: emit leftover triangles
        for ti in range(n_tri):
            if used[ti]:
                continue
            a, b, c = tris[ti]
            polys.append({"verts": [a, b, c], "score": 0.0})

    # ---- Convert to point lists ----
    out = []
    for poly in polys:
        poly_pts = pts[poly["verts"]]
        poly_pts = simplify_poly(poly_pts)
        if len(poly_pts) >= 3:
            out.append(poly_pts)
    return out


def _merge_tri_into_poly(poly_idx, shared_edge, tri_opp):
    """Merge a triangle (sharing `shared_edge`) into a polygon.

    poly_idx : list of vertex indices (counter-clockwise)
    shared_edge : (u, v) index pair present as consecutive edge in poly_idx
    tri_opp : the triangle's third vertex (not in shared_edge)

    Returns new vertex list, or None if the edge is not found as a
    consecutive pair (either orientation).
    """
    n = len(poly_idx)
    poly_idx_next = np.roll(poly_idx, -1)
    ks = np.where(((poly_idx == shared_edge[0]) & (poly_idx_next == shared_edge[1])) | ((poly_idx == shared_edge[1]) & (poly_idx_next == shared_edge[0])))[0]
    if len(ks) > 0:
        k = ks[0]
        # Insert tri_opp between u and v (or v and u)
        new = np.insert(poly_idx, k + 1, tri_opp)
        # cancel nearby reversed edge
        mask = new != np.roll(new, 2)
        mask &= np.roll(mask, -1)
        if not mask.all():
            new = new[mask]
        return new
    return None

def quad_cut_cells(w, h, pts, snap_ratio=0.6, boundary_spacing=None):
    """Like triangle_cells, but Delaunay triangles are merged into quads."""
    n_seeds = len(pts)
    aspect = w / max(h, 1e-6)
    nx = max(2, int(round(np.sqrt(n_seeds * aspect))))
    ny = max(2, int(round(n_seeds / nx)))
    if nx * ny < n_seeds:
        ny = int(np.ceil(n_seeds / nx))

    step_x = w / nx
    step_y = h / ny

    snap_dist = snap_ratio * min(step_x, step_y)
    pts = snap_points_to_rect(pts, w, h, snap_dist)

    if boundary_spacing is None:
        boundary_spacing = min(step_x, step_y) * 0.9
    bpts = _boundary_points(w, h, boundary_spacing)

    if len(bpts) > 0 and len(pts) > 0:
        min_sep = min(step_x, step_y) * 0.5
        min_sep_sq = min_sep * min_sep
        keep_mask = np.ones(len(bpts), dtype=bool)
        chunk = 2048
        for s in range(0, len(bpts), chunk):
            e = min(s + chunk, len(bpts))
            sub = bpts[s:e]
            d2 = ((sub[:, None, :] - pts[None, :, :]) ** 2).sum(axis=2)
            keep_mask[s:e] = d2.min(axis=1) >= min_sep_sq
        bpts = bpts[keep_mask]

    pts = np.vstack([pts, bpts])
    pts = dedupe_points(pts, eps=1e-6)
    pts = np.clip(pts, (0.0, 0.0), (w, h), out=pts)

    tris = delaunay_triangulate(pts)

    # Clip triangles to the rect *before* merging, so edge triangles that get
    # cut still have valid geometry; merging uses index adjacency which is
    # preserved by clipping only in position, not topology.
    # (We merge on indices, then clip the resulting quads.)
    quads = merge_triangles_to_quads(pts, tris)

    cells = []
    for poly in quads:
        clipped = clip_polygon_rect(poly, w, h)
        clipped = simplify_poly(clipped)
        if len(clipped) >= 3:
            cells.append(clipped)
    return cells


# ---------- knife cut ----------
def _pair_edge_score(pts, pairs, edge_map):
    """Average edge strength sampled at both endpoints of pair (i, j)."""
    if edge_map is None:
        return 0.0
    h, w = edge_map.shape
    ptsi = pts[pairs[:,0]]
    ptsj = pts[pairs[:,1]]
    xi = np.clip(ptsi[:,0], 0, w - 1).astype(np.int32)
    yi = np.clip(ptsi[:,1], 0, h - 1).astype(np.int32)
    xj = np.clip(ptsj[:,0], 0, w - 1).astype(np.int32)
    yj = np.clip(ptsj[:,1], 0, h - 1).astype(np.int32)
    return 0.5 * (edge_map[yi, xi] + edge_map[yj, xj])

def centroid_cut_sparse(centroids, w, h, n_seeds, rng, edge_map=None):
    """Each centroid only cuts against its single nearest neighbor.

    If edge_map is provided, the (random) subset of pairs is chosen with a
    bias toward pairs whose endpoints sit on strong image edges, so cuts
    tend to follow visual structure.
    """
    pts = np.asarray(centroids, dtype=np.float64)
    n = len(pts)
    if n < 2:
        return [[(0.0, 0.0), (w, 0.0), (w, h), (0.0, h)]]

    # Find nearest neighbor for each centroid
    d = ((pts[:, None, :] - pts[None, :, :]) ** 2).sum(axis=2)
    np.fill_diagonal(d, np.inf)
    nn = d.argmin(axis=1)

    # Deduplicate undirected pairs (i, nn[i])
    i_arr = np.arange(n)
    lo = np.minimum(i_arr, nn)
    hi = np.maximum(i_arr, nn)
    pairs = np.unique(np.stack([lo, hi], axis=1), axis=0)

    # Choose n//2 pairs. With an edge map, bias selection by edge strength.
    k = max(1, n // 2)
    if len(pairs) > k:
        if edge_map is not None:
            scores = _pair_edge_score(pts, pairs, edge_map)
            # Convert scores to sampling weights; add a small floor so that
            # non-edge pairs still have a chance (keeps coverage reasonable).
            weights = scores + 0.05
            weights /= weights.sum()
            pairs = rng.choice(pairs, size=k, replace=False, p=weights)
        else:
            pairs = rng.choice(pairs, size=k, replace=False)

    # Start with full rectangle, cut by each pair's bisector
    cells = [np.asarray([(0.0, 0.0), (w, 0.0), (w, h), (0.0, h)])]
    ptsi = pts[pairs[:,0]]
    ptsj = pts[pairs[:,1]]
    abc = solve_linear_abc(ptsi, ptsj)
    for (a, b, c) in abc:
        if len(cells) > n_seeds:
            break
        cells = clip_polygon_halfplane_both_batch(cells, a, b, c)
    return cells

def _select_centroids_by_area_with_quota(labels, comp_pal, comp_ids, comp_info,
                                         n_seeds, bias_scores, bias_score_bonus=0.5):
    m = len(comp_pal)
    if m <= n_seeds:
        return list(range(m))

    areas = np.array([comp_info[k][1] for k in comp_ids], dtype=np.float64)
    amax = areas.max()
    a_norm = areas / amax if amax > 0 else areas

    score = a_norm.copy()

    # ---- vectorized bias score per component ----
    bias_scores /= bias_scores.max()
    flat_labels = labels.ravel()
    flat_bias = bias_scores.ravel()

    n_labels = flat_labels.max()
    sums = np.bincount(flat_labels, weights=flat_bias, minlength=n_labels)
    counts = np.bincount(flat_labels, minlength=n_labels)

    ids = np.asarray(comp_ids)
    comp_bias = np.zeros(len(ids), dtype=np.float64)
    valid = counts[ids] > 0
    comp_bias[valid] = sums[ids[valid]] / counts[ids[valid]]

    score += comp_bias * bias_score_bonus

    pal = np.array(comp_pal, dtype=np.int64)

    selected = set()

    # ---- Pass 1: one (largest-score) component per palette color ----
    order_desc = np.argsort(score)[::-1]
    seen_pal = set()
    for i in order_desc:
        p = int(pal[i])
        if p not in seen_pal:
            seen_pal.add(p)
            selected.add(int(i))
            if len(selected) >= n_seeds:
                break

    # ---- Pass 2: fill remaining budget with highest-score components ----
    if len(selected) < n_seeds:
        for i in order_desc:
            if len(selected) >= n_seeds:
                break
            i = int(i)
            if i not in selected:
                selected.add(i)

    return sorted(selected)

def knife_cut_cells(img_small, pal_indices, n_palette, palette, w, h, n_seeds, manual_seeds, rng,
                    bias_type, bridge_ratio=0.01):
    seed_from_edges = bias_type == 'edges'
    edge_map = None
    gray = None
    if seed_from_edges:
        gray = np.array(img_small.convert("L"), dtype=np.float64)
        edge_map = _edge_map(gray)

    if len(manual_seeds) == 0:
        bridge_r = int(round(max(w, h) * bridge_ratio))
        min_area = w * h / (n_seeds * n_palette)
        labels, comp_info = same_color_components(
            pal_indices, bridge_radius=bridge_r
        )
        bias_scores = _seed_weights(img_small, rng, bias_type)

        centroids, comp_pal, comp_ids = component_representative_points_dt(
            labels, comp_info, min_area,
            bias_scores
        )
        if not centroids:
            return []

        if len(centroids) > 1:
            keep = _select_centroids_by_area_with_quota(
                labels, comp_pal, comp_ids, comp_info, int(n_seeds),
                bias_scores
            )
            centroids = [centroids[i] for i in keep]
    else:
        centroids = manual_seeds

    final_polys = centroid_cut_sparse(
        centroids, float(w), float(h), n_seeds, rng,
        edge_map=edge_map if seed_from_edges else None,
    )
    if not final_polys:
        return []
    return final_polys


# flower cut
def flower_seeds(center, poly, n_petals=12, seeds_per_petal=6, min_radius=2.0, rng=None):
    if rng is None:
        rng = np.random.default_rng(0)
    C = np.asarray(center, dtype=np.float64)
    P = np.asarray(poly, dtype=np.float64)
    seeds = [C]
    for s in range(1, seeds_per_petal + 1):
        n_ring_petals = max(3, n_petals - seeds_per_petal // 2 + s) # grow out with 1 more pedal per step
        for i in range(n_ring_petals):
            th = 2*np.pi * (i / n_petals + rng.normal(0, 0.5 / n_ring_petals))  # jitter
            r_frac = (s / seeds_per_petal) ** 2
            _, hit = ray_polygon_intersections(C, np.array([[np.cos(th), np.sin(th)]]), P)
            rmax = np.linalg.norm(hit[0] - C) if np.isfinite(hit[0]).all() else 0.5
            r = rmax * r_frac * (0.9 + 0.2 * rng.random())
            if r > min_radius:
                seeds.append(C + r * np.array([np.cos(th), np.sin(th)]))
    return np.array(seeds)

def flowers_cut_cells(img_small, pal_indices, n_palette, palette, w, h, n_seeds, manual_seeds, rng,
                    bias_type):
    is_manual_seed = len(manual_seeds) > 0
    seeds = manual_seeds if is_manual_seed else generate_seeds(w, h, rng.integers(1, 5, endpoint=True), img_small, rng, bias_type)
    rect = np.asarray([(0.0, 0.0), (w, 0.0), (w, h), (0.0, h)])

    if len(seeds) == 0:
        seeds = np.round((w / 2, h / 2))
    
    if len(seeds) <= 1:
        polygons = [rect]
        centroids = [seeds[0]]
    else:
        polygons = voronoi_batch(seeds, rect)
        # use manual seed as flower center if provided
        centroids = seeds if is_manual_seed else polygon_centroid_batch(polygons)
    areas = polygon_area_batch(polygons)
    n_sub_seeds = np.ceil(areas / areas.sum() * n_seeds).astype(np.int32)
    final_polys = []

    def _process_poly(args):
        poly, centroid, n_sub_seedi = args
        n_petals = 12 if n_sub_seedi > 12 else math.ceil(n_sub_seedi / 2)
        seeds_per_petal = math.ceil(n_sub_seedi / n_petals)
        sub_seeds = flower_seeds(centroid, poly, n_petals=n_petals, seeds_per_petal=seeds_per_petal)
        return voronoi_batch(sub_seeds, poly)
            
    for x in thread_pool.map(_process_poly, zip(polygons, centroids, n_sub_seeds)):
        final_polys.extend(x)
    return final_polys


def flowers_soft_cut_cells(img_small, pal_indices, n_palette, palette, w, h, n_seeds, manual_seeds, rng,
                    bias_type, warp_polygons=False):
    is_manual_seed = len(manual_seeds) > 0
    seeds = manual_seeds if is_manual_seed else generate_seeds(w, h, rng.integers(1, 5, endpoint=True), img_small, rng, bias_type)
    rect = np.asarray([(0.0, 0.0), (w, 0.0), (w, h), (0.0, h)])

    if len(seeds) == 0:
        seeds = np.round((w / 2, h / 2))
    
    if len(seeds) <= 1:
        polygons = [rect]
        centroids = [seeds[0]]
    else:
        polygons = voronoi_batch(seeds, rect)
        # use manual seed as flower center if provided
        centroids = seeds if is_manual_seed else polygon_centroid_batch(polygons)
    areas = polygon_area_batch(polygons)
    n_sub_seeds = np.ceil(areas / areas.sum() * n_seeds).astype(np.int32)

    final_seeds = []
    for poly, centroid, n_sub_seedi in zip(polygons, centroids, n_sub_seeds):
        n_petals = 12 if n_sub_seedi > 12 else math.ceil(n_sub_seedi / 2)
        seeds_per_petal = math.ceil(n_sub_seedi / n_petals)
        final_seeds.append(flower_seeds(centroid, poly, n_petals=n_petals, seeds_per_petal=seeds_per_petal))

    final_seeds = dedupe_points(np.concatenate(final_seeds), eps=2)       
    final_polys = voronoi_batch(final_seeds, rect)

    if warp_polygons:
        centers = generate_seeds(w, h, rng.integers(1, 3, endpoint=True), img_small, rng, bias_type)
        final_polys = warp_polygons_batch(final_polys, centers, w, h, rng)

    return final_polys


# river
def swirl_velocity(p, w, h, centers, strengths):
    """Sum of point vortices -> tangential velocity field.
    """
    v = np.zeros_like(p, dtype=np.float64)
    rwh = np.sqrt(w * h)
    for c_n, g in zip(centers, strengths):
        c = c_n * (w, h)
        d = p - c
        r = np.hypot(d[:,0], d[:,1])
        # u = d / r[:,None]
        # v[:,0] += -g * rwh * u[:,1]
        # v[:,1] += g * rwh * u[:,0]
        theta = np.zeros_like(r, dtype=np.float64)
        mask = r > 1e-6
        theta[mask] = g * rwh / r[mask]
        c, s = np.cos(theta), np.sin(theta)
        x, y = d[:, 0], d[:, 1]
        d_next = np.column_stack([x * c - y * s, x * s + y * c])
        v += d_next - d
    return v


def warp_points(P, p_centers, w, h, rng,
               n_steps=10):
    """Warp points with  a vortex velocity field.
    """
    if len(P) == 0:
        return P

    # add some low power jittering centers
    centers_low = grid_seeds(w, h, len(p_centers))
    centers = np.vstack([p_centers, centers_low]) / (w, h)
    n_centers = len(centers)
    signs = rng.choice([1.0, -1.0], size=n_centers)
    # high powers + low powers
    strengths = signs * np.append(rng.uniform(0.1, 0.25, size=n_centers // 2), rng.uniform(0.02, 0.05, size=n_centers // 2))

    # Integrate the flow field in n_steps small Euler steps
    step_strengths = strengths / n_steps
    for _ in range(n_steps):
        v = swirl_velocity(P, w, h, centers, step_strengths)
        # damping on borders
        # weight = np.min((1 - np.cos(P / (w, h) * 2 * np.pi)) / 2, axis=1)
        # np.clip(weight, 0.0, 1.0, out=weight)
        weight = np.min(1 - np.abs(P / (w, h) * 2 - 1) ** 0.5, axis=1)

        P += v * weight[:,None]
        np.clip(P, [0.0, 0.0], [w, h], out=P)
    return P


def warp_polygons_batch(polygons, centers, w, h, rng):
    lengths = [len(poly) for poly in polygons]
    merged = np.concatenate(polygons)
    merged = warp_points(merged, centers, w, h, rng)
    return np.split(merged, np.cumsum(lengths)[:-1])


def river_cut_cells(img_small, pal_indices, n_palette, palette, w, h, n_seeds, manual_seeds, rng,
                    bias_type):
    # double n_seeds then kick out poly out of range after wrap
    rect = np.asarray([(0.0, 0.0), (w, 0.0), (w, h), (0.0, h)])
    seeds = generate_seeds(w, h, n_seeds, img_small, rng, bias_type=bias_type)

    polygons = voronoi_batch(seeds, rect)

    if len(manual_seeds) > 0:
        centers = manual_seeds
    else:
        centers = generate_seeds(w, h, rng.integers(1, 3, endpoint=True), img_small, rng, bias_type)
    
    polygons = warp_polygons_batch(polygons, centers, w, h, rng)

    return polygons


# ---------- line sweep cut ----------

def splinters_cut_cells(img_small, pal_indices, n_palette, palette, w, h, n_seeds, manual_seeds, rng,
                         bias_type, angle_jitter=0.6, angel_mode="linspace"):
    """Sequential splinters cut.

    Strategy:
      1. Generate seeds.
      2. Start with the full rectangle.
      3. Process seeds one by one; for the polygon that currently contains the
         seed, cut it with a random-angle line passing through the seed
         (a through-the-point half-plane split), keeping both halves.
         The seed's own polygon is split, so later seeds land in smaller cells.

    angle_jitter: max deviation from a "spread" orientation, in radians
    (uniform random angle is also fine; this keeps cuts less parallel).
    """
    rect = np.asarray([(0.0, 0.0), (w, 0.0), (w, h), (0.0, h)])

    seeds = generate_seeds(w, h, n_seeds, img_small, rng, bias_type)

    # Start with a single rectangle; cells list holds current polygons.
    cells = [rect]

    def _point_in_poly(pt, poly):
        """Even-odd point-in-polygon test (closed loop)."""
        gx, gy = pt[0], pt[1]
        x0, y0 = np.min(poly, axis=0)
        x1, y1 = np.max(poly, axis=0)
        if gx < x0 or gx > x1 or gy < y0 or gy > y1:
            return False
        
        # Edge endpoints, closed loop
        ax = poly[:, 0]                     # (N,)
        ay = poly[:, 1]
        bx = np.roll(poly[:, 0], -1)        # (N,)  b = next vertex
        by = np.roll(poly[:, 1], -1)

        # Broadcast to (N, H, W)
        AY = ay[:, None, None]
        BY = by[:, None, None]
        AX = ax[:, None, None]
        BX = bx[:, None, None]

        cond = (AY > gy) != (BY > gy)                       # (N, H, W) bool
        x_int = (BX - AX) * (gy - AY) / (BY - AY + 1e-12) + AX
        cross = cond & (gx < x_int)                         # (N, H, W)

        inside = np.bitwise_xor.reduce(cross, axis=0)       # (H, W) bool
        return inside.any()

    if manual_seeds is not None and len(manual_seeds) > 0:
        if len(manual_seeds) != 2:
            inkex.errormsg("Splinters modes can only select 2 manual seed.")
            return []
        d = manual_seeds[0] - manual_seeds[1]
        base_angle = np.atan2(d[1], d[0])
    else:
        base_angle = rng.uniform(0.0, 2.0 * np.pi)

    if angel_mode == "blocky":
        base_angles = base_angle + rng.normal(0.0, angle_jitter, size=len(seeds))
        base_angles[len(seeds) // 10:] += np.pi / 2.0
    elif angel_mode == "sharp":
        base_angles = base_angle + rng.normal(0.0, angle_jitter, size=len(seeds))
    else:
        base_angles = base_angle + np.linspace(0.0, rng.choice([-np.pi, np.pi]) / 2 * len(seeds), max(len(seeds), 1), endpoint=False)\
            + rng.uniform(-angle_jitter, angle_jitter, size=len(seeds))

    for k, seed in enumerate(seeds):
        # Find the cell containing this seed
        target = None
        for ci, poly in enumerate(cells):
            if _point_in_poly(seed, poly):
                target = ci
                break
        if target is None:
            continue

        poly = cells[target]

        # Random line angle: golden-angle-ish base + jitter
        theta = base_angles[k]
        # Direction vector
        dx, dy = math.cos(theta), math.sin(theta)

        # Line through seed: normal (a, b), c such that a*x + b*y + c = 0
        a = -dy
        b = dx
        c = -(a * seed[0] + b * seed[1])

        for i, p in enumerate(clip_polygon_halfplane_both_batch([poly], a, b, c)):
            # Replace the target cell with the two halves
            if i == 0:
                cells[target] = p
            else:
                cells.append(p)

        if len(cells) >= n_seeds * 4:
            break

    return cells


def glass_facade_cut_cells(img_small, pal_indices, n_palette, palette, w, h, n_seeds, manual_seeds, rng,
                         bias_type, angle_jitter=0.2, mode="normal"):
    rect = np.asarray([(0.0, 0.0), (w, 0.0), (w, h), (0.0, h)])
    n_layers = 5

    seeds = generate_seeds(w, h, n_seeds // n_layers, img_small, rng, bias_type)

    # Start with a single rectangle; cells list holds current polygons.
    cells = [rect]

    N = (np.linspace(0.0, 1.0, n_layers, endpoint=False) ** 2.0 * len(seeds)).astype(np.int64)
    layer_seeds = np.split(seeds, N[1:])

    if manual_seeds is not None and len(manual_seeds) > 0:
        if len(manual_seeds) != 2:
            inkex.errormsg("Glass Facade modes can only select 2 manual seed.")
            return []
        d = manual_seeds[0] - manual_seeds[1]
        base_angle = np.atan2(d[1], d[0])
    else:
        base_angle = rng.uniform(0.0, 2.0 * np.pi) + rng.uniform(-angle_jitter, angle_jitter, size=n_layers)

    base_angles = base_angle + np.linspace(0.0, (n_layers - 1) * rng.choice([-1, 1]) * 2.0 * np.pi, n_layers, endpoint=False)
    for ss, theta in zip(layer_seeds, base_angles):
          # Direction vector
        dx, dy = np.cos(theta), np.sin(theta)

        # Line through seed: normal (a, b), c such that a*x + b*y + c = 0
        a = -dy
        b = dx
        oc = np.sort(-(a * ss[:, 0] + b * ss[:, 1]))

        # suppress cuts that are too close together (within 2% of the diagonal)
        oc_diff = np.maximum(
            np.abs(np.roll(oc, -1) - oc),
            np.abs(np.roll(oc, 1) - oc)
        )

        oc = oc[oc_diff > np.sqrt(w * h) * 0.02]

        for c in oc:
            if mode == "cracked":
                cells = clip_polygon_halfplane_crack_batch(cells, a, b, c)
            else:
                cells = clip_polygon_halfplane_both_batch(cells, a, b, c)

        if len(cells) > n_seeds * 4:
            break

    return cells


# ---------- voronoi cut ----------
def min_area_rect_axis_aligned_batch(polys):
    if len(polys) == 0:
        return np.empty((0, 4, 2), dtype=np.float64)

    lens = np.fromiter((len(p) for p in polys), dtype=np.int64)
    P = np.concatenate([np.asarray(p, dtype=np.float64) for p in polys], axis=0)  # (T, 2)
    poly_id = np.repeat(np.arange(len(polys)), lens)                             # (T,)

    pos_inf = np.inf
    neg_inf = -np.inf
    xmin = np.full(len(polys), pos_inf)
    ymin = np.full(len(polys), pos_inf)
    xmax = np.full(len(polys), neg_inf)
    ymax = np.full(len(polys), neg_inf)
    np.minimum.at(xmin, poly_id, P[:, 0])
    np.minimum.at(ymin, poly_id, P[:, 1])
    np.maximum.at(xmax, poly_id, P[:, 0])
    np.maximum.at(ymax, poly_id, P[:, 1])

    # (n_poly, 4, 2)
    x0 = xmin[:, None]
    y0 = ymin[:, None]
    x1 = xmax[:, None]
    y1 = ymax[:, None]
    out = np.stack([
        np.concatenate([x0, y0], axis=1),
        np.concatenate([x0, y1], axis=1),
        np.concatenate([x1, y1], axis=1),
        np.concatenate([x1, y0], axis=1),
    ], axis=1)  # (n_poly, 4, 2)
    return out

def min_enclosing_ellipse_polygon_batch(polys, n_sides=12, rng=None, jitter_type="pebble"):
    """Batch version: compute an approximate minimum enclosing ellipse for
    each polygon and return an n_sides polygon approximation.

    Parameters
    ----------
    polys : list of (Ni, 2) arrays (variable length) or single (N, 2) array
    n_sides : int
        Number of vertices for the output polygon (default 12).

    Returns
    -------
    list of (n_sides, 2) ndarray or None, one per input polygon.
    None is returned for degenerate polygons (zero area / too few points).
    """
    if len(polys) == 0:
        return []

    # Accept a single polygon too
    if isinstance(polys, np.ndarray) and polys.ndim == 2:
        polys = [polys]

    lens = np.fromiter((len(p) for p in polys), dtype=np.int64)
    P = np.concatenate([np.asarray(p, dtype=np.float64) for p in polys], axis=0)  # (T,2)
    n_poly = len(polys)

    # Vertex -> polygon id
    poly_id = np.repeat(np.arange(n_poly), lens)                                # (T,)

    # ---- Per-polygon center (mean) ----
    centers = np.zeros((n_poly, 2), dtype=np.float64)
    np.add.at(centers, poly_id, P)
    centers /= lens[:, None]
    Q = P - centers[poly_id]                                                     # (T,2)

    # ---- Per-polygon covariance (vectorized 2x2) ----
    # cov_xx, cov_xy, cov_yy per polygon
    qx = Q[:, 0]
    qy = Q[:, 1]
    sxx = np.zeros(n_poly); sxy = np.zeros(n_poly); syy = np.zeros(n_poly)
    np.add.at(sxx, poly_id, qx * qx)
    np.add.at(sxy, poly_id, qx * qy)
    np.add.at(syy, poly_id, qy * qy)
    inv_n = 1.0 / np.maximum(lens - 1, 1)
    sxx *= inv_n; sxy *= inv_n; syy *= inv_n

    # ---- Eigen-decomposition of each 2x2 covariance (closed form) ----
    # For [[a, b], [b, c]]:
    #   trace t = a + c, det d = a*c - b^2
    #   lambda_max = t/2 + sqrt((t/2)^2 - d)
    #   eigenvector for lambda_max: (b, lambda_max - a) or (lambda_max - c, b)
    a_cov, b_cov, c_cov = sxx, sxy, syy
    trace = a_cov + c_cov
    disc = np.sqrt(np.maximum((trace * 0.5) ** 2 - (a_cov * c_cov - b_cov * b_cov), 0.0))
    lam1 = trace * 0.5 + disc          # major
    lam2 = trace * 0.5 - disc          # minor

    # Eigenvector for lam1 (major axis)
    # Use (b, lam1 - a) unless that's ~0, then (lam1 - c, b)
    ev_x = b_cov.copy()
    ev_y = lam1 - a_cov
    near_zero = (np.abs(ev_x) < 1e-12) & (np.abs(ev_y) < 1e-12)
    ev_x[near_zero] = lam1[near_zero] - c_cov[near_zero]
    ev_y[near_zero] = b_cov[near_zero]
    # Normalize
    norm = np.hypot(ev_x, ev_y)
    norm = np.where(norm < 1e-12, 1.0, norm)
    ev_x /= norm
    ev_y /= norm

    # Angle of major axis
    angle = np.arctan2(ev_y, ev_x)                                              # (n_poly,)

    # ---- Rotate each point into its polygon's principal frame ----
    # Precomputed per-vertex cos/sin of that vertex's polygon's angle
    ca = np.cos(angle)[poly_id]
    sa = np.sin(angle)[poly_id]
    u =  Q[:, 0] * ca + Q[:, 1] * sa
    v = -Q[:, 0] * sa + Q[:, 1] * ca

    # ---- Per-polygon min/max in the rotated frame ----
    u_min = np.full(n_poly, np.inf);  u_max = np.full(n_poly, -np.inf)
    v_min = np.full(n_poly, np.inf);  v_max = np.full(n_poly, -np.inf)
    np.minimum.at(u_min, poly_id, u)
    np.maximum.at(u_max, poly_id, u)
    np.minimum.at(v_min, poly_id, v)
    np.maximum.at(v_max, poly_id, v)

    # ---- Equivalent to the single-polygon scale logic ----
    # A0 = sqrt(lam1), B0 = sqrt(lam2), normalized so max = 1
    A0 = np.sqrt(np.maximum(lam1, 0.0))
    B0 = np.sqrt(np.maximum(lam2, 0.0))
    scale0 = np.maximum(np.maximum(A0, B0), 1e-12)
    A0 /= scale0
    B0 /= scale0

    # s = max over points of sqrt((u/A0)^2 + (v/B0)^2)
    # We can't use the min/max bounding box here directly, because the
    # required scale must enclose the actual points. Compute per-polygon max
    # of that expression:
    denom_sq = np.zeros(n_poly)
    np.maximum.at(denom_sq, poly_id, (u / A0[poly_id]) ** 2 + (v / B0[poly_id]) ** 2)
    s = np.sqrt(np.maximum(denom_sq, 0.0))

    a_axis = s * A0   # semi-major
    b_axis = s * B0   # semi-minor

    # Ellipse center in the rotated frame
    cu = (u_max + u_min) * 0.5
    cv = (v_max + v_min) * 0.5

    # Back to world frame
    ec_x = centers[:, 0] + cu * np.cos(angle) - cv * np.sin(angle)
    ec_y = centers[:, 1] + cu * np.sin(angle) + cv * np.cos(angle)
    ec = np.column_stack([ec_x, ec_y])                                          # (n_poly, 2)

    # ---- Sample n_sides points on each ellipse, all polygons at once ----
    thetas = np.linspace(0.0, 2 * np.pi, n_sides, endpoint=False)
    cos_t = np.cos(thetas)                                                      # (M,)
    sin_t = np.sin(thetas)

    ex = a_axis[:, None] * cos_t[None, :]                                       # (n_poly, M)
    ey = b_axis[:, None] * sin_t[None, :]
    c_rot = np.cos(angle)[:, None]
    s_rot = np.sin(angle)[:, None]

    # jitter
    if jitter_type == "pebble":
        phase = rng.uniform(0.0, 2.0 * np.pi, size=n_poly)
        amp = rng.uniform(0.0, 0.3, size=n_poly)
        freq = rng.choice(3, n_poly)
        radical = 1.0 + amp[:, None] * (1 + np.cos(phase[:, None] + thetas[None, :] * freq[:, None]))
        out_x = ec[:, 0:1] + (ex * c_rot - ey * s_rot * radical)                                # (n_poly, M)
        out_y = ec[:, 1:2] + (ex * s_rot + ey * c_rot * radical)
    elif jitter_type == "biscuit":
        phase = rng.uniform(0.0, 2.0 * np.pi, size=n_poly)
        freq = rng.choice(np.arange(3, 6), n_poly)
        amp = 1.0 + 0.25 * np.abs(np.cos(freq[:, None] * thetas[None, :] + phase[:, None]))
        e = (1.25 - 0.25 * np.cos(thetas[None, :] + phase[:, None]))
        radical = amp * e
        out_x = ec[:, 0:1] + (ex * c_rot - ey * s_rot) * radical                               # (n_poly, M)
        out_y = ec[:, 1:2] + (ex * s_rot + ey * c_rot) * radical
    else:
        out_x = ec[:, 0:1] + (ex * c_rot - ey * s_rot)                                # (n_poly, M)
        out_y = ec[:, 1:2] + (ex * s_rot + ey * c_rot)

    out = np.stack([out_x, out_y], axis=2)                                      # (n_poly, M, 2)

    # Degenerate polygons (too few vertices, zero area) -> None
    bad = (lens < 3) | (a_axis <= 1e-12) | (b_axis <= 1e-12) | ~np.isfinite(a_axis)
    return out[~bad]

def voronoi_cut_cells(img_small, pal_indices, n_palette, palette, w, h, n_seeds, manual_seeds, rng,
                         bias_type, output_shape=None, warp_polygons=False):
    seeds = manual_seeds if len(manual_seeds) > 0 else generate_seeds(w, h, n_seeds, img_small, rng, bias_type=bias_type)
    rect = np.asarray([(0.0, 0.0), (w, 0.0), (w, h), (0.0, h)])

    polygons = voronoi_batch(seeds, rect)

    if output_shape == "rect":
        polygons = min_area_rect_axis_aligned_batch(polygons)
        side_x = polygons[:, 2, 0] - polygons[:, 0, 0]
        side_y = polygons[:, 2, 1] - polygons[:, 0, 1]
        order = np.argsort(-(side_x * side_y))
        polygons = polygons[order]
    elif output_shape == "ellipse":
        n_seg = 24 if n_seeds <= 500 else 12
        polygons = min_enclosing_ellipse_polygon_batch(polygons, n_seg, rng)
    elif output_shape == "biscuit":
        n_seg = 36
        polygons = min_enclosing_ellipse_polygon_batch(polygons, n_seg, rng, jitter_type="biscuit")

    
    if warp_polygons:
        centers = generate_seeds(w, h, rng.integers(1, 3, endpoint=True), img_small, rng, bias_type)
        polygons = warp_polygons_batch(polygons, centers, w, h, rng)

    return polygons


# crystals cut
def crystals_cut_cells(img_small, pal_indices, n_palette, palette, w, h, n_seeds, manual_seeds, rng,
                         bias_type):
    centers = manual_seeds if len(manual_seeds) > 0 else generate_seeds(w, h, n_seeds // 100 + 1, img_small, rng, bias_type=bias_type)
    rect = np.asarray([(0.0, 0.0), (w, 0.0), (w, h), (0.0, h)])

    seeds = grid_seeds(w, h, n_seeds)
    nr = np.hypot(w, h)
    # (N, M, 2)
    diff = seeds[:, None, :] - centers[None, :, :]
    d = np.sqrt((diff ** 2).sum(axis=-1)) + nr * 5e-3
    # d = np.maximum(d, 1e-12)

    v = (diff / (d[..., None] ** 2)).sum(axis=1) * nr / np.sqrt(len(centers)) * 5   # (N, 2)
    seeds += v

    return voronoi_batch(seeds, rect)


# awn cut
def awns_cut_cells(img_small, pal_indices, n_palette, palette, w, h, n_seeds, manual_seeds, rng,
                         bias_type):
    centers = manual_seeds if len(manual_seeds) > 0 else generate_seeds(w, h, n_seeds // 100 + 1, img_small, rng, bias_type=bias_type)
    rect = np.asarray([(0.0, 0.0), (w, 0.0), (w, h), (0.0, h)])

    seeds = grid_seeds(w, h, n_seeds)
    nr = np.sqrt(w * h / len(centers)) / 2 * rng.uniform(0.5, 2.0, size=len(centers))
    # (N, M, 2)
    diff = seeds[:, None, :] - centers[None, :, :]
    d = np.sqrt((diff ** 2).sum(axis=-1))
    dvalid = np.logical_and.reduce(d > nr[None, :], axis=-1)
    seeds = seeds[dvalid]
    # put centers on top to cover some bad small cell cuts
    full_seeds = np.concatenate([seeds, centers])
    weights = np.zeros(len(full_seeds))
    weights[-len(centers):] = (nr * 0.9) ** 2

    def _process_inner(args):
        poly, centeroid = args
        P = poly - centeroid

        thetas = np.atan2(P[:, 1], P[:, 0])
        dthetas = np.abs(np.diff(thetas, prepend=thetas[-1]))
        dthetas = np.minimum(dthetas, 2 * np.pi - dthetas)
        max_angle_step = np.pi / 6
        bad = dthetas > max_angle_step

        if bad.any():
            bad_idx = np.nonzero(bad)[0]
            segs = np.ceil(dthetas[bad] / max_angle_step)
            Pgood = np.split(P, bad_idx)
            Plist = []
            for i, (idx, n) in enumerate(zip(bad_idx, segs)):
                Plist.append(Pgood[i])
                Plist.append(P[idx - 1] + (P[idx] - P[idx - 1])[None, :] * (np.arange(1, n) / n)[:, None])
            Plist.append(Pgood[-1])
            P = np.concatenate(Plist)

        thetas = np.atan2(P[:, 1], P[:, 0])
        dthetas = np.abs(np.diff(thetas, prepend=thetas[-1]))
        dthetas = np.minimum(dthetas, 2 * np.pi - dthetas)
        min_angle_step = np.pi / 12

        good_idx = []
        sumdt = 0
        for i, dt in enumerate(dthetas):
            sumdt += dt
            if sumdt > min_angle_step:
                good_idx.append(i)
                sumdt = 0

        Pgood = P[good_idx]

        PNgood = np.roll(Pgood, -1, axis=0)
        Pinner = (Pgood + PNgood) / 2 * 2 / 3

        polys_outer = []

        for i, inext, pin in zip(good_idx, np.roll(good_idx, -1), Pinner):
            if i < inext:
                part = P[i: inext + 1]
            else:
                part = np.concatenate([P[i:], P[:inext + 1]])
            polys_outer.append(np.concatenate([part, [pin]]) + centeroid)

        polys_inner = np.stack([
            PNgood / 3,
            Pinner,
            PNgood,
            np.roll(Pinner, -1, axis=0)
        ], axis=-2) + centeroid

        polys_inner2 = np.stack([
            np.zeros_like(Pgood),
            Pgood / 3,
            Pinner,
            PNgood / 3
        ], axis=-2) + centeroid

        out = []
        out.extend(polys_outer)
        out.extend(polys_inner)
        out.extend(polys_inner2)

        return out


    # background
    polygons = voronoi_batch(full_seeds, rect)
    
    # forground awns
    big_polygons = voronoi_batch(full_seeds, rect, selected_seeds_idx=np.arange(len(full_seeds) - len(centers), len(full_seeds)), weights=weights)
    for x in thread_pool.map(_process_inner, zip(big_polygons, centers)):
        polygons.extend(x)

    return polygons


# rampart cut
def rampart_cut_cells(img_small, pal_indices, n_palette, palette, w, h, n_seeds, manual_seeds, rng,
                         bias_type):
    centers = manual_seeds if len(manual_seeds) > 0 else generate_seeds(w, h, n_seeds // 10, img_small, rng, bias_type=bias_type)
    rect = np.asarray([(0.0, 0.0), (w, 0.0), (w, h), (0.0, h)])

    seeds = grid_seeds(w, h, n_seeds)

    # background
    polygons = voronoi_batch(seeds, rect)
    
    # foreground
    fg_polygons = voronoi_batch(centers, rect)
    n_fg_poly = len(fg_polygons)
    lens = np.fromiter((len(p) for p in fg_polygons), dtype=np.int64)
    P = np.concatenate([np.asarray(p, dtype=np.float64) for p in fg_polygons], axis=0)  # (T, 2)
    poly_id = np.repeat(np.arange(n_fg_poly), lens)

    P -= centers[poly_id]

    thetas = np.atan2(P[:, 1], P[:, 0])
    phase = rng.uniform(0.0, 2 * np.pi, size=n_fg_poly)
    amp = rng.uniform(0.25, 0.75, size=n_fg_poly)
    radical = 1.0 - (1 + np.cos(thetas * 2 + phase[poly_id])) / 2 * amp[poly_id]
    P *= radical[:, None]

    P += centers[poly_id]

    polygons.extend(np.split(P, np.cumsum(lens)[:-1]))

    return polygons


def crusaders_cut_cells(img_small, pal_indices, n_palette, palette, w, h, n_seeds, manual_seeds, rng,
                         bias_type):
    seeds = manual_seeds if len(manual_seeds) > 0 else generate_seeds(w, h, n_seeds // 9, img_small, rng, bias_type=bias_type)
    rect = np.asarray([(0.0, 0.0), (w, 0.0), (w, h), (0.0, h)])

    polygons = voronoi_batch(seeds, rect)

    def _clip(args):
        poly, a, b, c1, c2, c3 = args
        lo = np.min(poly, axis=0)
        hi = np.max(poly, axis=0)
        half_line_width = np.min(hi - lo) / 9
        lines = [
            (a, b, c1 + half_line_width),
            (a, b, c1 - half_line_width),
            (b, a, c2 + half_line_width),
            (-b, a, c3 + half_line_width)
        ]

        out = [poly]
        for a, b, c in lines:
            out = clip_polygon_halfplane_both_batch(out, a, b, c)
        return out
    
    thetas = rng.uniform(-1.0, 1.0, size=len(seeds)) * np.pi / 12
    oa = np.sin(thetas)
    ob = np.cos(thetas)
    centroids = polygon_centroid_batch(polygons)
    oc1 = -(centroids[:, 0] * oa + centroids[:, 1] * ob)
    oc2 = -(centroids[:, 0] * ob + centroids[:, 1] * oa)
    oc3 = -(centroids[:, 0] * -ob + centroids[:, 1] * oa)

    final_polygons = []
    for x in thread_pool.map(_clip, zip(polygons, oa, ob, oc1, oc2, oc3)):
        final_polygons.extend(x)

    return final_polygons


# bubble and fan cut
def _make_ribs(seed, r_vis, th0, sw, rib_step, rib_thickness_deg, r_inner=0.0):
    """Vectorized rib builder.

    Returns a list of (3,2) triangles, one per angular slice of ~rib_step
    over [th0, th0+sw]. Slices are re-normalized so they tile the sector
    exactly (no gap/overlap at the edges).

    If rib_thickness_deg > 0, each slice is narrowed to that angular width
    around the slice midpoint (still returned as a triangle).
    """
    n_full = max(1, int(round(sw / rib_step)))
    step = sw / n_full

    # Angular slice edges: shape (n_full+1,)
    edges = th0 + step * np.arange(n_full + 1)

    if rib_thickness_deg <= 1e-12:
        a0 = edges[:-1]                       # (n_full,)
        a1 = edges[1:]                        # (n_full,)
    else:
        half = math.radians(rib_thickness_deg) / 2.0
        mid = 0.5 * (edges[:-1] + edges[1:])  # (n_full,)
        a0 = np.clip(mid - half, th0, th0 + sw)
        a1 = np.clip(mid + half, th0, th0 + sw)
        keep = a1 > a0
        a0 = a0[keep]
        a1 = a1[keep]
        if a0.size == 0:
            return []

    # Arc points: (n_full, 2) each
    p0 = seed[None,:] + r_vis * np.column_stack([np.cos(a0), np.sin(a0)])
    p1 = seed[None,:] + r_vis * np.column_stack([np.cos(a1), np.sin(a1)])

    # Stack into (n_full, 3, 2) triangles: [apex, p0, p1]
    if r_inner == 0.0:
        tris = np.empty((a0.size, 3, 2))
        tris[:, 0, :] = seed
        tris[:, 1, :] = p0
        tris[:, 2, :] = p1
    else:
        tris = np.empty((a0.size, 4, 2))
        p2 = seed[None,:] + r_inner * np.column_stack([np.cos(a1), np.sin(a1)])
        p3 = seed[None,:] + r_inner * np.column_stack([np.cos(a0), np.sin(a0)])
        tris[:, 0, :] = p0
        tris[:, 1, :] = p1
        tris[:, 2, :] = p2
        tris[:, 3, :] = p3
    return tris

def fans_cut_cells(
        img_small, pal_indices, n_palette, palette, w, h,
        n_seeds, manual_seeds, rng, bias_type,
        sector_sweep=2 * np.pi,
        output_mode="sector",       # "sector" | "fan"
        split_fan_face=False,
        rib_step_deg=15.0,          # one rib per ~30°
        rib_thickness=0.0):         # optional: give ribs a small thickness
    """Sequential sector-growth partition with optional folding-fan output.

    output_mode:
      "sector" -> list of polygons (one per seed)  [backward compatible]
      "fan"    -> list of dicts, one per seed:
                  {"face": (n_arc+2,2) polygon,
                   "ribs": list of (3,2) triangles,
                   "center", "theta0", "sweep", "radius"}

    rib_step_deg   : angular spacing between ribs, default 30°.
    rib_thickness  : if > 0, ribs are drawn as thin quads of this angular
                     width (in degrees) instead of zero-width triangles.
    """
    rib_step = math.radians(rib_step_deg)
    n_poly_per_seed = 1
    if output_mode == "fan":
        n_poly_per_seed += sector_sweep / rib_step / 2
        
    n_target = max(int(n_seeds / n_poly_per_seed), 1)

    # --- coverage-tracking raster ---
    res = int(np.sqrt(n_target * 12))
    res = min(256, max(64, res))
    aspect = w / max(h, 1e-6)
    if aspect >= 1.0:
        gw = res
        gh = max(2, int(round(res / aspect)))
    else:
        gh = res
        gw = max(2, int(round(res * aspect)))
    cw = w / gw
    ch = h / gh
    gx = (np.arange(gw) + 0.5) * cw
    gy = (np.arange(gh) + 0.5) * ch
    GX, GY = np.meshgrid(gx, gy)

    # --- growth increment per step ---
    arrival = np.full((gh, gw), np.inf, dtype=np.float64)

    max_steps = max(n_target * 2, 64)
    max_seeds = max(n_target * 2, 64)

    l_seeds = 0
    seeds = np.zeros((max_seeds, 2), dtype=np.float64)
    birth_times = np.zeros(max_seeds, dtype=np.int32)

    steps = np.linspace(0.0, 1.0, max_steps)
    factors = steps if output_mode == "fan" else np.pow(10.0, -steps)
    overlap_times = 4.0
    dr_unit = overlap_times * np.sqrt((w * h / n_target) * (2.0 * np.pi / sector_sweep) / np.pi) / factors[:n_target].sum()
    dr_seq = dr_unit * factors
    R = np.concatenate([[0.0], np.cumsum(dr_seq)])

    if sector_sweep >= 2.0 * np.pi - 1e-9:
        angles = np.zeros(max_seeds)
        sweeps = np.full(max_seeds, 2.0 * np.pi)
    else:
        angle_step_sign = rng.choice([-1.0, 1.0])
        base_angle0 = rng.uniform(0.0, 2.0 * np.pi)
        # golden-angle spacing
        angles = (base_angle0
                  + (angle_step_sign * np.arange(max_seeds) * 2.399963229728653)
                  + rng.uniform(-0.15, 0.15) * sector_sweep) % 2.0 * np.pi
        sweeps = sector_sweep * (1.0 + rng.uniform(-0.25, 0.25, size=max_seeds))

    # th0, sw
    seed_angels = np.column_stack([angles, sweeps])

    def add_seed(c, t, theta0, sweep):
        nonlocal l_seeds

        # Sector coverage mask: distance ≤ current radius AND direction within [theta0, theta0+sweep].
        dx = GX - c[0]
        dy = GY - c[1]
        dist = np.hypot(dx, dy)
        Rt = R[t:] - R[t]
        arrival_new = np.searchsorted(Rt, dist, side='left').astype(np.float64)
        arrival_new += t
        if sweep <= 2.0 * np.pi - 1e-9:
            ang = (np.arctan2(dy, dx) - theta0) % (2.0 * np.pi)
            arrival_new[ang > sweep] = np.inf
        np.minimum(arrival, arrival_new, out=arrival)

        # limit the number of final output
        # if len(seeds) > n_target:
        #     return
        
        seeds[l_seeds] = c
        birth_times[l_seeds] = t
        l_seeds += 1

    # --- initial seed(s): all born at step 0 ---
    if manual_seeds is not None and len(manual_seeds) > 0:
        init = np.asarray(manual_seeds, dtype=np.float64)
        init = np.clip(init, (0.0, 0.0), (w, h))
    else:
        init = generate_seeds(w, h, 1, img_small, rng, bias_type)

    for c in init:
        th0, sw = seed_angels[l_seeds - 1]
        add_seed(c, 0, th0, sw)
    t = 1

    # --- simulate growth until fully covered ---
    weights = _seed_weights(img_small, rng, bias_type)
    # grow fan from border to center by default
    if weights is None and output_mode == "fan":
        weights = (np.arange(gh)[:, None] / gh - 0.5) ** 2 + (np.arange(gw)[None: :] / gw - 0.5) ** 2 + 0.5
        # weights = weights.max() + 1 - weights

    while t < max_steps and l_seeds < max_seeds:
        # if arrival.max() <= t:
        #     break
        uncovered = arrival > t
        uy, ux = np.nonzero(uncovered)
        if len(uy) == 0:
            break
        if weights is not None:
            prob = weights[uy, ux]
            prob = prob / prob.sum()
            k = int(rng.choice(len(uy), p=prob))
        else:
            k = int(rng.integers(len(uy)))
        cx = (ux[k] + rng.uniform(0.2, 0.8)) * cw
        cy = (uy[k] + rng.uniform(0.2, 0.8)) * ch
        c = np.clip((cx, cy), (0.0, 0.0), (w, h))
        th0, sw = seed_angels[l_seeds - 1]
        add_seed(c, t, th0, sw)
        t += 1

    T_final = t

    # --- output one polygon per sector ---
    seeds = seeds[:l_seeds]
    seed_angels = seed_angels[:l_seeds]
    birth_times = birth_times[:l_seeds]
    r = R[T_final] - R[birth_times]

    good = r > 0

    seed_angels = seed_angels[good]
    seeds = seeds[good]
    r = r[good]

    # make fans near center or conner in front, by layers
    # if output_mode == "fan":
    #     # is_small = np.where(birth_times > T_final // 3 * 2, 1.0, 0.0)
    #     thetas = seed_angels[:,0] + seed_angels[:,1] / 2
    #     order = np.argsort(-np.sum((seeds / (w, h) - 0.5) ** 2, axis=-1))
    #     seed_angels = seed_angels[order]
    #     seeds = seeds[order]
    #     r = r[order]

    polygons = []

    for seed, rr, (th0, sw) in zip(seeds, r, seed_angels):
        n_arc = max(1, int(round(sw / rib_step)))
        if sw >= 2.0 * np.pi - 1e-9:
            # Full circle: regular n_arc-gon
            thetas = np.linspace(0.0, 2.0 * np.pi, n_arc, endpoint=False)
            r_vis = rr / math.cos(math.pi / n_arc)
            pts = np.column_stack([np.cos(thetas), np.sin(thetas)]) * r_vis
            face = pts + seed

            if output_mode == "fan" and rr > dr_unit:
                # Circle has no natural sector; treat as sweep=2π, ribs every 30°
                ribs = _make_ribs(cx, cy, r_vis / 2, 0.0, 2.0 * np.pi,
                                  rib_step, rib_thickness)
                polygons.append(face)
                polygons.extend(ribs)
            else:
                polygons.append(face)
        else:
            # Sector: center + n_arc arc points
            thetas = np.linspace(th0, th0 + sw, n_arc + 1)
            half_step = sw / (2.0 * n_arc)
            r_vis = rr / max(math.cos(half_step), 1e-6)
            arc = np.column_stack([np.cos(thetas), np.sin(thetas)]) * r_vis

            if output_mode == "fan" and rr > dr_unit:
                if split_fan_face:
                    ribs = _make_ribs(seed, r_vis, th0, sw,
                                    rib_step * 2, rib_thickness, r_inner=r_vis / 2)
                    polygons.extend(ribs)
                else:
                    face = np.vstack([arc / 2.1 + seed, arc[::-1] + seed])
                    polygons.append(face)
                ribs = _make_ribs(seed, r_vis / 2, th0, sw,
                                  rib_step, rib_thickness)
                polygons.extend(ribs)
            else:
                face = np.vstack([seed, arc + seed])
                polygons.append(face)

    return polygons

# ---------- maze cut ----------
def maze_cut_cells(img_small, pal_indices, n_palette, palette, w, h, n_seeds, manual_seeds, rng,
                   bias_type, wall_thickness_ratio=0.5, break_ratio=0.35):
    """Fake-maze partition -> connected components as polygons.

    Strategy:
      1. Build a low-res grid (gw, gh) from n_seeds.
      2. Every adjacent cell pair starts with a wall between them.
      3. Randomly knock walls down: a wall may only be removed if its two
         cells are in different connected components (union-find). Walls
         between already-connected cells are never removed -> no cycles.
      4. Group cells by connected component and emit each component's
         outline as one polygon (union of its grid cells).
    """
    w = float(w)
    h = float(h)
    if w < 2 or h < 2 or n_seeds < 1:
        return []

    # ---- 1. Low-res grid from aspect ratio and n_seeds ----
    aspect = w / max(h, 1e-6)
    gw = max(2, int(round(math.sqrt(n_seeds * aspect))))
    gh = max(2, int(round(n_seeds / gw)))
    gw = max(2, min(gw, int(w)))
    gh = max(2, min(gh, int(h)))

    cell_w = w / gw
    cell_h = h / gh
    n_cells = gw * gh

    def cid(cx, cy):
        return cy * gw + cx

    # ---- 2. Optional manual seeds: pre-connect their local neighbourhood ----
    priority_cells = []
    if manual_seeds is not None and len(manual_seeds) > 0:
        seeds = np.asarray(manual_seeds, dtype=np.float64)
        gx = np.clip((seeds[:, 0] / w * gw).astype(np.int64), 0, gw - 1)
        gy = np.clip((seeds[:, 1] / h * gh).astype(np.int64), 0, gh - 1)
        priority_cells = list(set(int(gy[i]) * gw + int(gx[i]) for i in range(len(seeds))))

    # ---- 3. Collect all internal walls (edge between two cells) ----
    # orient: 0 = vertical wall (between left/right), 1 = horizontal wall (top/bottom)
    cx, cy = np.meshgrid(np.arange(gw - 1), np.arange(gh))
    cx = cx.ravel()
    cy = cy.ravel()
    wallsv = np.column_stack([cid(cx, cy), cid(cx + 1, cy), np.full(len(cx), 0), cx, cy])

    cx, cy = np.meshgrid(np.arange(gw), np.arange(gh - 1))
    cx = cx.ravel()
    cy = cy.ravel()
    wallsh = np.column_stack([cid(cx, cy), cid(cx, cy + 1), np.full(len(cx), 1), cx, cy])

    walls = np.concatenate([wallsv, wallsh])

    if len(walls) == 0:
        return [np.array([(0.0, 0.0), (w, 0.0), (w, h), (0.0, h)])]

    # ---- 4. Random order, biased by image weights ----
    weights = _seed_weights(img_small, rng, bias_type)
    if weights is not None:
        hh, ww = weights.shape
        mid_x = (walls[:, 3] + 0.5) / gw * ww
        mid_y = (walls[:, 4] + 0.5) / gh * hh
        ix = np.clip(mid_x.astype(np.int64), 0, ww - 1)
        iy = np.clip(mid_y.astype(np.int64), 0, hh - 1)
        prio = weights[iy, ix].astype(np.float64)
        prio = prio / (prio.max() + 1e-12)
        order = np.argsort(prio + rng.uniform(0.0, 0.5, size=len(prio)))
    else:
        order = rng.permutation(len(walls))

    # ---- 5. Knock down walls only across different components ----
    uf = UnionFind(n_cells)
    for c in priority_cells:
        cx, cy = c % gw, c // gw
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nx, ny = cx + dx, cy + dy
            if 0 <= nx < gw and 0 <= ny < gh:
                uf.union(c, cid(nx, ny))

    kept = np.ones(len(walls), dtype=bool)

    target_removed = int(len(walls) * break_ratio)
    removed = 0
    for wi in order:
        if removed >= target_removed:
            break
        a, b = walls[wi, 0], walls[wi, 1]
        if uf.connected(a, b):
            # Already connected -> this wall must stay (no cycles allowed).
            continue
        uf.union(a, b)
        kept[wi] = False
        removed += 1

    # ---- 6. Group cells by component, emit each component's outline ----
    polygons = [
        grid_mask_to_polygon(cells % gw, cells // gw) * (cell_w, cell_h)
        for cells in uf.components()
    ]

    # output walls
    walls = walls[kept]
    t = max(1.0, min(cell_w, cell_h) * wall_thickness_ratio)
    half = t * 0.5

    is_v = walls[:, 2] == 0
    cx = walls[:, 3]
    cy = walls[:, 4]
    x = (cx + 1) * cell_w
    y = (cy + 1) * cell_h
    x0 = cx * cell_w
    x1 = (cx + 1) * cell_w
    y0 = cy * cell_h
    y1 = (cy + 1) * cell_h
    xs = np.zeros((len(walls), 4))
    ys = np.zeros((len(walls), 4))

    xs[is_v] = np.stack([x - half, x + half, x + half, x - half], axis=1)[is_v]
    ys[is_v] = np.stack([y0, y0, y1, y1], axis=1)[is_v]

    xs[~is_v] = np.stack([x0, x1, x1, x0], axis=1)[~is_v]
    ys[~is_v] = np.stack([y - half, y - half, y + half, y + half], axis=1)[~is_v]

    polygons.extend(np.stack([xs, ys], axis=-1))

    return polygons

# hearts
def hearts_cut_cells(
        img_small, pal_indices, n_palette, palette, w, h,
        n_seeds, manual_seeds, rng, bias_type,
        output_mode="heart"
    ):
    n_target = max(1, n_seeds)
    # --- coverage-tracking raster ---
    res = int(np.sqrt(n_target * 12))
    res = min(256, max(64, res))
    aspect = w / max(h, 1e-6)
    if aspect >= 1.0:
        gw = res
        gh = max(2, int(round(res / aspect)))
    else:
        gh = res
        gw = max(2, int(round(res * aspect)))
    cw = w / gw
    ch = h / gh
    gx = (np.arange(gw) + 0.5) * cw
    gy = (np.arange(gh) + 0.5) * ch
    GX, GY = np.meshgrid(gx, gy)

    # --- growth increment per step ---
    covered = np.zeros((gh, gw), dtype=bool)

    max_steps = max(n_target * 2, 64)
    max_seeds = max(n_target * 2, 64)

    steps = np.linspace(0.0, 1.0, max_steps)
    factors = 1.0 / (1.0 + 19.0 * steps)
    # factors = rng.uniform(0.5, 1.5, size=max_seeds)
    overlap_times = 1.6
    r_unit = overlap_times * np.sqrt((w * h) / factors[:n_target].sum() / np.pi)
    r_seq = r_unit * factors

    l_seeds = 0
    seeds = np.zeros((max_seeds, 2), dtype=np.float64)
    angle_step_sign = rng.choice([-1.0, 1.0])
    base_angle0 = rng.uniform(0.0, 2.0 * np.pi)
    # golden-angle spacing
    seed_angels = (base_angle0
                + (angle_step_sign * np.arange(max_seeds) * 2.399963229728653)
                ) % 2.0 * np.pi
    asymmetric_jitters = rng.uniform(-1.0, 1.0, size=max_seeds)

    def _heart_fun(theta, jitter):
        if output_mode=="asymmetric":
            theta %= (2.0 * np.pi)
            jitter *= 0.5 * np.pi
            jitter += np.where(jitter < 0.0, -0.25 * np.pi, 0.25 * np.pi)
            amp = np.abs(theta / np.pi - 1.0) ** 1.5
            distor = 1.0 - np.cos(theta + jitter) / 2.0
            return amp * distor * 2.6
        elif output_mode == "butterflies":
            jitter *= 0.5 * np.pi
            jitter += np.where(jitter < 0.0, -0.25 * np.pi, 0.25 * np.pi)
            return (1.25 - 0.5 * np.cos(4.0 * theta)) * (1.0 - 0.5 * np.cos(theta + jitter))
        elif output_mode == "shuliken":
            sign = np.where(jitter < 0.0, -1.0, 1.0)
            wave_len = 2.0 * np.pi / 4.0
            threshold = 0.75
            amp = (sign * theta) % wave_len / wave_len - threshold
            amp /= np.where(amp < 0.0, -threshold, (1.0 - threshold))
            amp2 = 0.1 + np.abs(jitter) ** 2 * 0.4
            return (amp2 + amp * (1.0 - amp2)) * 2.2
        elif output_mode == "gears":
            wave_len = 2.0 * np.pi / 6.0
            threshold = 0.35 + 0.1 * jitter
            amp = np.where(theta % wave_len / wave_len - threshold < 0.0, 0.0, 1.0)
            return 1.0 + 0.35 * amp
        elif output_mode == "maples":
            sign = np.where(jitter < 0.0, -1.0, 1.0)
            wave_len = 2.0 * np.pi / 6.0
            threshold = 0.75
            amp = (sign * theta) % wave_len / wave_len - threshold
            amp /= np.where(amp < 0.0, -threshold, (1.0 - threshold))
            amp2 = 0.2 + np.abs(jitter) ** 2 * 0.3
            jitter *= np.pi
            distor = 1.0 - np.cos(theta + jitter) / 2.0
            return (amp2 + amp * (1.0 - amp2)) * 2.2 * distor
        # todo feathers

        theta %= (2.0 * np.pi)
        amp = np.abs(theta / np.pi - 1.0)
        return amp * 2.2

    def add_seed(c):
        nonlocal l_seeds
        dx = GX - c[0]
        dy = GY - c[1]
        dist = np.hypot(dx, dy)
        theta = np.arctan2(dy, dx)
        new_covered = dist < r_seq[l_seeds] * _heart_fun(theta + seed_angels[l_seeds], asymmetric_jitters[l_seeds])
        np.logical_or(covered, new_covered, out=covered)
        seeds[l_seeds] = c
        l_seeds += 1

    # --- initial seed(s): all born at step 0 ---
    if manual_seeds is not None and len(manual_seeds) > 0:
        init = np.asarray(manual_seeds, dtype=np.float64)
        init = np.clip(init, (0.0, 0.0), (w, h))
    else:
        init = generate_seeds(w, h, 1, img_small, rng, bias_type)

    for c in init:
        add_seed(c)
    t = 1

    # --- simulate growth until fully covered ---
    weights = _seed_weights(img_small, rng, bias_type)
    while t < max_steps and l_seeds < max_seeds:
        if covered.all():
            break
        uy, ux = np.nonzero(~covered)
        if len(uy) == 0:
            break
        if weights is not None:
            prob = weights[uy, ux]
            prob = prob / prob.sum()
            k = int(rng.choice(len(uy), p=prob))
        else:
            k = int(rng.integers(len(uy)))
        cx = (ux[k] + rng.uniform(0.2, 0.8)) * cw
        cy = (uy[k] + rng.uniform(0.2, 0.8)) * ch
        c = np.clip((cx, cy), (0.0, 0.0), (w, h))
        add_seed(c)
        t += 1

    # --- output one polygon per sector ---
    seeds = seeds[:l_seeds]
    seed_angels = seed_angels[:l_seeds]
    r_seq = r_seq[:l_seeds]
    asymmetric_jitters = asymmetric_jitters[:l_seeds]

    polygons = []
    n_arc = 36
    
    if output_mode in ["heart", "asymmetric", "maples"]:
        thetas = (1.0 - np.cos(np.linspace(0.0, 1.0, n_arc, endpoint=False) * np.pi)) / 2.0 * 2.0 * np.pi
    else:
        thetas = np.linspace(0.0, 2.0 * np.pi, n_arc, endpoint=False)

    for seed, rr, th0, aj in zip(seeds, r_seq, seed_angels, asymmetric_jitters):
        r_vis = rr * _heart_fun(thetas, aj) / math.cos(math.pi / n_arc)
        th = thetas - th0
        pts = np.column_stack([np.cos(th), np.sin(th)]) * r_vis[:, None]
        polygons.append(pts + seed)

    return polygons


# ---------- Triangle-based per-cell sampling ----------

def dominant_palette_index_for_polygons(polygons, pal_indices, n_palette, w, h):
    """For each polygon, the dominant palette index of the pixels it covers.

    We rasterize each polygon separately using a simple even-odd point-in-polygon
    test on a per-polygon bounding box. For a few hundred cells this is fine.
    """
    def _process(args):
        pal_indices, poly, w, h = args
        lo = np.maximum(np.floor(np.min(poly, axis=0)), (0, 0)).astype(np.int32)
        hi = np.minimum(np.ceil(np.max(poly, axis=0)), (w, h)).astype(np.int32)
        if np.prod(hi - lo) <= 0:
            return 0
        x0, y0 = lo
        x1, y1 = hi
        # Pixel centers in bbox
        gx, gy = np.meshgrid(np.arange(x0, x1) + 0.5, np.arange(y0, y1) + 0.5)
        # Edge endpoints, closed loop
        ax = poly[:, 0]                     # (N,)
        ay = poly[:, 1]
        bx = np.roll(poly[:, 0], -1)        # (N,)  b = next vertex
        by = np.roll(poly[:, 1], -1)

        # Broadcast to (N, H, W)
        AY = ay[:, None, None]
        BY = by[:, None, None]
        AX = ax[:, None, None]
        BX = bx[:, None, None]

        cond = (AY > gy) != (BY > gy)                       # (N, H, W) bool
        x_int = (BX - AX) * (gy - AY) / (BY - AY + 1e-12) + AX
        cross = cond & (gx < x_int)                         # (N, H, W)

        inside = np.bitwise_xor.reduce(cross, axis=0)       # (H, W) bool
        if not inside.any():
            return 0
        # Map flat local index back to global pixel index
        local_y, local_x = np.nonzero(inside)
        vals = pal_indices[local_y + y0, local_x + x0]
        counts = np.bincount(vals, minlength=n_palette)
        return np.argmax(counts)

    results = list(thread_pool.map(_process, [(pal_indices, poly, w, h) for poly in polygons]))
    return np.array(results, dtype=np.int32)

# ---------- Inkscape extension ----------

class VectorStainedGlassExtension(inkex.EffectExtension):
    def add_arguments(self, pars):
        pars.add_argument(
            "--blur_size", type=int, default=0,
            help="Blur size applied before segmentation; 0 disables blur",
        )
        pars.add_argument(
            "--cell_shape", type=str, default="voronoi",
            choices=[
                "voronoi", "triangles", "quads", "knife_cut",
                "metro", "flowers", "flowers_soft", "river",
                "flowers_in_river", "splinters", "splinters2", "splinters3", "crystals",
                "poster_wall", "pebbles", "pebbles_in_river", "awns", "crusaders",
                "rampart", "bubbles", "folding_fans", "folding_fans2", "maze",
                "hearts", "hearts2", "butterflies", "biscuits", "glass_facade", "glass_facade2",
                "shuliken", "gears", "maples"
            ]
        )
        pars.add_argument("--n_colors", type=int, default=12)
        pars.add_argument("--n_seeds", type=int, default=600)
        pars.add_argument("--stroke_width", type=float, default=2.0)
        pars.add_argument("--bias_type", type=str, default="none",
            choices=["none", "edges", "brightness", "saliency"],
        )
        pars.add_argument("--random_seed", type=int, default=42)
        pars.add_argument("--max_dim", type=int, default=600)
        pars.add_argument("--clip_to_image", type=inkex.Boolean, default=False)

    def _load_image(self, image):
        xlink = image.get("{http://www.w3.org/1999/xlink}href")
        if xlink is None:
            xlink = image.get("href")
        if xlink is None:
            raise ValueError("Image element has no href")

        if xlink.startswith("data:image"):
            _, data = xlink.split(",", 1)
            return Image.open(io.BytesIO(base64.b64decode(data))).convert("RGB")

        if not os.path.isabs(xlink):
            base = os.path.dirname(self.document_path) if self.document_path else os.getcwd()
            xlink = os.path.normpath(os.path.join(base, xlink))
        return Image.open(xlink).convert("RGB")

    @staticmethod
    def _parse_length(value):
        if value is None:
            raise ValueError("missing length")
        return float(convert_unit(str(value), "px"))

    def _image_geometry(self, image):
        x = self._parse_length(image.get("x", 0))
        y = self._parse_length(image.get("y", 0))
        w = self._parse_length(image.get("width"))
        h = self._parse_length(image.get("height"))
        transform = image.get("transform")
        return x, y, w, h, transform

    def effect(self):
        image = None
        manual_seeds = []
        for el in self.svg.selection.values():
            if image is None and isinstance(el, inkex.Image):
                image = el
            else:
                # use non image elements as manual seeds, replacing random generated seed
                manual_seeds.append([int(convert_unit(str(value), "px")) for value in el.bounding_box().center])
       
        if image is None:
            inkex.errormsg("Please select a bitmap image first.")
            return
        
        try:
            img = self._load_image(image)
            img_x, img_y, img_w, img_h, img_transform = self._image_geometry(image)
        except Exception as e:
            inkex.errormsg(f"Cannot read image: {e}")
            return
     
        orig_w, orig_h = img.size
        max_dim = self.options.max_dim
        if max(orig_w, orig_h) > max_dim:
            ratio = max_dim / max(orig_w, orig_h)
            w, h = int(orig_w * ratio), int(orig_h * ratio)
            img_small = img.resize((w, h))
        else:
            w, h = orig_w, orig_h
            img_small = img

        if len(manual_seeds) > 0:
            manual_seeds = np.asarray(manual_seeds) - (img_x, img_y)
            mask = (manual_seeds[:,0] >= 0) & (manual_seeds[:,0] < img_w) & (manual_seeds[:,1] >= 0) & (manual_seeds[:,1] < img_h)
            manual_seeds = np.round(manual_seeds[mask] / img_w * w)

        blur_size = max(0, self.options.blur_size)
        if blur_size > 0:
            blur_size = int(blur_size) // 2 * 2 + 1
            img_small = img_small.filter(ImageFilter.MedianFilter(size=blur_size))

        if w < 1 or h < 1:
            inkex.errormsg("Image is too small.")
            return

        rng = np.random.default_rng(self.options.random_seed)

        # 1. Quantize -> palette index map
        pal_indices, palette = pil_quantize_indices(img_small, self.options.n_colors)
        n_palette = len(palette)

        # 2. Build cells according to the chosen shape
        cell_shape = self.options.cell_shape
        polygons = []
        dom_idx = None
        n_seeds = min(int(self.options.n_seeds), max(1, w * h // 100))

        if cell_shape == "triangles":
            seeds = manual_seeds if len(manual_seeds) > 0 else generate_seeds(w, h, n_seeds, img_small, rng, bias_type=self.options.bias_type)
            polygons = triangle_cells(w, h, seeds)
        elif cell_shape == "quads":
            seeds = manual_seeds if len(manual_seeds) > 0 else generate_seeds(w, h, n_seeds, img_small, rng, bias_type=self.options.bias_type)
            polygons = quad_cut_cells(w, h, seeds)
        elif cell_shape == "knife_cut":
            polygons = knife_cut_cells(
                img_small, pal_indices, n_palette, palette, w, h, n_seeds, manual_seeds, rng,
                bias_type=self.options.bias_type
            )
        elif cell_shape == "metro":
            polygons = metro_cut_cells(
                img_small, pal_indices, n_palette, palette, w, h, n_seeds, manual_seeds, rng,
                bias_type=self.options.bias_type
            )
        elif cell_shape == "flowers":
            polygons = flowers_cut_cells(
                img_small, pal_indices, n_palette, palette, w, h, n_seeds, manual_seeds, rng,
                bias_type=self.options.bias_type
            )
        elif cell_shape == "flowers_soft":
            polygons = flowers_soft_cut_cells(
                img_small, pal_indices, n_palette, palette, w, h, n_seeds, manual_seeds, rng,
                bias_type=self.options.bias_type
            )
        elif cell_shape == "river":
            polygons = river_cut_cells(
                img_small, pal_indices, n_palette, palette, w, h, n_seeds, manual_seeds, rng,
                bias_type=self.options.bias_type
            )
        elif cell_shape == "flowers_in_river":
            polygons = flowers_soft_cut_cells(
                img_small, pal_indices, n_palette, palette, w, h, n_seeds, manual_seeds, rng,
                bias_type=self.options.bias_type, warp_polygons=True
            )
        elif cell_shape == "splinters":
            polygons = splinters_cut_cells(
                img_small, pal_indices, n_palette, palette, w, h, n_seeds, manual_seeds, rng,
                bias_type=self.options.bias_type
            )
        elif cell_shape == "splinters2":
            polygons = splinters_cut_cells(
                img_small, pal_indices, n_palette, palette, w, h, n_seeds, manual_seeds, rng,
                bias_type=self.options.bias_type, angel_mode="blocky", angle_jitter=0.1
            )
        elif cell_shape == "splinters3":
            polygons = splinters_cut_cells(
                img_small, pal_indices, n_palette, palette, w, h, n_seeds, manual_seeds, rng,
                bias_type=self.options.bias_type, angel_mode="sharp", angle_jitter=0.1
            )
        elif cell_shape == "crystals":
            polygons = crystals_cut_cells(
                img_small, pal_indices, n_palette, palette, w, h, n_seeds, manual_seeds, rng,
                bias_type=self.options.bias_type
            )
        elif cell_shape == "poster_wall":
            polygons = voronoi_cut_cells(
                img_small, pal_indices, n_palette, palette, w, h, n_seeds, manual_seeds, rng,
                bias_type=self.options.bias_type, output_shape="rect"
            )
        elif cell_shape == "pebbles":
            polygons = voronoi_cut_cells(
                img_small, pal_indices, n_palette, palette, w, h, n_seeds, manual_seeds, rng,
                bias_type=self.options.bias_type, output_shape="ellipse"
            )
        elif cell_shape == "pebbles_in_river":
            polygons = voronoi_cut_cells(
                img_small, pal_indices, n_palette, palette, w, h, n_seeds, manual_seeds, rng,
                bias_type=self.options.bias_type, output_shape="ellipse", warp_polygons=True
            )
        elif cell_shape == "awns":
            polygons = awns_cut_cells(
                img_small, pal_indices, n_palette, palette, w, h, n_seeds, manual_seeds, rng,
                bias_type=self.options.bias_type
            )
        elif cell_shape == "crusaders":
            polygons = crusaders_cut_cells(
                img_small, pal_indices, n_palette, palette, w, h, n_seeds, manual_seeds, rng,
                bias_type=self.options.bias_type
            )
        elif cell_shape == "rampart":
            polygons = rampart_cut_cells(
                img_small, pal_indices, n_palette, palette, w, h, n_seeds, manual_seeds, rng,
                bias_type=self.options.bias_type
            )
        elif cell_shape == "bubbles":
            polygons = fans_cut_cells(
                img_small, pal_indices, n_palette, palette, w, h, n_seeds, manual_seeds, rng,
                bias_type=self.options.bias_type
            )
        elif cell_shape == "folding_fans":
            polygons = fans_cut_cells(
                img_small, pal_indices, n_palette, palette, w, h, n_seeds, manual_seeds, rng,
                bias_type=self.options.bias_type,
                sector_sweep=np.pi * 0.75,
                output_mode="fan"
            )
        elif cell_shape == "folding_fans2":
            polygons = fans_cut_cells(
                img_small, pal_indices, n_palette, palette, w, h, n_seeds, manual_seeds, rng,
                bias_type=self.options.bias_type,
                sector_sweep=np.pi * 0.75,
                split_fan_face=True,
                output_mode="fan"
            )
        elif cell_shape == "maze":
            polygons = maze_cut_cells(
                img_small, pal_indices, n_palette, palette, w, h, n_seeds, manual_seeds, rng,
                bias_type=self.options.bias_type
            )
        elif cell_shape == "hearts":
            polygons = hearts_cut_cells(
                img_small, pal_indices, n_palette, palette, w, h, n_seeds, manual_seeds, rng,
                bias_type=self.options.bias_type
            )
        elif cell_shape == "hearts2":
            polygons = hearts_cut_cells(
                img_small, pal_indices, n_palette, palette, w, h, n_seeds, manual_seeds, rng,
                bias_type=self.options.bias_type,
                output_mode="asymmetric"
            )
        elif cell_shape == "butterflies":
            polygons = hearts_cut_cells(
                img_small, pal_indices, n_palette, palette, w, h, n_seeds, manual_seeds, rng,
                bias_type=self.options.bias_type,
                output_mode="butterflies"
            )
        elif cell_shape == "shuliken":
            polygons = hearts_cut_cells(
                img_small, pal_indices, n_palette, palette, w, h, n_seeds, manual_seeds, rng,
                bias_type=self.options.bias_type,
                output_mode="shuliken"
            )
        elif cell_shape == "gears":
            polygons = hearts_cut_cells(
                img_small, pal_indices, n_palette, palette, w, h, n_seeds, manual_seeds, rng,
                bias_type=self.options.bias_type,
                output_mode="gears"
            )
        elif cell_shape == "maples":
            polygons = hearts_cut_cells(
                img_small, pal_indices, n_palette, palette, w, h, n_seeds, manual_seeds, rng,
                bias_type=self.options.bias_type,
                output_mode="maples"
            )
        elif cell_shape == "biscuits":
            polygons = voronoi_cut_cells(
                img_small, pal_indices, n_palette, palette, w, h, n_seeds, manual_seeds, rng,
                bias_type=self.options.bias_type, output_shape="biscuit"
            )
        elif cell_shape == "glass_facade":
            polygons = glass_facade_cut_cells(
                img_small, pal_indices, n_palette, palette, w, h, n_seeds, manual_seeds, rng,
                bias_type=self.options.bias_type
            )
        elif cell_shape == "glass_facade2":
            polygons = glass_facade_cut_cells(
                img_small, pal_indices, n_palette, palette, w, h, n_seeds, manual_seeds, rng,
                bias_type=self.options.bias_type, mode="cracked"
            )
        else:
            polygons = voronoi_cut_cells(
                img_small, pal_indices, n_palette, palette, w, h, n_seeds, manual_seeds, rng,
                bias_type=self.options.bias_type
            )

        if len(polygons) == 0:
            inkex.errormsg("No cells produced.")
            return

        dom_idx = dominant_palette_index_for_polygons(
            polygons, pal_indices, n_palette, w, h
        )

        # 5. Build SVG paths
        group = inkex.Group()
        group.set("inkscape:label", "Vector Stained Glass")

        scale_x = img_w / w
        scale_y = img_h / h
        offset_x = img_x
        offset_y = img_y

        paths = []
        lens = np.fromiter((len(p) for p in polygons), dtype=np.int64)
        final_polygons = np.concatenate(polygons) * (scale_x, scale_y) + (offset_x, offset_y)
        final_polygons = np.split(final_polygons, np.cumsum(lens)[:-1])
        for di, poly in zip(dom_idx, final_polygons):
            if len(poly) < 3:
                continue
            r, g, b = (int(v) for v in palette[di])

            parts = [f"{x:.3f},{y:.3f}" for x, y in poly]
            d = "M " + " L ".join(parts) + " Z"

            path = inkex.PathElement()
            path.set("d", d)
            path.set("fill", f"rgb({r},{g},{b})")
            path.set("stroke", "#1a1a1a")
            sw = self.options.stroke_width * ((scale_x + scale_y) / 2.0)
            path.set("stroke-width", f"{sw:.3f}")
            path.set("stroke-linejoin", "round")
            path.set("stroke-linecap", "round")
            paths.append(path)
        group.extend(paths)

        if img_transform:
            group.set("transform", img_transform)

        # Optional: clip the whole result to the image bounds
        if self.options.clip_to_image:
            clip_path = inkex.ClipPath()
            clip_path.set("clipPathUnits", "userSpaceOnUse")

            rect = inkex.Rectangle()
            rect.set("x", f"{img_x:.6f}")
            rect.set("y", f"{img_y:.6f}")
            rect.set("width", f"{img_w:.6f}")
            rect.set("height", f"{img_h:.6f}")
            if img_transform:
                rect.set("transform", img_transform)
            clip_path.append(rect)
            self.svg.defs.append(clip_path)

            group.set("clip-path", f"url(#{clip_path.get_id()})")

        self.svg.append(group)


if __name__ == "__main__":
    VectorStainedGlassExtension().run()