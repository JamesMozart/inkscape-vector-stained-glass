import inkex
import numpy as np
import math

from seed_helper import generate_seeds
from geometry_helper import clip_polygon_halfplane_both_batch, clip_polygon_halfplane_crack_batch, points_in_poly, solve_linear_abc, clip_polygon_by_polyline
from seed_helper import seed_edge_map, seed_weights
from image_helper import same_color_components, component_representative_points_dt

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
            lo = np.min(poly, axis=0)
            hi = np.max(poly, axis=0)
            if ((seed < lo) | (seed > hi)).any():
                continue
            if points_in_poly(seed[0], seed[1], poly):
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
        edge_map = seed_edge_map(gray)

    if len(manual_seeds) == 0:
        bridge_r = int(round(max(w, h) * bridge_ratio))
        min_area = w * h / (n_seeds * n_palette)
        labels, comp_info = same_color_components(
            pal_indices, bridge_radius=bridge_r
        )
        bias_scores = seed_weights(img_small, rng, bias_type)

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


# brick wall
def brick_wall_cut_cells(img_small, pal_indices, n_palette, palette, w, h, n_seeds, manual_seeds, rng,
                   bias_type):
    rect = np.asarray([(0.0, 0.0), (w, 0.0), (w, h), (0.0, h)])
    if len(manual_seeds) > 0:
        seeds = manual_seeds
    else:
        seeds = generate_seeds(w, h, n_seeds, img_small, rng, bias_type)

    brick_aspect = 2
    aspect = w / max(h, 1e-6) / brick_aspect
    n_row = np.sqrt(n_seeds / aspect)
    n_col = int(n_row * aspect)
    n_row = int(n_row)

    def _balanced_split_overlap(arr, n, overlap):
        L = len(arr)
        bounds = [round(i * L / n) for i in range(n + 1)]
        parts = []
        for i in range(n):
            s = max(0, bounds[i] - (overlap if i > 0 else 0))
            e = min(L, bounds[i + 1] + (overlap if i < n - 1 else 0))
            parts.append(arr[s:e])
        return parts

    order_y = np.argsort(seeds[:, 1])
    yg_seeds = _balanced_split_overlap(seeds[order_y], n_row, len(seeds) // (n_row * 2))

    cells = [rect]
    
    for y_seeds in yg_seeds:
        x = y_seeds[:, 0]
        y = y_seeds[:, 1]
        A = np.column_stack([x, np.ones_like(x)])
        p, *_ = np.linalg.lstsq(A, y, rcond=None)
        k, b = p
        cells = clip_polygon_halfplane_both_batch(cells, k, -1, b)

    polygons = []
    
    for ci, cell in enumerate(cells):
        x_seeds = seeds[points_in_poly(seeds[:, 0], seeds[:, 1], cell)]
        if len(x_seeds) < 2:
            continue

        order_x = np.argsort(x_seeds[:, 0])
        xg_seeds = _balanced_split_overlap(x_seeds[order_x], n_col, max(1, len(x_seeds) // (n_col * 2)))
    
        new_cells = [cell]
        for ss in xg_seeds:
            x = ss[:, 0]
            b = x.mean()
            new_cells = clip_polygon_halfplane_both_batch(new_cells, -1, 0, b)

        polygons.extend(new_cells)
    
    return polygons


def sickle_cut_cells(img_small, pal_indices, n_palette, palette, w, h, n_seeds, manual_seeds, rng,
                   bias_type):
    rect = np.asarray([(0.0, 0.0), (w, 0.0), (w, h), (0.0, h)])
    n_arc = 24
    if len(manual_seeds) > 0:
        seeds = manual_seeds
    else:
        seeds = generate_seeds(w, h, n_seeds // 4, img_small, rng, bias_type)

    # --- Sort seeds by distance from the rectangle center ---
    rect_center = np.array([w * 0.5, h * 0.5])
    seeds = np.asarray(seeds)
    dists = np.linalg.norm(seeds - rect_center[None, :], axis=1)
    order = np.argsort(dists)
    seeds = seeds[order]
    
    cells = [rect]
    n_arcs = len(seeds)

    diag = np.hypot(w, h)
    L = diag * 1.2

    # --- Golden-angle distribution: replaces the random base_angle ---
    golden_angle = np.pi * (3.0 - np.sqrt(5.0))  # ≈ 2.399963229728653 rad

    # --- Vectorized generation of all arc parameters OUTSIDE the for loop ---
    # Index of each arc
    ks = np.arange(n_arcs, dtype=np.float64)

    # Chord direction angles: golden-angle sequence + small random jitter
    # (jitter still uses rng, but generated in one shot)
    thetas = ks * golden_angle + rng.uniform(-0.3, 0.3, size=n_arcs)

    # Unit direction u and its normal n, shape (n_arcs, 2)
    u = np.stack([np.cos(thetas), np.sin(thetas)], axis=1)          # (n_arcs, 2)
    n = np.stack([-u[:, 1], u[:, 0]], axis=1)                       # (n_arcs, 2)

    # Sampling parameter t along the chord, shape (n_arc,)
    ts = np.linspace(-L, L, n_arc)

    # Bend amount per arc: random sign + magnitude
    bends = np.linspace(0.5, 2.0, n_arcs) * diag * rng.choice([-1.0, 1.0], size=n_arcs)

    # sharper at end
    sharp = np.linspace(0.0, 1.0, n_arc)

    # Parabolic offset: shape (n_arcs, n_arc)
    offsets = bends[:, None] * (ts[None, :] / L) ** 2 * sharp[None, :]


    # Assemble all arcs: seeds (n_arcs, 2) + ts * u + offsets * n
    # arc_all has shape (n_arcs, n_arc, 2)
    arc_all = (
        seeds[:, None, :]
        + ts[None, :, None] * u[:, None, :]
        + offsets[:, :, None] * n[:, None, :]
    )

    # Push the endpoints further out along the chord so the polyline
    # definitely exits the rectangle
    arc_all[:, 0, :]  -= u * diag * 1.0
    arc_all[:, -1, :] += u * diag * 1.0

    # --- Only the cutting remains inside the for loop ---
    for k in range(n_arcs):
        if len(cells) >= n_seeds * 4:
            break

        arc = arc_all[k]

        new_cells = []
        for poly in cells:
            clipped = clip_polygon_by_polyline(poly, arc)
            new_cells.extend(clipped)

        cells = new_cells

    return cells


# ----------- exports -------------
class CutterLine:
    CELL_SHAPES = ["splinters", "splinters2", "splinters3", 
                   "glass_facade", "glass_facade2", "knife_cut", "brick_wall",
                   "sickle"
                   ]

    @classmethod
    def cut(cls, cell_shape, img_small, pal_indices, n_palette, palette, w, h, n_seeds, manual_seeds, rng,
                bias_type):
        if cell_shape == "splinters":
            polygons = splinters_cut_cells(
                img_small, pal_indices, n_palette, palette, w, h, n_seeds, manual_seeds, rng,
                bias_type=bias_type
            )
        elif cell_shape == "splinters2":
            polygons = splinters_cut_cells(
                img_small, pal_indices, n_palette, palette, w, h, n_seeds, manual_seeds, rng,
                bias_type=bias_type, angel_mode="blocky", angle_jitter=0.1
            )
        elif cell_shape == "splinters3":
            polygons = splinters_cut_cells(
                img_small, pal_indices, n_palette, palette, w, h, n_seeds, manual_seeds, rng,
                bias_type=bias_type, angel_mode="sharp", angle_jitter=0.1
            )
        elif cell_shape == "glass_facade":
            polygons = glass_facade_cut_cells(
                img_small, pal_indices, n_palette, palette, w, h, n_seeds, manual_seeds, rng,
                bias_type=bias_type
            )
        elif cell_shape == "glass_facade2":
            polygons = glass_facade_cut_cells(
                img_small, pal_indices, n_palette, palette, w, h, n_seeds, manual_seeds, rng,
                bias_type=bias_type, mode="cracked"
            )
        elif cell_shape == "knife_cut":
            polygons = knife_cut_cells(
                img_small, pal_indices, n_palette, palette, w, h, n_seeds, manual_seeds, rng,
                bias_type=bias_type
            )
        elif cell_shape == "brick_wall":
            polygons = brick_wall_cut_cells(
                img_small, pal_indices, n_palette, palette, w, h, n_seeds, manual_seeds, rng,
                bias_type=bias_type
            )
        elif cell_shape == "sickle":
            polygons = sickle_cut_cells(
                img_small, pal_indices, n_palette, palette, w, h, n_seeds, manual_seeds, rng,
                bias_type=bias_type
            )
        else:
            polygons = []

        return polygons