import numpy as np

from seed_helper import generate_seeds
from geometry_helper import snap_points_to_rect, dedupe_points, delaunay_triangulate, min_enclosing_ellipse_polygon_batch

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


# ---------- quad cut ----------
def _argsort_directed_chain(edges):
    edges = np.asarray(edges)
    if len(edges) == 0:
        return edges

    starts = set(edges[:, 0].tolist())
    ends   = set(edges[:, 1].tolist())
    head_candidates = starts - ends
    if head_candidates:
        head = next(iter(head_candidates))
    else:
        head = edges[0, 0]

    from collections import defaultdict
    nxt = defaultdict(list)
    for i, (u, v) in enumerate(edges):
        nxt[u].append(i)

    order = []
    used = [False] * len(edges)
    cur = head
    while True:
        if not nxt[cur]:
            break
        i = nxt[cur].pop()
        if used[i]:
            continue
        used[i] = True
        order.append(i)
        cur = edges[i, 1]

    return order


# merge center point poly cut
def triangle_cut_cells(img_small, pal_indices, n_palette, palette, w, h, n_seeds, manual_seeds, rng,
            bias_type, snap_ratio=0.6, boundary_spacing=None, target_poly_edges=3):
    pts = manual_seeds if len(manual_seeds) > 0 else generate_seeds(w, h, n_seeds, img_small, rng, bias_type=bias_type)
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

    tris = np.asarray(delaunay_triangulate(pts))

    if target_poly_edges <= 3:
        return pts[tris]

    def _merge_tris(tris):
        covered = np.zeros(len(pts), dtype=bool)
        pt_to_edges = {}
        for ti, (a, b, c) in enumerate(tris):
            pt_to_edges.setdefault(a, []).append((ti, b, c))
            pt_to_edges.setdefault(b, []).append((ti, c, a))
            pt_to_edges.setdefault(c, []).append((ti, a, b))

        cells = []
        unused_tris_mask = np.ones(len(tris), dtype=bool)
        for i, edges in pt_to_edges.items():
            edges = np.asarray(edges)
            if len(edges) <= 1 or covered[i]:
                continue

            mapping = {}
            for e in edges:
                mapping[e[1]] = (e)

            # ring order sort
            order = _argsort_directed_chain(edges[:, 1:3])
            edges = edges[order]
            tis = edges[:, 0]
            ring = edges[:, 1].tolist()

            start = ring[0]
            lst = mapping[ring[-1]][2]
            is_close_ring = lst == start
            if not is_close_ring:
                ring.append(lst)

            # only one part
            if len(ring) <= target_poly_edges:
                if not is_close_ring:
                    ring.append(i)
                unused_tris_mask[tis] = False
                cells.append(ring)
                covered[ring] = True
            else:
                # split into polys
                ring.append(start)
                # single edge is an unused tri
                # for 4 edges, needs a 3 points of ring, joining the center point, and 2 triangles
                for ii in np.arange(len(ring) - 2, step = target_poly_edges - 2):
                    part = ring[ii: ii + target_poly_edges - 1]
                    path = np.concatenate([
                        [i],
                        part
                    ])
                    unused_tris_mask[tis[ii: ii + target_poly_edges - 2]] = False
                    cells.append(path)
                    covered[path] = True

        return cells, tris[unused_tris_mask]

    cells = []
    unused_tris = tris
    for _ in range(8):
        merged_cells, unused_tris = _merge_tris(unused_tris)
        if len(merged_cells) == 0:
            break

        for cell in merged_cells:
            cells.append(pts[cell])
    cells.extend(pts[unused_tris])
    
    return cells


def eval_hermite_batch(p1, p2, m1, m2, t):
    """Cubic Hermite, vectorized over batch. Shapes: (B,2) points, (T,) or scalar t."""
    t = np.asarray(t, dtype=float)
    if t.ndim == 0:
        t = np.array([t])
    t = t[:, None]  # (T,1)
    t2 = t * t
    t3 = t2 * t
    h00 = 2 * t3 - 3 * t2 + 1
    h10 = t3 - 2 * t2 + t
    h01 = -2 * t3 + 3 * t2
    h11 = t3 - t2
    return (h00 * p1[:, None, :] + h10 * m1[:, None, :] +
            h01 * p2[:, None, :] + h11 * m2[:, None, :])


def closed_spline_ngon_batch(triangles, n_samples=12, tau=0.5,
                             corner_round=0.0, n_fine=200):
    """
    Batch version: many triangles -> n-gons passing exactly through vertices.

    Parameters
    ----------
    triangles : (B, 3, 2) array
        Batch of B triangles.
    n_samples : int
        Number of edges in each output polygon.
    tau : float, (B,) or (B,3) array
        Tension. Scalar -> same for all; (B,) -> per-triangle;
        (B,3) -> per-vertex per-triangle.
    corner_round : float or (B,) array
        Vertex rounding in [0,1]. Scalar or per-triangle.
    n_fine : int
        Dense-sampling resolution per segment.

    Returns
    -------
    curves : (B, n_samples, 2) array
    """
    P = np.asarray(triangles, dtype=float)
    assert P.ndim == 3 and P.shape[1] == 3 and P.shape[2] == 2, \
        "Expected shape (B, 3, 2)"
    B = P.shape[0]
    n = P.shape[1]  # 3

    # Broadcast tau to (B, n)
    if np.isscalar(tau):
        tau_arr = np.full((B, n), tau, dtype=float)
    else:
        tau_arr = np.asarray(tau, dtype=float)
        if tau_arr.ndim == 1:
            tau_arr = np.broadcast_to(tau_arr[:, None], (B, n)).copy()
        elif tau_arr.shape == (B, n):
            pass
        else:
            raise ValueError("tau must be scalar, (B,), or (B,n)")

    # Broadcast corner_round to (B,)
    if np.isscalar(corner_round):
        cr_arr = np.full(B, corner_round, dtype=float)
    else:
        cr_arr = np.asarray(corner_round, dtype=float)
        if cr_arr.ndim == 0:
            cr_arr = np.full(B, float(cr_arr))
        elif cr_arr.shape != (B,):
            raise ValueError("corner_round must be scalar or (B,)")

    # Cyclic neighbor indices
    idx_prev = [(i - 1) % n for i in range(n)]
    idx_next = [(i + 1) % n for i in range(n)]
    idx_next2 = [(i + 2) % n for i in range(n)]

    # Precompute dense samples per segment (T values, half-open)
    ts = np.linspace(0, 1, n_fine, endpoint=False)  # (T,)

    # Collect dense samples for all segments: shape (B, n*n_fine, 2)
    fine_list = []
    for i in range(n):
        p0 = P[:, idx_prev[i], :]   # (B,2)
        p1 = P[:, i, :]             # (B,2)
        p2 = P[:, idx_next[i], :]   # (B,2)
        p3 = P[:, idx_next2[i], :]  # (B,2)

        ti = tau_arr[:, i][:, None]  # (B,1)
        m1 = ti * (p2 - p0)
        m2 = ti * (p3 - p1)

        cr = cr_arr[:, None]  # (B,1)
        if np.any(cr > 0):
            d_prev = p1 - p0
            d_next = p2 - p1
            m1 = (1 - cr) * m1 + cr * ti * d_next
            m2 = (1 - cr) * m2 + cr * ti * d_prev

        seg = eval_hermite_batch(p1, p2, m1, m2, ts)  # (B, T, 2)
        fine_list.append(seg)

    fine = np.concatenate(fine_list, axis=1)  # (B, n*T, 2)

    # Arc-length resampling per curve
    curves = np.zeros((B, n_samples, 2))
    for b in range(B):
        pts = fine[b]  # (M, 2)
        d = np.linalg.norm(np.diff(np.vstack([pts, pts[0]]), axis=0), axis=1)
        s = np.concatenate([[0], np.cumsum(d)])
        total = s[-1]
        if total <= 0:
            curves[b] = pts[0]
            continue
        target = np.linspace(0, total, n_samples, endpoint=False)

        idx = np.searchsorted(s, target) - 1
        idx = np.clip(idx, 0, len(pts) - 1)
        seg_len = s[idx + 1] - s[idx]
        alpha = np.where(seg_len > 0, (target - s[idx]) / seg_len, 0.0)
        nxt = (idx + 1) % len(pts)
        curves[b] = (1 - alpha)[:, None] * pts[idx] + alpha[:, None] * pts[nxt]

    return curves

# pick center point and soomth triangles to pedals cut
def sakura_cut_cells(img_small, pal_indices, n_palette, palette, w, h, n_seeds, manual_seeds, rng,
            bias_type, snap_ratio=0.6, boundary_spacing=None):
    pts = manual_seeds if len(manual_seeds) > 0 else generate_seeds(w, h, n_seeds, img_small, rng, bias_type=bias_type)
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

    tris = np.asarray(delaunay_triangulate(pts))
    rng.shuffle(tris)

    cells = []
    cores = []
    lens = []

    def _merge_tris(tris):
        covered = np.zeros(len(pts), dtype=bool)
        pt_to_edges = {}
        for ti, (a, b, c) in enumerate(tris):
            pt_to_edges.setdefault(a, []).append((ti, b, c))
            pt_to_edges.setdefault(b, []).append((ti, c, a))
            pt_to_edges.setdefault(c, []).append((ti, a, b))

        unused_tris_mask = np.ones(len(tris), dtype=bool)
        for i, edges in pt_to_edges.items():
            edges = np.asarray(edges)
            if len(edges) <= 2 or covered[i]:
                continue

            # ring order sort
            order = _argsort_directed_chain(edges[:, 1:3])
            edges = edges[order]
            tis = edges[:, 0]
            ring = edges[:, 1]

            # if covered[ring].any():
            #     continue

            unused_tris_mask[tis] = False
            covered[ring[:len(ring) // 2]] = True
            covered[i] = True

            cells.extend(np.column_stack([np.full(len(edges), i), ring, np.roll(ring, -1)]))
            cores.append(pts[i] + (pts[ring] - pts[i]) * rng.uniform(0.15, 0.35))

            lens.append(len(edges))

        return tris[unused_tris_mask]

    unused_tris = _merge_tris(tris)

    # put unused in background
    polygons = list(pts[unused_tris])
    
    pedals = closed_spline_ngon_batch(pts[cells], tau=0.85)
    cores = min_enclosing_ellipse_polygon_batch(cores, n_sides=12, rng=rng)
    for i, ps in enumerate(np.split(pedals, np.cumsum(lens)[: -1])):
        polygons.extend(ps)
        polygons.append(cores[i])
    
    
    return polygons


# ----------- exports -------------
class CutterTriangle:
    CELL_SHAPES = ["triangles", "quads", "merged_delaunay", "sakura"]

    @classmethod
    def cut(cls, cell_shape, img_small, pal_indices, n_palette, palette, w, h, n_seeds, manual_seeds, rng,
                bias_type):
        if cell_shape == "triangles":
            polygons = triangle_cut_cells(img_small, pal_indices, n_palette, palette, w, h, n_seeds, manual_seeds, rng,
                bias_type)
        elif cell_shape == "quads":
            polygons = triangle_cut_cells(img_small, pal_indices, n_palette, palette, w, h, n_seeds, manual_seeds, rng,
                bias_type, target_poly_edges=4)
        elif cell_shape == "merged_delaunay":
            polygons = triangle_cut_cells(img_small, pal_indices, n_palette, palette, w, h, n_seeds, manual_seeds, rng,
                bias_type, target_poly_edges=9)
        elif cell_shape == "sakura":
            polygons = sakura_cut_cells(img_small, pal_indices, n_palette, palette, w, h, n_seeds, manual_seeds, rng,
                bias_type)
        else:
            polygons = []

        return polygons