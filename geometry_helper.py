import numpy as np
from image_helper import thread_pool

# ---------- Geometry helpers ----------

def clip_polygon_halfplane(poly, a, b, c):
    """Clip a convex polygon against a*x + b*y + c <= 0 (Sutherland-Hodgman)."""
    poly = np.asarray(poly, dtype=float)

    ab = np.array([a, b], dtype=float)
    dist = poly @ ab + c
    inside = dist <= 1e-9
    # skip fully inside or outside
    if inside.all():
        return poly
    elif not inside.any():
        return np.empty((0, 2), dtype=float)

    def _intersect(p1, p2):
        # d holds distances for the whole polygon; recompute per-edge is cheap
        d1 = p1 @ ab + c
        d2 = p2 @ ab + c
        denom = d1 - d2
        safe = np.abs(denom) > 1e-12
        t = np.where(safe, d1 / np.where(safe, denom, 1.0), 0.0)
        return p1 + t[:, None] * (p2 - p1)

    inside_idx = np.nonzero(inside)[0]
    intersect_idx = np.nonzero(np.diff(inside, prepend=inside[-1]))[0]
    idx = np.argsort(np.concatenate([intersect_idx, inside_idx]))
    intersect_points = _intersect(poly[intersect_idx - 1], poly[intersect_idx])
    return np.concatenate([intersect_points, poly[inside]])[idx]


def clip_polygon_halfplane_both_batch(polys, a, b, c, return_is_cut=False):
    # polys = [np.asarray(p, dtype=np.float64) for p in polys if len(p) >= 3]
    n_poly = len(polys)
    lens = np.fromiter((len(p) for p in polys), dtype=np.int64)
    pos = np.concatenate([[0], np.cumsum(lens)])
    P = np.concatenate([np.asarray(p, dtype=np.float64) for p in polys], axis=0)  # (T, 2)
    roll_id = np.concatenate([pi + np.roll(np.arange(l), 1) for pi, l in zip(pos, lens)], axis=0)
    # PN = P[roll_id]

    ab = np.array([a, b], dtype=float)
    d = P @ ab + c
    inside_lo1 = d <= 0
    inside_lo2 = inside_lo1[roll_id]
    intersect_lo_mask = inside_lo1 ^ inside_lo2

    intersect_idx_all = np.nonzero(intersect_lo_mask)[0]
    intersect_idx_pos = np.searchsorted(intersect_idx_all, pos)

    idxn = roll_id[intersect_lo_mask]
    p1 = P[intersect_lo_mask]
    p2 = P[idxn]
    d1 = d[intersect_lo_mask]
    d2 = d[idxn]
    denom = d1 - d2
    safe = np.abs(denom) > 1e-12
    t = np.where(safe, d1 / np.where(safe, denom, 1.0), 0.0)
    intersect_points_all = p1 + t[..., None] * (p2 - p1)

    # Fully on one side: one side is the whole polygon, the other empty.
    is_both_side = np.logical_or.reduceat(intersect_lo_mask, pos[:-1])
    
    idx = np.nonzero(is_both_side)[0]
    if return_is_cut:
        cut_poly = []
    for i in idx:
        poly = polys[i]
        pi = pos[i]
        idx1 = intersect_idx_pos[i]
        idx2 = intersect_idx_pos[i+1]
        intersect_idx = intersect_idx_all[idx1: idx2] - pi
        intersect_points = intersect_points_all[idx1: idx2]

        # multi points intersection
        idx0 = intersect_idx[0]
        parts = np.split(np.roll(poly, -idx0, axis=0), intersect_idx[1:] - idx0)

        for ii, part, ip, ipn in zip(range(len(parts)), parts, intersect_points, np.roll(intersect_points, -1, axis=0)):
            poly = np.concatenate([[ipn, ip], part])
            if return_is_cut:
                cut_poly.append(poly)
            elif ii == 0:
                polys[i] = poly
            else:
                polys.append(poly)

    if return_is_cut:
        return cut_poly, idx
    
    return polys


def clip_polygon_halfplane_crack_batch(polys, a, b, c, return_is_cut=False):
    # polys = [np.asarray(p, dtype=np.float64) for p in polys if len(p) >= 3]
    n_poly = len(polys)
    lens = np.fromiter((len(p) for p in polys), dtype=np.int64)
    pos = np.concatenate([[0], np.cumsum(lens)])
    P = np.concatenate([np.asarray(p, dtype=np.float64) for p in polys], axis=0)  # (T, 2)
    roll_id = np.concatenate([pi + np.roll(np.arange(l), 1) for pi, l in zip(pos, lens)], axis=0)
    # PN = P[roll_id]

    ab = np.array([a, b], dtype=float)
    d = P @ ab + c
    inside_lo1 = d <= 0
    inside_lo2 = inside_lo1[roll_id]
    intersect_lo_mask = inside_lo1 ^ inside_lo2

    intersect_idx_all = np.nonzero(intersect_lo_mask)[0]
    intersect_idx_pos = np.searchsorted(intersect_idx_all, pos)

    # crack it, intersect at edge mid point instead
    idxn = roll_id[intersect_lo_mask]
    p1 = P[intersect_lo_mask]
    p2 = P[idxn]
    intersect_points_all = p1 + 0.5 * (p2 - p1)

    # Fully on one side: one side is the whole polygon, the other empty.
    is_both_side = np.logical_or.reduceat(intersect_lo_mask, pos[:-1])
    
    idx = np.nonzero(is_both_side)[0]
    if return_is_cut:
        cut_poly = []
    for i in idx:
        poly = polys[i]
        pi = pos[i]
        idx1 = intersect_idx_pos[i]
        idx2 = intersect_idx_pos[i+1]
        intersect_idx = intersect_idx_all[idx1: idx2] - pi
        intersect_points = intersect_points_all[idx1: idx2]

        # multi points intersection
        idx0 = intersect_idx[0]
        parts = np.split(np.roll(poly, -idx0, axis=0), intersect_idx[1:] - idx0)

        for ii, part, ip, ipn in zip(range(len(parts)), parts, intersect_points, np.roll(intersect_points, -1, axis=0)):
            poly = np.concatenate([[ipn, ip], part])
            if return_is_cut:
                cut_poly.append(poly)
            elif ii == 0:
                polys[i] = poly
            else:
                polys.append(poly)

    if return_is_cut:
        return cut_poly, idx
    
    return polys


def clip_polygon_rect(poly, w, h):
    """Clip a convex polygon against the rectangle [0,w]x[0,h]."""
    poly = clip_polygon_halfplane(poly, -1.0, 0.0, 0.0)   # x >= 0
    if len(poly) < 3:
        return []
    poly = clip_polygon_halfplane(poly, 1.0, 0.0, -w)       # x <= w
    if len(poly) < 3:
        return []
    poly = clip_polygon_halfplane(poly, 0.0, -1.0, 0.0)    # y >= 0
    if len(poly) < 3:
        return []
    poly = clip_polygon_halfplane(poly, 0.0, 1.0, -h)       # y <= h
    return poly


def solve_linear_abc(pts1, pts2):
    return np.column_stack([
        2.0 * (pts1 - pts2),
        (pts2 * pts2 - pts1 * pts1).sum(axis=1)
    ])


def voronoi_cell(i, seeds, poly, neighbors_idx=None, eps=1e-9, n_cut_limit=None, weights=None):
    """Compute Voronoi cell of seed i.

    Optimization: skip half-planes that provably cannot intersect the
    current polygon, and process candidates nearest-first so the polygon
    shrinks early and later pruning is stronger.
    """
    seedi = seeds[i]

    # Candidate seeds
    if neighbors_idx is None:
        neighbors_idx = np.ones(len(seeds), dtype=bool)
        neighbors_idx[i] = False
        
    other = seeds[neighbors_idx]

    if len(poly) < 3:
        return None

    # Distance from seed_i to each other seed; process nearest first.
    d = np.hypot(other[:, 0] - seedi[0], other[:, 1] - seedi[1])
    order = np.argsort(d)[:n_cut_limit]
    other = other[order]
    d = d[order]

    # Max radius: furthest polygon vertex from seed_i.
    # Any half-plane whose bisector lies farther than this cannot cut.
    def max_radius(p, s):
        d = p - s
        return np.hypot(d[:,0], d[:,1]).max()

    r = max_radius(poly, seedi)

    # Half-plane: points closer to seed_i than to oj
    # |p - seedi|^2 <= |p - oj|^2
    # 2*(oj - seedi)·p <= |oj|^2 - |seedi|^2
    oab = 2.0 * (other - seedi[None, :])
    oc = (seedi[None, :] ** 2 - other ** 2).sum(axis=-1)

    if weights is not None:
        d2 = d ** 2
        other_weights = weights[neighbors_idx][order]
        weighti = weights[i]
        oc += np.clip(other_weights - weighti, -d2, d2)

    for dj, ab, c in zip(d, oab, oc):
        # If the perpendicular bisector is at distance d/2 from seed_i
        # and exceeds the polygon's circumradius around seed_i,
        # the half-plane cannot clip the polygon.
        if dj * 0.5 > r + eps:
            break  # sorted by distance: all remaining are even farther
        
        a, b = ab
        # a*x + b*y + c <= 0

        new_poly = clip_polygon_halfplane(poly, a, b, c)
        if len(new_poly) < 3:
            return None
        # Did it actually change anything? If vertex count & coords identical,
        # skip radius recompute (no shrink).
        if new_poly is not poly:
            r = max_radius(poly, seedi)
        
        poly = new_poly
    return poly


def simplify_poly(poly, eps=0.05):
    """Remove near-duplicate consecutive vertices from a polygon."""
    if len(poly) < 3:
        return poly
    poly_diff = np.maximum(
        np.abs(np.roll(poly, -1) - poly).sum(axis=1),
        np.abs(np.roll(poly, 1) - poly).sum(axis=1)
    )
    return poly[poly_diff > eps]


def snap_points_to_rect(pts, w, h, snap_dist):
    """Snap points closer than snap_dist to a rectangle edge onto that edge.

    Returns a new snapped array (does not modify the original).
    """
    out = pts.copy()
    if len(out) == 0:
        return out

    # Distances to the four edges
    d_left = out[:, 0]
    d_right = w - out[:, 0]
    d_bottom = out[:, 1]
    d_top = h - out[:, 1]

    # Nearest edge for each point
    dists = np.stack([d_left, d_right, d_bottom, d_top], axis=1)
    nearest = np.argmin(dists, axis=1)
    min_d = dists[np.arange(len(out)), nearest]

    snap_mask = min_d < snap_dist
    # 0=left, 1=right, 2=bottom, 3=top
    out[snap_mask & (nearest == 0), 0] = 0.0
    out[snap_mask & (nearest == 1), 0] = w
    out[snap_mask & (nearest == 2), 1] = 0.0
    out[snap_mask & (nearest == 3), 1] = h

    # Clip to rectangle after snapping to guard against floating-point overshoot
    out[:, 0] = np.clip(out[:, 0], 0.0, w)
    out[:, 1] = np.clip(out[:, 1], 0.0, h)
    return out


def dedupe_points(pts, eps=1e-6):
    """Remove near-duplicate points (quantize to an eps grid, then dedupe)."""
    pts = np.asarray(pts)
    if len(pts) == 0:
        return pts
    keys = np.round(pts / eps).astype(np.int64)
    _, first_idx = np.unique(keys, axis=0, return_index=True)
    return pts[first_idx]


def ray_polygon_intersections(origin, directions, poly, eps=1e-12):
    """
    Find the nearest forward intersection of each ray with a polygon.

    Parameters
    ----------
    origin : (2,) array_like
        Ray origin (the shared center point).
    directions : (R, 2) array_like
        Unit direction vectors, one per ray.
    poly : (N, 2) array_like
        Polygon vertices in boundary order (do NOT repeat the first vertex
        at the end; the closing edge is added automatically via np.roll).
    eps : float, optional
        Tolerance for treating a ray as parallel to an edge
        (``|cross(D, E)| < eps``) and for the parametric bounds.

    Returns
    -------
    t : (R,) ndarray
        Distance parameter of the nearest forward hit for each ray.
        ``np.inf`` if the ray does not intersect the polygon.
    hit : (R, 2) ndarray
        Intersection coordinates ``origin + t * direction``.
        ``np.nan`` for rays with no hit.

    Notes
    -----
    For each edge ``P -> Q`` the ray ``O + t*D`` is solved against
    ``P + s*E`` (with ``E = Q - P``) using cross products:

        denom = cross(D, E)
        t = cross(P - O, E) / denom
        s = cross(P - O, D) / denom

    A hit is valid when the ray is not parallel to the edge
    (``|denom| > eps``), lies in the forward direction (``t >= 0``),
    and falls on the segment (``0 <= s <= 1``). When several edges are
    hit (e.g. a concave polygon), the smallest ``t`` is kept so the
    reported point is the *visible* boundary along the ray.
    """
    O = np.asarray(origin, dtype=np.float64)
    D = np.asarray(directions, dtype=np.float64)      # (R, 2)
    P = np.asarray(poly, dtype=np.float64)            # (N, 2)
    Q = np.roll(P, -1, axis=0)                        # (N, 2) edge end points
    E = Q - P                                         # (N, 2) edge vectors

    R = len(D)
    N = len(P)

    # Broadcast to (R, N)
    PO = P[None, :, :] - O[None, None, :]             # (1, N, 2)
    Px = PO[:, :, 0]                                  # (R, N) via broadcast
    Py = PO[:, :, 1]
    Dx = D[:, 0][:, None]                             # (R, 1)
    Dy = D[:, 1][:, None]
    Ex = E[None, :, 0]                                # (1, N)
    Ey = E[None, :, 1]

    denom = Dx * Ey - Dy * Ex                         # (R, N) cross(D, E)
    safe = np.abs(denom) > eps
    inv = np.where(safe, 1.0 / np.where(safe, denom, 1.0), 0.0)

    t = (Px * Ey - Py * Ex) * inv                     # (R, N)
    s = (Px * Dy - Py * Dx) * inv                     # (R, N)

    valid = safe & (t >= -1e-9) & (s >= -1e-9) & (s <= 1.0 + 1e-9)

    t_masked = np.where(valid, t, np.inf)             # (R, N)
    best = np.argmin(t_masked, axis=1)                # (R,)
    t_best = t_masked[np.arange(R), best]             # (R,)

    has = np.isfinite(t_best)
    hit = np.full((R, 2), np.nan)
    hit[has] = O + D[has] * t_best[has, None]
    return t_best, hit


def polygon_area(poly):
    p = np.asarray(poly, dtype=np.float64)
    if len(p) < 3:
        return 0.0
    x, y = p[:, 0], p[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def polygon_area_batch(polys):
    n_poly = len(polys)
    lens = np.fromiter((len(p) for p in polys), dtype=np.int64)
    P = np.concatenate([np.asarray(p, dtype=np.float64) for p in polys], axis=0)  # (T, 2)
    PN = np.concatenate([np.roll(np.asarray(p, dtype=np.float64), -1, axis=0) for p in polys], axis=0)  # (T, 2)
    poly_id = np.repeat(np.arange(n_poly), lens)

    x, y = P[..., 0], P[..., 1]
    xn, yn = PN[..., 0], PN[..., 1]
    cross = x * yn - xn * y                # (N,) signed cross terms
    A = np.zeros(n_poly)
    np.add.at(A, poly_id, cross)
    A *= 0.5
    return np.abs(A)


def polygon_centroid(poly):
    """Area centroid of a polygon. Returns (2,)."""
    p = np.asarray(poly, dtype=np.float64)
    if len(p) < 3:
        return p.mean(axis=0) if len(p) else np.zeros(2)
    x, y = p[:, 0], p[:, 1]
    xn = np.roll(x, -1)
    yn = np.roll(y, -1)
    cross = x * yn - xn * y                # (N,) signed cross terms
    A = 0.5 * cross.sum()
    if abs(A) < 1e-12:                     # degenerate -> vertex average
        return p.mean(axis=0)
    Cx = ((x + xn) * cross).sum() / (6.0 * A)
    Cy = ((y + yn) * cross).sum() / (6.0 * A)
    return np.array([Cx, Cy])


def polygon_centroid_batch(polys):
    n_poly = len(polys)
    lens = np.fromiter((len(p) for p in polys), dtype=np.int64)
    P = np.concatenate([np.asarray(p, dtype=np.float64) for p in polys], axis=0)  # (T, 2)
    PN = np.concatenate([np.roll(np.asarray(p, dtype=np.float64), -1, axis=0) for p in polys], axis=0)  # (T, 2)
    poly_id = np.repeat(np.arange(n_poly), lens)

    x, y = P[..., 0], P[..., 1]
    xn, yn = PN[..., 0], PN[..., 1]
    cross = x * yn - xn * y                # (N,) signed cross terms
    A = np.zeros(n_poly)
    np.add.at(A, poly_id, cross)
    A *= 0.5

    xsum = np.zeros(n_poly)
    ysum = np.zeros(n_poly)
    np.add.at(xsum, poly_id, ((x + xn) * cross))
    np.add.at(ysum, poly_id, ((y + yn) * cross))
    Cx = xsum / (6.0 * A)
    Cy = ysum / (6.0 * A)

    bad = ~(np.isfinite(Cx) & np.isfinite(Cy))

    if bad.any():
        bad_id = poly_id[np.isin(poly_id, np.nonzero(bad)[0])]
        xsum = np.zeros(len(bad_id))
        ysum = np.zeros(len(bad_id))
        np.add.at(xsum, bad_id, x[bad_id])
        np.add.at(ysum, bad_id, y[bad_id])
        Cx[bad] = xsum / lens[bad]
        Cy[bad] = ysum / lens[bad]

    return np.column_stack([Cx, Cy])

def voronoi_batch(seeds, rect, selected_seeds_idx=None, weights=None):
    # weights : power = |x-p_i|^2 - w_i
    def _voronoi_process(args):
        i, seeds, rect, weights = args
        poly = voronoi_cell(i, seeds, rect, weights=weights)
        if poly is None or len(poly) < 3:
            return
        poly = simplify_poly(poly)
        if len(poly) < 3:
            return

        lo = np.min(poly, axis=0)
        hi = np.max(poly, axis=0)

        if np.prod(hi - lo) < 4.0:
            return
        return poly

    if selected_seeds_idx is None:
        selected_seeds_idx = np.arange(len(seeds))
    
    polygons = [x for x in thread_pool.map(_voronoi_process, [(i, seeds, rect, weights) for i in selected_seeds_idx]) if x is not None]
    return polygons


def delaunay_triangulate(points):
    """Bowyer-Watson incremental Delaunay triangulation (vectorized inner steps).

    points : (N, 2) float array
    returns: (M, 3) int array of CCW index triples into points
    """
    pts = np.asarray(points, dtype=np.float64)
    n = len(pts)
    if n < 3:
        return np.empty((0, 3), dtype=np.int64)

    # ---- Super-triangle enclosing all points --------------------------------
    min_xy = pts.min(axis=0)
    max_xy = pts.max(axis=0)
    center = (min_xy + max_xy) / 2.0
    span = max(max_xy - min_xy) * 20.0 + 1e-6
    st = np.array([
        [center[0] - span, center[1] - span],
        [center[0] + span, center[1] - span],
        [center[0], center[1] + span],
    ])
    all_pts = np.vstack([pts, st])

    # ---- Precompute circumcircle data in vectorized form --------------------
    # For a triangle (a,b,c) with CCW orientation, a point p is strictly
    # inside its circumcircle iff the 3x3 orient2d-style determinant > 0.
    # We keep triangles in a growing numpy array and recompute the predicate
    # for all triangles at once each insertion.
    #
    # tri: (M, 3) int  -- current triangulation (indices into all_pts)
    tri = np.array([[n, n + 1, n + 2]], dtype=np.int64)

    # Precompute circumcircle center & r^2 for all current triangles.
    def circumcircles(tri_arr, P):
        """Vectorized circumcircle for (M,3) triangles. Returns (cx, cy, r2)."""
        a = P[tri_arr[:, 0]]
        b = P[tri_arr[:, 1]]
        c = P[tri_arr[:, 2]]
        ax, ay = a[:, 0], a[:, 1]
        bx, by = b[:, 0], b[:, 1]
        cx_, cy_ = c[:, 0], c[:, 1]
        d = 2.0 * (ax * (by - cy_) + bx * (cy_ - ay) + cx_ * (ay - by))
        # Degenerate triangles -> mark with -inf radius
        safe = np.abs(d) > 1e-12
        d_safe = np.where(safe, d, 1.0)
        ux = ((ax * ax + ay * ay) * (by - cy_) +
              (bx * bx + by * by) * (cy_ - ay) +
              (cx_ * cx_ + cy_ * cy_) * (ay - by)) / d_safe
        uy = ((ax * ax + ay * ay) * (cx_ - bx) +
              (bx * bx + by * by) * (ax - cx_) +
              (cx_ * cx_ + cy_ * cy_) * (bx - ax)) / d_safe
        r2 = (ax - ux) ** 2 + (ay - uy) ** 2
        r2 = np.where(safe, r2, -np.inf)
        return ux, uy, r2

    ux, uy, r2 = circumcircles(tri, all_pts)

    # Scale-aware tolerance for "inside circumcircle"
    scale = max(span, 1.0)
    eps = 1e-12 * scale * scale

    for pi in range(n):
        p = all_pts[pi]

        # ---- Vectorized: which triangles are "bad" (circle contains p)? ----
        dist2 = (p[0] - ux) ** 2 + (p[1] - uy) ** 2
        bad_mask = (r2 > 0) & (dist2 < r2 - eps)
        bad_idx = np.flatnonzero(bad_mask)
        if bad_idx.size == 0:
            continue

        # ---- Vectorized: cavity boundary = edges appearing exactly once ----
        bad_tris = tri[bad_idx]                       # (K, 3)
        edges = np.concatenate([
            bad_tris[:, [0, 1]],
            bad_tris[:, [1, 2]],
            bad_tris[:, [2, 0]],
        ], axis=0)                                    # (3K, 2)
        # canonicalize edge direction (smaller index first)
        e_min = np.minimum(edges[:, 0], edges[:, 1])
        e_max = np.maximum(edges[:, 0], edges[:, 1])
        canon = np.stack([e_min, e_max], axis=1)
        # unique rows + counts
        _, inv, counts = np.unique(canon, axis=0,
                                   return_inverse=True, return_counts=True)
        keep = counts[inv] == 1                       # boolean per edge
        boundary = edges[keep]                        # (B, 2), original dir

        # ---- Drop bad triangles (vectorized mask) --------------------------
        keep_tri = np.ones(len(tri), dtype=bool)
        keep_tri[bad_idx] = False
        tri = tri[keep_tri]
        ux = ux[keep_tri]
        uy = uy[keep_tri]
        r2 = r2[keep_tri]

        # ---- Add new triangles (a, b, pi) for each boundary edge -----------
        if boundary.shape[0]:
            new_tris = np.column_stack([
                boundary[:, 0], boundary[:, 1],
                np.full(boundary.shape[0], pi, dtype=np.int64),
            ])
            # Orient each new triangle CCW (swap a,b if orient2d < 0)
            a_xy = all_pts[new_tris[:, 0]]
            b_xy = all_pts[new_tris[:, 1]]
            c_xy = all_pts[new_tris[:, 2]]
            orient = ((b_xy[:, 0] - a_xy[:, 0]) * (c_xy[:, 1] - a_xy[:, 1]) -
                      (b_xy[:, 1] - a_xy[:, 1]) * (c_xy[:, 0] - a_xy[:, 0]))
            flip = orient < 0
            if flip.any():
                new_tris[flip, 0], new_tris[flip, 1] = (
                    new_tris[flip, 1].copy(), new_tris[flip, 0].copy()
                )
            tri = np.vstack([tri, new_tris])

            # Recompute circumcircles only for the newly added triangles and
            # concatenate (old ones are still valid).
            nux, nuy, nr2 = circumcircles(new_tris, all_pts)
            ux = np.concatenate([ux, nux])
            uy = np.concatenate([uy, nuy])
            r2 = np.concatenate([r2, nr2])

    # ---- Drop triangles touching super-triangle vertices --------------------
    mask = np.all(tri < n, axis=1)
    result = tri[mask]
    return result


def grid_mask_to_polygon(gx, gy):
    xmin = np.min(gx)
    ymin = np.min(gy)
    # +2 for pad zeros around, +1 for border on both side
    gw = np.max(gx) - xmin + 3
    gh = np.max(gy) - ymin + 3
    grid_mask = np.zeros((gh, gw), dtype=np.int32)
    grid_mask[gy - ymin + 1, gx - xmin + 1] = 1
    def cid(cx, cy):
        return cy * gw + cx
    
    edge_map = {}

    left_right = np.diff(grid_mask, axis=0)
    gy, gx  = np.nonzero(left_right)
    for y, x in zip(gy, gx):
        v = left_right[y, x]
        if v > 0:
            edge_map[cid(x - 1, y)] = cid(x, y)
        else:
            edge_map[cid(x, y)] = cid(x - 1, y)

    up_down = np.diff(grid_mask, axis=1)
    gy, gx = np.nonzero(up_down)
    for y, x in zip(gy, gx):
        v = up_down[y, x]
        if v < 0:
            edge_map[cid(x, y - 1)] = cid(x, y)
        else:
            edge_map[cid(x, y)] = cid(x, y - 1)

    end = cid(gx[0], gy[0])
    cur = edge_map[end]

    polygon = []
    # every point can enter 2 times
    max_pts = len(edge_map) * 2

    while cur != end and len(polygon) < max_pts:       
        # try find way to exit holes
        if cur in polygon:
            nxt = None
            x = cur % gw
            y = cur // gw
            targets = np.clip([
                [x - 1, y],
                [x + 1, y],
                [x, y - 1],
                [x, y + 1]
            ], (0, 0), (gw - 1, gh - 1))
            for xx, yy in targets:
                id = cid(xx, yy)
                if id not in polygon and id in edge_map:
                    nxt = id
                    break
            if nxt is None:
                break
        else:
            nxt = edge_map[cur]

        polygon.append(cur)
        cur = nxt

    polygon.append(end)

    polygon = np.asarray(polygon)
    return np.column_stack([polygon % gw + xmin, polygon // gw + ymin])


class UnionFind:
    """Disjoint-set with path compression + union by size."""
    def __init__(self, n):
        self.parent = np.arange(n)

    def find(self, x):
        root = x
        while self.parent[root] != root:
            root = self.parent[root]
        return root

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False
        if rb < ra:
            ra, rb = rb, ra
        self.parent[self.parent == rb] = ra
        return True

    def connected(self, a, b):
        return self.find(a) == self.find(b)

    def roots(self):
        return np.unique(self.parent)

    def components(self):   
        for root in self.roots():
            yield np.nonzero(self.parent == root)[0]


def points_in_poly(x, y, poly):
    """Even-odd point-in-polygon test (closed loop)."""   
    # Edge endpoints, closed loop
    ax = poly[:, 0]                     # (N,)
    ay = poly[:, 1]
    bx = np.roll(ax, -1)        # (N,)  b = next vertex
    by = np.roll(ay, -1)

    # Broadcast to (N, I)
    AY = ay[:, None]
    BY = by[:, None]
    AX = ax[:, None]
    BX = bx[:, None]

    cond = (AY > y) != (BY > y)                       # (N, I) bool
    x_int = (BX - AX) * (y - AY) / (BY - AY + 1e-12) + AX
    cross = cond & (x < x_int)                         # (N, I)

    inside = np.bitwise_xor.reduce(cross, axis=0)       # (I) bool
    return inside


def convex_hull(points):
    """Return convex hull vertices in counter-clockwise order."""
    points = np.asarray(points, dtype=float)
    # Sort by x ascending, then y ascending
    order = np.lexsort((points[:, 1], points[:, 0]))
    pts = points[order]

    # Remove duplicate points
    pts = np.unique(pts, axis=0)

    if len(pts) <= 1:
        return pts

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    # Lower hull
    lower = []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)

    # Upper hull
    upper = []
    for p in pts[::-1]:
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)

    # Concatenate, dropping the duplicated endpoints
    hull = np.array(lower[:-1] + upper[:-1])
    return hull


def triangle_wave(x, wave_len, ratio):
    """Triangle wave function with given wavelength and ratio."""
    y = x % wave_len / wave_len - ratio
    y /= np.where(y < 0.0, -ratio, 1.0 - ratio)
    
    return y

def square_wave(x, wave_len, ratio):
    """Square wave function with given wavelength and ratio."""
    y = x % wave_len - ratio
    y = np.where(y < 0.0, 0.0, 1.0)
    
    return y


def line_segment_intersection_vec(p1, p2, p3, p4):
    """
    Vectorized segment-segment intersection.

    p1, p2: shape (N, 2)  -- polyline segment start/end points
    p3, p4: shape (M, 2)  -- polygon segment start/end points

    Returns:
        intersection: shape (N, M, 2) intersection points
        valid:        shape (N, M) boolean mask of valid intersections
    """
    d1 = p2 - p1                      # (N, 2)
    d2 = p4 - p3                      # (M, 2)

    # cross[i, j] = d1[i] x d2[j]
    cross = d1[:, None, 0] * d2[None, :, 1] - d1[:, None, 1] * d2[None, :, 0]

    # diff[i, j] = p3[j] - p1[i]
    diff = p3[None, :, :] - p1[:, None, :]

    # t1[i, j] = (diff x d2) / cross
    t1_num = diff[..., 0] * d2[None, :, 1] - diff[..., 1] * d2[None, :, 0]
    # t2[i, j] = (diff x d1) / cross
    t2_num = diff[..., 0] * d1[:, None, 1] - diff[..., 1] * d1[:, None, 0]

    with np.errstate(divide='ignore', invalid='ignore'):
        t1 = t1_num / cross
        t2 = t2_num / cross

    valid = (
        (cross != 0)
        & (t1 >= 0) & (t1 <= 1)
        & (t2 >= 0) & (t2 <= 1)
    )
    valid = np.nan_to_num(valid, nan=False).astype(bool)

    # intersection[i, j] = p1[i] + t1[i, j] * d1[i]
    intersection = p1[:, None, :] + t1[..., None] * d1[:, None, :]

    return intersection, valid


def clip_polygon_by_polyline(polygon, polyline):
    inside = points_in_poly(polyline[:, 0], polyline[:, 1], polygon)

    if inside.all() or not inside.any():
        return [polygon]

    inside_prev = np.roll(inside, 1, axis=0)
    polyline_prev = np.roll(polyline, 1, axis=0)
    polygon_prev = np.roll(polygon, 1, axis=0)

    intersection_idx = np.nonzero(inside_prev != inside)[0]

    # Segment i of polyline is (polyline_prev[i], polyline[i])
    # Segment j of polygon is (polygon_prev[j], polygon[j])
    intersection, valid = line_segment_intersection_vec(
        polyline_prev[intersection_idx], polyline[intersection_idx], polygon_prev, polygon
    )

    # Collect (i, j, ip) in ascending i order
    ii_idx, jj_idx = np.nonzero(valid)
    order = np.argsort(ii_idx, kind='stable')  # ensure ascending i
    ii_idx = ii_idx[order]
    jj_idx = jj_idx[order]

    intersection = intersection[ii_idx, jj_idx]

    cells = []
    out_to_in_parts = []
    def _get_seg(arr, a, b):
        if b < 0:
            b += len(arr)
        if a <= b:
            return arr[a: b]
        return np.concatenate([arr[a:], arr[:b]])
    
    # todo walk througth ii_index make it correct
    # the current version only works for convex polygon

    for k in range(1, len(intersection_idx)):
        i, j, ip = intersection_idx[k], jj_idx[k], intersection[k]
        i_prev, j_prev, ip_prev = intersection_idx[k - 1], jj_idx[k - 1], intersection[k - 1]
        polyline_seg = _get_seg(polyline, i_prev, i)
        polygon_seg = _get_seg(polygon, j_prev, j)

        if inside[i_prev]:
            # out to in -> in to out, as a full cell
            cell = np.concatenate([
                [ip_prev],
                polyline_seg,
                [ip],
                polygon_seg[::-1]
            ])
            cells.append(cell)
            out_to_in_parts.append(np.concatenate([
                [ip_prev],
                polyline_seg,
                [ip],
            ]))
        else:
            # in to out -> out to in, collect parts first
            out_to_in_parts.append(polygon_seg)

    # join the out_to_in_parts
    jj0 = jj_idx[0]
    jjl = jj_idx[-1]
    if jjl == jj0:
        remain_part = np.roll(polygon, -jj0, axis=0)[::-1]
    else:
        remain_part = _get_seg(polygon, jjl, jj0)
    cells.append(np.concatenate(out_to_in_parts + [remain_part]))

    if len(cells) == 0:
        return [polygon]

    return cells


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