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


def clip_polygon_halfplane_both(poly, a, b, c, eps=1e-9):
    """Clip a convex polygon against a*x + b*y + c <= 0 AND >= 0.

    Returns
    -------
    left : ndarray (M, 2)
        The part with a*x + b*y + c <= 0.
    right : ndarray (K, 2)
        The part with a*x + b*y + c >= 0.
    Each may be empty (shape (0, 2)) if the polygon lies entirely on the
    other side.  Together they partition the input polygon.
    """
    poly = np.asarray(poly, dtype=float)

    ab = np.array([a, b], dtype=float)
    dist = poly @ ab + c                     # (N,)
    inside_lo = dist <= eps                  # <= 0 side
    inside_hi = dist >= -eps                 # >= 0 side

    # Fully on one side: one side is the whole polygon, the other empty.
    if inside_lo.all():
        return poly, np.empty((0, 2), dtype=float)
    if inside_hi.all():
        return np.empty((0, 2), dtype=float), poly

    def _clip(inside):
        """Sutherland-Hodgman using a precomputed inside mask."""
        inside_idx = np.nonzero(inside)[0]
        intersect_idx = np.nonzero(np.diff(inside, prepend=inside[-1]))[0]
        idx = np.argsort(np.concatenate([intersect_idx, inside_idx]))
        intersect_points = _intersect(poly[intersect_idx - 1], poly[intersect_idx])
        return np.concatenate([intersect_points, poly[inside]])[idx]

    def _intersect(p1, p2):
        # d holds distances for the whole polygon; recompute per-edge is cheap
        d1 = p1 @ ab + c
        d2 = p2 @ ab + c
        denom = d1 - d2
        safe = np.abs(denom) > 1e-12
        t = np.where(safe, d1 / np.where(safe, denom, 1.0), 0.0)
        return p1 + t[:, None] * (p2 - p1)

    left = _clip(inside_lo)
    right = _clip(inside_hi)
    return left, right


def clip_polygon_halfplane_both_batch(polys, a, b, c):
    polys = [np.asarray(p, dtype=np.float64) for p in polys if len(p) >= 3]
    n_poly = len(polys)
    lens = np.fromiter((len(p) for p in polys), dtype=np.int64)
    pos = np.concatenate([[0], np.cumsum(lens)])
    P = np.concatenate([np.asarray(p, dtype=np.float64) for p in polys], axis=0)  # (T, 2)
    PN = np.concatenate([np.roll(np.asarray(p, dtype=np.float64), -1, axis=0) for p in polys], axis=0)  # (T, 2)

    ab = np.array([a, b], dtype=float)
    dist = P @ ab + c
    inside_lo = dist <= 0

    inside_lo_prev = np.concatenate(
        [np.roll(x, 1) for x in np.split(inside_lo, pos[1:-1])]
    )
    intersect_lo_mask = inside_lo ^ inside_lo_prev

    all_one_side = ~np.logical_or.reduceat(intersect_lo_mask, pos[:-1])

    def _clip(poly, inside, intersect_idx, intersect_points):
        """Sutherland-Hodgman using a precomputed inside mask."""
        inside_idx = np.nonzero(inside)[0]
        idx = np.argsort(np.concatenate([intersect_idx, inside_idx]))
        return np.concatenate([intersect_points, poly[inside]])[idx]
    
    for i in range(n_poly):
        pi = pos[i]
        pin = pos[i + 1]
        poly = P[pi:pin]
        # Fully on one side: one side is the whole polygon, the other empty.
        if all_one_side[i]:
            yield poly
        else:
            intersect_idx = np.nonzero(intersect_lo_mask[pi:pin])[0]
            dist_i = dist[pi:pin]

            p1 = poly[intersect_idx - 1]
            p2 = poly[intersect_idx]
            d1 = dist_i[intersect_idx - 1]
            d2 = dist_i[intersect_idx]
            denom = d1 - d2
            safe = np.abs(denom) > 1e-12
            t = np.where(safe, d1 / np.where(safe, denom, 1.0), 0.0)
            intersect_points = p1 + t[..., None] * (p2 - p1)

            idx = np.argsort(np.concatenate([intersect_idx, np.arange(len(poly))]))
            full_poly = np.concatenate([intersect_points, poly])[idx]

            idx0, idx1 = np.nonzero(idx == np.arange(len(intersect_idx))[:, None])[1]

            yield full_poly[idx0: idx1 + 1]
            yield np.concatenate([full_poly[idx1:], full_poly[:idx0 + 1]])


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


# ---------- Bowyer-Watson Delaunay triangulation (numpy only) ----------

def delaunay_triangulate(points):
    """Bowyer-Watson incremental Delaunay triangulation.

    points : (N, 2) float array
    returns: list of (i, j, k) index triples into points (counter-clockwise)
    """
    pts = np.asarray(points, dtype=np.float64)
    n = len(pts)
    if n < 3:
        return []

    # Super-triangle enclosing all points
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
    n_all = len(all_pts)

    def circumcircle(p1, p2, p3):
        """Return (cx, cy, r2) of circumcircle. Degenerate -> r2 = -inf."""
        ax, ay = p1
        bx, by = p2
        cx_, cy_ = p3
        d = 2.0 * (ax * (by - cy_) + bx * (cy_ - ay) + cx_ * (ay - by))
        if abs(d) < 1e-12:
            return 0.0, 0.0, -np.inf
        ux = ((ax * ax + ay * ay) * (by - cy_) +
              (bx * bx + by * by) * (cy_ - ay) +
              (cx_ * cx_ + cy_ * cy_) * (ay - by)) / d
        uy = ((ax * ax + ay * ay) * (cx_ - bx) +
              (bx * bx + by * by) * (ax - cx_) +
              (cx_ * cx_ + cy_ * cy_) * (bx - ax)) / d
        r2 = (ax - ux) ** 2 + (ay - uy) ** 2
        return ux, uy, r2

    # Start with super-triangle
    tri = [(n, n + 1, n + 2)]
    cc = [circumcircle(all_pts[n], all_pts[n + 1], all_pts[n + 2])]

    for pi in range(n):
        p = all_pts[pi]
        bad = []
        for ti, (ux, uy, r2) in enumerate(cc):
            if r2 > 0 and (p[0] - ux) ** 2 + (p[1] - uy) ** 2 < r2 - 1e-9:
                bad.append(ti)
        if not bad:
            continue

        # Boundary edges of the cavity (edges appearing exactly once)
        edge_count = {}
        for ti in bad:
            a, b, c = tri[ti]
            for e in ((a, b), (b, c), (c, a)):
                key = (min(e), max(e))
                if key in edge_count:
                    edge_count[key][1] += 1
                else:
                    edge_count[key] = [e, 1]
        boundary = [v[0] for v in edge_count.values() if v[1] == 1]

        # Remove bad triangles
        for ti in sorted(bad, reverse=True):
            tri.pop(ti)
            cc.pop(ti)

        # Re-triangulate cavity with new point
        for (a, b) in boundary:
            tri.append((a, b, pi))
            cc.append(circumcircle(all_pts[a], all_pts[b], all_pts[pi]))

    # Drop triangles touching super-triangle vertices
    result = []
    for (a, b, c) in tri:
        if a >= n or b >= n or c >= n:
            continue
        result.append((a, b, c))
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

    def components(self):
        roots = np.unique(self.parent)
    
        for root in roots:
            yield np.nonzero(self.parent == root)[0]