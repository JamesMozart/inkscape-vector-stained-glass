import numpy as np
import math

from seed_helper import generate_seeds
from geometry_helper import clip_polygon_halfplane_both_batch, voronoi_batch, points_in_poly, polygon_centroid_batch, polygon_area_batch,\
    ray_polygon_intersections, convex_hull, dedupe_points, delaunay_triangulate, clip_polygon_halfplane_crack_batch
from seed_helper import grid_seeds
from image_helper import thread_pool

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
                         bias_type, output_shape=None):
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
    amp = rng.uniform(0.5, 0.75, size=n_fg_poly)
    radical = 1.0 - (1 + np.cos(thetas * 2 + phase[poly_id])) / 2 * amp[poly_id]
    P *= radical[:, None]

    centroids = polygon_centroid_batch(fg_polygons)
    P += centroids[poly_id]

    fg_polygons = np.split(P, np.cumsum(lens)[:-1])

    # pick background polygons cover by foreground polygons and join them up
    poly_to_remove = []
    for poly in fg_polygons:
        idx = np.nonzero(points_in_poly(seeds[:,0], seeds[:,1], poly))[0]
        if len(idx) > 0:
            pts = np.concatenate([polygons[i] for i in idx])
            polygons.append(convex_hull(pts))
            poly_to_remove.extend(idx)

    return [poly for i, poly in enumerate(polygons) if i not in poly_to_remove]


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

    final_seeds = []
    for poly, centroid, n_sub_seedi in zip(polygons, centroids, n_sub_seeds):
        n_petals = 12 if n_sub_seedi > 12 else math.ceil(n_sub_seedi / 2)
        seeds_per_petal = math.ceil(n_sub_seedi / n_petals)
        final_seeds.append(flower_seeds(centroid, poly, n_petals=n_petals, seeds_per_petal=seeds_per_petal))

    final_seeds = dedupe_points(np.concatenate(final_seeds), eps=2)       
    final_polys = voronoi_batch(final_seeds, rect)

    return final_polys


def voronoi_maze_cut_cells(img_small, pal_indices, n_palette, palette, w, h, n_seeds, manual_seeds, rng,
                         bias_type, seeds_per_block_ratio=0.01):
    pts = manual_seeds if len(manual_seeds) > 0 else generate_seeds(w, h, n_seeds, img_small, rng, bias_type=bias_type)
    n_seeds = len(pts)
    seeds_per_block = int(n_seeds * seeds_per_block_ratio)

    rect = np.asarray([(0.0, 0.0), (w, 0.0), (w, h), (0.0, h)])
    cells = voronoi_batch(pts, rect)

    tris = delaunay_triangulate(pts)
    # kick some of tris out to let it be walls
    tris = rng.choice(tris, n_seeds // 2, replace=False)
    directions = {}
    for tri in tris:
        for i in range(len(tri)):
            directions.setdefault(tri[i], []).append(tri[i - 1])
            # directions.setdefault(tri[i - 1], []).append(tri[i])

    for k in directions:
        directions[k] = np.asarray(directions[k])

    centers = np.arange(n_seeds // seeds_per_block)

    covered = np.full(n_seeds, -1) # -1 = uncovered, >= 0 are covered by centers[i]
    covered[:len(centers)] = centers

    paths = [[c] for c in centers]

    has_new_covered = True
    while has_new_covered:
        has_new_covered = False
        for i, p in enumerate(paths):
            if len(p) > seeds_per_block:
                continue
            for k in reversed(range(len(p))):
                pos = p[k]
                if pos not in directions:
                    continue
                cand = directions[pos]
                cand = cand[covered[cand] == -1]
                if len(cand) == 0:
                    continue
                new_pos = rng.choice(cand)
                p.append(new_pos)
                covered[new_pos] = i
                has_new_covered = True
                break

    paths = [np.asarray(p) for p in paths]

    polygons = []
    for p in paths:
        poly = convex_hull(np.concatenate([
            cells[i] for i in p
        ]))
        polygons.append(poly)

    gi = np.nonzero(covered == -1)[0]
    for i in gi:
        polygons.append(cells[i])

    return polygons


# voronoi bullet hole
def bullet_hole_cut_cells(img_small, pal_indices, n_palette, palette, w, h, n_seeds, manual_seeds, rng,
            bias_type, n_holes_range=(1, 3), n_hole_rads_range=(7, 12), hole_r_ratio = 0.03):
    rect = np.asarray([(0.0, 0.0), (w, 0.0), (w, h), (0.0, h)])

    centers = manual_seeds if len(manual_seeds) > 0 else generate_seeds(w, h, rng.integers(n_holes_range[0], n_holes_range[1], endpoint=True), img_small, rng, bias_type=bias_type, reverse_weight=True)
    n_center = len(centers)

    nr = np.sqrt(w * h / np.pi)

    mask_cells = voronoi_batch(centers, rect)

    ys, xs = np.mgrid[0:h, 0:w]                 # (H,W)
    grid = np.stack([xs, ys], axis=-1)          # (H,W,2)

    # (H,W,1,2) - (1,1,M,2) -> (H,W,M,2)
    diff = grid[:, :, None, :] - centers[None, None, :, :]
    dist = np.hypot(diff[..., 0], diff[..., 1])    # (H,W,M)

    weights = (1.0 / (dist ** 2 + 1e-6)).mean(axis=-1)
    seeds = generate_seeds(w, h, n_seeds, img_small, rng, bias_type=bias_type, weights=weights)

    cells = voronoi_batch(seeds, rect)

    min_seg, max_seg = n_hole_rads_range
    n_seg_all = rng.integers(min_seg, max_seg, endpoint=True, size=n_center)
    phase_all = rng.uniform(0.0, 2.0 * np.pi, size=n_center)
    hole_r_all = (hole_r_ratio + 0.02 * (n_seg_all - min_seg) / (max_seg - min_seg)) * nr

    seg_pos = np.cumsum(n_seg_all)
    r_m = nr
    rs_all = np.split(
        np.clip(rng.normal(r_m, r_m / 2.0, size=seg_pos[-1]), 0.0, r_m * 2.0),
        seg_pos[:-1]
    )

    centroids_pre = polygon_centroid_batch(cells)

    polygons = []
    
    for center, n_seg, phase, hole_r, rs, mask_cell in zip(centers, n_seg_all, phase_all, hole_r_all, rs_all, mask_cells):
        idx = np.nonzero(points_in_poly(centroids_pre[:, 0], centroids_pre[:, 1], mask_cell))[0]
        group_cells = [cells[i] for i in idx]
        centroids = centroids_pre[idx]

        thetas = phase + np.linspace(0.0, np.pi, n_seg, endpoint=False) + rng.uniform(-1.0, 1.0, size=n_seg) * np.pi / n_seg / 2.0

        dx, dy = np.cos(thetas), np.sin(thetas)
        
        # Line through seed: normal (a, b), c such that a*x + b*y + c = 0
        oa = -dy
        ob = dx
        oc = -(oa * center[0] + ob * center[1]) + rng.uniform(-0.5, 0.5, size=n_seg) * hole_r

        d = np.hypot(centroids[..., 0] - center[0], centroids[..., 1] - center[1])

        c_d = np.column_stack([centroids[..., 0], centroids[..., 1], d])

        # pre hole area clean up
        in_hole = d < hole_r
        if in_hole.any():
            idx = np.nonzero(in_hole)[0]
            merge_pts = []

            for i in idx:
                merge_pts.extend(group_cells[i])

            polygons.append(convex_hull(merge_pts))

            group_cells = [c for i, c in enumerate(group_cells) if i not in idx]
            c_d = c_d[~in_hole]

        for i, a, b, c, r in zip(range(len(oa)), oa, ob, oc, rs):
            d = c_d[..., 2]
            idx = np.nonzero((d < r) & (d > hole_r * 2.0))[0]
            if len(idx) == 0:
                continue
            cut_cells = [group_cells[id] for id in idx]
            if r > r_m:
                cut_cells, is_cut_idx = clip_polygon_halfplane_crack_batch(cut_cells, a, b, c, return_is_cut=True)
            else:
                cut_cells, is_cut_idx = clip_polygon_halfplane_both_batch(cut_cells, a, b, c, return_is_cut=True)

            if len(is_cut_idx) == 0:
                continue
            
            cut_centroids = polygon_centroid_batch(cut_cells)
            cut_d = np.hypot(cut_centroids[..., 0] - center[0], cut_centroids[..., 1] - center[1])

            cut_c_d = np.column_stack([cut_centroids, cut_d])

            idx = idx[is_cut_idx]
            
            for ii, id in enumerate(idx):
                group_cells[id] = cut_cells[ii]

            n_is_cut_idx = len(is_cut_idx)
            c_d[idx] = cut_c_d[:n_is_cut_idx]
            group_cells.extend(cut_cells[n_is_cut_idx:])
            c_d = np.concatenate([c_d, cut_c_d[n_is_cut_idx:]])

        polygons.extend(group_cells)
    
    return polygons


# ----------- exports -------------
class CutterVoronoi:
    CELL_SHAPES = ["voronoi", "flowers", "flowers_soft",
                   "pebbles", "awns", "crusaders", "bullet_holes", "bullet_holes_many",
                   "crystals", "voronoi_maze", "poster_wall", "biscuits", "rampart"]

    @classmethod
    def cut(cls, cell_shape, img_small, pal_indices, n_palette, palette, w, h, n_seeds, manual_seeds, rng,
                bias_type):
        if cell_shape == "voronoi":
            polygons = voronoi_cut_cells(
                img_small, pal_indices, n_palette, palette, w, h, n_seeds, manual_seeds, rng,
                bias_type=bias_type
            )
        elif cell_shape == "biscuits":
            polygons = voronoi_cut_cells(
                img_small, pal_indices, n_palette, palette, w, h, n_seeds, manual_seeds, rng,
                bias_type=bias_type, output_shape="biscuit"
            )
        elif cell_shape == "voronoi_maze":
            polygons = voronoi_maze_cut_cells(
                img_small, pal_indices, n_palette, palette, w, h, n_seeds, manual_seeds, rng,
                bias_type=bias_type
            )
        elif cell_shape == "flowers":
            polygons = flowers_cut_cells(
                img_small, pal_indices, n_palette, palette, w, h, n_seeds, manual_seeds, rng,
                bias_type=bias_type
            )
        elif cell_shape == "flowers_soft":
            polygons = flowers_soft_cut_cells(
                img_small, pal_indices, n_palette, palette, w, h, n_seeds, manual_seeds, rng,
                bias_type=bias_type
            )
        elif cell_shape == "crystals":
            polygons = crystals_cut_cells(
                img_small, pal_indices, n_palette, palette, w, h, n_seeds, manual_seeds, rng,
                bias_type=bias_type
            )
        elif cell_shape == "poster_wall":
            polygons = voronoi_cut_cells(
                img_small, pal_indices, n_palette, palette, w, h, n_seeds, manual_seeds, rng,
                bias_type=bias_type, output_shape="rect"
            )
        elif cell_shape == "pebbles":
            polygons = voronoi_cut_cells(
                img_small, pal_indices, n_palette, palette, w, h, n_seeds, manual_seeds, rng,
                bias_type=bias_type, output_shape="ellipse"
            )
        elif cell_shape == "awns":
            polygons = awns_cut_cells(
                img_small, pal_indices, n_palette, palette, w, h, n_seeds, manual_seeds, rng,
                bias_type=bias_type
            )
        elif cell_shape == "crusaders":
            polygons = crusaders_cut_cells(
                img_small, pal_indices, n_palette, palette, w, h, n_seeds, manual_seeds, rng,
                bias_type=bias_type
            )
        elif cell_shape == "rampart":
            polygons = rampart_cut_cells(
                img_small, pal_indices, n_palette, palette, w, h, n_seeds, manual_seeds, rng,
                bias_type=bias_type
            )
        elif cell_shape == "bullet_holes":
            polygons = bullet_hole_cut_cells(img_small, pal_indices, n_palette, palette, w, h, n_seeds, manual_seeds, rng,
                bias_type=bias_type
            )
        elif cell_shape == "bullet_holes_many":
            n_holes_range = (n_seeds // 100, n_seeds // 100)
            polygons = bullet_hole_cut_cells(img_small, pal_indices, n_palette, palette, w, h, n_seeds, manual_seeds, rng,
                bias_type=bias_type, n_holes_range=n_holes_range, n_hole_rads_range=(5, 10), hole_r_ratio=0.01
            )
        else:
            polygons = []

        return polygons