import numpy as np
import math

from seed_helper import generate_seeds
from geometry_helper import triangle_wave, square_wave, grid_mask_to_polygon
from seed_helper import seed_weights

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
    weights = seed_weights(img_small, rng, bias_type)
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


# hearts
def hearts_cut_cells(
        img_small, pal_indices, n_palette, palette, w, h,
        n_seeds, manual_seeds, rng, bias_type,
        output_mode="heart"
    ):
    n_target = max(1, n_seeds)
    # --- coverage-tracking raster ---
    res = int(np.sqrt(n_target * 12))
    res = min(512, max(64, res))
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
    overlap_times = 1.9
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
            amp = triangle_wave((sign * theta), 2.0 * np.pi / 4.0, 0.75)
            amp2 = 0.1 + np.abs(jitter) ** 2 * 0.4
            return (amp2 + amp * (1.0 - amp2)) * 2.2
        elif output_mode == "gears":
            amp = square_wave(theta, 2.0 * np.pi / 6.0, 0.35 + 0.1 * jitter)
            return 1.0 + 0.35 * amp
        elif output_mode == "maples":
            sign = np.where(jitter < 0.0, -1.0, 1.0)
            amp = triangle_wave((sign * theta), 2.0 * np.pi / 6.0, 0.75)
            amp2 = 0.2 + np.abs(jitter) ** 2 * 0.3
            distor = 1.0 - np.cos(theta + jitter * np.pi) / 2.0
            return (amp2 + amp * (1.0 - amp2)) * 2.2 * distor
        # todo feathers

        theta %= (2.0 * np.pi)
        amp = np.abs(theta / np.pi - 1.0) ** (1.0 + 0.15 * jitter)
        return amp * 2.2

    def add_seed(c):
        nonlocal l_seeds
        dx = GX - c[0]
        dy = GY - c[1]
        dist = np.hypot(dx, dy)
        theta = np.arctan2(dy, dx)
        new_covered = dist + 2 < r_seq[l_seeds] * _heart_fun(theta + seed_angels[l_seeds], asymmetric_jitters[l_seeds])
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
    weights = seed_weights(img_small, rng, bias_type)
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


# pixel growth
def pixel_growth_cut_cells(
        img_small, pal_indices, n_palette, palette, w, h,
        n_seeds, manual_seeds, rng, bias_type
    ):
    w = int(w)
    h = int(h)

    # low res grid
    res = int(np.sqrt(n_seeds * 12))
    res = min(256, max(64, res))
    aspect = w / h
    if aspect >= 1.0:
        gw = res
        gh = max(2, int(round(res / aspect)))
    else:
        gh = res
        gw = max(2, int(round(res * aspect)))
    cw = w / gw
    ch = h / gh

    # --- growth increment per step ---
    covered = np.full((gw, gh), -1, dtype=np.int64)

    if manual_seeds is not None and len(manual_seeds) > 0:
        seeds = manual_seeds
    else:
        seeds = generate_seeds(w, h, n_seeds, img_small, rng, bias_type=bias_type)

    seeds = (seeds / (cw, ch)).astype(np.int64)

    n_seeds = len(seeds)
    seed_id = np.arange(n_seeds)
    covered[seeds[:, 0], seeds[:, 1]] = seed_id
    
    not_covered = covered == -1
    window_size = 5

    t = 0
    while t < gw * gh and not_covered.any():
        igx, igy = np.nonzero(not_covered)

        pad = np.pad(not_covered.astype(np.float64), window_size // 2, mode='constant', constant_values=0.0)
        windows = np.lib.stride_tricks.sliding_window_view(pad, (window_size, window_size))

        s = windows[igx, igy].sum(axis=(1, 2))
        prob = (1.0 - s / (window_size ** 2)) ** 2
        prob = prob / prob.sum()
        
        idx = rng.choice(len(igx), size=min(5, len(igx)), replace=False, p=prob)
        igx = igx[idx]
        igy = igy[idx]

        p = np.pad(covered, 1, mode='constant', constant_values=-1)

        top = p[igx + 1, igy]
        left = p[igx, igy + 1]
        # p[x + 1, y + 1],
        right = p[igx + 2, igy + 1]
        down = p[igx + 1, igy + 2]

        cands = np.column_stack([top, left, right, down])
        pad = np.pad(covered, window_size // 2, mode='constant', constant_values=-1)

        for x, y, cand in zip(igx, igy, cands):
            vals = cand[cand != -1]
            if len(vals) == 0:
                continue

            flat = pad[x:x + window_size, y:y + window_size].ravel()
            vals, counts = np.unique(flat[np.isin(flat, vals)], return_counts=True)
            covered[x, y] = vals[np.argmin(counts)]

        not_covered = covered == -1
        t += 1
    
    cells = [
        np.nonzero(covered == i)
        for i in seed_id
    ]
        
    return [grid_mask_to_polygon(gx, gy) * (cw, ch) for gx, gy in cells if len(gx) > 0]


# ----------- exports -------------
class CutterGrowth:
    CELL_SHAPES = ["bubbles", "folding_fans", "folding_fans2",
                    "hearts", "hearts2", "butterflies",
                    "shuliken", "gears", "maples", "pixel_growth"]

    @classmethod
    def cut(cls, cell_shape, img_small, pal_indices, n_palette, palette, w, h, n_seeds, manual_seeds, rng,
                bias_type):
        if cell_shape == "bubbles":
            polygons = fans_cut_cells(
                img_small, pal_indices, n_palette, palette, w, h, n_seeds, manual_seeds, rng,
                bias_type=bias_type
            )
        elif cell_shape == "folding_fans":
            polygons = fans_cut_cells(
                img_small, pal_indices, n_palette, palette, w, h, n_seeds, manual_seeds, rng,
                bias_type=bias_type,
                sector_sweep=np.pi * 0.75,
                output_mode="fan"
            )
        elif cell_shape == "folding_fans2":
            polygons = fans_cut_cells(
                img_small, pal_indices, n_palette, palette, w, h, n_seeds, manual_seeds, rng,
                bias_type=bias_type,
                sector_sweep=np.pi * 0.75,
                split_fan_face=True,
                output_mode="fan"
            )
        elif cell_shape == "hearts":
            polygons = hearts_cut_cells(
                img_small, pal_indices, n_palette, palette, w, h, n_seeds, manual_seeds, rng,
                bias_type=bias_type
            )
        elif cell_shape == "hearts2":
            polygons = hearts_cut_cells(
                img_small, pal_indices, n_palette, palette, w, h, n_seeds, manual_seeds, rng,
                bias_type=bias_type,
                output_mode="asymmetric"
            )
        elif cell_shape == "butterflies":
            polygons = hearts_cut_cells(
                img_small, pal_indices, n_palette, palette, w, h, n_seeds, manual_seeds, rng,
                bias_type=bias_type,
                output_mode="butterflies"
            )
        elif cell_shape == "shuliken":
            polygons = hearts_cut_cells(
                img_small, pal_indices, n_palette, palette, w, h, n_seeds, manual_seeds, rng,
                bias_type=bias_type,
                output_mode="shuliken"
            )
        elif cell_shape == "gears":
            polygons = hearts_cut_cells(
                img_small, pal_indices, n_palette, palette, w, h, n_seeds, manual_seeds, rng,
                bias_type=bias_type,
                output_mode="gears"
            )
        elif cell_shape == "maples":
            polygons = hearts_cut_cells(
                img_small, pal_indices, n_palette, palette, w, h, n_seeds, manual_seeds, rng,
                bias_type=bias_type,
                output_mode="maples"
            )
        elif cell_shape == "pixel_growth":
            polygons = pixel_growth_cut_cells(
                img_small, pal_indices, n_palette, palette, w, h, n_seeds, manual_seeds, rng,
                bias_type=bias_type
            )
        else:
            polygons = []

        return polygons