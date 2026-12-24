import numpy as np


from image_helper import simple_saliency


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


def seed_edge_map(gray):
    """Sobel-ish gradient magnitude, normalized to [0, 1]."""
    gx = np.abs(np.diff(gray, axis=1, prepend=gray[:, :1]))
    gy = np.abs(np.diff(gray, axis=0, prepend=gray[:1, :]))
    e = gx + gy
    mx = e.max()
    return e / mx if mx > 0 else e


def seed_weights(img_small, rng, bias_type, reverse_weight=False):
    weights = None
    if bias_type == 'edges':
        gray = np.array(img_small.convert("L"), dtype=np.float64)
        edge_map = seed_edge_map(gray)
        weights = edge_map + edge_map.mean() * 0.5
    elif bias_type == 'brightness':
        gray = np.array(img_small.convert("L"), dtype=np.float64)
        weights = 256.0 - gray
    elif bias_type == 'saliency':
        weights = simple_saliency(img_small.convert("L"))

    if weights is not None and reverse_weight:
        flat_weights = weights.ravel()
        order = np.argsort(flat_weights)
        flat_weights[order] = flat_weights[order[::-1]]

    return weights

def generate_seeds(w, h, n_seeds, img_small, rng, bias_type, reverse_weight=False, weights=None):
    if weights is None:
        weights = seed_weights(img_small, rng, bias_type, reverse_weight)

    if weights is not None:
        prob = weights.ravel()
        prob /= prob.sum()
        idx = rng.choice(w * h, n_seeds, replace=False, p=prob)
        return np.stack([idx % w, idx // w], axis=1).astype(np.float64)
    
    return grid_seeds(w, h, n_seeds, rng=rng)