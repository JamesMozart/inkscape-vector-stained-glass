#!/usr/bin/env python3
import inkex
import numpy as np
import io
import base64
import os
from PIL import Image, ImageFilter

from inkex.units import convert_unit

from image_helper import pil_quantize_indices, thread_pool
from geometry_helper import points_in_poly
from seed_helper import grid_seeds, generate_seeds
from simplex_noise import SimplexNoise

from cutter_line import CutterLine
from cutter_voronoi import CutterVoronoi
from cutter_grid import CutterGrid
from cutter_growth import CutterGrowth
from cutter_triangle import CutterTriangle

CUTTERS = [CutterVoronoi, CutterLine, CutterGrid, CutterGrowth, CutterTriangle]
CELL_SHAPES = []
CELL_FUNC = {}
for C in CUTTERS:
    CELL_SHAPES.extend(C.CELL_SHAPES)
    for cs in C.CELL_SHAPES:
        CELL_FUNC[cs] = C.cut


# after distortion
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


def warp_points_swirl(P, p_centers, w, h, rng,
               n_steps=10, strength=1.0):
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
    strengths = strength * signs * np.append(rng.uniform(0.1, 0.25, size=n_centers // 2), rng.uniform(0.02, 0.05, size=n_centers // 2))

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


def simplex_velocity(P, w, h, noise, scale, octaves, strength, mode="simplex"):
    """Velocity field from the gradient of a simplex-noise scalar field.

    Returns displacement per integration step (same shape as P).
    """
    diag = np.sqrt(w * h)
    # Normalize to resolution-independent noise coordinates
    x = P[:, 0] / diag
    y = P[:, 1] / diag

    if mode == "turbulence":
        gx, gy = noise.turbulence_gradient_batch(
            x * scale, y * scale, octaves=octaves
        )
    if mode == "fbm":
        gx, gy = noise.fbm_gradient_batch(
            x * scale, y * scale, octaves=octaves
        )
    else:
        gx, gy = noise.noise_gradient_batch(
            x * scale, y * scale
        )

    amp = strength * diag
    v = np.column_stack([gx, gy]) * amp
    return v


def warp_points_simplex(P, w, h, rng, scale=1, octaves=3,
                        strength=0.03, n_steps=10, mode="simplex", tangent=False):
    """Integrate points along the gradient field of simplex noise.

    Structurally identical to warp_points_swirl: n_steps Euler steps,
    border damping, clip to image bounds.
    """
    if len(P) == 0:
        return P

    seed = int(rng.integers(0, 2**31 - 1))
    noise = SimplexNoise(seed=seed)

    step_strength = strength / n_steps / np.sqrt(w * h) * 4.0

    for _ in range(n_steps):
        v = simplex_velocity(P, w, h, noise, scale, octaves, step_strength, mode)
        if tangent:
            v[:, 0] = -v[:, 0]

        # Same border damping as swirl: taper velocity to 0 at the edges
        weight = np.min(1 - np.abs(P / (w, h) * 2 - 1) ** 4, axis=1)
        P += v * weight[:, None]

        np.clip(P, [0.0, 0.0], [w, h], out=P)

    return P


def _closest_point_on_segment(P, a, b):
    """P: (N,2), a,b: (2,). Returns closest point Q (N,2) and parameter t (N,) in [0,1]."""
    ab = b - a
    denom = float(np.dot(ab, ab))
    if denom < 1e-12:
        t = np.zeros(len(P), dtype=np.float64)
        Q = np.tile(a, (len(P), 1))
        return Q, t
    t = ((P - a) @ ab) / denom
    t = np.clip(t, 0.0, 1.0)
    Q = a + t[:, None] * ab
    return Q, t


def smear_velocity(P, w, h, strokes):
    """Sum of finger-smear displacements.

    strokes: list of (a, b, strength, radius)
      a, b: segment endpoints in pixel coordinates; a is the finger-down point,
            direction a->b is the smear direction
      strength: pull strength for this stroke (pixel magnitude)
      radius: influence radius in pixels; no effect beyond this distance
    """
    v = np.zeros_like(P, dtype=np.float64)
    for a, b, strength, radius in strokes:
        a = np.asarray(a, dtype=np.float64)
        b = np.asarray(b, dtype=np.float64)
        d = b - a
        L = np.hypot(d[0], d[1])
        if L < 1e-6:
            continue
        dir_vec = d / L  # unit direction

        Q, t = _closest_point_on_segment(P, a, b)
        dist = np.hypot(P[:, 0] - Q[:, 0], P[:, 1] - Q[:, 1])

        # Distance falloff: smooth cosine kernel, active within `radius`
        u = np.clip(dist / radius, 0.0, 1.0)
        falloff = 0.5 * (1.0 + np.cos(np.pi * u))  # 1 -> 0 smoothly
        falloff[u >= 1.0] = 0.0

        # Taper near segment endpoints (t=0/1) to avoid hard edges
        edge = np.minimum(t, 1.0 - t) * 4.0
        edge = np.clip(edge, 0.0, 1.0)
        weight = falloff * edge

        v += dir_vec[None, :] * (strength * weight)[:, None]
    return v


def warp_points_smear(P, w, h, rng, strength=1.0, n_strokes=6,
                      radius_frac=0.12, length_frac=1.45, n_steps=8):
    """Finger smear: random directed segments pull vertices along segment direction
    based on distance to the segment."""
    if len(P) == 0:
        return P

    diag = np.sqrt(w * h)
    radius = radius_frac * diag
    base_len = length_frac * diag

    strokes = []
    for _ in range(n_strokes):
        # Random start point, random direction
        a = np.array([rng.uniform(0, w), rng.uniform(0, h)])
        angle = rng.uniform(0, 2 * np.pi)
        L = base_len * rng.uniform(0.6, 1.4)
        b = a + L * np.array([np.cos(angle), np.sin(angle)])
        # Random sign per stroke: some smear one way, some the other, for interleaving
        s = strength * diag * rng.uniform(0.05, 0.25) * rng.choice([1.0, -1.0])
        strokes.append((a, b, s, radius * rng.uniform(0.7, 1.3)))

    step_strokes = [(a, b, s / n_steps, r) for (a, b, s, r) in strokes]
    for _ in range(n_steps):
        v = smear_velocity(P, w, h, step_strokes)
        # Same border damping as swirl
        weight = np.min(1 - np.abs(P / (w, h) * 2 - 1), axis=1)
        P += v * weight[:, None]
        np.clip(P, [0.0, 0.0], [w, h], out=P)
    return P


def warp_polygons_batch(polygons, img_small, bias_type, w, h, rng, vertex_distortion, strength, noise_scale):
    """Warp points with  a vortex velocity field.
    """
    lengths = [len(poly) for poly in polygons]
    merged = np.concatenate(polygons)
    if vertex_distortion == 'swirl':
        centers = generate_seeds(w, h, rng.integers(1, 3, endpoint=True), img_small, rng, bias_type)
        merged = warp_points_swirl(merged, centers, w, h, rng, strength=strength)
    elif vertex_distortion == 'simplex':
        merged = warp_points_simplex(merged, w, h, rng, strength=strength, scale=noise_scale)
    elif vertex_distortion == 'fbm':
        merged = warp_points_simplex(merged, w, h, rng, mode="fbm", strength=strength, scale=noise_scale)
    elif vertex_distortion == 'turbulence':
        merged = warp_points_simplex(merged, w, h, rng, mode="turbulence", strength=strength, scale=noise_scale)
    elif vertex_distortion == 'simplex_tangent':
        merged = warp_points_simplex(merged, w, h, rng, tangent=True, strength=strength, scale=noise_scale)
    elif vertex_distortion == 'fbm_tangent':
        merged = warp_points_simplex(merged, w, h, rng, tangent=True, mode="fbm", strength=strength, scale=noise_scale)
    elif vertex_distortion == 'turbulence_tangent':
        merged = warp_points_simplex(merged, w, h, rng, tangent=True, mode="turbulence", strength=strength, scale=noise_scale)
    elif vertex_distortion == 'smear':
        merged = warp_points_smear(merged, w, h, rng, strength=strength)

    return np.split(merged, np.cumsum(lengths)[:-1])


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

        gx = gx.ravel()
        gy = gy.ravel()

        inside = points_in_poly(gx, gy, poly)       # (H, W) bool
        if not inside.any():
            return 0
        # Map flat local index back to global pixel index
        vals = pal_indices[gy[inside].astype(np.int32), gx[inside].astype(np.int32)]
        counts = np.bincount(vals, minlength=n_palette)
        return np.argmax(counts)

    results = list(thread_pool.map(_process, [(pal_indices, poly, w, h) for poly in polygons]))
    return np.array(results, dtype=np.int32)

# ---------- Inkscape extension ----------

class VectorStainedGlassExtension(inkex.EffectExtension):
    def add_arguments(self, pars):
        pars.add_argument(
            "--tab", type=str, default="setting",
        )
        pars.add_argument(
            "--blur_size", type=int, default=0,
            help="Blur size applied before segmentation; 0 disables blur",
        )
        pars.add_argument(
            "--cell_shape", type=str, default="voronoi",
            choices=CELL_SHAPES
        )
        pars.add_argument("--n_colors", type=int, default=12)
        pars.add_argument("--n_seeds", type=int, default=600)
        pars.add_argument("--stroke_width", type=float, default=2.0)
        pars.add_argument("--bias_type", type=str, default="none",
            choices=["none", "edges", "brightness", "saliency"],
        )
        pars.add_argument("--random_seed", type=int, default=42)
        pars.add_argument("--max_dim", type=int, default=600)
        pars.add_argument("--vertex_distortion", type=str, default="none",
            choices=["none", "swirl", "simplex", "fbm", "turbulence",
                     "simplex_tangent", "fbm_tangent", "turbulence_tangent",
                     "smear"
                     ],
        )
        pars.add_argument("--distortion_strength", type=float, default=1.0)
        pars.add_argument("--noise_scale", type=float, default=1.0)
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
            base = os.path.dirname(self.document_path()) if self.document_path() else os.getcwd()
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

        args = (
            cell_shape,
            img_small, pal_indices, n_palette, palette, w, h, n_seeds, manual_seeds, rng,
            self.options.bias_type
        )

        polygons = CELL_FUNC[cell_shape](*args)

        if len(polygons) == 0:
            inkex.errormsg("No cells produced.")
            return

        vertex_distortion = self.options.vertex_distortion
        distortion_strength = self.options.distortion_strength
        noise_scale = self.options.noise_scale
        if vertex_distortion != "none":
            polygons = warp_polygons_batch(polygons, img_small, self.options.bias_type, w, h, rng, vertex_distortion, distortion_strength, noise_scale)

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