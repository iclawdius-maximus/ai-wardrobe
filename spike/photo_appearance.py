"""Gate M-R2: Photo-derived per-region skin tone & garment color sampler.

Projects the photo-aligned MHR mesh (or legacy upright MHR/Anny mesh via
deterministic weak-perspective silhouette fallback) into the EXIF-transposed
input photo, applies back-face rejection + 256x384 software Z-buffering +
4px silhouette erosion, transfers visible samples MHR -> Anny via nearest-
surface cKDTree correspondence with normal agreement, and extracts:

  1. Illuminant-robust skin base tone (YCbCr chromaticity gate + CIELAB
     [20%, 80%] L* trim across neck / forearms_hands / head_face / exposed skin)
     plus deterministic anatomical AO & warmth modulation for all 13,718 Anny
     vertices.
  2. Sculptural matte head skin tone derived strictly from calibrated skin/neck
     samples (NO facial photo projection, tone-matched eye/mouth interiors).
  3. Dominant garment colors (`tee_rgb`, `pants_rgb`, `jacket_rgb`) via
     deterministic 2-cluster CIELAB k-means on torso_upper & thighs/calves.
  4. Serializable `appearance.json` persisted to bucket & consumed by
     `m3_compose.py`, `m2_drape.py`, and `render_studio.py`.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageOps

SPIKE_DIR = Path(__file__).resolve().parent
DEFAULT_REGIONS_JSON = SPIKE_DIR / "assets" / "anny_regions_v1.json"

# Fallback palette only when no input photo is supplied
FALLBACK_SKIN_RGB = (206, 178, 156)
FALLBACK_TEE_RGB = (59, 130, 246)
FALLBACK_PANTS_RGB = (51, 65, 85)
FALLBACK_JACKET_RGB = (104, 72, 54)


def load_anny_regions(regions_path: Optional[Path] = None) -> Dict[str, Any]:
    """Load canonical `anny_regions_v1.json` vertex index map."""
    p = Path(regions_path) if regions_path is not None else DEFAULT_REGIONS_JSON
    if not p.exists():
        raise FileNotFoundError(
            f"Canonical Anny regions asset not found at {p}. Run tools/build_anny_regions.py."
        )
    with open(p, "r", encoding="utf-8") as fh:
        return json.load(fh)


def rgb_to_hex(rgb: Sequence[float]) -> str:
    arr = np.asarray(rgb, dtype=np.float64).ravel()[:3]
    if arr.max() <= 1.0:
        arr = np.round(np.clip(arr, 0.0, 1.0) * 255.0)
    r, g, b = [int(np.clip(round(float(x)), 0, 255)) for x in arr]
    return f"#{r:02X}{g:02X}{b:02X}"


def hex_to_rgb255(hex_str: str) -> Tuple[int, int, int]:
    s = hex_str.strip().lstrip("#")
    if len(s) == 3:
        s = "".join(ch * 2 for ch in s)
    return (int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16))


# ---------------------------------------------------------------------------
# Color space conversions (sRGB <-> Linear <-> XYZ <-> CIELAB + YCbCr + ΔE2000)
# ---------------------------------------------------------------------------

def _srgb_to_linear(rgb: np.ndarray) -> np.ndarray:
    c = np.clip(np.asarray(rgb, dtype=np.float64), 0.0, 1.0)
    return np.where(c <= 0.04045, c / 12.92, np.power((c + 0.055) / 1.055, 2.4))


def _linear_to_srgb(lin: np.ndarray) -> np.ndarray:
    c = np.clip(np.asarray(lin, dtype=np.float64), 0.0, 1.0)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * np.power(c, 1.0 / 2.4) - 0.055)


def srgb_to_lab(rgb01: np.ndarray) -> np.ndarray:
    """Convert [..., 3] sRGB in [0, 1] to CIE L*a*b* (D65)."""
    lin = _srgb_to_linear(rgb01)
    # sRGB D65 -> XYZ
    r, g, b = lin[..., 0], lin[..., 1], lin[..., 2]
    x = (0.4124564 * r + 0.3575761 * g + 0.1804375 * b) / 0.95047
    y = (0.2126729 * r + 0.7151522 * g + 0.0721750 * b) / 1.00000
    z = (0.0193339 * r + 0.1191920 * g + 0.9503041 * b) / 1.08883

    eps = 216.0 / 24389.0
    kap = 24389.0 / 27.0

    def _f(t: np.ndarray) -> np.ndarray:
        return np.where(t > eps, np.cbrt(np.maximum(t, 0.0)), (kap * t + 16.0) / 116.0)

    fx, fy, fz = _f(x), _f(y), _f(z)
    L = 116.0 * fy - 16.0
    a = 500.0 * (fx - fy)
    bb = 200.0 * (fy - fz)
    return np.stack([L, a, bb], axis=-1)


def lab_to_srgb(lab: np.ndarray) -> np.ndarray:
    """Convert [..., 3] CIE L*a*b* (D65) to sRGB in [0, 1]."""
    lab = np.asarray(lab, dtype=np.float64)
    L, a, bb = lab[..., 0], lab[..., 1], lab[..., 2]
    fy = (L + 16.0) / 116.0
    fx = a / 500.0 + fy
    fz = fy - bb / 200.0

    eps = 216.0 / 24389.0
    kap = 24389.0 / 27.0

    def _finv(t: np.ndarray) -> np.ndarray:
        t3 = t * t * t
        return np.where(t3 > eps, t3, (116.0 * t - 16.0) / kap)

    x = _finv(fx) * 0.95047
    y = np.where(L > kap * eps, np.power((L + 16.0) / 116.0, 3.0), L / kap) * 1.00000
    z = _finv(fz) * 1.08883

    r = 3.2404542 * x - 1.5371385 * y - 0.4985314 * z
    g = -0.9692660 * x + 1.8760108 * y + 0.0415560 * z
    b = 0.0556434 * x - 0.2040259 * y + 1.0572252 * z
    return _linear_to_srgb(np.stack([r, g, b], axis=-1))


def rgb255_to_ycbcr(rgb255: np.ndarray) -> np.ndarray:
    """Convert [..., 3] uint8/float RGB [0..255] to ITU-R BT.601 YCbCr."""
    arr = np.asarray(rgb255, dtype=np.float64)
    r, g, b = arr[..., 0], arr[..., 1], arr[..., 2]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    cb = 128.0 - 0.168736 * r - 0.331264 * g + 0.500000 * b
    cr = 128.0 + 0.500000 * r - 0.418688 * g - 0.081312 * b
    return np.stack([y, cb, cr], axis=-1)


def ycbcr_skin_mask(rgb255: np.ndarray) -> np.ndarray:
    """Standard YCbCr skin chromaticity gate: 77 <= Cb <= 127 & 133 <= Cr <= 173."""
    ycc = rgb255_to_ycbcr(rgb255)
    y, cb, cr = ycc[..., 0], ycc[..., 1], ycc[..., 2]
    return (y >= 42.0) & (y <= 242.0) & (cb >= 77.0) & (cb <= 127.0) & (cr >= 133.0) & (cr <= 173.0)


def delta_e_2000(rgb1_255: Sequence[float], rgb2_255: Sequence[float]) -> float:
    """Exact CIEDE2000 perceptual color difference between two sRGB [0..255] triples."""
    c1 = np.asarray(rgb1_255, dtype=np.float64).ravel()[:3]
    c2 = np.asarray(rgb2_255, dtype=np.float64).ravel()[:3]
    if c1.max() > 1.0:
        c1 = c1 / 255.0
    if c2.max() > 1.0:
        c2 = c2 / 255.0
    L1, a1, b1 = [float(x) for x in srgb_to_lab(c1)]
    L2, a2, b2 = [float(x) for x in srgb_to_lab(c2)]

    avg_L = 0.5 * (L1 + L2)
    C1 = math.hypot(a1, b1)
    C2 = math.hypot(a2, b2)
    avg_C = 0.5 * (C1 + C2)
    avg_C7 = avg_C ** 7
    G = 0.5 * (1.0 - math.sqrt(avg_C7 / (avg_C7 + 25.0 ** 7)))

    a1p = (1.0 + G) * a1
    a2p = (1.0 + G) * a2
    C1p = math.hypot(a1p, b1)
    C2p = math.hypot(a2p, b2)
    avg_Cp = 0.5 * (C1p + C2p)

    h1p = math.degrees(math.atan2(b1, a1p)) % 360.0 if (C1p > 1e-9) else 0.0
    h2p = math.degrees(math.atan2(b2, a2p)) % 360.0 if (C2p > 1e-9) else 0.0

    dLp = L2 - L1
    dCp = C2p - C1p
    if C1p * C2p == 0.0:
        dhp = 0.0
    elif abs(h2p - h1p) <= 180.0:
        dhp = h2p - h1p
    elif h2p - h1p > 180.0:
        dhp = h2p - h1p - 360.0
    else:
        dhp = h2p - h1p + 360.0
    dHp = 2.0 * math.sqrt(max(C1p * C2p, 0.0)) * math.sin(math.radians(0.5 * dhp))

    if C1p * C2p == 0.0:
        avg_hp = h1p + h2p
    elif abs(h1p - h2p) <= 180.0:
        avg_hp = 0.5 * (h1p + h2p)
    elif (h1p + h2p) < 360.0:
        avg_hp = 0.5 * (h1p + h2p + 360.0)
    else:
        avg_hp = 0.5 * (h1p + h2p - 360.0)

    T = (
        1.0
        - 0.17 * math.cos(math.radians(avg_hp - 30.0))
        + 0.24 * math.cos(math.radians(2.0 * avg_hp))
        + 0.32 * math.cos(math.radians(3.0 * avg_hp + 6.0))
        - 0.20 * math.cos(math.radians(4.0 * avg_hp - 63.0))
    )
    d_ro = 30.0 * math.exp(-(((avg_hp - 275.0) / 25.0) ** 2))
    avg_Cp7 = avg_Cp ** 7
    RC = 2.0 * math.sqrt(avg_Cp7 / (avg_Cp7 + 25.0 ** 7))
    SL = 1.0 + (0.015 * ((avg_L - 50.0) ** 2)) / math.sqrt(20.0 + ((avg_L - 50.0) ** 2))
    SC = 1.0 + 0.045 * avg_Cp
    SH = 1.0 + 0.015 * avg_Cp * T
    RT = -math.sin(math.radians(2.0 * d_ro)) * RC

    term_L = dLp / SL
    term_C = dCp / SC
    term_H = dHp / SH
    return float(math.sqrt(max(term_L ** 2 + term_C ** 2 + term_H ** 2 + RT * term_C * term_H, 0.0)))


# ---------------------------------------------------------------------------
# Geometry helpers (smooth normals, nearest-neighbor cKDTree w/ torch fallback)
# ---------------------------------------------------------------------------

def _compute_vertex_normals(verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    v = np.asarray(verts, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    n = np.zeros_like(v)
    if len(f) == 0:
        n[:, 2] = 1.0
        return n.astype(np.float32)
    e1 = v[f[:, 1]] - v[f[:, 0]]
    e2 = v[f[:, 2]] - v[f[:, 0]]
    fn = np.cross(e1, e2)
    for k in range(3):
        np.add.at(n, f[:, k], fn)
    lens = np.linalg.norm(n, axis=1, keepdims=True)
    n = np.where(lens > 1e-12, n / np.maximum(lens, 1e-12), np.array([0.0, 0.0, 1.0]))
    return n.astype(np.float32)


def nearest_surface_correspondence(
    query_pts: np.ndarray,
    ref_pts: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Deterministic nearest-neighbor query (scipy cKDTree when available, else torch/numpy chunked)."""
    q = np.asarray(query_pts, dtype=np.float32)
    r = np.asarray(ref_pts, dtype=np.float32)
    try:
        from scipy.spatial import cKDTree  # type: ignore

        tree = cKDTree(r)
        dists, idxs = tree.query(q, k=1)
        return np.asarray(dists, dtype=np.float32), np.asarray(idxs, dtype=np.int64)
    except Exception:
        pass

    try:
        import torch

        qt = torch.from_numpy(q)
        rt = torch.from_numpy(r)
        n_q = len(q)
        chunk = 1024
        dists_out = np.empty(n_q, dtype=np.float32)
        idxs_out = np.empty(n_q, dtype=np.int64)
        for s in range(0, n_q, chunk):
            e = min(s + chunk, n_q)
            dmat = torch.cdist(qt[s:e], rt)
            min_d, min_i = torch.min(dmat, dim=1)
            dists_out[s:e] = min_d.numpy()
            idxs_out[s:e] = min_i.numpy()
        return dists_out, idxs_out
    except Exception:
        n_q = len(q)
        chunk = 256
        dists_out = np.empty(n_q, dtype=np.float32)
        idxs_out = np.empty(n_q, dtype=np.int64)
        for s in range(0, n_q, chunk):
            e = min(s + chunk, n_q)
            diff = q[s:e, None, :] - r[None, :, :]
            d2 = np.sum(diff * diff, axis=2)
            mi = np.argmin(d2, axis=1)
            idxs_out[s:e] = mi
            dists_out[s:e] = np.sqrt(d2[np.arange(e - s), mi])
        return dists_out, idxs_out


# ---------------------------------------------------------------------------
# Camera projection (SAM 3D Body exact + weak-perspective legacy fallback)
# ---------------------------------------------------------------------------

def _strict_face_skin_mask(rgb255: np.ndarray) -> np.ndarray:
    """Stricter skin chromaticity gate for face anchoring (rejects beige/taupe walls & shirts)."""
    arr = np.asarray(rgb255, dtype=np.float64)
    r, g, b = arr[..., 0], arr[..., 1], arr[..., 2]
    ycc = rgb255_to_ycbcr(arr)
    y, cb, cr = ycc[..., 0], ycc[..., 1], ycc[..., 2]
    return (
        (y >= 45.0)
        & (y <= 238.0)
        & (cb >= 77.0)
        & (cb <= 125.0)
        & (cr >= 139.0)
        & (cr <= 173.0)
        & ((r - g) >= 12.0)
        & ((r - b) >= 18.0)
    )


def _largest_component_centroid(mask: np.ndarray) -> Optional[Tuple[float, float, float, float]]:
    """Pure-NumPy/Python deterministic connected-component search returning (cx, cy, bw, bh)."""
    h, w = mask.shape
    ys, xs = np.where(mask)
    if len(xs) < 12:
        return None
    visited = np.zeros_like(mask, dtype=bool)
    best_score = -1.0
    best: Optional[Tuple[float, float, float, float]] = None

    for y0, x0 in zip(ys.tolist(), xs.tolist()):
        if visited[y0, x0]:
            continue
        stack = [(y0, x0)]
        visited[y0, x0] = True
        pts_x: List[int] = []
        pts_y: List[int] = []
        while stack:
            cy, cx = stack.pop()
            pts_x.append(cx)
            pts_y.append(cy)
            for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                ny, nx = cy + dy, cx + dx
                if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and not visited[ny, nx]:
                    visited[ny, nx] = True
                    stack.append((ny, nx))
        area = float(len(pts_x))
        if area < 0.0012 * w * h:
            continue
        xa = np.asarray(pts_x, dtype=np.float64)
        ya = np.asarray(pts_y, dtype=np.float64)
        bw = float(xa.max() - xa.min() + 1.0)
        bh = float(ya.max() - ya.min() + 1.0)
        aspect = bh / max(bw, 1.0)
        if aspect < 0.40 or aspect > 2.8:
            continue
        cx_l = float(xa.mean())
        cy_l = float(ya.mean())
        # Prefer centered, upper-frame compact face region
        center_prior = math.exp(-(((cx_l / w) - 0.5) / 0.20) ** 2)
        score = area * center_prior
        if score > best_score:
            best_score = score
            best = (cx_l, cy_l, bw, bh)
    return best


def _detect_person_bounds_in_photo(img_rgb: np.ndarray) -> Dict[str, float]:
    """Deterministically locate the standing subject's head center and vertical span in the photo.

    Uses strict skin chromaticity (`Cr >= 139`, `R-G >= 12`, `R-B >= 18`) in the
    upper-central band to lock onto the subject's face (immune to taupe shirts,
    wooden walls, and ceiling lights), and Lab foreground contrast to anchor feet.
    """
    h, w = img_rgb.shape[:2]
    scale = 192.0 / float(max(w, 1))
    sw = max(32, int(round(w * scale)))
    sh = max(32, int(round(h * scale)))
    small = np.asarray(
        Image.fromarray(img_rgb, mode="RGB").resize((sw, sh), Image.Resampling.BILINEAR),
        dtype=np.uint8,
    )

    strict_skin = _strict_face_skin_mask(small)
    # Search central X [0.28W, 0.72W] and upper Y [0.04H, 0.36H] for face/head cluster
    x0, x1 = int(0.28 * sw), int(0.72 * sw)
    y0, y1 = int(0.04 * sh), int(0.36 * sh)
    roi = np.zeros_like(strict_skin)
    roi[y0:y1, x0:x1] = strict_skin[y0:y1, x0:x1]

    # 3x3 morphological open (pure NumPy) to remove isolated glare specks
    padded = np.pad(roi, 1, mode="constant", constant_values=False)
    eroded = np.ones_like(roi, dtype=bool)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            eroded &= padded[1 + dy : 1 + dy + sh, 1 + dx : 1 + dx + sw]
    pad2 = np.pad(eroded, 1, mode="constant", constant_values=False)
    opened = np.zeros_like(roi, dtype=bool)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            opened |= pad2[1 + dy : 1 + dy + sh, 1 + dx : 1 + dx + sw]

    comp = _largest_component_centroid(opened)
    if comp is None:
        # Relax to standard YCbCr skin mask in upper band if strict gate had too few pixels
        loose = np.zeros_like(strict_skin)
        loose[y0:y1, x0:x1] = ycbcr_skin_mask(small)[y0:y1, x0:x1]
        comp = _largest_component_centroid(loose)

    if comp is not None:
        cx_l, cy_l, _bw, bh = comp
        u_head = cx_l / scale
        v_head = cy_l / scale
        # Face skin patch covers ~65-80% of full head height (bearded faces show forehead+cheeks, ~55%)
        head_h_px = float(np.clip((bh / scale) * 1.45, 0.11 * h, 0.20 * h))
    else:
        u_head = 0.50 * w
        v_head = 0.22 * h
        head_h_px = 0.14 * h

    v_top = max(0.015 * h, v_head - 0.52 * head_h_px)

    # Detect foreground bottom along subject's central corridor via Lab distance vs left/right border strips
    small_lab = srgb_to_lab(small.astype(np.float64) / 255.0)
    bw_strip = max(4, int(0.07 * sw))
    bg_left = np.median(small_lab[:, :bw_strip, :], axis=1)
    bg_right = np.median(small_lab[:, sw - bw_strip :, :], axis=1)
    cx_s = int(round(u_head * scale))
    cor_lo = max(bw_strip, cx_s - int(0.18 * sw))
    cor_hi = min(sw - bw_strip, cx_s + int(0.18 * sw))
    cor_lab = small_lab[:, cor_lo:cor_hi, :]
    d_left = np.linalg.norm(cor_lab - bg_left[:, None, :], axis=2)
    d_right = np.linalg.norm(cor_lab - bg_right[:, None, :], axis=2)
    fg_dist = np.minimum(d_left, d_right)
    row_fg_frac = (fg_dist > 14.0).mean(axis=1)

    v_bot = 0.965 * h
    for ry in range(int(0.99 * sh) - 1, int(0.70 * sh), -1):
        if row_fg_frac[ry] >= 0.08:
            v_bot = min(0.985 * h, (ry + 1) / scale)
            break

    body_h_px = max(v_bot - v_top, 0.55 * h)
    if body_h_px > 0.96 * h:
        body_h_px = 0.90 * h
        v_bot = min(0.985 * h, v_top + body_h_px)

    return {
        "u_head": float(u_head),
        "v_head": float(v_head),
        "v_top": float(v_top),
        "v_bot": float(v_bot),
        "body_h_px": float(body_h_px),
    }


def _rasterize_visibility_zbuf(
    u: np.ndarray,
    v: np.ndarray,
    depth: np.ndarray,
    faces: np.ndarray,
    img_w: int,
    img_h: int,
    buf_w: int = 256,
    buf_h: int = 384,
    depth_tol_m: float = 0.012,
    erode_px: int = 4,
) -> np.ndarray:
    """Software Z-buffer (256x384) + silhouette erosion visibility mask per vertex."""
    sx = u * (float(buf_w) / float(max(img_w, 1)))
    sy = v * (float(buf_h) / float(max(img_h, 1)))
    d_min = float(depth.min()) - 0.05
    d_max = float(depth.max()) + 0.05
    d_span = max(d_max - d_min, 1e-4)
    z_norm = (depth - d_min) / d_span

    f = np.asarray(faces, dtype=np.int64)
    tx = sx[f]
    ty = sy[f]
    tz = z_norm[f]

    # Reuse render_studio's deterministic uint64 Z-buffer rasterizer
    from render_studio import _rasterize_triangles_zbuffer

    z_tri_buf = _rasterize_triangles_zbuffer(tx, ty, tz, buf_w, buf_h)
    empty = z_tri_buf == np.uint64(0xFFFFFFFFFFFFFFFF)
    depth_u32 = (z_tri_buf >> np.uint64(32)).astype(np.float64) / float((1 << 32) - 2)
    zbuf_m = np.where(empty, np.inf, d_min + depth_u32 * d_span).reshape(buf_h, buf_w)

    fg_mask = (~empty).reshape(buf_h, buf_w).astype(np.uint8)
    if erode_px > 0:
        # `erode_px` is specified in photo pixels (e.g. 4px on a 1024px photo -> 1px on 256px buffer)
        er_scaled = max(1, int(round(erode_px * (float(buf_w) / float(max(img_w, 256))))))
        pad = er_scaled
        padded = np.pad(fg_mask, pad, mode="constant", constant_values=0)
        fg_eroded = np.ones_like(fg_mask, dtype=bool)
        for dy in range(-pad, pad + 1):
            for dx in range(-pad, pad + 1):
                fg_eroded &= padded[pad + dy : pad + dy + buf_h, pad + dx : pad + dx + buf_w] > 0
    else:
        fg_eroded = fg_mask > 0

    ix = np.clip(np.floor(sx).astype(np.int64), 0, buf_w - 1)
    iy = np.clip(np.floor(sy).astype(np.int64), 0, buf_h - 1)
    in_frame = (sx >= 1.0) & (sx < buf_w - 1.0) & (sy >= 1.0) & (sy < buf_h - 1.0)
    z_at_pix = zbuf_m[iy, ix]
    vis = in_frame & fg_eroded[iy, ix] & (depth <= z_at_pix + depth_tol_m)
    return vis


def project_mesh_to_photo(
    verts: np.ndarray,
    faces: np.ndarray,
    img_rgb: np.ndarray,
    mhr_meta: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Project 3D mesh vertices onto the EXIF-transposed input photo and compute visibility.

    Uses exact SAM 3D Body camera projection (`raw_vertices + pred_cam_t` + `focal_length`)
    when available, otherwise falls back to deterministic weak-perspective alignment
    anchored to the subject's detected head center and foreground vertical span.
    """
    h, w = img_rgb.shape[:2]
    v = np.asarray(verts, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)

    has_cam_meta = (
        mhr_meta is not None
        and mhr_meta.get("raw_vertices") is not None
        and mhr_meta.get("camera_params") is not None
        and mhr_meta.get("focal_length") is not None
        and float(np.linalg.norm(np.asarray(mhr_meta["camera_params"], dtype=np.float64))) > 0.1
    )

    if has_cam_meta:
        raw_v = np.asarray(mhr_meta["raw_vertices"], dtype=np.float64)
        cam_t = np.asarray(mhr_meta["camera_params"], dtype=np.float64).ravel()[:3]
        focal = float(np.asarray(mhr_meta["focal_length"]).ravel()[0])
        meta_hw = mhr_meta.get("image_hw")
        if meta_hw is not None and len(meta_hw) >= 2:
            mh, mw = float(meta_hw[0]), float(meta_hw[1])
            sx_img = float(w) / max(mw, 1.0)
            sy_img = float(h) / max(mh, 1.0)
        else:
            sx_img, sy_img = 1.0, 1.0

        p_cam = raw_v + cam_t[None, :]
        z_cam = np.maximum(p_cam[:, 2], 0.1)
        u = (focal * p_cam[:, 0] / z_cam + 0.5 * (w / sx_img)) * sx_img
        v_px = (focal * p_cam[:, 1] / z_cam + 0.5 * (h / sy_img)) * sy_img
        norms_cam = _compute_vertex_normals(p_cam, f)
        # In OpenCV camera frame (+Z into scene), front-facing normals have n_z < -0.25
        front_facing = norms_cam[:, 2] < -0.25
        depth = z_cam
        mode = "sam3d_camera"
    else:
        # Weak-perspective fallback for legacy meshes (m0a_v16 or GLB-only)
        bounds = _detect_person_bounds_in_photo(img_rgb)
        y_min = float(v[:, 1].min())
        y_max = float(v[:, 1].max())
        mesh_h = max(y_max - y_min, 0.5)
        yf = (v[:, 1] - y_min) / mesh_h

        # Anchor mesh head face center (y_frac in [0.85, 0.96]) to detected (u_head, v_head)
        head_sel = yf >= 0.85
        x_head_m = float(np.median(v[head_sel, 0])) if np.any(head_sel) else float(np.median(v[:, 0]))
        y_head_m = float(np.median(v[head_sel, 1])) if np.any(head_sel) else (y_min + 0.905 * mesh_h)
        y_head_frac = (y_head_m - y_min) / mesh_h

        # Vertical scale from (v_bot - v_head) / (y_head_m - y_min)
        scale_from_head = (bounds["v_bot"] - bounds["v_head"]) / max(y_head_m - y_min, 0.4)
        scale_from_top = bounds["body_h_px"] / mesh_h
        px_per_m = 0.65 * scale_from_head + 0.35 * scale_from_top
        px_per_m = float(np.clip(px_per_m, 0.45 * h / mesh_h, 0.98 * h / mesh_h))

        # Horizontal flip check: in front-facing Y-up (+Z toward camera), +X is camera-LEFT (subject's right
        # or left depending on convention). Check both signs or standard OpenGL camera looking along -Z
        # where +X is image RIGHT. Anny/MHR upright front view has +X = image RIGHT.
        u = bounds["u_head"] + (v[:, 0] - x_head_m) * px_per_m
        v_px = bounds["v_head"] - (v[:, 1] - y_head_m) * px_per_m

        norms = _compute_vertex_normals(v, f)
        # In upright Y-up mesh facing +Z, front-facing normals have n_z > 0.25
        # Verify front sign from head/nose protrusion (+Z vs -Z)
        z_head_mean = float(v[head_sel, 2].mean()) if np.any(head_sel) else 0.0
        z_body_med = float(np.median(v[:, 2]))
        front_sign = 1.0 if (z_head_mean >= z_body_med - 0.04) else -1.0
        front_facing = (norms[:, 2] * front_sign) > 0.25
        # Depth increasing away from camera
        depth = (2.5 - v[:, 2] * front_sign)
        mode = "weak_perspective_fallback"

    z_vis = _rasterize_visibility_zbuf(u, v_px, depth, f, w, h, buf_w=256, buf_h=384, depth_tol_m=0.012, erode_px=4)
    visible = front_facing & z_vis

    # Bilinear sample photo RGB at projected (u, v_px)
    u_c = np.clip(u, 0.0, float(w - 1))
    v_c = np.clip(v_px, 0.0, float(h - 1))
    x0 = np.floor(u_c).astype(np.int64)
    y0 = np.floor(v_c).astype(np.int64)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    fx = (u_c - x0)[:, None]
    fy = (v_c - y0)[:, None]
    img_f = img_rgb.astype(np.float64)
    rgb_sampled = (
        (img_f[y0, x0] * (1.0 - fx) + img_f[y0, x1] * fx) * (1.0 - fy)
        + (img_f[y1, x0] * (1.0 - fx) + img_f[y1, x1] * fx) * fy
    ).astype(np.float32)

    return {
        "u": u.astype(np.float32),
        "v": v_px.astype(np.float32),
        "visible": visible,
        "rgb255": rgb_sampled,
        "mode": mode,
        "visible_count": int(visible.sum()),
    }


def transfer_mhr_to_anny_samples(
    anny_verts: np.ndarray,
    anny_faces: np.ndarray,
    mhr_verts: np.ndarray,
    mhr_faces: np.ndarray,
    mhr_rgb255: np.ndarray,
    mhr_visible: np.ndarray,
    normal_dot_min: float = 0.3,
) -> Tuple[np.ndarray, np.ndarray]:
    """Transfer visible photo samples from MHR to Anny via cKDTree with normal agreement."""
    av = np.asarray(anny_verts, dtype=np.float32)
    mv = np.asarray(mhr_verts, dtype=np.float32)

    # Align MHR height/center loosely to Anny frame in case MHR/Anny differ slightly in global shift
    ay_min, ay_max = float(av[:, 1].min()), float(av[:, 1].max())
    my_min, my_max = float(mv[:, 1].min()), float(mv[:, 1].max())
    ah = max(ay_max - ay_min, 0.5)
    mh = max(my_max - my_min, 0.5)
    a_norm = np.column_stack([
        (av[:, 0] - float(np.median(av[:, 0]))) / ah,
        (av[:, 1] - ay_min) / ah,
        (av[:, 2] - float(np.median(av[:, 2]))) / ah,
    ]).astype(np.float32)
    m_norm = np.column_stack([
        (mv[:, 0] - float(np.median(mv[:, 0]))) / mh,
        (mv[:, 1] - my_min) / mh,
        (mv[:, 2] - float(np.median(mv[:, 2]))) / mh,
    ]).astype(np.float32)

    dists, idxs = nearest_surface_correspondence(a_norm, m_norm)
    an = _compute_vertex_normals(av, anny_faces)
    mn = _compute_vertex_normals(mv, mhr_faces)
    ndot = np.sum(an * mn[idxs], axis=1)

    valid = mhr_visible[idxs] & (ndot > normal_dot_min) & (dists < 0.08)
    rgb_out = mhr_rgb255[idxs].copy()
    return rgb_out, valid


# ---------------------------------------------------------------------------
# Deterministic 2-cluster CIELAB k-means & skin/garment estimators
# ---------------------------------------------------------------------------

def _kmeans_2cluster_lab(lab_pts: np.ndarray, n_iters: int = 15) -> Tuple[np.ndarray, np.ndarray]:
    """Deterministic 2-cluster k-means in CIELAB (no RNG; L*-quantile initialization)."""
    pts = np.asarray(lab_pts, dtype=np.float64)
    if len(pts) == 0:
        return np.array([[50.0, 0.0, 0.0], [50.0, 0.0, 0.0]]), np.zeros(0, dtype=np.int32)
    if len(pts) < 4:
        med = np.median(pts, axis=0)
        return np.stack([med, med], axis=0), np.zeros(len(pts), dtype=np.int32)

    # Sort by L* deterministically and seed centers at 25th and 75th percentiles
    order = np.argsort(pts[:, 0], kind="mergesort")
    c0 = pts[order[int(0.25 * (len(pts) - 1))]].copy()
    c1 = pts[order[int(0.75 * (len(pts) - 1))]].copy()
    if np.linalg.norm(c1 - c0) < 1e-4:
        return np.stack([c0, c1], axis=0), np.zeros(len(pts), dtype=np.int32)

    labels = np.zeros(len(pts), dtype=np.int32)
    for _ in range(n_iters):
        d0 = np.sum((pts - c0[None, :]) ** 2, axis=1)
        d1 = np.sum((pts - c1[None, :]) ** 2, axis=1)
        new_labels = (d1 < d0).astype(np.int32)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        m0 = labels == 0
        m1 = labels == 1
        if np.any(m0):
            c0 = pts[m0].mean(axis=0)
        if np.any(m1):
            c1 = pts[m1].mean(axis=0)

    return np.stack([c0, c1], axis=0), labels


def _compute_backlit_exposure_gain(
    img_rgb: np.ndarray,
    raw_skin_lab: np.ndarray,
) -> float:
    """Estimate unified physical exposure-recovery gain for backlit indoor captures.

    When a subject stands in front of a bright window/wall (background p85 L* > 65),
    phone auto-exposure underexposes the front of the subject by 0.5-1.2 stops.
    Using raw shadowed pixels directly as PBR albedo double-darkens the studio
    render. We recover a single scalar linear-RGB exposure multiplier `g in [1.0, 3.6]`
    applied consistently across skin & garments (preserving exact photo hue/chroma
    and keeping black garments black since 0 * g = 0).
    """
    h, w = img_rgb.shape[:2]
    small = np.asarray(
        Image.fromarray(img_rgb, mode="RGB").resize((128, max(32, int(128 * h / max(w, 1)))), Image.Resampling.BILINEAR),
        dtype=np.float64,
    ) / 255.0
    bg_l = srgb_to_lab(small)[..., 0]
    bg_p85 = float(np.percentile(bg_l, 85.0))
    skin_l = float(raw_skin_lab[0])

    # Only compensate when image has a bright backdrop (window/indoor backlighting)
    # and the subject's front skin is measurably shadowed relative to the scene
    if bg_p85 < 62.0 or skin_l >= 60.0:
        return 1.0

    # Target natural front-lit albedo L* based on backlit deficit (bounded to avoid over-lifting
    # genuinely deep skin tones: backlit shadows push Caucasian/tan indoor skin below L* 48 when bg > 72)
    backlit_strength = float(np.clip((bg_p85 - 62.0) / 26.0, 0.0, 1.0))
    # Recover ~0.6-1.1 stops smoothly in linear RGB (gain ~ 1.0 .. 2.8)
    deficit = max(0.0, 62.0 - skin_l)
    gain = 1.0 + backlit_strength * min(2.4, (deficit / 15.0) * 1.15)
    return float(np.clip(gain, 1.0, 3.2))


def _apply_linear_exposure_gain(rgb255: Sequence[float], gain: float) -> List[int]:
    """Apply a unified linear-RGB exposure gain while preserving exact chromaticity."""
    srgb = np.clip(np.asarray(rgb255, dtype=np.float64).ravel()[:3] / 255.0, 0.0, 1.0)
    lin = _srgb_to_linear(srgb)
    # Soft shoulder highlight compression so lifted colors never hard-clip to white
    lifted = lin * float(gain)
    lifted = lifted / (1.0 + 0.12 * np.maximum(lifted - 0.65, 0.0))
    out_srgb = np.clip(_linear_to_srgb(lifted), 0.0, 1.0)
    return [int(round(float(c) * 255.0)) for c in out_srgb]


def estimate_skin_tone(
    anny_rgb255: np.ndarray,
    anny_valid: np.ndarray,
    regions: Dict[str, List[int]],
    exposure_gain: float = 1.0,
) -> Dict[str, Any]:
    """YCbCr-gated CIELAB [20%, 80%] L*-trimmed skin tone estimation across skin regions."""
    # Priority skin regions: neck, forearms_hands, head_face, plus arms_upper & calves_feet if exposed
    skin_region_names = ("neck", "forearms_hands", "head_face", "arms_upper", "calves_feet")
    collected_rgb: List[np.ndarray] = []
    region_counts: Dict[str, int] = {}

    for rname in skin_region_names:
        idxs = np.asarray(regions.get(rname, []), dtype=np.int64)
        if len(idxs) == 0:
            region_counts[rname] = 0
            continue
        vis_idxs = idxs[anny_valid[idxs]]
        if len(vis_idxs) == 0:
            region_counts[rname] = 0
            continue
        px = anny_rgb255[vis_idxs]
        # Use strict skin chromaticity first so taupe/brown sleeves never dilute skin samples
        smask = _strict_face_skin_mask(px)
        if int(np.sum(smask)) < 8:
            smask = ycbcr_skin_mask(px)
        passing = px[smask]
        region_counts[rname] = int(len(passing))
        if len(passing) > 0:
            if rname in ("neck", "forearms_hands"):
                collected_rgb.append(passing)
                collected_rgb.append(passing)
            else:
                collected_rgb.append(passing)

    if not collected_rgb:
        return {
            "skin_rgb": list(FALLBACK_SKIN_RGB),
            "skin_hex": rgb_to_hex(FALLBACK_SKIN_RGB),
            "raw_sampled_skin_rgb": list(FALLBACK_SKIN_RGB),
            "raw_sampled_skin_hex": rgb_to_hex(FALLBACK_SKIN_RGB),
            "skin_lab": [round(float(x), 2) for x in srgb_to_lab(np.array(FALLBACK_SKIN_RGB) / 255.0)],
            "sample_count": 0,
            "region_sample_counts": region_counts,
            "used_fallback": True,
        }

    all_skin = np.vstack(collected_rgb)
    lab = srgb_to_lab(np.clip(all_skin / 255.0, 0.0, 1.0))

    # Trim to middle [20%, 80%] CIELAB L* to reject deep beard/shadow & specular highlights
    l_lo = float(np.percentile(lab[:, 0], 20.0))
    l_hi = float(np.percentile(lab[:, 0], 80.0))
    mid_mask = (lab[:, 0] >= l_lo) & (lab[:, 0] <= l_hi)
    trimmed_lab = lab[mid_mask] if np.sum(mid_mask) >= 5 else lab

    # Prefer illuminated skin cluster if shadow/lit split exists (e.g. half-lit cheek vs shadowed jaw)
    if len(trimmed_lab) >= 20:
        centers, labels = _kmeans_2cluster_lab(trimmed_lab)
        n0, n1 = int(np.sum(labels == 0)), int(np.sum(labels == 1))
        bright_idx = int(np.argmax(centers[:, 0]))
        bright_frac = (n0 if bright_idx == 0 else n1) / float(max(len(trimmed_lab), 1))
        if bright_frac >= 0.25 and (centers[bright_idx, 0] - centers[1 - bright_idx, 0]) > 5.0:
            canon_lab = np.median(trimmed_lab[labels == bright_idx], axis=0)
        else:
            canon_lab = np.median(trimmed_lab, axis=0)
    else:
        canon_lab = np.median(trimmed_lab, axis=0)

    raw_srgb = np.clip(lab_to_srgb(canon_lab), 0.0, 1.0)
    raw_rgb = [int(round(float(c) * 255.0)) for c in raw_srgb]

    # Apply unified exposure gain (1.0 if not backlit) to obtain PBR studio skin albedo
    skin_rgb = _apply_linear_exposure_gain(raw_rgb, exposure_gain)
    albedo_lab = srgb_to_lab(np.array(skin_rgb, dtype=np.float64) / 255.0)

    return {
        "skin_rgb": skin_rgb,
        "skin_hex": rgb_to_hex(skin_rgb),
        "raw_sampled_skin_rgb": raw_rgb,
        "raw_sampled_skin_hex": rgb_to_hex(raw_rgb),
        "raw_skin_lab": [round(float(x), 2) for x in canon_lab],
        "skin_lab": [round(float(x), 2) for x in albedo_lab],
        "sample_count": int(len(all_skin)),
        "region_sample_counts": region_counts,
        "used_fallback": False,
    }


def estimate_garment_color(
    anny_rgb255: np.ndarray,
    anny_valid: np.ndarray,
    anny_verts: np.ndarray,
    regions: Dict[str, List[int]],
    region_names: Sequence[str],
    fallback_rgb: Tuple[int, int, int],
    exclude_skin: bool = True,
    min_y_frac: float = 0.0,
    exposure_gain: float = 1.0,
) -> Dict[str, Any]:
    """Deterministic 2-cluster CIELAB k-means dominant garment color extraction."""
    y_min = float(anny_verts[:, 1].min())
    y_max = float(anny_verts[:, 1].max())
    h = max(y_max - y_min, 1e-6)
    yf = (anny_verts[:, 1] - y_min) / h

    idx_chunks = [np.asarray(regions.get(rn, []), dtype=np.int64) for rn in region_names]
    all_idx = np.concatenate([c for c in idx_chunks if len(c) > 0]) if idx_chunks else np.zeros(0, dtype=np.int64)
    if len(all_idx) == 0:
        return {"rgb": list(fallback_rgb), "hex": rgb_to_hex(fallback_rgb), "sample_count": 0, "used_fallback": True}

    sel = anny_valid[all_idx] & (yf[all_idx] >= min_y_frac)
    vis_idx = all_idx[sel]
    if len(vis_idx) < 8:
        return {"rgb": list(fallback_rgb), "hex": rgb_to_hex(fallback_rgb), "sample_count": int(len(vis_idx)), "used_fallback": True}

    px = anny_rgb255[vis_idx]
    if exclude_skin:
        # Use strict skin gate so warm beige/taupe fabric is NOT mistakenly rejected as skin!
        not_skin = ~_strict_face_skin_mask(px)
        if int(np.sum(not_skin)) >= max(10, int(0.20 * len(px))):
            px = px[not_skin]

    lab = srgb_to_lab(np.clip(px / 255.0, 0.0, 1.0))
    # Trim extreme 10% dark shadow & 5% specular highlight outliers
    l_lo = float(np.percentile(lab[:, 0], 10.0))
    l_hi = float(np.percentile(lab[:, 0], 95.0))
    keep = (lab[:, 0] >= l_lo) & (lab[:, 0] <= l_hi)
    lab_trim = lab[keep] if int(np.sum(keep)) >= 6 else lab

    centers, labels = _kmeans_2cluster_lab(lab_trim)
    n0 = int(np.sum(labels == 0))
    n1 = int(np.sum(labels == 1))
    dom_idx = 0 if n0 >= n1 else 1
    dom_pts = lab_trim[labels == dom_idx]
    dom_lab = np.median(dom_pts, axis=0) if len(dom_pts) > 0 else centers[dom_idx]

    raw_srgb = np.clip(lab_to_srgb(dom_lab), 0.0, 1.0)
    raw_out = [int(round(float(c) * 255.0)) for c in raw_srgb]

    # Apply the same unified exposure gain (keeps jet black near charcoal, lifts backlit heather taupe naturally)
    lifted_rgb = _apply_linear_exposure_gain(raw_out, exposure_gain)
    render_lab = srgb_to_lab(np.array(lifted_rgb, dtype=np.float64) / 255.0)
    # Floor ultra-dark fabrics slightly (L* >= 14.5) so jet-black garments still show
    # woven fabric micro-detail, folds, and silhouette modeling under studio lighting
    if render_lab[0] < 14.5:
        render_lab[0] = 14.5 + 0.20 * render_lab[0]
    dom_srgb = np.clip(lab_to_srgb(render_lab), 0.0, 1.0)
    rgb_out = [int(round(float(c) * 255.0)) for c in dom_srgb]

    return {
        "rgb": rgb_out,
        "hex": rgb_to_hex(rgb_out),
        "raw_sampled_rgb": raw_out,
        "raw_sampled_hex": rgb_to_hex(raw_out),
        "lab": [round(float(x), 2) for x in render_lab],
        "sample_count": int(len(px)),
        "cluster_sizes": [n0, n1],
        "used_fallback": False,
    }


def compute_anatomical_skin_vertex_colors(
    anny_verts: np.ndarray,
    anny_faces: np.ndarray,
    base_skin_rgb255: Sequence[float],
    regions: Dict[str, List[int]],
) -> np.ndarray:
    """Build per-vertex [V, 3] float32 sRGB skin colors with anatomical AO & tonal warmth.

    - Never flat uniform mannequin color: computes geometric concavity AO +
      anatomical crease shading (under chin, axilla, inner elbows, knees, clavicles)
      with subtle warm subsurface shift in shadowed crevices.
    - Head (`head_face`, `head_scalp`, `eyes_mouth_interior`): clean sculptural
      matte skin tone derived strictly from calibrated skin/neck samples (NO facial projection).
    """
    v = np.asarray(anny_verts, dtype=np.float64)
    f = np.asarray(anny_faces, dtype=np.int64)
    n_verts = len(v)
    base_srgb = np.clip(np.asarray(base_skin_rgb255, dtype=np.float64).ravel()[:3] / 255.0, 0.0, 1.0)
    base_lab = srgb_to_lab(base_srgb)

    # 1. Deterministic geometric mean-curvature / concavity proxy for local AO
    normals = _compute_vertex_normals(v, f).astype(np.float64)
    nb_sum = np.zeros_like(v)
    nb_cnt = np.zeros(n_verts, dtype=np.float64)
    for i0, i1 in ((0, 1), (1, 2), (2, 0)):
        np.add.at(nb_sum, f[:, i0], v[f[:, i1]])
        np.add.at(nb_cnt, f[:, i0], 1.0)
        np.add.at(nb_sum, f[:, i1], v[f[:, i0]])
        np.add.at(nb_cnt, f[:, i1], 1.0)
    nb_avg = nb_sum / np.maximum(nb_cnt[:, None], 1.0)
    # Laplacian vector points inward on convex parts and outward on concave creases
    lap = nb_avg - v
    concavity = np.sum(lap * normals, axis=1)  # >0 in concave creases (neck, axilla, fingers)
    # Smooth concavity 2 passes so AO is soft and organic
    for _ in range(2):
        c_sum = np.zeros(n_verts, dtype=np.float64)
        for i0, i1 in ((0, 1), (1, 2), (2, 0)):
            np.add.at(c_sum, f[:, i0], concavity[f[:, i1]])
            np.add.at(c_sum, f[:, i1], concavity[f[:, i0]])
        concavity = 0.5 * concavity + 0.5 * (c_sum / np.maximum(nb_cnt, 1.0))

    # Normalize concavity to [0, 1] crease darkening factor
    c_scale = max(float(np.percentile(np.abs(concavity), 92)), 1e-4)
    crease_occ = np.clip(concavity / (c_scale * 2.2), 0.0, 1.0)

    # 2. Anatomical landmarks for soft macro-AO (under chin, underarms, knees)
    y_min = float(v[:, 1].min())
    y_max = float(v[:, 1].max())
    h = max(y_max - y_min, 1e-6)
    yf = (v[:, 1] - y_min) / h

    # Downward-facing normal AO (soft shadow under chin, jaw, brow, ribcage, knees)
    down_ao = np.clip(-normals[:, 1], 0.0, 1.0)

    # Build per-vertex Lab offsets
    v_lab = np.broadcast_to(base_lab[None, :], (n_verts, 3)).copy()

    # Macro-AO luminance darkening & subtle warm subsurface red/yellow shift in shadows
    macro_dark = 4.2 * crease_occ + 2.8 * down_ao
    v_lab[:, 0] -= macro_dark
    v_lab[:, 1] += 0.30 * macro_dark  # subtle warm capillary/SSS richness in crevices
    v_lab[:, 2] += 0.12 * macro_dark

    # Subtle anatomical regional modulation
    neck_idx = np.asarray(regions.get("neck", []), dtype=np.int64)
    if len(neck_idx) > 0:
        # Soft chin shadow on upper neck
        neck_top = float(yf[neck_idx].max())
        chin_prox = np.exp(-(((neck_top - yf[neck_idx]) / 0.025) ** 2))
        v_lab[neck_idx, 0] -= 3.2 * chin_prox
        v_lab[neck_idx, 1] += 1.0 * chin_prox

    fore_idx = np.asarray(regions.get("forearms_hands", []), dtype=np.int64)
    if len(fore_idx) > 0:
        # Forearms & hands naturally slightly sun-warmed on dorsal/upward surfaces
        sun_up = np.clip(normals[fore_idx, 1] * 0.5 + 0.5, 0.0, 1.0)
        v_lab[fore_idx, 0] -= 1.2 * sun_up
        v_lab[fore_idx, 1] += 1.4 * sun_up
        v_lab[fore_idx, 2] += 1.6 * sun_up

    upper_arm_idx = np.asarray(regions.get("arms_upper", []), dtype=np.int64)
    if len(upper_arm_idx) > 0:
        # Underarm/axilla occlusion where inward/downward normal meets torso
        axilla = np.clip(-normals[upper_arm_idx, 1], 0.0, 1.0) * np.exp(-(((yf[upper_arm_idx] - 0.74) / 0.05) ** 2))
        v_lab[upper_arm_idx, 0] -= 3.8 * axilla

    calves_idx = np.asarray(regions.get("calves_feet", []), dtype=np.int64)
    if len(calves_idx) > 0:
        # Slight warmth near feet/ankles
        ankle_prox = np.clip((0.10 - yf[calves_idx]) / 0.10, 0.0, 1.0)
        v_lab[calves_idx, 1] += 1.1 * ankle_prox

    # 3. Sculptural Head Policy (NO facial projection — calm matte skin tone from neck/skin)
    # Suppress strong concavity darkening on smoothed face/eyes/mouth so eye sockets don't look hollow/creepy!
    head_face_idx = np.asarray(regions.get("head_face", []), dtype=np.int64)
    head_scalp_idx = np.asarray(regions.get("head_scalp", []), dtype=np.int64)
    interior_idx = np.asarray(regions.get("eyes_mouth_interior", []), dtype=np.int64)

    if len(head_face_idx) > 0:
        # Smooth, gentle downward jaw-shadow only (eliminate dark eye-socket & mouth concavity creases)
        face_down = np.clip(-normals[head_face_idx, 1], 0.0, 1.0)
        v_lab[head_face_idx, 0] = base_lab[0] - 2.2 * face_down + 0.6
        v_lab[head_face_idx, 1] = base_lab[1] + 0.5 * face_down
        v_lab[head_face_idx, 2] = base_lab[2] + 0.3 * face_down

    if len(head_scalp_idx) > 0:
        # Slightly softer, calm matte tone on sculptural crown
        scalp_down = np.clip(-normals[head_scalp_idx, 1], 0.0, 1.0)
        v_lab[head_scalp_idx, 0] = base_lab[0] - 1.8 * scalp_down - 0.5
        v_lab[head_scalp_idx, 1] = base_lab[1] * 0.94
        v_lab[head_scalp_idx, 2] = base_lab[2] * 0.96

    if len(interior_idx) > 0:
        v_lab[interior_idx] = base_lab

    v_lab[:, 0] = np.clip(v_lab[:, 0], 18.0, 94.0)
    v_srgb = np.clip(lab_to_srgb(v_lab), 0.0, 1.0).astype(np.float32)
    return v_srgb


# ---------------------------------------------------------------------------
# High-level orchestrator: extract_photo_appearance -> appearance.json
# ---------------------------------------------------------------------------

def extract_photo_appearance(
    photo_path: Optional[Path],
    anny_verts: np.ndarray,
    anny_faces: np.ndarray,
    mhr_verts: Optional[np.ndarray] = None,
    mhr_faces: Optional[np.ndarray] = None,
    mhr_meta: Optional[Dict[str, Any]] = None,
    regions_path: Optional[Path] = None,
    out_json: Optional[Path] = None,
) -> Dict[str, Any]:
    """Extract photo-derived skin & garment appearance and per-vertex skin shading.

    Returns a dict containing:
      - `appearance`: JSON-serializable summary (`skin_rgb`, `tee_rgb`, `pants_rgb`,
        `jacket_rgb`, hex values, projection mode, sample counts, diagnostics)
      - `body_vertex_colors`: `[V, 3]` float32 sRGB per-vertex colors for Anny
      - `projection_debug`: projected `(u, v, visible)` for visual overlay QA
    """
    regions_data = load_anny_regions(regions_path)
    regions = regions_data["regions"]
    av = np.asarray(anny_verts, dtype=np.float32)
    af = np.asarray(anny_faces, dtype=np.int32)

    if photo_path is None or not Path(photo_path).exists():
        body_vc = compute_anatomical_skin_vertex_colors(av, af, FALLBACK_SKIN_RGB, regions)
        appearance = {
            "schema_version": "appearance_v1",
            "source_photo": None,
            "projection_mode": "fallback_no_photo",
            "skin_rgb": list(FALLBACK_SKIN_RGB),
            "skin_hex": rgb_to_hex(FALLBACK_SKIN_RGB),
            "tee_rgb": list(FALLBACK_TEE_RGB),
            "tee_hex": rgb_to_hex(FALLBACK_TEE_RGB),
            "pants_rgb": list(FALLBACK_PANTS_RGB),
            "pants_hex": rgb_to_hex(FALLBACK_PANTS_RGB),
            "jacket_rgb": list(FALLBACK_JACKET_RGB),
            "jacket_hex": rgb_to_hex(FALLBACK_JACKET_RGB),
            "head_policy": "sculptural_matte_skin_no_face_projection",
            "diagnostics": {"used_fallback": True},
        }
        if out_json is not None:
            out_json = Path(out_json)
            out_json.parent.mkdir(parents=True, exist_ok=True)
            out_json.write_text(json.dumps(appearance, indent=2), encoding="utf-8")
        return {"appearance": appearance, "body_vertex_colors": body_vc, "projection_debug": None}

    img = ImageOps.exif_transpose(Image.open(photo_path)).convert("RGB")
    img_rgb = np.asarray(img, dtype=np.uint8)

    if mhr_verts is not None and mhr_faces is not None and len(mhr_verts) > 0:
        proj = project_mesh_to_photo(mhr_verts, mhr_faces, img_rgb, mhr_meta=mhr_meta)
        anny_rgb255, anny_valid = transfer_mhr_to_anny_samples(
            av, af, mhr_verts, mhr_faces, proj["rgb255"], proj["visible"], normal_dot_min=0.3
        )
        # Verify MHR->Anny transfer populated both torso and head/skin regions;
        # for legacy cached meshes lacking SAM 3D camera metadata (where MHR & Anny may have
        # different global yaw/abduction), fall back to direct Anny weak-perspective projection.
        torso_hits = int(anny_valid[np.asarray(regions.get("torso_upper", []), dtype=np.int64)].sum())
        head_hits = int(anny_valid[np.asarray(regions.get("head_face", []), dtype=np.int64)].sum())
        if int(anny_valid.sum()) < 2000 or torso_hits < 120 or head_hits < 120:
            proj_direct = project_mesh_to_photo(av, af, img_rgb, mhr_meta=None)
            anny_rgb255 = proj_direct["rgb255"]
            anny_valid = proj_direct["visible"]
            proj = proj_direct
    else:
        proj = project_mesh_to_photo(av, af, img_rgb, mhr_meta=None)
        anny_rgb255 = proj["rgb255"]
        anny_valid = proj["visible"]

    skin_raw_pass = estimate_skin_tone(anny_rgb255, anny_valid, regions, exposure_gain=1.0)
    raw_skin_lab = np.asarray(skin_raw_pass.get("raw_skin_lab", skin_raw_pass["skin_lab"]), dtype=np.float64)
    exposure_gain = _compute_backlit_exposure_gain(img_rgb, raw_skin_lab) if not skin_raw_pass["used_fallback"] else 1.0

    skin_info = estimate_skin_tone(anny_rgb255, anny_valid, regions, exposure_gain=exposure_gain)
    tee_info = estimate_garment_color(
        anny_rgb255, anny_valid, av, regions,
        region_names=("torso_upper",),
        fallback_rgb=FALLBACK_TEE_RGB,
        exclude_skin=True,
        min_y_frac=0.58,
        exposure_gain=exposure_gain,
    )
    pants_info = estimate_garment_color(
        anny_rgb255, anny_valid, av, regions,
        region_names=("thighs", "calves_feet"),
        fallback_rgb=FALLBACK_PANTS_RGB,
        exclude_skin=True,
        min_y_frac=0.12,  # exclude shoes/flip-flops/floor at bottom 12%H
        exposure_gain=exposure_gain,
    )

    # Harmonized outerwear jacket tone (slightly deeper/richer earthy complement to tee/pants)
    tee_lab = srgb_to_lab(np.array(tee_info["rgb"], dtype=np.float64) / 255.0)
    jkt_lab = np.array([
        float(np.clip(tee_lab[0] * 0.68 + 10.0, 22.0, 48.0)),
        float(np.clip(tee_lab[1] * 0.7 + 2.0, -8.0, 12.0)),
        float(np.clip(tee_lab[2] * 0.7 + 4.0, -10.0, 16.0)),
    ])
    jacket_rgb = [int(round(float(c) * 255.0)) for c in np.clip(lab_to_srgb(jkt_lab), 0.0, 1.0)]

    body_vc = compute_anatomical_skin_vertex_colors(av, af, skin_info["skin_rgb"], regions)

    appearance = {
        "schema_version": "appearance_v1",
        "source_photo": str(Path(photo_path).name),
        "photo_hw": [int(img_rgb.shape[0]), int(img_rgb.shape[1])],
        "projection_mode": proj["mode"],
        "skin_rgb": skin_info["skin_rgb"],
        "skin_hex": skin_info["skin_hex"],
        "raw_sampled_skin_rgb": skin_info.get("raw_sampled_skin_rgb", skin_info["skin_rgb"]),
        "tee_rgb": tee_info["rgb"],
        "tee_hex": tee_info["hex"],
        "raw_sampled_tee_rgb": tee_info.get("raw_sampled_rgb", tee_info["rgb"]),
        "pants_rgb": pants_info["rgb"],
        "pants_hex": pants_info["hex"],
        "raw_sampled_pants_rgb": pants_info.get("raw_sampled_rgb", pants_info["rgb"]),
        "jacket_rgb": jacket_rgb,
        "jacket_hex": rgb_to_hex(jacket_rgb),
        "head_policy": "sculptural_matte_skin_no_face_projection",
        "exposure_gain": round(float(exposure_gain), 3),
        "diagnostics": {
            "projected_visible_verts": int(proj["visible_count"]),
            "anny_valid_verts": int(anny_valid.sum()),
            "skin": skin_info,
            "tee": tee_info,
            "pants": pants_info,
        },
    }

    if out_json is not None:
        out_json = Path(out_json)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(appearance, indent=2), encoding="utf-8")

    return {
        "appearance": appearance,
        "body_vertex_colors": body_vc,
        "projection_debug": proj,
    }


def load_or_build_appearance(
    anny_verts: np.ndarray,
    anny_faces: np.ndarray,
    appearance_json: Optional[Path] = None,
    photo_path: Optional[Path] = None,
    mhr_npz: Optional[Path] = None,
    regions_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Load cached `appearance.json` (and rebuild per-vertex skin shading) or extract from photo."""
    regions_data = load_anny_regions(regions_path)
    regions = regions_data["regions"]

    if appearance_json is not None and Path(appearance_json).exists() and photo_path is None:
        app = json.loads(Path(appearance_json).read_text(encoding="utf-8"))
        body_vc = compute_anatomical_skin_vertex_colors(
            anny_verts, anny_faces, app.get("skin_rgb", FALLBACK_SKIN_RGB), regions
        )
        return {"appearance": app, "body_vertex_colors": body_vc, "projection_debug": None}

    mhr_verts: Optional[np.ndarray] = None
    mhr_faces: Optional[np.ndarray] = None
    mhr_meta: Optional[Dict[str, Any]] = None
    if mhr_npz is not None and Path(mhr_npz).exists():
        data = np.load(mhr_npz, allow_pickle=True)
        if "vertices" in data and "faces" in data:
            mhr_verts = np.asarray(data["vertices"], dtype=np.float32)
            mhr_faces = np.asarray(data["faces"], dtype=np.int32)
            mhr_meta = {
                "raw_vertices": data["raw_vertices"] if "raw_vertices" in data else None,
                "camera_params": data["camera_params"] if "camera_params" in data else None,
                "focal_length": data["focal_length"] if "focal_length" in data else None,
                "image_hw": data["image_hw"] if "image_hw" in data else None,
            }

    return extract_photo_appearance(
        photo_path=photo_path,
        anny_verts=anny_verts,
        anny_faces=anny_faces,
        mhr_verts=mhr_verts,
        mhr_faces=mhr_faces,
        mhr_meta=mhr_meta,
        regions_path=regions_path,
        out_json=appearance_json,
    )
