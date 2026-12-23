#!/usr/bin/env python3
"""Evaluate footwear try-on fidelity and ghost silhouette/halo on a rendered PNG.

Uses Python stdlib + PIL + numpy only.
No top-down product photo assumption: samples dominant boot color statistics
directly from the 3/4-angle reference boots photo and compares against the
render's bottom-35% footwear region.

Usage:
    python runpod/eval_footwear_render.py <render.png> [output.json] [--ref <path_or_url>]

Always exits 0 and prints the evaluation JSON to stdout (and writes output.json if given).
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import sys
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageFilter

DEFAULT_REF_BOOTS_URL = (
    "https://tmcfiscdluwwpkcaeyky.supabase.co/storage/v1/object/public/"
    "approach2-artifacts/test-inputs/j-boots-1220.jpg"
)
DEFAULT_REF_CACHE_PATH = "/tmp/eval_ref_boots_j1220.jpg"

# Evaluation thresholds
TAN_RATIO_MIN = 0.18            # >= 18% of footwear-region foreground pixels match wheat palette
MIN_TOTAL_WHEAT_PX = 400        # minimum total wheat pixels in bottom 35% to reject specks
PER_FOOT_MIN_WHEAT_PX = 150     # both horizontal halves must exceed 150 wheat pixels (> 150)
MIN_SHAFT_PX = 14               # 6-inch boot vertical extent on 768x1024 render
FLOOR_CONTACT_BOTTOM_PCT = 0.02 # wheat pixels within bottom 2% of image height
MAX_GHOST_RATIO = 0.06          # ghost halo pixels / 6px ring pixels must be < 0.06


def _load_reference_image(
    ref_path_or_url: str,
    cache_path: str = DEFAULT_REF_CACHE_PATH,
) -> Image.Image:
    if os.path.isfile(ref_path_or_url):
        return Image.open(ref_path_or_url).convert("RGB")
    if os.path.isfile(cache_path) and os.path.getsize(cache_path) > 0:
        return Image.open(cache_path).convert("RGB")
    req = urllib.request.Request(ref_path_or_url, headers={"User-Agent": "eval-footwear/2.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = resp.read()
    tmp_path = cache_path + ".tmp"
    with open(tmp_path, "wb") as f:
        f.write(data)
    os.replace(tmp_path, cache_path)
    return Image.open(cache_path).convert("RGB")


def _rgb_to_hsv_deg(rgb: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute HSV (hue in [0,360), sat in [0,1], val in [0,1]) for (..., 3) uint8/float RGB."""
    f = rgb.astype(np.float32) / 255.0
    r, g, b = f[..., 0], f[..., 1], f[..., 2]
    cmax = np.maximum(np.maximum(r, g), b)
    cmin = np.minimum(np.minimum(r, g), b)
    delta = cmax - cmin

    hue = np.zeros_like(cmax, dtype=np.float32)
    nz = delta > 1e-6

    mask_r = nz & (cmax == r)
    mask_g = nz & (cmax == g) & (~mask_r)
    mask_b = nz & (~mask_r) & (~mask_g)

    hue[mask_r] = 60.0 * (((g[mask_r] - b[mask_r]) / delta[mask_r]) % 6.0)
    hue[mask_g] = 60.0 * (((b[mask_g] - r[mask_g]) / delta[mask_g]) + 2.0)
    hue[mask_b] = 60.0 * (((r[mask_b] - g[mask_b]) / delta[mask_b]) + 4.0)

    sat = np.where(cmax > 1e-6, delta / np.maximum(cmax, 1e-6), 0.0).astype(np.float32)
    val = cmax.astype(np.float32)
    return hue % 360.0, sat, val


def _circular_hue_diff_deg(h1: np.ndarray, h2_scalar: float) -> np.ndarray:
    d = np.abs(h1 - h2_scalar) % 360.0
    return np.minimum(d, 360.0 - d)


def _estimate_bg_rgb_from_corners(rgb: np.ndarray, patch: int = 20) -> np.ndarray:
    """Estimate studio background RGB color from the 4 corner patches."""
    h, w, _ = rgb.shape
    p = max(4, min(patch, h // 10, w // 10))
    corners = np.concatenate(
        [
            rgb[:p, :p].reshape(-1, 3),
            rgb[:p, -p:].reshape(-1, 3),
            rgb[-p:, :p].reshape(-1, 3),
            rgb[-p:, -p:].reshape(-1, 3),
        ],
        axis=0,
    )
    return np.median(corners.astype(np.float32), axis=0)


def _dilate(mask: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0:
        return mask.copy()
    im = Image.fromarray((mask.astype(np.uint8) * 255))
    for _ in range(radius):
        im = im.filter(ImageFilter.MaxFilter(3))
    return np.asarray(im) > 127


def _erode(mask: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0:
        return mask.copy()
    im = Image.fromarray((mask.astype(np.uint8) * 255))
    for _ in range(radius):
        im = im.filter(ImageFilter.MinFilter(3))
    return np.asarray(im) > 127


def sample_reference_boots(ref_img: Image.Image) -> Dict[str, Any]:
    """Sample dominant boot color distribution from a 3/4-angle reference boots photo.

    No top-down geometry assumption: works purely off foreground hue/sat/val/RGB statistics
    after excluding the uniform studio background and dark collar/sole accents.
    """
    arr = np.asarray(ref_img.convert("RGB"), dtype=np.uint8)
    bg_rgb = _estimate_bg_rgb_from_corners(arr, patch=20)
    diff_bg = np.linalg.norm(arr.astype(np.float32) - bg_rgb, axis=-1)
    non_bg = diff_bg > 20.0

    hue, sat, val = _rgb_to_hsv_deg(arr)
    r = arr[..., 0].astype(np.int32)
    g = arr[..., 1].astype(np.int32)
    b = arr[..., 2].astype(np.int32)

    # Isolate dominant warm wheat/tan leather (exclude padded dark collar & very bright glints)
    warm_boot = non_bg & (sat > 0.25) & (val > 0.28) & (r > b + 30) & (g > b + 10)
    sample_mask = warm_boot if int(np.sum(warm_boot)) >= 500 else non_bg

    sample_rgb = arr[sample_mask]
    if len(sample_rgb) == 0:
        return {
            "sampled_pixels": 0,
            "non_bg_pixels": 0,
            "ref_wheat_fraction_of_non_bg": 0.0,
            "median_hue_deg": 27.4,
            "hue_p5_p95_deg": [17.5, 35.5],
            "hue_tol_deg": 16.0,
            "sat_p5_p50_p95": [0.48, 0.66, 0.81],
            "val_p5_p50_p95": [0.43, 0.62, 0.81],
            "sat_min": 0.34,
            "val_min": 0.40,
            "median_rgb": [159.0, 101.0, 55.0],
            "r_range": [110, 235],
            "g_range": [60, 200],
            "b_range": [15, 140],
            "min_r_minus_b": 35,
            "min_g_minus_b": 15,
        }

    sh = hue[sample_mask]
    ss = sat[sample_mask]
    sv = val[sample_mask]

    med_hue = float(np.median(sh))
    p5_h, p95_h = [float(v) for v in np.percentile(sh, [5, 95])]
    p5_s, p50_s, p95_s = [float(v) for v in np.percentile(ss, [5, 50, 95])]
    p5_v, p50_v, p95_v = [float(v) for v in np.percentile(sv, [5, 50, 95])]

    p5_r, p50_r, p95_r = [float(v) for v in np.percentile(sample_rgb[:, 0], [5, 50, 95])]
    p5_g, p50_g, p95_g = [float(v) for v in np.percentile(sample_rgb[:, 1], [5, 50, 95])]
    p5_b, p50_b, p95_b = [float(v) for v in np.percentile(sample_rgb[:, 2], [5, 50, 95])]

    # Tune tolerances to sampled wheat leather distribution:
    # Wide enough for studio lighting shifts in try-on renders, strict enough to reject
    # dark/desaturated grey-brown shoes (which have sat ~0.31, val ~0.33, R ~85).
    hue_tol = float(max(15.0, min(20.0, (p95_h - p5_h) * 0.90)))
    sat_min = float(max(0.32, min(0.40, p5_s - 0.13)))
    val_min = float(max(0.40, min(0.46, p5_v - 0.03)))

    r_lo = int(max(105, min(125, round(p5_r))))
    r_hi = int(min(245, max(220, round(p95_r + 25))))
    g_lo = int(max(60, min(85, round(p5_g))))
    g_hi = int(min(210, max(185, round(p95_g + 25))))
    b_lo = int(max(10, min(40, round(p5_b - 10))))
    b_hi = int(min(150, max(125, round(p95_b + 35))))

    non_bg_count = int(np.sum(non_bg))
    return {
        "sampled_pixels": int(len(sample_rgb)),
        "non_bg_pixels": non_bg_count,
        "ref_wheat_fraction_of_non_bg": round(float(len(sample_rgb) / max(1, non_bg_count)), 4),
        "median_hue_deg": round(med_hue, 2),
        "hue_p5_p95_deg": [round(p5_h, 2), round(p95_h, 2)],
        "hue_tol_deg": round(hue_tol, 2),
        "sat_p5_p50_p95": [round(p5_s, 3), round(p50_s, 3), round(p95_s, 3)],
        "val_p5_p50_p95": [round(p5_v, 3), round(p50_v, 3), round(p95_v, 3)],
        "sat_min": round(sat_min, 3),
        "val_min": round(val_min, 3),
        "median_rgb": [round(p50_r, 1), round(p50_g, 1), round(p50_b, 1)],
        "r_range": [r_lo, r_hi],
        "g_range": [g_lo, g_hi],
        "b_range": [b_lo, b_hi],
        "min_r_minus_b": 35,
        "min_g_minus_b": 15,
    }


def classify_wheat_pixels(rgb: np.ndarray, calib: Dict[str, Any]) -> np.ndarray:
    """Return boolean mask of wheat/tan boot pixels matching reference boot statistics."""
    r = rgb[..., 0].astype(np.int32)
    g = rgb[..., 1].astype(np.int32)
    b = rgb[..., 2].astype(np.int32)
    r_lo, r_hi = calib["r_range"]
    g_lo, g_hi = calib["g_range"]
    b_lo, b_hi = calib["b_range"]

    cand = (
        (r >= r_lo)
        & (r <= r_hi)
        & (g >= g_lo)
        & (g <= g_hi)
        & (b >= b_lo)
        & (b <= b_hi)
        & (r > b + int(calib["min_r_minus_b"]))
        & (g > b + int(calib["min_g_minus_b"]))
    )
    if not np.any(cand):
        return cand

    hue, sat, val = _rgb_to_hsv_deg(rgb[cand])
    hue_ok = _circular_hue_diff_deg(hue, float(calib["median_hue_deg"])) <= float(calib["hue_tol_deg"])
    sv_ok = (sat >= float(calib["sat_min"])) & (val >= float(calib["val_min"]))

    refined = np.zeros_like(cand, dtype=bool)
    refined[cand] = hue_ok & sv_ok
    return refined


def largest_connected_component_bounds(
    mask: np.ndarray,
) -> Tuple[int, Optional[Tuple[int, int, int, int]]]:
    """8-connected component BFS in pure stdlib+numpy. Returns (area, (y_min, y_max, x_min, x_max))."""
    h, w = mask.shape
    ys, xs = np.where(mask)
    if len(ys) == 0:
        return 0, None

    best_area = 0
    best_bounds: Optional[Tuple[int, int, int, int]] = None
    mask_list = mask.tolist()
    vis_list = [[False] * w for _ in range(h)]
    neighbors = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))

    for sy, sx in zip(ys.tolist(), xs.tolist()):
        if vis_list[sy][sx]:
            continue
        q = collections.deque([(sy, sx)])
        vis_list[sy][sx] = True
        area = 0
        ymin = ymax = sy
        xmin = xmax = sx
        while q:
            cy, cx = q.popleft()
            area += 1
            if cy < ymin:
                ymin = cy
            if cy > ymax:
                ymax = cy
            if cx < xmin:
                xmin = cx
            if cx > xmax:
                xmax = cx
            for dy, dx in neighbors:
                ny, nx = cy + dy, cx + dx
                if 0 <= ny < h and 0 <= nx < w and mask_list[ny][nx] and not vis_list[ny][nx]:
                    vis_list[ny][nx] = True
                    q.append((ny, nx))
        if area > best_area:
            best_area = area
            best_bounds = (ymin, ymax, xmin, xmax)

    return best_area, best_bounds


def compute_ghost_silhouette(full_rgb: np.ndarray) -> Dict[str, Any]:
    """Detect visible ghost silhouette / halo around the person mask.

    1. Estimate background RGB from the 4 corner patches.
    2. Build high-confidence person interior mask (pixels strongly differing from bg
       by L2 > 70, OR moderate diff L2 > 38 with clear chroma above bg so bright warm skin
       is preserved while neutral-gray halo bands are excluded).
    3. Build a 6px-wide band just outside the person mask (offset by 1px to avoid
       penalizing standard 1px anti-aliasing along clean cutout edges).
    4. Ghost pixels = ring pixels that are NEITHER close to bg (L2 <= 15) NOR part of
       the high-confidence person interior.
    5. ghost_ratio = ghost_pixels / ring_pixels; require < 0.06.
    """
    arr = full_rgb.astype(np.float32)
    bg_rgb = _estimate_bg_rgb_from_corners(full_rgb, patch=20)
    bg_chroma = float(np.max(bg_rgb) - np.min(bg_rgb))

    diff_l2 = np.linalg.norm(arr - bg_rgb, axis=-1)
    chroma = np.max(arr, axis=-1) - np.min(arr, axis=-1)

    raw_person = (diff_l2 > 70.0) | ((diff_l2 > 38.0) & (chroma > bg_chroma + 18.0))
    # Open 1px (drop isolated noise) then close 2px (fill tiny highlight pinholes inside person)
    person_mask = _dilate(_erode(raw_person, 1), 1)
    person_mask = _erode(_dilate(person_mask, 2), 2)

    # 6px-wide ring just outside person mask (skip 1px immediate AA fringe)
    inner_ring_excl = _dilate(person_mask, 1)
    outer_ring_incl = _dilate(person_mask, 7)
    ring_mask = outer_ring_incl & (~inner_ring_excl)

    ring_px = int(np.sum(ring_mask))
    if ring_px == 0:
        return {
            "ghost_ratio": 0.0,
            "ghost_ok": True,
            "ghost_px": 0,
            "ring_px": 0,
            "person_px": int(np.sum(person_mask)),
            "bg_rgb": [round(float(v), 1) for v in bg_rgb],
        }

    # Ghost = ring pixel neither close to bg (L2 <= 15) nor high-confidence person interior
    ghost_mask = ring_mask & (diff_l2 > 15.0) & (~raw_person)
    ghost_px = int(np.sum(ghost_mask))
    ghost_ratio = float(ghost_px / ring_px)

    return {
        "ghost_ratio": round(ghost_ratio, 6),
        "ghost_ok": bool(ghost_ratio < MAX_GHOST_RATIO),
        "ghost_px": ghost_px,
        "ring_px": ring_px,
        "person_px": int(np.sum(person_mask)),
        "bg_rgb": [round(float(v), 1) for v in bg_rgb],
    }


def evaluate_render(
    render_path: str,
    ref_path_or_url: str = DEFAULT_REF_BOOTS_URL,
) -> Dict[str, Any]:
    ref_img = _load_reference_image(ref_path_or_url)
    calib = sample_reference_boots(ref_img)
    print(
        f"[eval_footwear] ref boots ({calib['sampled_pixels']} px): "
        f"med_hue={calib['median_hue_deg']}deg (tol=+/-{calib['hue_tol_deg']}), "
        f"sat_min={calib['sat_min']}, val_min={calib['val_min']}, "
        f"med_rgb={calib['median_rgb']}, R={calib['r_range']}, G={calib['g_range']}, B={calib['b_range']}",
        file=sys.stderr,
    )

    render_img = Image.open(render_path).convert("RGB")
    full_rgb = np.asarray(render_img, dtype=np.uint8)
    h, w, _ = full_rgb.shape

    bg_rgb = _estimate_bg_rgb_from_corners(full_rgb, patch=20)
    full_diff_l2 = np.linalg.norm(full_rgb.astype(np.float32) - bg_rgb, axis=-1)

    # 1. Crop bottom 35% of frame
    crop_y0 = int(round(h * 0.65))
    bot_rgb = full_rgb[crop_y0:, :]
    bot_diff_l2 = full_diff_l2[crop_y0:, :]
    bh, bw, _ = bot_rgb.shape

    wheat_bot = classify_wheat_pixels(bot_rgb, calib)
    wheat_count = int(np.sum(wheat_bot))

    # Foreground mask in bottom 35% and in lower footwear band (bottom 18% of frame)
    fg_bot35 = bot_diff_l2 > 35.0
    foot_band_crop_y0 = max(0, int(round(h * 0.82)) - crop_y0)
    foot_region_mask = np.zeros((bh, bw), dtype=bool)
    foot_region_mask[foot_band_crop_y0:, :] = fg_bot35[foot_band_crop_y0:, :]
    # Include any detected wheat pixels above the 18% line (e.g. tall boot shafts)
    region_mask = foot_region_mask | wheat_bot
    if not np.any(region_mask):
        region_mask = fg_bot35

    region_px = int(np.sum(region_mask))
    tan_ratio = float(wheat_count / region_px) if region_px > 0 else 0.0
    tan_ratio_crop = float(wheat_count / max(1, bh * bw))
    tan_ratio_fg35 = float(wheat_count / max(1, int(np.sum(fg_bot35))))

    boot_color_match = bool(tan_ratio >= TAN_RATIO_MIN and wheat_count >= MIN_TOTAL_WHEAT_PX)

    # Per-foot presence: split footwear region horizontally using foreground foot bbox midpoint
    # (so single-foot wheat cannot split itself in half and falsely pass both sides)
    rys, rxs = np.where(region_mask)
    if len(rxs) > 0:
        rx0, rx1 = int(rxs.min()), int(rxs.max())
        ry0, ry1 = int(rys.min()), int(rys.max())
    else:
        rx0, rx1, ry0, ry1 = 0, bw - 1, 0, bh - 1
    mid_x = (rx0 + rx1) // 2
    left_wheat_px = int(np.sum(wheat_bot[:, : mid_x + 1]))
    right_wheat_px = int(np.sum(wheat_bot[:, mid_x + 1 :]))
    per_foot_ok = bool(left_wheat_px > PER_FOOT_MIN_WHEAT_PX and right_wheat_px > PER_FOOT_MIN_WHEAT_PX)

    # 2. Shaft height: vertical extent (px) of largest connected wheat blob
    largest_area, bounds = largest_connected_component_bounds(wheat_bot)
    if bounds is not None:
        by0, by1, _bx0, _bx1 = bounds
        shaft_px = int(by1 - by0 + 1)
    else:
        shaft_px = 0
    shaft_ok = bool(shaft_px >= MIN_SHAFT_PX)

    # 3. Floor contact: wheat pixels within bottom 2% of image
    contact_y_full = int(round(h * (1.0 - FLOOR_CONTACT_BOTTOM_PCT)))
    contact_y_crop = max(0, contact_y_full - crop_y0)
    floor_contact = bool(np.any(wheat_bot[contact_y_crop:, :]))

    wheat_rows = np.where(np.any(wheat_bot, axis=1))[0]
    floor_y_wheat = int(crop_y0 + wheat_rows.max()) if len(wheat_rows) > 0 else None
    wheat_bottom_gap_pct = (
        round(float((h - 1 - floor_y_wheat) / h * 100.0), 2)
        if floor_y_wheat is not None
        else 100.0
    )

    fg_y_all = np.where(full_diff_l2 > 35.0)[0]
    fg_bottom_y = int(fg_y_all.max()) if len(fg_y_all) > 0 else None
    fg_bottom_gap_pct = (
        round(float((h - 1 - fg_bottom_y) / h * 100.0), 2)
        if fg_bottom_y is not None
        else 100.0
    )

    # Dark-boot anchoring diagnostics in bottom 15% foreground
    bot15_y0 = int(round(h * 0.85))
    bot15_rgb = full_rgb[bot15_y0:, :]
    bot15_fg = full_diff_l2[bot15_y0:, :] > 35.0
    if np.any(bot15_fg):
        fg_pix = bot15_rgb[bot15_fg]
        bot15_med_rgb = [round(float(v), 1) for v in np.median(fg_pix, axis=0)]
        luma = 0.299 * fg_pix[:, 0] + 0.587 * fg_pix[:, 1] + 0.114 * fg_pix[:, 2]
        dark_boot_ratio = round(float(np.mean(luma < 110.0)), 4)
    else:
        bot15_med_rgb = [0.0, 0.0, 0.0]
        dark_boot_ratio = 0.0

    # 4. Ghost silhouette check
    ghost_info = compute_ghost_silhouette(full_rgb)
    ghost_ratio = float(ghost_info["ghost_ratio"])
    ghost_ok = bool(ghost_info["ghost_ok"])

    # 5. Final flags, reasons, and 0..100 score
    boot_like = bool(boot_color_match and per_foot_ok and shaft_ok and floor_contact)
    overall_pass = bool(boot_like and ghost_ok)

    reasons: List[str] = []
    if not boot_color_match:
        reasons.append(
            f"boot color mismatch (tan_ratio={tan_ratio:.4f} < {TAN_RATIO_MIN:.2f} "
            f"or wheat_px={wheat_count} < {MIN_TOTAL_WHEAT_PX}; "
            f"bottom15_dark_ratio={dark_boot_ratio:.4f}, bottom15_median_rgb={bot15_med_rgb})"
        )
    if not per_foot_ok:
        reasons.append(
            f"per-foot wheat presence failed (left={left_wheat_px}px, right={right_wheat_px}px; "
            f"require both > {PER_FOOT_MIN_WHEAT_PX}px)"
        )
    if not shaft_ok:
        reasons.append(f"boot shaft too short (shaft_px={shaft_px} < {MIN_SHAFT_PX}px)")
    if not floor_contact:
        reasons.append(
            f"no wheat pixels within bottom 2% of image (floor_y_wheat={floor_y_wheat}, "
            f"wheat_bottom_gap_pct={wheat_bottom_gap_pct}%, fg_bottom_y={fg_bottom_y}, "
            f"fg_bottom_gap_pct={fg_bottom_gap_pct}%, img_h={h})"
        )
    if not ghost_ok:
        reasons.append(
            f"ghost silhouette/halo detected around body (ghost_ratio={ghost_ratio:.4f} >= {MAX_GHOST_RATIO:.2f}; "
            f"ghost_px={ghost_info['ghost_px']}/{ghost_info['ring_px']})"
        )
    if dark_boot_ratio >= 0.50 and not boot_color_match:
        reasons.append(
            "dark pixel dominance in footwear region (model likely anchoring on dark boots in body photo)"
        )

    # Continuous 0..100 score (75 pts footwear fidelity + 25 pts clean silhouette)
    s_color = 25.0 * min(1.0, tan_ratio / max(TAN_RATIO_MIN, 1e-6)) * min(1.0, wheat_count / max(MIN_TOTAL_WHEAT_PX, 1))
    s_feet = 10.0 * min(1.0, left_wheat_px / float(PER_FOOT_MIN_WHEAT_PX)) + 10.0 * min(
        1.0, right_wheat_px / float(PER_FOOT_MIN_WHEAT_PX)
    )
    s_shaft = 15.0 * min(1.0, shaft_px / 40.0)
    s_floor = 15.0 if floor_contact else 0.0
    if ghost_ok:
        s_ghost = 25.0
    else:
        # Smooth decay from 25 at 0.06 down to 0 at >= 0.30
        s_ghost = max(0.0, 25.0 * (1.0 - (ghost_ratio - MAX_GHOST_RATIO) / 0.24))
    score = round(min(100.0, max(0.0, s_color + s_feet + s_shaft + s_floor + s_ghost)), 2)

    return {
        "boot_color_match": boot_color_match,
        "tan_ratio": round(tan_ratio, 6),
        "per_foot_ok": per_foot_ok,
        "shaft_px": int(shaft_px),
        "floor_contact": floor_contact,
        "ghost_ratio": round(ghost_ratio, 6),
        "boot_like": boot_like,
        "ghost_ok": ghost_ok,
        "overall_pass": overall_pass,
        "score": score,
        "reasons": reasons,
        "ref_stats": calib,
        "diagnostics": {
            "render_size": [w, h],
            "wheat_pixel_count": wheat_count,
            "region_pixel_count": region_px,
            "tan_ratio_crop_bottom35": round(tan_ratio_crop, 6),
            "tan_ratio_fg_bottom35": round(tan_ratio_fg35, 6),
            "left_wheat_px": left_wheat_px,
            "right_wheat_px": right_wheat_px,
            "split_mid_x": mid_x,
            "region_bbox_crop": [ry0, ry1, rx0, rx1],
            "largest_wheat_blob_px": int(largest_area),
            "floor_y_wheat": floor_y_wheat,
            "wheat_bottom_gap_pct": wheat_bottom_gap_pct,
            "fg_bottom_y": fg_bottom_y,
            "fg_bottom_gap_pct": fg_bottom_gap_pct,
            "bottom15_dark_ratio": dark_boot_ratio,
            "bottom15_median_rgb": bot15_med_rgb,
            "ghost_px": ghost_info["ghost_px"],
            "ghost_ring_px": ghost_info["ring_px"],
            "person_mask_px": ghost_info["person_px"],
            "bg_rgb": ghost_info["bg_rgb"],
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate rendered footwear try-on PNG.")
    parser.add_argument("render_png", help="Path to rendered PNG image")
    parser.add_argument(
        "output_json",
        nargs="?",
        default=None,
        help="Optional output path to write JSON result",
    )
    parser.add_argument(
        "-o",
        "--output",
        dest="output_flag",
        default=None,
        help="Optional output path to write JSON result (alternative to positional output_json)",
    )
    parser.add_argument(
        "--ref",
        default=DEFAULT_REF_BOOTS_URL,
        help="Path or URL to 3/4-angle reference boots photo",
    )
    args = parser.parse_args()
    out_path = args.output_flag or args.output_json

    try:
        result = evaluate_render(args.render_png, ref_path_or_url=args.ref)
    except Exception as exc:
        result = {
            "boot_color_match": False,
            "tan_ratio": 0.0,
            "per_foot_ok": False,
            "shaft_px": 0,
            "floor_contact": False,
            "ghost_ratio": 1.0,
            "boot_like": False,
            "ghost_ok": False,
            "overall_pass": False,
            "score": 0.0,
            "reasons": [f"evaluation_error: {exc}"],
        }

    text = json.dumps(result, indent=2)
    if out_path:
        parent = os.path.dirname(os.path.abspath(out_path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        tmp_path = out_path + ".tmp"
        with open(tmp_path, "w", encoding="utf-8") as f:
            f.write(text + "\n")
        os.replace(tmp_path, out_path)

    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
