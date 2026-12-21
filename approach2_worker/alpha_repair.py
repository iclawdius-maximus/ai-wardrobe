"""v63 garment-alpha repair utilities (numpy + scipy only; no torch/cv2).

Fixes the flat-lay tearing incident (2026-12-21, J's gray henley): the
SegFormer×BiRefNet AND-gate punched a hole through the shirt midsection,
orange edge contamination haloed the cuts, and a disconnected island
floated beside the body. This module repairs such masks deterministically:

1. Island filtering FIRST (so morphological closing can't merge floating
   fragments back into the garment).
2. Adaptive morphological closing sized to the mask bridges tear notches
   (including notches open to the silhouette edge) without bloating real
   concave garment features.
3. `binary_fill_holes` seals fully-interior voids (folds/shadows the
   classifier punched out mid-garment).
4. Healed pixels are color-inpainted from the nearest originally-opaque
   pixel (distance-transform nearest-neighbor copy), so repaired regions
   show garment fabric, not background smear.
5. Alpha feathers at the boundary for clean compositing edges.

`analyze_cutout_tears` reports PRE-repair damage so callers can decide to
retry with a different matte strategy instead of shipping a destroyed
cutout. `max_fragments` is slot-aware (a shoes cutout legitimately has 2
pieces; a top/bottom/dress must be a single connected piece).
"""

from typing import Dict, Tuple

import numpy as np

try:  # scipy is in the worker image; kept optional for bare test hosts
    from scipy.ndimage import (
        binary_closing,
        binary_fill_holes,
        distance_transform_edt,
        gaussian_filter,
        label,
    )
except Exception:  # pragma: no cover
    binary_closing = None  # type: ignore
    binary_fill_holes = None  # type: ignore
    distance_transform_edt = None  # type: ignore
    gaussian_filter = None  # type: ignore
    label = None  # type: ignore


def disk_structure(radius: int) -> np.ndarray:
    """Circular boolean structuring element of the given radius."""
    r = int(radius)
    y, x = np.ogrid[-r : r + 1, -r : r + 1]
    return x * x + y * y <= r * r


def _component_filter(mask_bool: np.ndarray, min_keep_frac: float) -> np.ndarray:
    """Keep components >= max(min_keep_frac * largest, 256 px)."""
    lbl, n = label(mask_bool)
    kept = np.zeros_like(mask_bool)
    if n == 0:
        return kept
    sizes = np.bincount(lbl.ravel())
    sizes[0] = 0
    largest = int(sizes.max())
    threshold = max(min_keep_frac * largest, 256.0)
    keep_ids = [cid for cid in range(1, n + 1) if sizes[cid] >= threshold]
    if keep_ids:
        kept = np.isin(lbl, keep_ids)
    return kept


def analyze_cutout_tears(
    mask_bool: np.ndarray, *, max_fragments: int = 1
) -> Dict[str, float]:
    """Measure tearing damage of a binary garment mask (PRE-repair).

    torn if interior transparent area > 4% of the filled mask, or the mask
    has more than `max_fragments` connected pieces (default 1: a garment
    cutout must be one piece; pass 2 for shoes pairs).
    """
    if binary_fill_holes is None or label is None:
        return {"holes_frac": 0.0, "fragments": 0, "torn": False}

    mask = mask_bool.astype(bool)
    if not mask.any():
        return {"holes_frac": 0.0, "fragments": 0, "torn": False}

    # Island-filter first so analysis isn't fooled by stray fragments.
    filtered = _component_filter(mask, min_keep_frac=0.05)
    if not filtered.any():
        filtered = mask

    filled = binary_fill_holes(filtered)
    holes_mask = filled & ~filtered
    hole_frac = float(holes_mask.sum()) / max(float(filled.sum()), 1.0)

    lbl, n = label(filled)
    sizes = np.bincount(lbl.ravel())
    comp_sizes = sorted((int(s) for s in sizes[1:] if s >= 64), reverse=True)
    fragments = len(comp_sizes)

    # v66 acceptance finding (henley with crossed arms): a garment-class mask
    # legitimately splits into 2 large pieces when the wearer's arms occlude
    # the midsection — that is OCCLUSION, not tearing. Tearing loses fabric
    # (interior holes) or chips off debris (a tiny fragment beside the main
    # piece). Rule: torn if interior holes > 4%, or >2 pieces, or exactly 2
    # pieces where the smaller one is a chip (< 25% of the largest).
    torn = bool(
        hole_frac > 0.04
        or fragments > max(2, max_fragments)
        or (
            fragments == 2
            and max_fragments == 1
            and comp_sizes
            and comp_sizes[-1] < 0.25 * comp_sizes[0]
        )
    )
    return {
        "holes_frac": round(hole_frac, 4),
        "fragments": fragments,
        "torn": torn,
        "occluded_split": bool(fragments == 2 and not torn),
    }


def bridge_occlusion_gap(
    mask_bool: np.ndarray,
    *,
    max_bridge_frac: float = 0.4,
    min_piece_frac: float = 0.2,
    max_gap_rows: int = 0,
) -> np.ndarray:
    """v68: bridge the occlusion band in a split garment mask (crossed arms).

    Two mechanisms, both guarded so genuinely-separate garments (shirt next
    to pants, sleeve void) are never merged:

    A) Row-span fill — when two major pieces COEXIST horizontally in a row
       (arms crossed but garment visible at the edges): fill the transparent
       run between leftmost/rightmost garment pixels when the gap is small
       relative to the row span.

    B) Stacked-piece fill — when the occluded band is fully empty (garment
       severed into an upper and lower piece): if the pieces' bounding boxes
       overlap horizontally by >= 50% of the narrower piece and the vertical
       gap is small relative to the garment, fill the band with linearly
       interpolated widths. This restores the hidden midsection.
    """
    if binary_fill_holes is None or label is None:
        return mask_bool
    mask = mask_bool.astype(bool)
    if not mask.any():
        return mask

    lbl, n = label(mask)
    if n < 2:
        return mask
    sizes = np.bincount(lbl.ravel())
    sizes[0] = 0
    largest = int(sizes.max())
    if largest <= 0:
        return mask

    majors = [cid for cid in range(1, n + 1) if sizes[cid] >= min_piece_frac * largest]
    if len(majors) < 2:
        return mask

    h, w = mask.shape
    ordered = sorted(majors, key=lambda cid: -sizes[cid])[:2]
    cid_hi, cid_lo = ordered[0], ordered[1]
    boxes = {}
    for cid in (cid_hi, cid_lo):
        m = lbl == cid
        ys = np.where(m.any(axis=1))[0]
        xs = np.where(m.any(axis=0))[0]
        boxes[cid] = (int(ys.min()), int(ys.max()), int(xs.min()), int(xs.max()))

    out = mask.copy()
    bridged_px = 0
    major_any = np.isin(lbl, (cid_hi, cid_lo))

    # --- Mechanism A: rows where both pieces coexist horizontally ---
    lo_y = max(boxes[cid_hi][0], boxes[cid_lo][0])
    hi_y = min(boxes[cid_hi][1], boxes[cid_lo][1])
    for y in range(lo_y, hi_y + 1):
        row = major_any[y]
        if not row.any():
            continue
        xs = np.where(row)[0]
        left, right = int(xs.min()), int(xs.max())
        span = right - left + 1
        if span <= 1:
            continue
        interior = ~row[left : right + 1]
        gap = int(interior.sum())
        if gap == 0 or gap > max_bridge_frac * span:
            continue
        out[y, left : right + 1] = True
        bridged_px += gap

    # --- Mechanism B: fully-empty occluded band between stacked pieces ---
    # v68 fix: order pieces top-to-bottom by ymin (piece size does not imply
    # vertical position), then bridge the vertical gap between them.
    if boxes[cid_hi][0] <= boxes[cid_lo][0]:
        upper, lower = cid_hi, cid_lo
    else:
        upper, lower = cid_lo, cid_hi
    hi_bottom = boxes[upper][1]
    lo_top = boxes[lower][0]
    gap_rows = lo_top - hi_bottom - 1
    if gap_rows > 0:
        # Require real horizontal relationship (same garment stacked, not side-by-side).
        x_overlap = min(boxes[cid_hi][3], boxes[cid_lo][3]) - max(boxes[cid_hi][2], boxes[cid_lo][2])
        narrower = min(boxes[cid_hi][3] - boxes[cid_hi][2], boxes[cid_lo][3] - boxes[cid_lo][2]) + 1
        if x_overlap >= 0.5 * narrower:
            gap_cap = max_gap_rows or max(12, int(0.6 * min(
                boxes[cid_hi][1] - boxes[cid_hi][0] + 1,
                boxes[cid_lo][1] - boxes[cid_lo][0] + 1,
            )))
            if gap_rows <= gap_cap:
                # v68: fill band rows with the INTERSECTION of the two pieces'
                # x-spans. Lerping full bounding boxes bulges the silhouette
                # upward (the upper piece's box includes sleeves/arms), so use
                # the overlapped width only — the hem-region width both pieces
                # share.
                cl = max(int(boxes[upper][2]), int(boxes[lower][2]))
                cr = min(int(boxes[upper][3]), int(boxes[lower][3]))
                cl = max(0, cl)
                cr = min(w - 1, cr)
                if cr >= cl and (cr - cl + 1) >= 16:
                    out[hi_bottom + 1 : hi_bottom + 1 + gap_rows, cl : cr + 1] = True
                    bridged_px += gap_rows * (cr - cl + 1)

    if bridged_px == 0:
        return mask
    return out



def interior_gap_band(raw_mask: np.ndarray, final_mask: np.ndarray) -> np.ndarray:
    """Rows of the occluded band: rows that are empty in the RAW mask but
    solid in the FINAL mask AND sit vertically between the raw mask's major
    pieces. Used to route bridged pixels to vertical fabric interpolation."""
    if binary_fill_holes is None or label is None:
        return np.zeros_like(raw_mask)
    raw = raw_mask.astype(bool)
    if not raw.any():
        return np.zeros_like(raw_mask)
    filtered = _component_filter(raw, min_keep_frac=0.05)
    lbl, n = label(filtered)
    if n < 2:
        return np.zeros_like(raw_mask)
    sizes = np.bincount(lbl.ravel())
    sizes[0] = 0
    largest = int(sizes.max())
    majors = [cid for cid in range(1, n + 1) if sizes[cid] >= 0.2 * largest]
    if len(majors) < 2:
        return np.zeros_like(raw_mask)
    ys = []
    for cid in majors[:2]:
        yy = np.where((lbl == cid).any(axis=1))[0]
        ys.append((int(yy.min()), int(yy.max())))
    ys.sort()
    lo, hi = ys[0][1], ys[1][0]
    band = np.zeros_like(raw_mask, dtype=bool)
    if hi > lo + 1:
        band[lo + 1 : hi, :] = True
    return band & final_mask & ~raw


def sanitize_garment_cutout(
    rgba: np.ndarray,
    *,
    slot: str = "inner_top",
    min_keep_frac: float = 0.05,
    feather_sigma: float = 0.9,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Repair a garment RGBA cutout: drop islands, bridge tears, seal
    interior holes, inpaint healed pixels, feather the alpha edge.

    Slot-aware: shoes cutouts keep up to 2 pieces; everything else is
    forced to a single connected piece.
    """
    max_fragments = 2 if slot == "shoes" else 1
    benign = {"holes_frac": 0.0, "fragments": 0, "torn": False, "repaired": False}
    if (
        rgba.ndim != 3
        or rgba.shape[2] < 4
        or binary_fill_holes is None
        or label is None
        or distance_transform_edt is None
    ):
        return rgba, benign

    alpha_in = rgba[:, :, 3]
    raw_mask = alpha_in >= 128
    if not raw_mask.any():
        return rgba, {**benign, "fragments": 0}

    tears = analyze_cutout_tears(raw_mask, max_fragments=max_fragments)

    # 1) Island filtering BEFORE closing (closing would merge fragments in).
    kept_mask = _component_filter(raw_mask, min_keep_frac)
    if not kept_mask.any():
        kept_mask = raw_mask

    # 1b) v68 bridge fill: DORMANT — visual QA on the henley acceptance showed
    # the geometric fill reads as a pasted bar when hands sit inside the
    # silhouette. The generative de-occlusion pass (worker.py v68) replaces it.
    # bridge_occlusion_gap stays available for offline experiments.
    pre_tears = analyze_cutout_tears(kept_mask, max_fragments=max_fragments)
    bridged_px = 0
    if False:  # dormant — see comment above
        bridged_mask = bridge_occlusion_gap(kept_mask)
        _bp = int((bridged_mask & ~kept_mask).sum())
        if _bp > 0:
            kept_mask = bridged_mask
            # Re-apply island filter in case bridging re-attached debris.
            refiltered = _component_filter(kept_mask, min_keep_frac)
            if refiltered.any():
                kept_mask = refiltered

    # 2) Adaptive closing: bridges tear notches open to the silhouette edge.
    #    Scaled to garment size (sqrt of area), capped so real concave
    #    silhouettes (waist shaping, sleeve gaps) are not filled.
    adaptive_radius = int(min(24, max(7, round(0.12 * np.sqrt(kept_mask.sum())))))
    closed = binary_closing(kept_mask, structure=disk_structure(adaptive_radius))

    # 3) Seal fully-interior voids.
    filled = binary_fill_holes(closed)

    # 4) Re-filter in case closing manufactured a stray bridge component.
    final_mask = _component_filter(filled, min_keep_frac)
    if not final_mask.any():
        final_mask = kept_mask

    healed = final_mask & ~raw_mask

    rgb_out = rgba[:, :, :3].copy()
    if healed.any():
        # v68: two-tier inpaint.
        # Tier 1 — bridged occlusion band pixels: column-wise vertical
        # interpolation between the nearest REAL garment fabric above and
        # below the band. Nearest-opaque would sample the wearer's hands/
        # wrists resting at the hem edge (skin tone bled into the band on
        # the 2026-12-21 henley acceptance), so for bridged pixels we walk
        # up/down each column INWARD past any pixels that were opaque in
        # the input but are NOT garment fabric in the final mask (hands get
        # excised by repair) and blend fabric colors vertically.
        # Tier 2 — everything else (small hole seals): nearest-opaque.
        bridge_like = healed & interior_gap_band(raw_mask, final_mask)
        other = healed & ~bridge_like
        if bridge_like.any():
            # v68 band color: strip-median vertical lerp. Sampling per-column
            # anchors walks straight into the hands/wrists resting on the hem
            # (skin bleed in the 2026-12-21 acceptance). Instead take the
            # median color of real garment strips just above/below the band
            # (excluding warm skin pixels) and lerp vertically once.
            by, bx = np.where(bridge_like)
            y0, y1 = int(by.min()), int(by.max())
            strip = 40
            upper_px = []
            lower_px = []
            y_up0 = max(y0 - strip, 0)
            up_sel = raw_mask[y_up0:y0]
            if up_sel.any():
                up_rgb = rgba[y_up0:y0][:, :, :3][up_sel].astype(np.float32)
                warm = (up_rgb[:, 0] > 95) & (up_rgb[:, 0] > up_rgb[:, 1] + 12) & (up_rgb[:, 0] > up_rgb[:, 2] + 20)
                good = up_rgb[~warm] if (~warm).sum() >= 200 else up_rgb
                upper_px = np.median(good, axis=0)
            dn_sel = raw_mask[y1 + 1 : y1 + 1 + strip]
            if dn_sel.any():
                dn_rgb = rgba[y1 + 1 : y1 + 1 + strip][:, :, :3][dn_sel].astype(np.float32)
                warm = (dn_rgb[:, 0] > 95) & (dn_rgb[:, 0] > dn_rgb[:, 1] + 12) & (dn_rgb[:, 0] > dn_rgb[:, 2] + 20)
                good = dn_rgb[~warm] if (~warm).sum() >= 200 else dn_rgb
                lower_px = np.median(good, axis=0)
            if upper_px is not None and lower_px is not None:
                span = max(y1 - y0, 1)
                c_up = np.asarray(upper_px, dtype=np.float32)
                c_dn = np.asarray(lower_px, dtype=np.float32)
                for y in range(y0, y1 + 1):
                    t = (y - y0) / span
                    rgb_out[y, bridge_like[y], :3] = (
                        c_up * (1.0 - t) + c_dn * t
                    ).astype(np.uint8)
            elif upper_px is not None:
                rgb_out[y0 : y1 + 1, bridge_like[y0 : y1 + 1], :3] = np.asarray(upper_px, dtype=np.uint8)
            elif lower_px is not None:
                rgb_out[y0 : y1 + 1, bridge_like[y0 : y1 + 1], :3] = np.asarray(lower_px, dtype=np.uint8)
        if other.any():
            _, indices = distance_transform_edt(~raw_mask, return_indices=True)
            iy, ix = indices
            rgb_out[other] = rgba[iy[other], ix[other], :3]

    # 5) Feather only the boundary; healed/interior stays fully opaque.
    soft = gaussian_filter(final_mask.astype(np.float32), sigma=feather_sigma)
    alpha_out = np.clip(soft, 0.0, 1.0)
    interior = distance_transform_edt(final_mask) > 2
    alpha_out[interior] = np.maximum(alpha_out[interior], 1.0)
    new_alpha = np.round(alpha_out * 255.0).astype(np.uint8)

    out = np.dstack([rgb_out, new_alpha])
    lbl, n_lbl = label(final_mask)
    sizes = np.bincount(lbl.ravel())
    fragments_after = int(np.count_nonzero(sizes[1:] >= 64)) if n_lbl > 0 else 0
    # v64 fix: the caller's torn decision must use the POST-repair mask.
    # Previously the PRE-repair verdict leaked into `torn`, which made the
    # worker discard a perfectly repaired garment-only cutout and fall back
    # to the salient person matte (incident: 2026-12-21 henley acceptance).
    post = analyze_cutout_tears(final_mask, max_fragments=max_fragments)
    metrics = {
        **post,
        "pre_torn": bool(tears.get("torn")),
        "pre_holes_frac": tears.get("holes_frac"),
        "pre_fragments": tears.get("fragments"),
        "occluded_split": bool(pre_tears.get("occluded_split")),
        "bridged_px": int(bridged_px),
        "healed_px": int(healed.sum()),
        "adaptive_close_radius": adaptive_radius,
        "repaired": True,
    }
    return out, metrics
