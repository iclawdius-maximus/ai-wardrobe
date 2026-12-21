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
        # Nearest originally-opaque pixel color for every healed pixel.
        _, indices = distance_transform_edt(~raw_mask, return_indices=True)
        iy, ix = indices
        rgb_out[healed] = rgba[iy[healed], ix[healed], :3]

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
        "healed_px": int(healed.sum()),
        "adaptive_close_radius": adaptive_radius,
        "repaired": True,
    }
    return out, metrics
