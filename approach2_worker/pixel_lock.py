"""Deterministic Pixel-Lock Post-Compositor (V2 §3A step 3 & §3B).

Restores untouched `face`, `hair`, `hands`, `feet`, and `background` regions from
the original Canonical Photo Twin onto any generated render — UNLESS a rendered
garment physically covers that region (computed deterministically via mask
subtraction):

    lock_mask = original_identity_mask - rendered_garment_mask

Blends using a 6–10 px Gaussian soft feather so face/hands/background have zero
generative drift while garment collars/sleeves/hems sit cleanly in front.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np
from scipy.ndimage import gaussian_filter


@dataclass(frozen=True)
class PixelLockResult:
    composited: np.ndarray  # uint8 [H, W, 3]
    lock_alpha: np.ndarray  # float32 [H, W] in [0, 1]
    locked_pixel_ratio: float
    stats: Dict[str, float]


def compute_lock_mask(
    original_identity_mask: np.ndarray,
    rendered_garment_mask: np.ndarray,
    *,
    feather_px: int = 8,
) -> np.ndarray:
    """Compute `lock_mask = clip(original_identity_mask - rendered_garment_mask, 0, 1)` with soft feather."""
    id_f = np.clip(original_identity_mask.astype(np.float32), 0.0, 1.0)
    garm_f = np.clip(rendered_garment_mask.astype(np.float32), 0.0, 1.0)

    # Subtract rendered garment pixels so sleeves/collars/hems naturally occlude skin/bg
    raw_lock = np.clip(id_f - garm_f, 0.0, 1.0)

    clamped_feather = max(0, min(feather_px, 24))
    if clamped_feather == 0:
        return raw_lock

    sigma = max(0.5, clamped_feather / 3.0)
    soft_lock = gaussian_filter(raw_lock, sigma=sigma)
    # Prevent lock alpha from bleeding back over solidly rendered garments
    soft_lock = np.where(garm_f > 0.85, 0.0, soft_lock)
    return np.clip(soft_lock, 0.0, 1.0).astype(np.float32)


def apply_pixel_lock(
    original_rgb: np.ndarray,
    rendered_rgb: np.ndarray,
    original_identity_mask: np.ndarray,
    rendered_garment_mask: np.ndarray,
    *,
    feather_px: int = 8,
    neck_band_mask: Optional[np.ndarray] = None,
) -> PixelLockResult:
    """Composite untouched face/hair/neck/hands/feet/bg from `original_rgb` onto `rendered_rgb`.

    When `neck_band_mask` is supplied (v32): `original_identity_mask` already includes the
    neck band, and subtracting `rendered_garment_mask` locks only visible neck skin while
    letting genuine collar garment pixels sit in front; logs exact `collar_overlap_px`.
    """
    if original_rgb.shape != rendered_rgb.shape:
        raise ValueError(
            f"Shape mismatch: original {original_rgb.shape} vs rendered {rendered_rgb.shape}"
        )

    eff_id_mask = np.clip(original_identity_mask.astype(np.float32), 0.0, 1.0)
    collar_overlap_px = 0
    neck_band_px = 0
    neck_visible_locked_px = 0
    if neck_band_mask is not None and neck_band_mask.shape[:2] == eff_id_mask.shape[:2]:
        neck_f = np.clip(neck_band_mask.astype(np.float32), 0.0, 1.0)
        eff_id_mask = np.maximum(eff_id_mask, neck_f)
        neck_b = neck_f > 0.5
        garm_b = rendered_garment_mask > 0.5
        neck_band_px = int(np.sum(neck_b))
        collar_overlap_px = int(np.sum(neck_b & garm_b))
        neck_visible_locked_px = int(np.sum(neck_b & (~garm_b)))
        print(
            f"[pixel-lock] neck_band_px={neck_band_px} collar_overlap_px={collar_overlap_px} "
            f"neck_visible_locked_px={neck_visible_locked_px}"
        )

    lock_alpha = compute_lock_mask(
        eff_id_mask,
        rendered_garment_mask,
        feather_px=feather_px,
    )
    alpha_3 = lock_alpha[:, :, None]
    orig_f = original_rgb.astype(np.float32)
    rend_f = rendered_rgb.astype(np.float32)
    blended = orig_f * alpha_3 + rend_f * (1.0 - alpha_3)
    composited = np.clip(np.round(blended), 0, 255).astype(np.uint8)

    locked_ratio = float(np.mean(lock_alpha > 0.5))
    # Verify protected-region pixel fidelity after composite
    hard_locked = lock_alpha > 0.95
    if np.any(hard_locked):
        l1_after = float(np.mean(np.abs(composited[hard_locked].astype(np.float32) - orig_f[hard_locked])) / 255.0)
    else:
        l1_after = 0.0

    stats: Dict[str, float] = {
        "feather_px": float(feather_px),
        "locked_pixel_ratio": round(locked_ratio, 4),
        "hard_locked_l1": round(l1_after, 6),
    }
    if neck_band_mask is not None:
        stats["neck_band_px"] = float(neck_band_px)
        stats["collar_overlap_px"] = float(collar_overlap_px)
        stats["neck_visible_locked_px"] = float(neck_visible_locked_px)

    return PixelLockResult(
        composited=composited,
        lock_alpha=lock_alpha,
        locked_pixel_ratio=round(locked_ratio, 4),
        stats=stats,
    )
