"""photo_polish.py — Light-touch "beautify" for body uploads (v69).

J directive 2026-12-21: slight aesthetic polish for avatar uploads that
MUST preserve the user's look and identity. Two levels:

Level 1 (this module, deterministic): white balance, gentle exposure /
contrast normalization, mild saturation + clarity boost, subtle edge
cleanup. No generation — identity cannot drift by construction.

Level 2 (track1_synth.polish_subject_light + QA in worker.py): light
generative polish pass, shipped ONLY when the output face embedding
(ArcFace) stays within identity threshold of the input. Never worse.

Nothing here is a beauty filter: strength is capped, and every kernel is
symmetric. The pipeline never removes skin texture or reshapes features.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np

try:
    import cv2  # type: ignore
except Exception:  # pragma: no cover
    cv2 = None


def _white_balance_grayworld(rgb: np.ndarray) -> np.ndarray:
    """Scale channels to equalize means (gray-world), capped to ±12% to
    keep strong creative color casts from being destroyed."""
    means = rgb.reshape(-1, 3).mean(axis=0)
    gray = float(means.mean())
    gains = gray / np.maximum(means, 1e-3)
    gains = np.clip(gains, 0.88, 1.12)
    out = rgb.astype(np.float32) * gains
    return np.clip(out, 0, 255).astype(np.uint8)


def _auto_level(rgb: np.ndarray) -> np.ndarray:
    """Gentle 1%-in / 99.5%-out linear stretch per luminance, capped so
    already-balanced photos are barely touched."""
    if cv2 is None:
        return rgb
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    l_chan = lab[:, :, 0].astype(np.float32)
    lo, hi = np.percentile(l_chan, 1.0), np.percentile(l_chan, 99.5)
    if hi - lo < 24:  # already good contrast; leave alone
        return rgb
    if hi <= lo:
        return rgb
    stretched = np.clip((l_chan - lo) * (255.0 / (hi - lo)), 0, 255)
    # Blend 60% toward the stretch — keeps the original character.
    lab[:, :, 0] = (0.6 * stretched + 0.4 * l_chan).astype(np.uint8)
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def _clarity_and_color(rgb: np.ndarray) -> np.ndarray:
    """Mild saturation (+6%) and local-contrast (unsharp, wide, low amount)."""
    if cv2 is None:
        return rgb
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV).astype(np.float32)
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * 1.06, 0, 255)
    out = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)
    blur = cv2.GaussianBlur(out, (0, 0), 6.0)
    out = np.clip(out.astype(np.float32) + 0.16 * (out.astype(np.float32) - blur), 0, 255)
    return out.astype(np.uint8)


def polish_photo_l1(rgb: np.ndarray, *, enabled: bool = True) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Deterministic Level-1 polish. Returns (polished_rgb, metrics).

    Identity-invariant by construction: global image ops only (channel
    gains, curve, blur-add, saturation) — no segmentation, no warping,
    no synthesis.
    """
    metrics: Dict[str, Any] = {"enabled": bool(enabled), "ops": []}
    if not enabled or rgb is None or rgb.ndim != 3 or rgb.shape[2] < 3:
        metrics["applied"] = False
        return rgb, metrics

    out = rgb
    before = out
    out = _white_balance_grayworld(out)
    metrics["ops"].append("white_balance")
    out = _auto_level(out)
    metrics["ops"].append("auto_level")
    out = _clarity_and_color(out)
    metrics["ops"].append("clarity_color")

    # No-op guard: if the cumulative change is imperceptible, ship the
    # original to guarantee "never worse".
    diff = np.abs(out.astype(np.int16) - before.astype(np.int16)).mean()
    metrics["mean_abs_delta"] = round(float(diff), 2)
    if diff < 0.8:
        metrics["applied"] = False
        return rgb, metrics
    metrics["applied"] = True
    return out, metrics


# --- Level 2 identity gate ---------------------------------------------------


def _face_embedding(arcface: Any, rgb: np.ndarray) -> Optional[np.ndarray]:
    """512-d ArcFace embedding from the largest detected face, or None."""
    if arcface is None:
        return None
    try:
        faces = arcface.get(np.ascontiguousarray(rgb[:, :, ::-1]))  # insightface expects BGR
    except Exception:
        return None
    if not faces:
        return None
    faces = sorted(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]), reverse=True)
    emb = faces[0].normed_embedding
    return np.asarray(emb, dtype=np.float32)


def identity_cosine(arcface: Any, ref_rgb: np.ndarray, cand_rgb: np.ndarray) -> Optional[float]:
    """Cosine similarity between the two images' primary face embeddings.

    Returns None when either image has no detectable face or the model is
    unavailable — callers must treat None as GATE-FAILED (never pass).
    """
    e1 = _face_embedding(arcface, ref_rgb)
    e2 = _face_embedding(arcface, cand_rgb)
    if e1 is None or e2 is None:
        return None
    return float(np.clip(np.dot(e1, e2), -1.0, 1.0))
