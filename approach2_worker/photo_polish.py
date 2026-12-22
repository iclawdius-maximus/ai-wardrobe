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


# --- v71: face-region preservation composite --------------------------------


def _face_record(arcface: Any, rgb: np.ndarray):
    """(bbox, embedding) of the largest detected face, or None."""
    if arcface is None:
        return None
    try:
        faces = arcface.get(np.ascontiguousarray(rgb[:, :, ::-1]))
    except Exception:
        return None
    if not faces:
        return None
    faces = sorted(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]), reverse=True)
    f0 = faces[0]
    return np.asarray(f0.bbox, dtype=np.float32), np.asarray(f0.normed_embedding, dtype=np.float32)


def composite_face_preserve(
    ref_rgb: np.ndarray,
    gen_rgb: np.ndarray,
    arcface: Any,
    *,
    pad_x: float = 0.55,
    pad_up: float = 0.75,
    pad_down: float = 0.45,
) -> Optional[Tuple[np.ndarray, Dict[str, Any]]]:
    """v71: paste the ORIGINAL face/head region from `ref_rgb` onto the
    polished `gen_rgb` so generative polish can never alter identity.

    Detection-driven: ArcFace bboxes define the transfer (scale + position).
    The pasted patch is color-matched to the generated neighborhood (mean/std
    transfer) and blended with a wide gaussian feather so the seam reads as
    one image. Returns (composited_rgb, meta) or None when either image has
    no detectable face (caller ships the un-preservable candidate or falls
    back per its own policy).
    """
    if cv2 is None:
        return None
    rec_ref = _face_record(arcface, ref_rgb)
    rec_gen = _face_record(arcface, gen_rgb)
    if rec_ref is None or rec_gen is None:
        return None
    (bx1, by1, bx2, by2), _ = rec_ref
    (gx1, gy1, gx2, gy2), _ = rec_gen

    h, w = gen_rgb.shape[:2]
    fw_ref, fh_ref = bx2 - bx1, by2 - by1
    fw_gen, fh_gen = gx2 - gx1, gy1 - by2 * 0.0  # widths are what we scale by
    fw_gen = gx2 - gx1
    if fw_ref <= 4 or fw_gen <= 4:
        return None

    # Expanded head region in ref coordinates (portrait aspect).
    cx, cy = (bx1 + bx2) / 2.0, (by1 + by2) / 2.0
    rw = fw_ref * (1 + 2 * pad_x)
    top = cy - fh_ref * (0.5 + pad_up)
    bot = cy + fh_ref * (0.5 + pad_down)
    left, right = cx - rw / 2, cx + rw / 2
    l_i, t_i = int(max(left, 0)), int(max(top, 0))
    r_i, b_i = int(min(right, ref_rgb.shape[1])), int(min(bot, ref_rgb.shape[0]))
    if r_i - l_i < 16 or b_i - t_i < 16:
        return None
    patch = ref_rgb[t_i:b_i, l_i:r_i].astype(np.float32)

    # Scale patch so its face width matches the generated face width.
    scale = fw_gen / fw_ref
    ph, pw = max(8, int(patch.shape[0] * scale)), max(8, int(patch.shape[1] * scale))
    patch = cv2.resize(patch, (pw, ph), interpolation=cv2.INTER_LANCZOS4)

    # Placement: generated face bbox center maps to the patch's face center
    # (bbox center within the cropped patch, scaled).
    pcx_ref = (cx - left) * scale
    pcy_ref = (cy - top) * scale
    gcx, gcy = (gx1 + gx2) / 2.0, (gy1 + gy2) / 2.0
    px = int(round(gcx - pcx_ref))
    py = int(round(gcy - pcy_ref))
    px0, py0 = max(px, 0), max(py, 0)
    px1, py1 = min(px + pw, w), min(py + ph, h)
    if px1 - px0 < 16 or py1 - py0 < 16:
        return None
    sub = patch[py0 - py : py1 - py, px0 - px : px1 - px]

    # Color match to the generated neighborhood (mean/std transfer).
    ring = 24
    rx0, ry0 = max(px0 - ring, 0), max(py0 - ring, 0)
    rx1, ry1 = min(px1 + ring, w), min(py1 + ring, h)
    ref_stats = gen_rgb[ry0:ry1, rx0:rx1].astype(np.float32)
    if ref_stats.size:
        m_t, s_t = ref_stats.reshape(-1, 3).mean(0), ref_stats.reshape(-1, 3).std(0) + 1e-3
        m_s, s_s = sub.reshape(-1, 3).mean(0), sub.reshape(-1, 3).std(0) + 1e-3
        gain = np.clip(s_t / s_s, 0.6, 1.6)
        shifted = (sub - m_s) * gain + m_t
        sub = np.clip(shifted, 0, 255)

    # Feathered elliptical mask (wide gaussian), opaque in the face core.
    mask = np.zeros((py1 - py0, px1 - px0), np.float32)
    fh_px, fw_px = mask.shape
    cv2.ellipse(
        mask,
        (fw_px // 2, fh_px // 2),
        (int(fw_px * 0.46), int(fh_px * 0.46)),
        0, 0, 360, 1.0, -1,
    )
    mask = cv2.GaussianBlur(mask, (0, 0), min(fh_px, fw_px) * 0.16)

    out = gen_rgb.astype(np.float32).copy()
    region = out[py0:py1, px0:px1]
    m3 = mask[:, :, None]
    out[py0:py1, px0:px1] = region * (1 - m3) + sub * m3
    meta = {
        "face_preserve": True,
        "scale": round(float(scale), 3),
        "patch_xywh": [int(px0), int(py0), int(px1 - px0), int(py1 - py0)],
    }
    return np.clip(out, 0, 255).astype(np.uint8), meta
