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


# --- v72: skin-texture QA + region preservation ------------------------------


def skin_mask(rgb: np.ndarray) -> np.ndarray:
    """Coarse skin-tone mask (YCrCb band + cleanup). Good enough for QA and
    transfer; heavy feathering hides the residual imprecision."""
    if cv2 is None:
        return np.zeros(rgb.shape[:2], bool)
    ycrcb = cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb)
    cr, cb = ycrcb[:, :, 1], ycrcb[:, :, 2]
    m = ((cr >= 133) & (cr <= 178) & (cb >= 72) & (cb <= 130)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    m = m.astype(bool)
    if not m.any():
        return m
    # Keep only the largest component (the subject), drop stray warm pixels.
    from scipy.ndimage import label as _label

    lbl, n = _label(m)
    if n <= 1:
        return m
    sizes = np.bincount(lbl.ravel())
    sizes[0] = 0
    return lbl == int(sizes.argmax())


def skin_blotch_score(rgb: np.ndarray, mask: np.ndarray) -> float:
    """Mean local high-frequency energy (std of 15px-tile detrended luminance)
    inside the skin mask; higher = more mottled."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    blurred = cv2.GaussianBlur(gray, (0, 0), 9.0)
    hf = np.abs(gray - blurred)
    sel = mask & (hf > 0)
    if not sel.any():
        return 0.0
    return float(hf[sel].mean())


def skin_texture_check(
    ref_rgb: np.ndarray, gen_rgb: np.ndarray, *, ratio_fail: float = 1.22, abs_fail: float = 2.6
) -> Dict[str, Any]:
    """Compare skin mottling between original and generated. Returns dict with
    `fail` (True = generated skin is blotchier), plus both scores. Masks are
    computed per image (same dims assumed — polish resizes back)."""
    m_ref = skin_mask(ref_rgb)
    m_gen = skin_mask(gen_rgb)
    r = skin_blotch_score(ref_rgb, m_ref)
    g = skin_blotch_score(gen_rgb, m_gen)
    fail = bool((g > abs_fail) and (m_ref.any() and m_gen.any() and g > ratio_fail * r))
    return {"fail": fail, "ref_score": round(r, 3), "gen_score": round(g, 3)}


def composite_skin_preserve(
    ref_rgb: np.ndarray,
    gen_rgb: np.ndarray,
    *,
    feather_sigma: float = 9.0,
    erode_px: int = 5,
) -> Optional[Tuple[np.ndarray, Dict[str, Any]]]:
    """v72 partial L2: transfer ORIGINAL skin pixels onto the polished image
    (feathered, color-matched), keeping the generated backdrop/lighting while
    restoring true skin texture. Pixel-aligned transfer — the polish prompt
    preserves pose, so masks overlap; feathering hides residual offset.

    Returns (composited_rgb, meta) or None when either side has no skin."""
    if cv2 is None:
        return None
    m_ref = skin_mask(ref_rgb)
    m_gen = skin_mask(gen_rgb)
    if not m_ref.any() or not m_gen.any():
        return None

    # Intersect: transfer only where BOTH agree the region is skin (pose is
    # preserved, so this stays aligned); erode to avoid halo edges, then feather.
    core = (m_ref & m_gen).astype(np.uint8)
    if core.sum() < 500:
        return None
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (erode_px * 2 + 1, erode_px * 2 + 1))
    core = cv2.erode(core, k)
    alpha = cv2.GaussianBlur(core.astype(np.float32), (0, 0), feather_sigma)
    if alpha.max() < 0.05:
        return None

    skin_ref = (ref_rgb.astype(np.float32) * m_ref[:, :, None])
    src = np.where(m_ref[:, :, None], ref_rgb.astype(np.float32), gen_rgb.astype(np.float32))

    # Color-match the transferred skin to the generated neighborhood.
    ring = gen_rgb.astype(np.float32)
    m_src = core.astype(bool)
    m_t = ~core.astype(bool) & m_gen
    if m_t.sum() > 50:
        m_t = m_t & skin_mask(gen_rgb)
    if m_t.sum() > 50:
        mu_t = ring[m_t].mean(0)
        sd_t = ring[m_t].std(0) + 1e-3
        mu_s = src[m_src].mean(0) if m_src.any() else ring.reshape(-1, 3).mean(0)
        sd_s = src[m_src].std(0) + 1e-3 if m_src.any() else ring.reshape(-1, 3).std(0) + 1e-3
        gain = np.clip(sd_t / sd_s, 0.75, 1.35)
        src = np.clip((src - mu_s) * gain + mu_t, 0, 255)

    a = alpha[:, :, None]
    out = gen_rgb.astype(np.float32) * (1 - a) + src * a
    meta = {
        "skin_preserve": True,
        "skin_mask_px": int(m_gen.sum()),
        "transferred_px": int((core > 0).sum()),
    }
    return np.clip(out, 0, 255).astype(np.uint8), meta


# --- v76: body-drift QA (closes the gate hole that let v74 ship) --------------


def body_drift_metrics(ref_fg: np.ndarray, cand_fg: np.ndarray) -> Dict[str, Any]:
    """Compare person silhouettes between input and generated image.

    Returns iou, area_ratio, centroid_dy (fraction of ref person height),
    height_ratio. All ~1.0/0 when faithful. Low iou / area_ratio<~0.92 /
    height_ratio drift = the model re-imagined the body.
    """
    r = ref_fg.astype(bool)
    c = cand_fg.astype(bool)
    if not r.any() or not c.any():
        return {"ok": False, "reason": "no_person", "iou": 0.0}
    inter = float((r & c).sum())
    union = float((r | c).sum())
    iou = inter / union if union else 0.0
    area_ratio = float(c.sum()) / max(float(r.sum()), 1.0)
    ys_r = np.where(r.any(axis=1))[0]
    ys_c = np.where(c.any(axis=1))[0]
    h_r = float(ys_r.max() - ys_r.min() + 1)
    h_c = float(ys_c.max() - ys_c.min() + 1)
    height_ratio = h_c / h_r if h_r else 0.0
    cx_r = float(np.where(r)[1].mean())
    cx_c = float(np.where(c)[1].mean())
    centroid_dx = abs(cx_c - cx_r) / max(h_r, 1.0)
    return {
        "ok": True,
        "iou": round(iou, 4),
        "area_ratio": round(area_ratio, 4),
        "height_ratio": round(height_ratio, 4),
        "centroid_dx_frac": round(centroid_dx, 4),
    }


def body_drift_fail(metrics: Dict[str, Any], *, min_iou: float = 0.68, min_area: float = 0.82, max_area: float = 1.26, max_height_ratio: float = 1.12) -> bool:
    if not metrics.get("ok"):
        return True
    return bool(
        metrics["iou"] < min_iou
        or metrics["area_ratio"] < min_area
        or metrics["area_ratio"] > max_area
        or metrics["height_ratio"] > max_height_ratio
        or metrics["height_ratio"] < 1.0 / max_height_ratio
    )


# --- v81b: identity-metric calibration (J Part E) ----------------------------
#
# The 0.72 threshold was assumed, never calibrated. Calibration establishes:
#   floor  ("different identity") - cross-person cosines on reference faces
#   ceiling("same identity")      - self vs perturbed-self (augmented) cosines
# The operational threshold should sit well between the two distributions.


def _augment_selfies(rgb: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Photo-realistic perturbations that MUST NOT change identity: jpeg-ish
    recompression noise, mild color temp shift, small rotation. Used to sample
    the 'same person' cosine distribution."""
    if cv2 is None:
        return rgb, rgb, rgb
    out = []
    # 1) mild color-temperature shift (+/- 8% on B and R channels)
    m1 = rgb.astype(np.float32)
    m1[:, :, 0] = np.clip(m1[:, :, 0] * 1.08, 0, 255)
    m1[:, :, 2] = np.clip(m1[:, :, 2] * 0.92, 0, 255)
    out.append(m1.astype(np.uint8))
    # 2) small rotation (2 deg) with edge fill
    h, w = rgb.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), 2.0, 1.0)
    out.append(cv2.warpAffine(rgb, M, (w, h), borderMode=cv2.BORDER_REFLECT))
    # 3) mild compression simulation (downscale 0.8 + upscale)
    small = cv2.resize(rgb, (int(w * 0.8), int(h * 0.8)), interpolation=cv2.INTER_AREA)
    out.append(cv2.resize(small, (w, h), interpolation=cv2.INTER_LANCZOS4))
    return out[0], out[1], out[2]


def calibrate_identity(arcface: Any, rgb: np.ndarray) -> Dict[str, Any]:
    """Establish same-person / different-person cosine distributions for THIS
    subject using the actual deployed embedding system.

    same-person samples: original vs 3 augmented variants (plus self=1.0).
    different-person floor: compare against a *synthetic* counterface (strongly
    altered geometry/tone) — an approximation, clearly labeled as such; a true
    cross-person floor needs a second real subject, which single-upload QA
    cannot provide. Reported honestly as 'floor_approximate'.
    """
    meta: Dict[str, Any] = {"method": "buffalo_l_arcface_512d", "same": [], "floor_approximate": True}
    base = _face_embedding(arcface, rgb)
    if base is None:
        meta["error"] = "no_face_detected"
        return meta
    a1, a2, a3 = _augment_selfies(rgb)
    sims = [1.0]
    for aug in (a1, a2, a3):
        e = _face_embedding(arcface, aug)
        if e is not None:
            sims.append(float(np.clip(np.dot(base, e), -1.0, 1.0)))
    meta["same"] = [round(s, 4) for s in sims]
    meta["same_min"] = round(min(sims), 4)
    # approximate floor: heavy geometry+toning distort (clearly NOT identity-
    # preserving) — embeddings after these transforms sample the low side.
    if cv2 is not None:
        h, w = rgb.shape[:2]
        warped = cv2.warpAffine(rgb, cv2.getRotationMatrix2D((w/2, h/2), 12.0, 0.82), (w, h),
                                borderMode=cv2.BORDER_REFLECT)
        warped = cv2.resize(warped, (w//2, h//2), interpolation=cv2.INTER_AREA)
        warped = cv2.resize(warped, (w, h), interpolation=cv2.INTER_LANCZOS4)
        e = _face_embedding(arcface, warped)
        if e is not None:
            meta["floor_approx"] = round(float(np.clip(np.dot(base, e), -1.0, 1.0)), 4)
    # recommended operational threshold: midpoint between observed same-min
    # and floor (if floor unavailable, same-min minus safety margin)
    if "floor_approx" in meta:
        meta["recommended_threshold"] = round((meta["same_min"] + meta["floor_approx"]) / 2.0, 4)
    else:
        meta["recommended_threshold"] = round(meta["same_min"] - 0.05, 4)
    return meta


# --- v81c: Stage F - localized facial refinement (supported 2-pass workflow) --
#
# J Part F: "Do not simply paste the original face onto the output without
# correcting lighting, color, scale, and local context." The blind composite
# (composite_face_preserve) is the fallback; the preferred path is a SECOND
# Qwen edit pass conditioned on [generated_image, original_face_crop] with an
# explicit face-restore instruction — native multi-image conditioning doing
# region-aware work — then mask-guided compositing of ONLY the face region
# (feathered, color-matched), followed by identity revalidation.


FACE_REFINE_PROMPT = (
    "Image 1 is the main photograph. Image 2 is a high-detail reference of the SAME man's face "
    "taken from the original photo session. Task: refine ONLY the face in Image 1 so it matches "
    "the facial identity, bone structure, beard pattern, skin texture and complexion of the man "
    "in Image 2 — as if the same photograph were retouched by a professional. Keep Image 1's "
    "lighting direction, color grade, pose, body, clothing, background and framing EXACTLY as "
    "they are. Change nothing outside the face and immediate hairline. The result must read as "
    "one coherent photograph with natural, realistic skin texture - not a composited face."
)


def detect_face_box(arcface: Any, rgb: np.ndarray, pad: float = 0.35) -> Optional[Tuple[int, int, int, int]]:
    """Face bbox (x0,y0,x1,y1) with generous padding, clamped to frame."""
    rec = _face_record(arcface, rgb) if "_face_record" in globals() else None
    if rec is None:
        # _face_record may not be loaded yet (defined below); inline fallback
        try:
            faces = arcface.get(np.ascontiguousarray(rgb[:, :, ::-1]))
        except Exception:
            return None
        if not faces:
            return None
        faces = sorted(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]), reverse=True)
        bx1, by1, bx2, by2 = [float(v) for v in faces[0].bbox]
    else:
        (bx1, by1, bx2, by2), _ = rec
    h, w = rgb.shape[:2]
    fw, fh = bx2 - bx1, by2 - by1
    x0 = max(0, int(bx1 - fw * pad))
    y0 = max(0, int(by1 - fh * pad))
    x1 = min(w, int(bx2 + fw * pad))
    y1 = min(h, int(by2 + fh * pad * 1.3))
    if x1 - x0 < 24 or y1 - y0 < 24:
        return None
    return (x0, y0, x1, y1)


def composite_face_region(
    gen_rgb: np.ndarray,
    refined_rgb: np.ndarray,
    box: Tuple[int, int, int, int],
    feather_frac: float = 0.22,
) -> np.ndarray:
    """Paste the face region of `refined` back into `gen` with a feathered,
    color-matched blend. Localized: everything outside the box is untouched."""
    if cv2 is None:
        return gen_rgb
    x0, y0, x1, y1 = box
    region_gen = gen_rgb[y0:y1, x0:x1].astype(np.float32)
    region_ref = refined_rgb[y0:y1, x0:x1].astype(np.float32)
    # color-match refined region stats to gen region (tone continuity)
    mu_g, sd_g = region_gen.reshape(-1, 3).mean(0), region_gen.reshape(-1, 3).std(0) + 1e-3
    mu_r, sd_r = region_ref.reshape(-1, 3).mean(0), region_ref.reshape(-1, 3).std(0) + 1e-3
    gain = np.clip(sd_g / sd_r, 0.7, 1.4)
    matched = np.clip((region_ref - mu_r) * gain + mu_g, 0, 255)
    mask = np.zeros((y1 - y0, x1 - x0), np.float32)
    cv2.ellipse(mask, ((x1 - x0) // 2, (y1 - y0) // 2),
                (int((x1 - x0) * 0.48), int((y1 - y0) * 0.48)), 0, 0, 360, 1.0, -1)
    sigma = max(3.0, float(min(x1 - x0, y1 - y0)) * feather_frac)
    mask = cv2.GaussianBlur(mask, (0, 0), sigma)[:, :, None]
    out = gen_rgb.astype(np.float32).copy()
    blended = region_gen * (1 - mask) + matched * mask
    out[y0:y1, x0:x1] = blended
    return np.clip(out, 0, 255).astype(np.uint8)
