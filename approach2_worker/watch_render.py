"""Watches v1 engine-side handlers: `watch_plate_segmentation` + `watch_render`.

Job contracts (app side, mirrored in ai-wardrobe `app/staged/services/`:
`watchSegmentation.ts`, `watchJobs.ts`, `watchApplyFlow.ts`,
`watchCardHydration.ts`, `watchRenderGate.ts`):

  watch_plate_segmentation payload:
      user_ref          : str   (REQUIRED; must match `auth_<uid>`)
      avatar_id         : str   (REQUIRED; owning avatar scope)
      subject_id        : str   (optional)
      watch_id          : str   (REQUIRED; stable client/db identifier, e.g. `w_<uuid>`)
      source_image_uri  : str   (REQUIRED; worker-downloadable watch photo URL or r2:// URI)
      watch_style_id    : str   (optional; catalog taxonomy hint from watch_styles.py)
      case_mm           : float (optional; dial diameter in mm, clamped 26.0..52.0, default 40.0)
      outputs           : dict  (optional; override `{ watch_plate_uri: "watch_assets/<user_ref>/<watch_id>/plate.png" }`)

  watch_plate_segmentation result:
      {
        "status": "complete" | "failed",
        "stage": "complete" | "failed",
        "render_uri": "<watch_plate_uri>" | None,
        "result": {
          "avatar_id": str,
          "watch_id": str,
          "watch_plate": {
            "watch_plate_uri": str,
            "width_px": int,
            "height_px": int,
            "fg_coverage": float,
            "dial_aspect_ratio": float,
            "method": "birefnet_watch_plate_v1"
          }
        },
        "error": None | "WATCH_SEGMENT_AUTH_REQUIRED" | "WATCH_SEGMENT_MISSING_AVATAR_ID"
                      | "WATCH_SEGMENT_MISSING_WATCH_ID" | "WATCH_SEGMENT_MISSING_SOURCE_IMAGE"
                      | "WATCH_SEGMENT_SOURCE_UNREADABLE" | "WATCH_SEGMENT_LOW_QUALITY"
                      | "WATCH_SEGMENTATION_FAILED"
      }

  watch_render payload:
      user_ref          : str   (REQUIRED; must match `auth_<uid>`)
      avatar_id         : str   (REQUIRED)
      subject_id        : str   (optional)
      watch_id          : str   (REQUIRED)
      watch_plate_uri   : str   (REQUIRED; plated RGBA watch PNG URI)
      base_avatar_uri   : str   (REQUIRED; posed avatar PNG URI, typically wrist_show)
      pose_id           : str   (optional; default `"wrist_show"`, normalized via `poses.normalize_pose_id`)
      wrist             : str   (optional; `"left"` | `"right"`, default `"left"`)
      watch_style_id    : str   (optional; resolved via `watch_styles.resolve_watch_style`)
      case_mm           : float (optional; default 40.0, scales prompt proportion hint)
      seam_check        : bool  (optional; default True)
      seed              : int   (optional; default 42)

  watch_render result:
      {
        "status": "complete" | "failed",
        "stage": "complete" | "failed_seam_check" | "failed",
        "render_uri": "<watch_render_uri>" | None,
        "inter_pass_qa": { "watch_seam": { "pass": bool, "checks": [...] } },
        "result": {
          "watch_render_uri": str,
          "watch_layer_uri": str | None,
          "watch_plate_uri": str,
          "seam_check": bool,
          "attempts": int,
          "render_mode": "qwen_multiref_edit",
          "watch_id": str,
          "pose_id": str,
          "wrist": "left" | "right",
          "user_ref": str
        },
        "error": None | "WATCH_RENDER_AUTH_REQUIRED" | "WATCH_RENDER_MISSING_AVATAR_ID"
                      | "WATCH_RENDER_MISSING_WATCH_ID" | "WATCH_RENDER_MISSING_PLATE"
                      | "WATCH_RENDER_MISSING_BASE_AVATAR" | "WATCH_RENDER_UNKNOWN_POSE"
                      | "WATCH_RENDER_UNKNOWN_STYLE" | "WATCH_RENDER_BASE_UNREADABLE"
                      | "WATCH_RENDER_PLATE_UNREADABLE" | "WATCH_RENDER_GENERATION_FAILED"
                      | "WATCH_SEAM_CHECK_FAILED"
      }

Zero new model weights: reuses PerceptionSuite (BiRefNet matte, SegFormer parse,
DWPose wrist/elbow keypoints) and Track1QwenEngine._run_multiref_edit (`ref_mode="multi"`,
`quant_mode="int8"`, `lightning_scheduler=True`). Hard `auth_<uid>` privacy gate enforced
on both handlers before touching storage or models.
"""

from __future__ import annotations

import os
import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

from . import poses
from .hair_render import _identity_cosine, _load_image_rgb, is_auth_user_ref
from .watch_styles import resolve_watch_style

WATCH_SEAM_MIN_IDENTITY_COSINE: float = 0.65
# v110 seam-gate recalibration (hair v103 remap, calibrated on the 2026-12-30
# serialized smoke diagnostics: jobs/6043d1b1 (coherent int8 render, watch
# correctly placed, visually verified) vs jobs/a003b633 (true whole-frame
# NF4 mosaic)). The old whole-frame body/cuff metrics read global re-encoding
# noise (the 1024 render was up-sampled into the razor-sharp 2443px base and
# diffed there) and rejected the GOOD render. Remap, mirroring hair v103:
#   - like-for-like comparison at the render's NATIVE canvas (base + matte
#     resampled to out dims; anchor radius scaled accordingly)
#   - body/noise preservation is measured OUTSIDE the base person matte (the
#     `non_wrist_body_preservation` check keeps its name for app/ops parity;
#     calibration: coherent render 0.059 vs mosaic 0.244 -> max 0.12)
#   - wrist_cuff_continuity stays a LOCAL fg-masked annulus around the wrist
#     ROI, now at render scale (good 0.089 vs mosaic 0.138; max kept 0.14)
#   - wrist_roi_presence keeps only its no-op FLOOR (unchanged 0.04); no
#     ceiling: a high-contrast watch legitimately produces large local delta
# Thresholds sit strictly inside the calibrated separation gaps.
# identity_arcface is UNCHANGED (0.65, pose-floor clamped >= 0.45).
WATCH_SEAM_MAX_CUFF_DELTA_MEAN: float = 0.14
WATCH_SEAM_MAX_BG_DELTA_MEAN: float = 0.12
WATCH_MIN_WRIST_ROI_DELTA: float = 0.04
WATCH_RENDER_SEAM_RETRY_SEED_OFFSET: int = 137

# v111 cuff-edit policy (J decision 2026-12-31: design (b) + geometric
# roll-limit; NOT a raised pixel cap).
#
# The v110 cuff metric cannot distinguish an AUTHORIZED cuff edit (the prompt
# itself asks Qwen to tuck/roll the cuff ~2cm so the watch sits visible) from
# unauthorized fabric damage inside the edit zone — job eaa1fafd's over-rolled
# cuff scored a PASSABLE 0.108 inside the 1.0R..2.2R annulus. Per J:\# the gate is now ZONE-SPLIT by policy:
#
#   strict_sleeve (DEFAULT — fallback per J's clause 3):
#     The CPU calibration of the SegFormer roll measurement FAILED (see
#     `_measure_cuff_roll_cm` docstring): rolled cuff fabric is still parsed
#     as `upper_clothes` (0% bare-arm pixels in the whole corpus), the
#     thin-band->full-fabric transition scan yielded anatomically impossible
#     magnitudes in base-anchored corridors, and both smoke renders re-pose
#     the forearm so base-anchored corridors cannot anchor absolute roll-cm
#     without render-side DWPose re-alignment. Nothing is relaxed: the prompt
#     LOCKS the sleeve cuff pixel-exactly as Picture 1 (no roll requested,
#     so no authorized-edit zone exists) and the v110 pixel gate applies over
#     the FULL annulus. A GPU-verified live calibration is required before
#     flipping this flag — that is the human-review handoff.
#
#   roll_limit (J's approved design (b) + roll-limit; flag-gated):
#     Inside the authorized cuff-edit zone the pixel metric is REPLACED by a
#     geometric roll-limit measured with SegFormer cuff lines + DWPose
#     elbow->wrist axes (see `_measure_cuff_roll_cm`); the pixel annulus
#     masks OUT the edit zone and keeps its 0.14 cap on the remainder.
#     Discovered measurement-unavailability at runtime falls back to
#     strict_sleeve behavior (prompt lock + full-annulus pixel gate) with
#     `cuff_policy_fallback` recorded — never a relaxation.
WATCH_CUFF_POLICY: str = "strict_sleeve"  # | "roll_limit"
WATCH_CUFF_MAX_ROLL_CM: float = 3.0  # 1.5x the instructed 2cm roll
# Authorized cuff-edit zone geometry (fractions of the wrist-anchor radius R):
WATCH_CUFF_EDIT_ZONE_INNER: float = 0.55  # covers watch case + strap contact
WATCH_CUFF_EDIT_ZONE_OUTER: float = 1.75  # distal edge of instructed 2cm tuck
# SegFormer upper-clothes class id (mirrors perception.SEGFORMER_UPPER_CLOTHES;
# duplicated to keep this module import-light for CPU tests)
WATCH_SEGFORMER_UPPER_CLOTHES: int = 4
# Roll measurement corridor params — see _measure_cuff_roll_cm docstring.
WATCH_ROLL_SLAB_THRESHOLD_FRAC: float = 0.50  # of BASE corridor median slab coverage
WATCH_ROLL_MIN_CORRIDOR_SLAB_PX: int = 40
WATCH_ROLL_MAX_PROXIMAL_FRAC: float = 1.05  # corridor t bound vs elbow distance


def _effective_cuff_policy() -> str:
    """Resolve the cuff-edit policy: module default, env override, safe fallback.

    WATCH_CUFF_POLICY env may select `roll_limit`; anything unknown/blank
    resolves to the safe strict_sleeve default (never a relaxation).
    """
    env = str(os.environ.get("WATCH_CUFF_POLICY", "") or "").strip().lower()
    if env in ("strict_sleeve", "roll_limit"):
        return env
    return WATCH_CUFF_POLICY if WATCH_CUFF_POLICY in ("strict_sleeve", "roll_limit") else "strict_sleeve"


def _measure_cuff_roll_cm(
    perc_base: Any,
    perc_out: Any,
    anchor: Tuple[float, float, int, Optional[float]],
    image_shape: Tuple[int, int],
    wrist: str,
) -> Optional[float]:
    """Geometric cuff-roll measurement (v111 `roll_limit` policy path).

    Implements J's 2026-12-31 approved design (b) + roll-limit: measure the
    cuff-line displacement along the forearm axis between base pose and
    render, in centimeters, using:
      - SegFormer upper-clothes masks (perc.parsing_map == WATCH_SEGFORMER_UPPER_CLOTHES)
        in a corridor along the DWPose elbow->wrist axis (bounded
        WATCH_ROLL_MAX_PROXIMAL_FRAC * elbow distance, half-width 0.6*R),
      - the cuff line = distal-most axial slab with substantial fabric
        coverage (slab >= WATCH_ROLL_SLAB_THRESHOLD_FRAC of the base
        corridor median),
      - displacement converted via px->cm scale from body height (175cm
        reference), each image measured in its OWN frame with its OWN
        DWPose wrist/elbow anchors (render-side re-anchoring is required —
        fixed base corridors produced implausible magnitudes in CPU
        calibration).

    CPU CALIBRATION VERDICT (2026-12-31, corpus in workspace/tmp_watch_cal —
    the reason this path is NOT the default):
      Rolled cuff fabric is still parsed by SegFormer as `upper_clothes`
      (0% bare-arm pixels in all four corpus images), so there is no
      fabric<->skin boundary at the roll site; the distal-edge scan then
      reads the ROLL SITE ITSELF as the cuff (GOOD render: false ~26-30cm
      roll), and on the NF4 mosaic the parse is garbled (roll reads
      negative -> would PASS). Detection is UNRELIABLE per J's clause 3:
      do not relax anything; run the strict_sleeve fallback and stop for
      human review. This function stays for the GPU-verified live
      re-calibration before the policy flag is flipped.

    Returns displacement in cm (positive = cuff receded proximally), or
    None when either parse lacks a localized cuff line (caller must fall
    back to strict_sleeve behavior — never a relaxation).
    """
    if perc_base is None or perc_out is None or anchor is None:
        return None
    try:
        pb = np.asarray(getattr(perc_base, "parsing_map"), dtype=np.int32)
        po = np.asarray(getattr(perc_out, "parsing_map"), dtype=np.int32)
    except Exception:
        return None
    if pb.ndim != 2 or po.ndim != 2:
        return None

    cx, cy, radius, body_h = anchor
    kps = getattr(perc_base, "keypoints", None) or {}
    w_pt = kps.get(f"{wrist}_wrist")
    e_pt = kps.get(f"{wrist}_elbow")
    if not isinstance(w_pt, (tuple, list)) or not isinstance(e_pt, (tuple, list)):
        return None
    try:
        wx, wy = float(w_pt[0]), float(w_pt[1])
        ex, ey = float(e_pt[0]), float(e_pt[1])
    except (TypeError, ValueError):
        return None
    axis = float(np.hypot(ex - wx, ey - wy))
    if axis < 24.0 or radius < 12.0:
        return None
    ux, uy = (ex - wx) / axis, (ey - wy) / axis

    # px -> cm scale from body height (175cm anatomical reference), per frame.
    def _px_per_cm(perc: Any, arr: np.ndarray) -> Optional[float]:
        bh = getattr(perc, "body_height_px", None)
        if isinstance(bh, (int, float)) and float(bh) > 64.0:
            return float(bh) / 175.0
        # matte bbox fallback at this frame's scale
        matte = getattr(perc, "foreground_matte", None)
        if matte is not None:
            try:
                m = np.asarray(matte, dtype=np.float32)
                if m.shape[:2] == arr.shape[:2]:
                    ys = np.where(m > 0.5)[0]
                    span = float(ys.max() - ys.min())
                    if span > 64.0:
                        return span / 175.0
            except Exception:
                pass
        return None

    base_ppcm = _px_per_cm(perc_base, pb)
    out_ppcm = _px_per_cm(perc_out, po)
    if base_ppcm is None or out_ppcm is None:
        return None

    max_t = int(axis * WATCH_ROLL_MAX_PROXIMAL_FRAC)
    half = max(8.0, 0.6 * float(radius))
    corr_w = pb.shape[1]
    corr_h = pb.shape[0]

    def _cuff_line(p_arr: np.ndarray, frame_w: int, frame_h: int) -> Optional[float]:
        # corridor at THIS frame's own wrist/elbow coords, scaled if needed
        if (frame_w, frame_h) == (corr_w, corr_h):
            wx_f, wy_f, ex_f, ey_f = wx, wy, ex, ey
        else:
            sx = frame_w / float(corr_w)
            sy = frame_h / float(corr_h)
            s = max(sx, sy)
            wx_f, wy_f, ex_f, ey_f = wx * sx, wy * sy, ex * sx, ey * sy
        axis_f = float(np.hypot(ex_f - wx_f, ey_f - wy_f))
        if axis_f < 16.0:
            return None
        ux_f, uy_f = (ex_f - wx_f) / axis_f, (ey_f - wy_f) / axis_f
        yy, xx = np.ogrid[:frame_h, :frame_w]
        t = (xx - wx_f) * ux_f + (yy - wy_f) * uy_f
        p = np.abs((xx - wx_f) * uy_f - (yy - wy_f) * ux_f)
        max_tf = int(axis_f * WATCH_ROLL_MAX_PROXIMAL_FRAC)
        sleeve = (p_arr == WATCH_SEGFORMER_UPPER_CLOTHES) & (t >= -0.5 * radius) & (t <= max_tf) & (p <= half)
        slab_px = 3
        ts = list(range(int(-0.5 * radius), max_tf, slab_px))
        counts = np.array([int((sleeve & (t >= tt) & (t < tt + slab_px)).sum()) for tt in ts], dtype=float)
        if counts.sum() < WATCH_ROLL_MIN_CORRIDOR_SLAB_PX:
            return None
        med = float(np.median(counts[counts > 0]))
        thr = max(24.0, WATCH_ROLL_SLAB_THRESHOLD_FRAC * med)
        cuff = next((tt for tt, c in zip(ts, counts) if c >= thr), None)
        return float(cuff) if cuff is not None else None

    cuff_base = _cuff_line(pb, pb.shape[1], pb.shape[0])
    cuff_out = _cuff_line(po, po.shape[1], po.shape[0])
    if cuff_base is None or cuff_out is None:
        return None

    roll_px_base = cuff_base - (-0.5 * radius)  # distance from wrist-side corridor start
    roll_px_out = cuff_out - (-0.5 * radius)
    roll_cm = roll_px_out / out_ppcm - roll_px_base / base_ppcm
    return float(roll_cm)
WATCH_PLATE_MIN_DIM: int = 768
WATCH_PLATE_MAX_DIM: int = 1024
WATCH_SEGMENT_FG_MIN: float = 0.015
WATCH_SEGMENT_FG_MAX: float = 0.97

# SegFormer-Clothes label IDs used for sleeve detection near target wrist
_SEGFORMER_SLEEVE_CLASSES = (4, 7)  # UPPER_CLOTHES, DRESS


def _sanitize_segment(raw: str, *, fallback: str = "item", max_len: int = 64) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_-]", "_", str(raw or "").strip())[:max_len]
    return cleaned or fallback


def _clamp_case_mm(raw: Any) -> float:
    try:
        val = float(raw)
        if not np.isfinite(val):
            return 40.0
    except (TypeError, ValueError):
        return 40.0
    return max(26.0, min(52.0, val))


def _flatten_rgba_on_white(arr: np.ndarray) -> np.ndarray:
    """Flatten an RGBA array onto studio white `(255, 255, 255)` for 3-channel VAE input."""
    if arr.ndim == 3 and arr.shape[2] == 4:
        alpha = arr[:, :, 3:4].astype(np.float32) / 255.0
        white = np.full_like(arr[:, :, :3].astype(np.float32), 255.0)
        flat = arr[:, :, :3].astype(np.float32) * alpha + white * (1.0 - alpha)
        return np.clip(np.round(flat), 0, 255).astype(np.uint8)
    return np.ascontiguousarray(arr[:, :, :3].astype(np.uint8))


def _morphological_close_and_fill(fg_mask: np.ndarray) -> np.ndarray:
    """Apply 3x3 morphological closing + largest connected component hole fill.

    Seals dark-dial / black-strap holes and crystal glare cutouts without eroding lugs.
    """
    fg = np.asarray(fg_mask, dtype=bool)
    if fg.size == 0 or not np.any(fg):
        return fg
    try:
        from scipy.ndimage import binary_closing, binary_fill_holes, label  # type: ignore

        structure = np.ones((3, 3), dtype=bool)
        closed = binary_closing(fg, structure=structure)
        labeled, n_comp = label(closed)
        if n_comp > 0:
            counts = np.bincount(labeled.ravel())
            counts[0] = 0
            largest_id = int(np.argmax(counts))
            if largest_id > 0:
                closed = labeled == largest_id
        filled = binary_fill_holes(closed)
        return np.asarray(filled, dtype=bool)
    except Exception:
        # Pure-numpy 3x3 morphological closing fallback (dilate then erode)
        padded = np.pad(fg, 1, mode="constant", constant_values=False)
        dilated = np.zeros_like(fg, dtype=bool)
        for dy in range(3):
            for dx in range(3):
                dilated |= padded[dy : dy + fg.shape[0], dx : dx + fg.shape[1]]
        padded_d = np.pad(dilated, 1, mode="constant", constant_values=True)
        eroded = np.ones_like(fg, dtype=bool)
        for dy in range(3):
            for dx in range(3):
                eroded &= padded_d[dy : dy + fg.shape[0], dx : dx + fg.shape[1]]
        return eroded


def _lift_low_light_rgb(rgb: np.ndarray, fg_mask: np.ndarray) -> np.ndarray:
    """Apply bounded highlight-safe gamma lift if watch foreground is severely underexposed."""
    if not np.any(fg_mask):
        return rgb
    fg_pixels = rgb[fg_mask].astype(np.float32)
    luma = 0.299 * fg_pixels[:, 0] + 0.587 * fg_pixels[:, 1] + 0.114 * fg_pixels[:, 2]
    mean_luma = float(np.mean(luma))
    if mean_luma >= 55.0:
        return rgb
    gamma = max(0.75, min(1.0, 0.75 + 0.25 * (mean_luma / 55.0)))
    lifted = np.power(np.clip(rgb.astype(np.float32) / 255.0, 0.0, 1.0), gamma) * 255.0
    return np.clip(np.round(lifted), 0, 255).astype(np.uint8)


def _extract_perception(worker: Any, rgb: np.ndarray) -> Any:
    perc_obj = getattr(worker, "perception", None)
    if perc_obj is None:
        return None
    if hasattr(perc_obj, "analyze_person") and callable(perc_obj.analyze_person):
        return perc_obj.analyze_person(rgb[:, :, :3])
    if hasattr(perc_obj, "segment_foreground") and callable(perc_obj.segment_foreground):
        matte = perc_obj.segment_foreground(rgb[:, :, :3])
        return type("_SimplePerc", (), {"foreground_matte": matte, "keypoints": {}})()
    return perc_obj


def _body_height_from_perc(perc_base: Any, image_h: int) -> Optional[float]:
    if perc_base is None:
        return None
    bh = getattr(perc_base, "body_height_px", None)
    if isinstance(bh, (int, float)) and float(bh) > 16.0:
        return float(bh)
    kps = getattr(perc_base, "keypoints", None) or {}
    ys_kp: List[float] = []
    for val in kps.values():
        if isinstance(val, (tuple, list)) and len(val) >= 2:
            try:
                y = float(val[1])
                if np.isfinite(y) and y >= 0.0:
                    ys_kp.append(y)
            except (TypeError, ValueError):
                pass
    matte = getattr(perc_base, "foreground_matte", None)
    if matte is not None:
        try:
            ys_fg = np.where(np.asarray(matte, dtype=np.float32) > 0.5)[0]
            if len(ys_fg) >= 16:
                span = float(int(ys_fg.max()) - int(ys_fg.min()))
                if span > 16.0:
                    return span
        except Exception:
            pass
    if len(ys_kp) >= 2:
        span = max(ys_kp) - min(ys_kp)
        if span > 16.0:
            return float(span)
    return None


def _resolve_wrist_anchor(
    perc_base: Any,
    wrist: str,
    image_h: int,
) -> Optional[Tuple[float, float, int, Optional[float]]]:
    """Return `(cx, cy, R, body_height_px)` for target wrist, or None if unavailable."""
    if perc_base is None:
        return None
    kps = getattr(perc_base, "keypoints", None) or {}
    wrist_key = f"{wrist}_wrist"
    elbow_key = f"{wrist}_elbow"
    w_pt = kps.get(wrist_key)
    if not isinstance(w_pt, (tuple, list)) or len(w_pt) < 2:
        return None
    try:
        wx, wy = float(w_pt[0]), float(w_pt[1])
        if not (np.isfinite(wx) and np.isfinite(wy)):
            return None
    except (TypeError, ValueError):
        return None

    cx, cy = wx, wy
    e_pt = kps.get(elbow_key)
    if isinstance(e_pt, (tuple, list)) and len(e_pt) >= 2:
        try:
            ex, ey = float(e_pt[0]), float(e_pt[1])
            if np.isfinite(ex) and np.isfinite(ey):
                cx = wx + 0.15 * (ex - wx)
                cy = wy + 0.15 * (ey - wy)
        except (TypeError, ValueError):
            pass

    body_height_px = _body_height_from_perc(perc_base, image_h)
    if body_height_px is not None and body_height_px > 0:
        radius = max(24, int(round(0.055 * body_height_px)))
    else:
        radius = max(24, int(round(0.045 * float(max(1, image_h)))))
    return (cx, cy, radius, body_height_px)


def _detect_sleeve_near_wrist(
    perc_base: Any,
    anchor: Optional[Tuple[float, float, int, Optional[float]]],
    image_shape: Tuple[int, int],
) -> bool:
    if perc_base is None or anchor is None:
        return False
    parsing = getattr(perc_base, "parsing_map", None)
    if parsing is None:
        return False
    try:
        p_arr = np.asarray(parsing)
        if p_arr.ndim != 2 or p_arr.shape != image_shape:
            return False
        cx, cy, radius, body_h = anchor
        check_r = max(float(radius) * 0.8, 0.04 * float(body_h)) if body_h else float(radius) * 0.8
        h, w = image_shape
        yy, xx = np.ogrid[:h, :w]
        roi = ((xx - cx) ** 2 + (yy - cy) ** 2) <= (check_r ** 2)
        roi_count = int(roi.sum())
        if roi_count < 8:
            return False
        sleeve = np.isin(p_arr, _SEGFORMER_SLEEVE_CLASSES)
        return float((sleeve & roi).sum()) / float(roi_count) >= 0.10
    except Exception:
        return False


def _case_mm_proportion_hint(case_mm: float) -> str:
    if case_mm <= 36.0:
        return f"compact classic ~{case_mm:.0f}mm proportion covering ~55% of wrist width"
    if case_mm <= 42.0:
        return f"balanced standard ~{case_mm:.0f}mm proportion covering ~65% of wrist width"
    return f"bold sport ~{case_mm:.0f}mm proportion covering ~75% of wrist width"


def _watch_prompt(
    *,
    wrist: str,
    case_mm: float,
    style: Optional[Dict[str, Any]] = None,
    sleeve_near_wrist: bool = False,
    cuff_policy: str = "strict_sleeve",
) -> str:
    """Build the 2-ref Qwen prompt placing Picture 2's watch onto Picture 1's wrist.

    Cuff policy (J decision 2026-12-31):
      - strict_sleeve (default): the cuff is NOT an authorized edit — the prompt
        LOCKS the sleeve cuff exactly as Picture 1 (no roll/tuck requested), so
        the v110 pixel gate is valid over the FULL annulus.
      - roll_limit: the ~2cm cuff tuck IS authorized inside the edit zone; the
        prompt requests it and the gate replaces the in-zone pixel metric with
        the geometric roll-limit.
    """
    prop_hint = _case_mm_proportion_hint(case_mm)
    other_wrist = "right" if wrist == "left" else "left"
    style_hint = str((style or {}).get("prompt_hint") or "").strip()
    style_clause = f" Watch styling detail: {style_hint}" if style_hint else ""
    sleeve_clause = ""
    if cuff_policy == "roll_limit" and sleeve_near_wrist:
        sleeve_clause = (
            " Sleeve cuff handling: tuck the sleeve cuff edge cleanly just behind the watch case "
            "so the watch dial and lugs sit clearly visible at the wrist without distorting the "
            "sleeve color or fabric."
        )
    elif sleeve_near_wrist or cuff_policy != "roll_limit":
        sleeve_clause = (
            " Sleeve handling: keep the sleeve cuff in its EXACT Picture-1 position, shape, and "
            "color — do NOT roll, tuck, shorten, push up, or reposition the sleeve fabric. If the "
            "cuff covers the wrist, render the watch face and strap visible over/around the cuff "
            "fabric exactly as a watch worn over a sleeve cuff."
        )
    return (
        f"Place the exact timepiece from Picture 2 onto the person's {wrist} wrist from Picture 1. "
        "Wrap the watch strap or bracelet anatomically around the wrist circumference with a "
        "natural contact shadow against the skin and realistic metallic/glass specular reflections "
        "matching Picture 1's studio lighting while preserving the subject's exact skin tone. "
        f"Render the watch at a realistic {prop_hint} (never oversized). "
        f"Replace any pre-existing watch on the {wrist} wrist with Picture 2's watch while leaving "
        f"the {other_wrist} wrist completely untouched."
        f"{style_clause}{sleeve_clause} "
        "Keep the face, hair, clothing, pose, hands, fingers, opposite wrist, camera framing, "
        "subject scale, and plain #EEF0F3 studio backdrop pixel-identical to Picture 1."
    )


def _foreground_mask_for_base(base: np.ndarray, perc_base: Any) -> np.ndarray:
    hb, wb = base.shape[:2]
    matte = getattr(perc_base, "foreground_matte", None) if perc_base is not None else None
    if matte is not None:
        m = np.asarray(matte, dtype=np.float32)
        if m.shape[:2] == (hb, wb):
            fg = m > 0.5
            if int(fg.sum()) >= 64:
                return fg
    if base.ndim == 3 and base.shape[2] == 4:
        fg = base[:, :, 3] >= 128
        if int(fg.sum()) >= 64:
            return fg
    fg = (base[:, :, :3].astype(np.float32) < 245.0).any(axis=2)
    if int(fg.sum()) >= 64:
        return fg
    return np.ones((hb, wb), dtype=bool)


def _run_wrist_seam_check(
    engine: Any,
    base: np.ndarray,
    out: np.ndarray,
    perc_base: Any,
    *,
    wrist: str = "left",
    pose_spec: Optional[poses.PoseSpec] = None,
    cuff_policy: str = "strict_sleeve",
    perc_out: Any = None,
) -> Dict[str, Any]:
    """Deterministic wrist seam gate (v110 remap — hair v103 analog):
      1. identity_arcface >= max(0.45, min(0.65, pose_spec.arcface_min_cosine))
         (UNCHANGED from spec — the face must never drift)
      2. wrist_cuff_continuity  : LOCAL annulus (1.0R..2.2R) around the wrist,
         masked to the base person matte, compared at the render's NATIVE
         canvas (base + matte resampled to `out` dims) <= 0.14
      3. non_wrist_body_preservation : OUTSIDE-foreground mean |ΔRGB| (mosaic /
         quant-noise region; name kept for ops parity, semantics now outside
         the person rather than far-inside the body) <= 0.12
      4. wrist_roi_presence : fg-masked mean |ΔRGB| inside 1.0R >= 0.04
         (no-op detector only; no ceiling — a high-contrast watch is a PASS)

    All three ΔRGB checks are like-for-like at the render's native canvas: the
    v109 gate diffed a ~1024px render against the multi-megapixel base, so
    up-sampling blur alone pushed every band over threshold. Calibration
    corpus (2026-12-30 smoke): coherent int8 render scores
    (cuff 0.089 / outside-fg 0.059) vs real NF4 mosaic
    (cuff 0.138 / outside-fg 0.244).
    """
    hb, wb = base.shape[:2]
    if hb == 0 or wb == 0 or out is None or out.size == 0:
        return {
            "pass": False,
            "checks": [{"name": "wrist_keypoint_available", "value": False, "required": True}],
            "reason": "WATCH_RENDER_WRIST_NOT_VISIBLE",
        }

    anchor = _resolve_wrist_anchor(perc_base, wrist, hb)
    if anchor is None:
        return {
            "pass": False,
            "checks": [{"name": "wrist_keypoint_available", "value": False, "required": True}],
            "reason": "WATCH_RENDER_WRIST_NOT_VISIBLE",
        }

    cx_full, cy_full, radius, _ = anchor
    base_rgb_full = _flatten_rgba_on_white(base).astype(np.float32)
    out_rgb_u8 = _flatten_rgba_on_white(out)
    oh, ow = out_rgb_u8.shape[:2]

    # v110 remap: compare like-for-like at the render's NATIVE canvas.
    # Qwen regenerates at <=1024px; diffing that against the multi-MP base
    # measures up-sampling blur (good renders read ~0.24 on far-body).
    if (oh, ow) != (hb, wb):
        diff_h, diff_w = oh, ow
        base_cmp = np.array(
            Image.fromarray(base_rgb_full.astype(np.uint8)).resize((ow, oh), Image.BILINEAR),
            dtype=np.float32,
        )
    else:
        diff_h, diff_w = hb, wb
        base_cmp = base_rgb_full

    # Matte: exact BiRefNet matte when available at base scale; otherwise a
    # backdrop-color distance mask at the comparison scale (posed avatars are
    # #EEF0F3-backdrop plates by construction). Resample an exact matte if the
    # sizes disagree.
    matte_full = getattr(perc_base, "foreground_matte", None) if perc_base is not None else None
    fg_cmp: Optional[np.ndarray] = None
    if matte_full is not None:
        m = np.asarray(matte_full, dtype=np.float32)
        if m.shape[:2] == (diff_h, diff_w):
            fg_cmp = m > 0.5
        elif m.shape[:2] == (hb, wb) and (diff_h, diff_w) != (hb, wb):
            m_r = np.array(
                Image.fromarray((m * 255.0).astype(np.uint8)).resize((ow, oh), Image.BILINEAR),
                dtype=np.float32,
            )
            fg_cmp = m_r > 127.0
    if fg_cmp is None or int(fg_cmp.sum()) < 256:
        corners = np.concatenate(
            [
                base_cmp[:32, :32].reshape(-1, 3),
                base_cmp[:32, -32:].reshape(-1, 3),
                base_cmp[-32:, :32].reshape(-1, 3),
                base_cmp[-32:, -32:].reshape(-1, 3),
            ]
        )
        bg_color = np.median(corners, axis=0)
        dist_bg = np.sqrt(((base_cmp - bg_color) ** 2).sum(axis=2))
        fg_cmp = dist_bg > 24.0
        if int(fg_cmp.sum()) < 256:  # degenerate backdrop -> whole-frame mask
            fg_cmp = np.ones((diff_h, diff_w), dtype=bool)

    # Anchor at comparison scale (v109 anchors were computed on the FULL base).
    scale_x = ow / float(wb)
    scale_y = oh / float(hb)
    cx = cx_full * scale_x
    cy = cy_full * scale_y
    radius_c = max(12, int(round(radius * max(scale_x, scale_y))))

    yy, xx = np.ogrid[:diff_h, :diff_w]
    dist_sq = (xx - cx) ** 2 + (yy - cy) ** 2
    r1_sq = float(radius_c) ** 2
    r2_sq = float(2.2 * radius_c) ** 2

    inner_zone = dist_sq <= r1_sq
    annular_zone_full = (dist_sq > r1_sq) & (dist_sq <= r2_sq)
    outer_zone = dist_sq > r2_sq

    inner_mask = inner_zone & fg_cmp
    if int(inner_mask.sum()) < 16:
        inner_mask = inner_zone
    annular_mask = annular_zone_full & fg_cmp
    if int(annular_mask.sum()) < 16:
        annular_mask = annular_zone_full
    outside_mask = outer_zone & (~fg_cmp)  # v110: OUTSIDE the person's matte
    if int(outside_mask.sum()) < 256:
        outside_mask = outer_zone & ~fg_cmp if np.any(~fg_cmp) else outer_zone

    # v111 zone-split (J design (b) + roll-limit): in `roll_limit` policy the
    # authorized cuff-edit zone (disk radius <= WATCH_CUFF_EDIT_ZONE_OUTER*R
    # around the wrist anchor; INNER marks the watch-contact proximal bound)
    # is masked OUT of the cuff annulus — the pixel cap 0.14 keeps catching
    # halos/tearing on the REMAINING annulus — and the in-zone check is the
    # geometric roll-limit instead. In `strict_sleeve` (default) the cuff is
    # prompt-locked as Picture 1, no edit is authorized, and the FULL annulus
    # pixel gate applies unchanged (never a relaxation).
    cuff_policy_eff = (
        cuff_policy if cuff_policy in ("strict_sleeve", "roll_limit") else "strict_sleeve"
    )
    roll_check: Optional[Dict[str, Any]] = None
    policy_note: Optional[str] = None
    if cuff_policy_eff == "roll_limit":
        edit_r_sq = (WATCH_CUFF_EDIT_ZONE_OUTER * float(radius_c)) ** 2
        edit_zone = dist_sq <= edit_r_sq
        remaining = annular_mask & (~edit_zone)
        roll_cm: Optional[float] = None
        if perc_out is not None:
            try:
                roll_cm = _measure_cuff_roll_cm(
                    perc_base, perc_out, anchor, (diff_h, diff_w), wrist
                )
            except Exception:
                roll_cm = None
        if roll_cm is None:
            # Fallback guard (J clause 3): measurement unavailable -> strict
            # strict_sleeve behavior over the FULL annulus; never a relaxation.
            policy_note = "cuff_policy_fallback: roll measurement unavailable -> strict_sleeve full-annulus gate"
        else:
            if int(remaining.sum()) >= 256:
                annular_mask = remaining
            roll_check = {
                "name": "cuff_roll_cm",
                "value": round(float(roll_cm), 2),
                "max": WATCH_CUFF_MAX_ROLL_CM,
                "policy": "roll_limit",
            }

    out_rgb = out_rgb_u8.astype(np.float32) if out_rgb_u8.shape[:2] == (diff_h, diff_w) else np.array(
        Image.fromarray(out_rgb_u8).resize((ow, oh), Image.BILINEAR), dtype=np.float32
    )
    if out_rgb.shape[:2] != (diff_h, diff_w):
        out_rgb = out_rgb_u8.astype(np.float32)

    diff = np.abs(base_cmp - out_rgb) / 255.0
    wrist_roi_delta = float(np.mean(diff[inner_mask])) if np.any(inner_mask) else 0.0
    cuff_delta = float(np.mean(diff[annular_mask])) if np.any(annular_mask) else 0.0
    body_delta = float(np.mean(diff[outside_mask])) if np.any(outside_mask) else 0.0

    pose_floor = float(
        getattr(pose_spec, "arcface_min_cosine", WATCH_SEAM_MIN_IDENTITY_COSINE)
        or WATCH_SEAM_MIN_IDENTITY_COSINE
    )
    min_identity = max(0.45, min(WATCH_SEAM_MIN_IDENTITY_COSINE, pose_floor))
    cos = _identity_cosine(engine, base_rgb_full.astype(np.uint8), out_rgb_u8)

    checks: List[Dict[str, Any]] = [
        {
            "name": "wrist_roi_presence",
            "value": round(wrist_roi_delta, 4),
            "min": WATCH_MIN_WRIST_ROI_DELTA,
        },
    ]
    passed = wrist_roi_delta >= WATCH_MIN_WRIST_ROI_DELTA
    if roll_check is not None:
        checks.append(roll_check)
        passed = passed and float(roll_check["value"]) <= WATCH_CUFF_MAX_ROLL_CM
    # v111 zone-split: in roll_limit the annulus pixel metric applies to the
    # REMAINING annulus (edit zone masked out); in strict_sleeve + fallback
    # it applies to the FULL annulus (unchanged v110 semantics, cap 0.14).
    checks.append(
        {
            "name": "wrist_cuff_continuity",
            "value": round(cuff_delta, 4),
            "max": WATCH_SEAM_MAX_CUFF_DELTA_MEAN,
            "zone": "remaining_annulus" if roll_check is not None else "full_annulus",
        }
    )
    passed = passed and cuff_delta <= WATCH_SEAM_MAX_CUFF_DELTA_MEAN
    checks.append(
        {
            "name": "non_wrist_body_preservation",
            "value": round(body_delta, 4),
            "max": WATCH_SEAM_MAX_BG_DELTA_MEAN,
        }
    )
    passed = passed and body_delta <= WATCH_SEAM_MAX_BG_DELTA_MEAN
    if policy_note is not None:
        checks.append({"name": "cuff_policy_note", "value": policy_note})
    if cos is not None:
        checks.append(
            {
                "name": "identity_arcface",
                "value": round(cos, 4),
                "min": round(min_identity, 4),
            }
        )
        passed = passed and cos >= min_identity

    return {"pass": bool(passed), "checks": checks}


def _extract_wrist_layer_rgba(
    base: np.ndarray,
    out: np.ndarray,
    perc_base: Any,
    *,
    wrist: str = "left",
) -> Optional[np.ndarray]:
    """Build a best-effort feathered full-frame RGBA wrist cutout layer (`1.4*R` soft mask)."""
    hb, wb = base.shape[:2]
    anchor = _resolve_wrist_anchor(perc_base, wrist, hb)
    if anchor is None:
        return None
    cx, cy, radius, _ = anchor
    base_rgb = _flatten_rgba_on_white(base).astype(np.float32)
    out_u8 = _flatten_rgba_on_white(out)
    if out_u8.shape[:2] != (hb, wb):
        out_u8 = np.array(
            Image.fromarray(out_u8).resize((wb, hb), Image.BILINEAR),
            dtype=np.uint8,
        )
    out_rgb = out_u8.astype(np.float32)

    yy, xx = np.ogrid[:hb, :wb]
    dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2).astype(np.float32)
    outer_r = max(1.0, 1.4 * float(radius))
    inner_r = 0.85 * float(radius)
    radial = np.clip((outer_r - dist) / max(1.0, outer_r - inner_r), 0.0, 1.0)

    fg_matte = getattr(perc_base, "foreground_matte", None)
    if fg_matte is not None and np.asarray(fg_matte).shape[:2] == (hb, wb):
        matte = np.clip(np.asarray(fg_matte, dtype=np.float32), 0.0, 1.0)
    else:
        matte = _foreground_mask_for_base(base, perc_base).astype(np.float32)

    delta_max = np.max(np.abs(out_rgb - base_rgb), axis=2) / 255.0
    changed_boost = np.clip((delta_max - (10.0 / 255.0)) * 4.0, 0.0, 1.0)
    alpha_f = radial * np.clip(matte + changed_boost * (1.0 - matte), 0.0, 1.0)
    # Boost alpha where watch pixels clearly changed inside radial mask
    alpha_f = np.where(delta_max > (10.0 / 255.0), np.maximum(alpha_f, radial), alpha_f * 0.5)
    alpha_u8 = np.clip(np.round(alpha_f * 255.0), 0, 255).astype(np.uint8)
    if int((alpha_u8 > 16).sum()) == 0:
        return None
    return np.ascontiguousarray(np.dstack([out_u8[:, :, :3], alpha_u8[:, :, None]]))


def _upsert_watch_cache_marker(
    worker: Any,
    user_ref: str,
    watch_id: str,
    pose_id: str,
    wrist: str,
    watch_render_uri: str,
) -> None:
    """Best-effort cache marker record (never writes to `profiles` table)."""
    if getattr(worker, "supa", None) is None:
        return
    key = f"watch_{user_ref}_{watch_id}_{pose_id}_{wrist}"[:80]
    record = getattr(worker.supa, "record_marker", None)
    if callable(record):
        try:
            record(key, watch_render_uri)
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Entry points (registered in worker.process_job dispatch)
# ---------------------------------------------------------------------------


def run_watch_plate_segmentation(
    worker: Any,
    job_id: str,
    payload: Dict[str, Any],
) -> Dict[str, Any]:
    """Convert a raw user watch photo into a canonical transparent RGBA watch plate PNG."""
    user_ref = str(payload.get("user_ref") or "").strip()
    if not is_auth_user_ref(user_ref):
        return {
            "status": "failed",
            "stage": "failed",
            "render_uri": None,
            "result": {
                "progress_message": "WATCH_SEGMENT_AUTH_REQUIRED: user_ref must start with 'auth_'",
                "user_ref": user_ref,
            },
            "error": "WATCH_SEGMENT_AUTH_REQUIRED",
        }

    avatar_id = str(payload.get("avatar_id") or "").strip()
    watch_id = str(payload.get("watch_id") or "").strip()
    source_uri = str(payload.get("source_image_uri") or "").strip()
    subject_id = str(payload.get("subject_id") or "").strip()

    if not avatar_id:
        return {
            "status": "failed",
            "stage": "failed",
            "render_uri": None,
            "result": {"progress_message": "WATCH_SEGMENT_MISSING_AVATAR_ID"},
            "error": "WATCH_SEGMENT_MISSING_AVATAR_ID",
        }
    if not watch_id:
        return {
            "status": "failed",
            "stage": "failed",
            "render_uri": None,
            "result": {"progress_message": "WATCH_SEGMENT_MISSING_WATCH_ID"},
            "error": "WATCH_SEGMENT_MISSING_WATCH_ID",
        }
    if not source_uri:
        return {
            "status": "failed",
            "stage": "failed",
            "render_uri": None,
            "result": {"progress_message": "WATCH_SEGMENT_MISSING_SOURCE_IMAGE"},
            "error": "WATCH_SEGMENT_MISSING_SOURCE_IMAGE",
        }

    outputs = payload.get("outputs") if isinstance(payload.get("outputs"), dict) else {}
    safe_user = _sanitize_segment(user_ref, fallback="user", max_len=64)
    safe_watch = _sanitize_segment(watch_id, fallback="watch", max_len=60)
    out_plate = str(
        outputs.get("watch_plate_uri") or f"watch_assets/{safe_user}/{safe_watch}/plate.png"
    ).strip()

    worker._emit_job_stage(job_id, "cutout")

    raw_img = _load_image_rgb(source_uri, worker.supa)
    if (
        raw_img.ndim < 3
        or raw_img.shape[0] <= 64
        or raw_img.shape[1] <= 64
        or raw_img.size <= 3 * 64 * 64
    ):
        return {
            "status": "failed",
            "stage": "failed",
            "render_uri": None,
            "result": {
                "progress_message": "WATCH_SEGMENT_SOURCE_UNREADABLE",
                "avatar_id": avatar_id,
                "watch_id": watch_id,
            },
            "error": "WATCH_SEGMENT_SOURCE_UNREADABLE",
        }

    rgb = _flatten_rgba_on_white(raw_img)

    try:
        perc = _extract_perception(worker, rgb)
    except Exception as perc_exc:
        return {
            "status": "failed",
            "stage": "failed",
            "render_uri": None,
            "result": {
                "progress_message": f"WATCH_SEGMENTATION_FAILED: {perc_exc}"[:300],
                "avatar_id": avatar_id,
                "watch_id": watch_id,
            },
            "error": "WATCH_SEGMENTATION_FAILED",
        }

    matte_raw = getattr(perc, "foreground_matte", None) if perc is not None else None
    if matte_raw is None:
        return {
            "status": "failed",
            "stage": "failed",
            "render_uri": None,
            "result": {
                "progress_message": "WATCH_SEGMENTATION_FAILED: foreground matte unavailable",
                "avatar_id": avatar_id,
                "watch_id": watch_id,
            },
            "error": "WATCH_SEGMENTATION_FAILED",
        }

    matte = np.asarray(matte_raw, dtype=np.float32)
    if matte.ndim != 2 or matte.size == 0:
        return {
            "status": "failed",
            "stage": "failed",
            "render_uri": None,
            "result": {
                "progress_message": "WATCH_SEGMENTATION_FAILED: empty matte",
                "avatar_id": avatar_id,
                "watch_id": watch_id,
            },
            "error": "WATCH_SEGMENTATION_FAILED",
        }

    if matte.shape != rgb.shape[:2]:
        matte = (
            np.array(
                Image.fromarray(np.clip(matte * 255.0, 0, 255).astype(np.uint8)).resize(
                    (rgb.shape[1], rgb.shape[0]), Image.BILINEAR
                ),
                dtype=np.float32,
            )
            / 255.0
        )

    fg_initial = matte > 0.5
    fg_closed = _morphological_close_and_fill(fg_initial)
    fg_coverage = float(fg_closed.mean())
    if fg_coverage < WATCH_SEGMENT_FG_MIN or fg_coverage > WATCH_SEGMENT_FG_MAX:
        return {
            "status": "failed",
            "stage": "failed",
            "render_uri": None,
            "result": {
                "progress_message": "WATCH_SEGMENT_LOW_QUALITY",
                "avatar_id": avatar_id,
                "watch_id": watch_id,
                "fg_coverage": round(fg_coverage, 4),
            },
            "error": "WATCH_SEGMENT_LOW_QUALITY",
        }

    ys, xs = np.where(fg_closed)
    if len(ys) == 0 or len(xs) == 0:
        return {
            "status": "failed",
            "stage": "failed",
            "render_uri": None,
            "result": {
                "progress_message": "WATCH_SEGMENT_LOW_QUALITY",
                "avatar_id": avatar_id,
                "watch_id": watch_id,
                "fg_coverage": 0.0,
            },
            "error": "WATCH_SEGMENT_LOW_QUALITY",
        }

    rgb_lifted = _lift_low_light_rgb(rgb, fg_closed)
    # Sealed holes inside fg_closed get opaque alpha; natural BiRefNet edge alpha kept elsewhere
    sealed_holes = fg_closed & (~fg_initial)
    alpha_f = np.where(fg_closed, np.where(sealed_holes, 1.0, np.clip(matte, 0.0, 1.0)), 0.0)
    alpha_u8 = np.clip(np.round(alpha_f * 255.0), 0, 255).astype(np.uint8)
    full_rgba = np.dstack([rgb_lifted[:, :, :3], alpha_u8[:, :, None]])

    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    bh = max(1, y1 - y0)
    bw = max(1, x1 - x0)
    pad_y = max(2, int(round(0.06 * bh)))
    pad_x = max(2, int(round(0.06 * bw)))

    cropped_tight = full_rgba[y0:y1, x0:x1]
    padded_h = bh + 2 * pad_y
    padded_w = bw + 2 * pad_x
    plate_rgba = np.zeros((padded_h, padded_w, 4), dtype=np.uint8)
    plate_rgba[pad_y : pad_y + bh, pad_x : pad_x + bw] = cropped_tight

    dial_aspect_ratio = round(float(bw) / float(bh), 4)

    longer = max(plate_rgba.shape[0], plate_rgba.shape[1])
    if longer > WATCH_PLATE_MAX_DIM:
        scale = float(WATCH_PLATE_MAX_DIM) / float(longer)
        new_w = max(1, int(round(plate_rgba.shape[1] * scale)))
        new_h = max(1, int(round(plate_rgba.shape[0] * scale)))
        plate_rgba = np.array(
            Image.fromarray(plate_rgba).resize((new_w, new_h), Image.BILINEAR),
            dtype=np.uint8,
        )
    elif longer < WATCH_PLATE_MIN_DIM:
        scale = float(WATCH_PLATE_MIN_DIM) / float(longer)
        new_w = max(1, int(round(plate_rgba.shape[1] * scale)))
        new_h = max(1, int(round(plate_rgba.shape[0] * scale)))
        plate_rgba = np.array(
            Image.fromarray(plate_rgba).resize((new_w, new_h), Image.LANCZOS),
            dtype=np.uint8,
        )

    plate_rgba = np.ascontiguousarray(plate_rgba)
    plate_uri = worker._save_and_upload_png_at_path(
        plate_rgba, job_id, "watch_plate.png", out_plate
    )

    watch_plate = {
        "watch_plate_uri": plate_uri,
        "width_px": int(plate_rgba.shape[1]),
        "height_px": int(plate_rgba.shape[0]),
        "fg_coverage": round(fg_coverage, 4),
        "dial_aspect_ratio": dial_aspect_ratio,
        "method": "birefnet_watch_plate_v1",
    }
    return {
        "status": "complete",
        "stage": "complete",
        "render_uri": plate_uri,
        "result": {
            "avatar_id": avatar_id,
            **({"subject_id": subject_id} if subject_id else {}),
            "watch_id": watch_id,
            "watch_plate": watch_plate,
        },
        "error": None,
    }


def run_watch_render(
    worker: Any,
    job_id: str,
    payload: Dict[str, Any],
) -> Dict[str, Any]:
    """Render a plated RGBA watch onto a posed avatar wrist with deterministic seam gating."""
    user_ref = str(payload.get("user_ref") or "").strip()
    if not is_auth_user_ref(user_ref):
        return {
            "status": "failed",
            "stage": "failed",
            "render_uri": None,
            "result": {
                "progress_message": "WATCH_RENDER_AUTH_REQUIRED: user_ref must start with 'auth_'",
                "user_ref": user_ref,
            },
            "error": "WATCH_RENDER_AUTH_REQUIRED",
        }

    avatar_id = str(payload.get("avatar_id") or "").strip()
    watch_id = str(payload.get("watch_id") or "").strip()
    watch_plate_uri = str(payload.get("watch_plate_uri") or "").strip()
    base_avatar_uri = str(payload.get("base_avatar_uri") or "").strip()

    if not avatar_id:
        return {
            "status": "failed",
            "stage": "failed",
            "render_uri": None,
            "result": {"progress_message": "WATCH_RENDER_MISSING_AVATAR_ID"},
            "error": "WATCH_RENDER_MISSING_AVATAR_ID",
        }
    if not watch_id:
        return {
            "status": "failed",
            "stage": "failed",
            "render_uri": None,
            "result": {"progress_message": "WATCH_RENDER_MISSING_WATCH_ID"},
            "error": "WATCH_RENDER_MISSING_WATCH_ID",
        }
    if not watch_plate_uri:
        return {
            "status": "failed",
            "stage": "failed",
            "render_uri": None,
            "result": {"progress_message": "WATCH_RENDER_MISSING_PLATE"},
            "error": "WATCH_RENDER_MISSING_PLATE",
        }
    if not base_avatar_uri:
        return {
            "status": "failed",
            "stage": "failed",
            "render_uri": None,
            "result": {"progress_message": "WATCH_RENDER_MISSING_BASE_AVATAR"},
            "error": "WATCH_RENDER_MISSING_BASE_AVATAR",
        }

    raw_pose = str(payload.get("pose_id") or "").strip() or "wrist_show"
    pose_id = poses.normalize_pose_id(raw_pose)
    pose_spec = poses.get_pose_spec(pose_id)
    if pose_spec is None:
        return {
            "status": "failed",
            "stage": "failed",
            "render_uri": None,
            "result": {
                "progress_message": "WATCH_RENDER_UNKNOWN_POSE",
                "pose_id": raw_pose,
            },
            "error": "WATCH_RENDER_UNKNOWN_POSE",
        }

    raw_wrist = str(payload.get("wrist") or "left").strip().lower()
    wrist = raw_wrist if raw_wrist in ("left", "right") else "left"

    raw_style_id = str(payload.get("watch_style_id") or "").strip()
    if raw_style_id:
        style = resolve_watch_style(raw_style_id)
        if style is None:
            return {
                "status": "failed",
                "stage": "failed",
                "render_uri": None,
                "result": {
                    "progress_message": "WATCH_RENDER_UNKNOWN_STYLE",
                    "watch_style_id": raw_style_id,
                },
                "error": "WATCH_RENDER_UNKNOWN_STYLE",
            }
    else:
        style = resolve_watch_style("custom_upload")

    case_mm = _clamp_case_mm(payload.get("case_mm", 40.0))
    seam_check = bool(payload.get("seam_check", True))
    seed = int(payload.get("seed") or 42)

    base_raw = _load_image_rgb(base_avatar_uri, worker.supa)
    if (
        base_raw.ndim < 3
        or base_raw.shape[0] <= 64
        or base_raw.shape[1] <= 64
        or base_raw.size <= 3 * 64 * 64
    ):
        return {
            "status": "failed",
            "stage": "failed",
            "render_uri": None,
            "result": {
                "progress_message": "WATCH_RENDER_BASE_UNREADABLE",
                "base_avatar_uri": base_avatar_uri,
            },
            "error": "WATCH_RENDER_BASE_UNREADABLE",
        }
    base_rgb = _flatten_rgba_on_white(base_raw)

    plate_raw = _load_image_rgb(watch_plate_uri, worker.supa)
    if (
        plate_raw.ndim < 3
        or plate_raw.shape[0] <= 64
        or plate_raw.shape[1] <= 64
        or plate_raw.size <= 3 * 64 * 64
    ):
        return {
            "status": "failed",
            "stage": "failed",
            "render_uri": None,
            "result": {
                "progress_message": "WATCH_RENDER_PLATE_UNREADABLE",
                "watch_plate_uri": watch_plate_uri,
            },
            "error": "WATCH_RENDER_PLATE_UNREADABLE",
        }
    plate_rgb = _flatten_rgba_on_white(plate_raw)

    try:
        perc_base = _extract_perception(worker, base_rgb)
    except Exception:
        perc_base = None

    anchor = _resolve_wrist_anchor(perc_base, wrist, base_rgb.shape[0])
    sleeve_near_wrist = _detect_sleeve_near_wrist(perc_base, anchor, base_rgb.shape[:2])

    # v111 cuff-edit policy (J decision 2026-12-31): default strict_sleeve —
    # CPU calibration proved SegFormer cuff-line localization UNRELIABLE on
    # the smoke corpus (rolled cuff parsed as sleeve fabric; GOOD render
    # false-read a ~26-30cm roll; mosaic parse garbled -> roll PASS), so per
    # J's clause 3 nothing is relaxed and the strict-sleeve fallback is the
    # shipped default. roll_limit (design (b) + 3.0cm geometric roll cap) is
    # fully implemented and testable behind WATCH_CUFF_POLICY="roll_limit".
    cuff_policy = _effective_cuff_policy()

    worker._emit_job_stage(job_id, "rendering")
    prompt = _watch_prompt(
        wrist=wrist,
        case_mm=case_mm,
        style=style,
        sleeve_near_wrist=sleeve_near_wrist,
        cuff_policy=cuff_policy,
    )
    refs = [base_rgb, plate_rgb]

    def _run_edit_attempt(attempt_prompt: str, attempt_seed: int) -> np.ndarray:
        prev_flags = dict(getattr(worker.track1_qwen, "debug_flags", None) or {})
        worker.track1_qwen.debug_flags = {
            **prev_flags,
            "ref_mode": "multi",
            **(
                {"quant_mode": "int8", "lightning_scheduler": True}
                if not str(prev_flags.get("quant_mode") or "").strip()
                else {}
            ),
        }
        try:
            return worker.track1_qwen._run_multiref_edit(
                [Image.fromarray(r) for r in refs],
                attempt_prompt,
                seed=attempt_seed,
                width=min(1024, max(256, int(base_rgb.shape[1]))),
                height=min(1024, max(256, int(base_rgb.shape[0]))),
            )
        finally:
            worker.track1_qwen.debug_flags = prev_flags

    try:
        out = _run_edit_attempt(prompt, seed)
    except Exception as render_exc:
        return {
            "status": "failed",
            "stage": "failed",
            "render_uri": None,
            "result": {
                "progress_message": f"WATCH_RENDER_GENERATION_FAILED: {render_exc}"[:400],
                "watch_id": watch_id,
                "pose_id": pose_id,
                "wrist": wrist,
            },
            "error": "WATCH_RENDER_GENERATION_FAILED",
        }

    attempts = 1
    seam: Dict[str, Any] = {"pass": True, "checks": [], "skipped": True}
    if seam_check:
        # v111: roll_limit policy needs render-side perception (SegFormer parse
        # + DWPose) for the geometric cuff-roll measurement; strict_sleeve
        # (default) never uses perc_out and keeps the v110 full-annulus gate.
        perc_out = None
        if cuff_policy == "roll_limit":
            try:
                perc_out = _extract_perception(worker, out)
            except Exception:
                perc_out = None
        seam = _run_wrist_seam_check(
            worker.track1_qwen,
            base_rgb,
            out,
            perc_base,
            wrist=wrist,
            pose_spec=pose_spec,
            cuff_policy=cuff_policy,
            perc_out=perc_out,
        )
        if not seam.get("pass") and seam.get("reason") != "WATCH_RENDER_WRIST_NOT_VISIBLE":
            checks_by_name = {
                c.get("name"): c
                for c in (seam.get("checks") or [])
                if isinstance(c, dict)
            }
            roi_val = float((checks_by_name.get("wrist_roi_presence") or {}).get("value", 1.0))
            if roi_val < WATCH_MIN_WRIST_ROI_DELTA:
                retry_suffix = (
                    f" Important: the timepiece from Picture 2 MUST be clearly visible and worn "
                    f"snugly around the person's {wrist} wrist (do not leave the wrist bare)."
                )
            else:
                retry_suffix = (
                    " Strict pixel-identity framing lock: keep the exact camera scale, face, "
                    "hair, clothing, and sleeve cuff unchanged; modify ONLY the watch area on "
                    f"the {wrist} wrist."
                )
            retry_prompt = f"{prompt}{retry_suffix}"
            retry_seed = seed + WATCH_RENDER_SEAM_RETRY_SEED_OFFSET
            try:
                retry_out = _run_edit_attempt(retry_prompt, retry_seed)
                attempts = 2
                retry_seam = _run_wrist_seam_check(
                    worker.track1_qwen,
                    base_rgb,
                    retry_out,
                    perc_base,
                    wrist=wrist,
                    pose_spec=pose_spec,
                    cuff_policy=cuff_policy,
                    perc_out=(perc_out if cuff_policy == "roll_limit" else None),
                )
                if retry_seam.get("pass"):
                    out = retry_out
                    seam = retry_seam
                else:
                    def _drift_score(s: Dict[str, Any]) -> float:
                        by_n = {
                            c.get("name"): float(c.get("value", 1.0))
                            for c in (s.get("checks") or [])
                            if isinstance(c, dict) and isinstance(c.get("value"), (int, float))
                        }
                        return by_n.get("wrist_cuff_continuity", 1.0) + by_n.get(
                            "non_wrist_body_preservation", 1.0
                        )

                    if _drift_score(retry_seam) <= _drift_score(seam):
                        out = retry_out
                        seam = retry_seam
            except Exception:
                pass

        if not seam.get("pass"):
            seam_vector = {
                c.get("name"): c.get("value")
                for c in (seam.get("checks") or [])
                if isinstance(c, dict)
            }
            safe_watch_dbg = _sanitize_segment(watch_id, fallback="watch", max_len=60)
            try:
                debug_uri = worker._save_and_upload_png_at_path(
                    out,
                    job_id,
                    f"watch_seam_failed_{safe_watch_dbg}_{wrist}.png",
                    f"jobs/{job_id}/watch_seam_failed_{safe_watch_dbg}_{wrist}.png",
                )
            except Exception:
                debug_uri = None
            return {
                "status": "failed",
                "stage": "failed_seam_check",
                "render_uri": None,
                "inter_pass_qa": {"watch_seam": seam},
                "result": {
                    "progress_message": "WATCH_SEAM_CHECK_FAILED",
                    "watch_id": watch_id,
                    "pose_id": pose_id,
                    "wrist": wrist,
                    "attempts": attempts,
                    "seam_vector": {
                        **seam_vector,
                        "attempts": attempts,
                        "quant_mode": str(
                            getattr(worker.track1_qwen, "_loaded_quant_mode", "") or "n/a"
                        ),
                    },
                    **({"failed_render_debug": seam.get("checks")} if seam else {}),
                    **({"failed_render_uri": debug_uri} if debug_uri else {}),
                },
                "error": "WATCH_SEAM_CHECK_FAILED",
            }

    safe_user = _sanitize_segment(user_ref, fallback="user", max_len=64)
    safe_watch = _sanitize_segment(watch_id, fallback="watch", max_len=60)
    safe_pose = _sanitize_segment(pose_id, fallback="wrist_show", max_len=40)
    remote_path = f"watch_assets/{safe_user}/{safe_watch}@{safe_pose}_{wrist}.png"
    watch_render_uri = worker._save_and_upload_png_at_path(
        out, job_id, "watch_render.png", remote_path
    )

    watch_layer_uri: Optional[str] = None
    try:
        layer_rgba = _extract_wrist_layer_rgba(base_rgb, out, perc_base, wrist=wrist)
        if layer_rgba is not None:
            layer_path = f"watch_assets/{safe_user}/{safe_watch}@{safe_pose}_{wrist}_layer.png"
            watch_layer_uri = worker._save_and_upload_png_at_path(
                layer_rgba, job_id, "watch_layer.png", layer_path
            )
    except Exception:
        watch_layer_uri = None

    _upsert_watch_cache_marker(worker, user_ref, watch_id, pose_id, wrist, watch_render_uri)

    return {
        "status": "complete",
        "stage": "complete",
        "render_uri": watch_render_uri,
        "inter_pass_qa": {"watch_seam": seam},
        "result": {
            "watch_render_uri": watch_render_uri,
            "watch_layer_uri": watch_layer_uri,
            "watch_plate_uri": watch_plate_uri,
            "seam_check": bool(seam.get("pass")),
            "attempts": attempts,
            "render_mode": "qwen_multiref_edit",
            "watch_id": watch_id,
            "pose_id": pose_id,
            "wrist": wrist,
            "user_ref": user_ref,
        },
        "error": None,
    }
