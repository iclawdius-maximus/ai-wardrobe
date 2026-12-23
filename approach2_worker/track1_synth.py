"""Track 1 Primary — Outfit-First Unified Multi-Reference DiT Synthesis (V2 §1, §2, §3A).

Two Apache-2.0 self-hosted open-weight engines selectable per job on Colab L4:
  - Track 1A (`track1_qwen`): `Qwen/Qwen-Image-Edit-2511` (NF4 4-bit quantization
    + `lightx2v/Qwen-Image-Lightning` 8-step LoRA, ~14–16 GB VRAM).
  - Track 1B (`track1_flux2_klein`): `black-forest-labs/FLUX.2-klein-4B`
    (BF16/FP8 rectified flow DiT, ~9–13 GB VRAM).

Multi-Garment Strategy (V2 §3A):
  - 1–3 garments -> 1 single joint multi-reference pass `[avatar, bottom, top, outerwear]`
  - 4 garments   -> 2-stage joint pass (`[bottom, inner_top]` -> Inter-Pass QA -> `[mid_layer, outerwear]`)
  - Post-render deterministic pixel-lock restores untouched face/hair/hands/background.
"""

from __future__ import annotations

import os

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

from .config import DEFAULT_RENDER_HEIGHT, DEFAULT_RENDER_WIDTH, IP1_MAX_KEYPOINT_DRIFT_PCT, MODEL_IDS
from .inter_pass_qa import (
    IP4Result,
    IP5Result,
    InterPassQAReport,
    ShoesQAResult,
    cosine_similarity,
    evaluate_inter_pass_gates,
    evaluate_ip1_identity_anatomy,
    evaluate_ip2_occlusion_preservation,
    evaluate_ip3_boundary_coherence,
    evaluate_ip4_vertical_proportions,
    evaluate_ip5_garment_fit,
    evaluate_shoes_qa,
)

VERTICAL_PROPORTION_PROMPT_CLAUSE = (
    "Preserve the exact head size, neck length, chin position, and shoulder line height from Picture 1; "
    "the collar sits at the shoulder line with the chin clearly above it; "
    "single person alone against a plain empty light-grey studio backdrop, no other people or objects."
)

# Sensitive entry/exit/timestep modules in QwenImageTransformer2DModel (~100 MB total in BF16):
# keeping these out of 4-bit/8-bit quantization preserves fine skin/fabric texture without blowing VRAM.
SENSITIVE_SKIP_MODULES: List[str] = ["img_in", "txt_in", "proj_out", "norm_out", "time_text_embed"]

# Mosaic-free Track-1 steering defaults for pose jobs (`avatar_pose` and `garment_pose_render`).
# Campaign evidence (2026-12-02 Attempt 34b): plain NF4 and even nf4_safe_all produce full-body
# Van-Gogh/mosaic corruption, whereas `int8` (8-bit transformer skipping SENSITIVE_SKIP_MODULES
# in BF16 + 4-bit NF4 text_encoder) eliminates the mosaic cleanly. Pairing with
# `lightning_scheduler=True` configures FlowMatchEulerDiscreteScheduler (base_shift=max_shift=ln(3),
# shift_terminal=None) to match the 8-step Lightning LoRA training schedule.
POSE_TRACK1_DEFAULT_QUANT_MODE = "int8"
POSE_TRACK1_A100_QUANT_MODE = "bf16"
POSE_TRACK1_DEFAULT_LIGHTNING_SCHEDULER = True
POSE_REQUIRES_L40_ERROR = "pose_requires_l40"
POSE_MOSAIC_FREE_QUANT_MODES = frozenset({"bf16", "int8", "nf8"})


def default_pose_quant_mode_for_gpu(gpu_label: Optional[str] = None) -> str:
    """Resolve default mosaic-free Track-1 pose `quant_mode` from `GPU_LABEL`.

    - `A100-80` (80GB A100): full unquantized `bf16` (H3 oracle config, arcface ~0.99).
    - `L40` (48GB) or unset/other: `int8` with BF16 sensitive skip-modules (arcface 0.77-0.85).
    """
    raw = gpu_label if gpu_label is not None else os.environ.get("GPU_LABEL", "")
    norm = str(raw or "").strip().upper()
    if "A100" in norm and "40GB" not in norm and "40G" not in norm:
        return POSE_TRACK1_A100_QUANT_MODE
    return POSE_TRACK1_DEFAULT_QUANT_MODE


class PoseRequiresL40Error(RuntimeError):
    """Fail-fast error raised on the Track-1 pose path when quantization would drop
    below the mosaic-free `int8` floor (e.g. CUDA OOM on a 24 GB RTX 4090 attempting
    to fall back to `nf4`/`nf4_safe_all`).
    """

    error_code: str = POSE_REQUIRES_L40_ERROR

    def __init__(self, detail: str = "") -> None:
        msg = f"{POSE_REQUIRES_L40_ERROR}: {detail}" if detail else POSE_REQUIRES_L40_ERROR
        super().__init__(msg)
        self.detail = detail


def _is_below_mosaic_free_floor(quant_mode: Optional[str]) -> bool:
    """Return True when `quant_mode` is below the mosaic-free `int8` floor."""
    qm = str(quant_mode or "").strip().lower()
    return qm not in POSE_MOSAIC_FREE_QUANT_MODES


# Ordered CUDA OOM fallback ladder when a higher-precision quant_mode exceeds device VRAM
# (e.g. a 24 GB RTX 4090 claiming a job configured for 48 GB L40 `int8`).
# NOTE: On the pose path (`pose_require_mosaic_free=True`), stepping below `int8`
# (to `nf4`/`nf4_safe_all`) is refused and fails fast with `PoseRequiresL40Error`.
_OOM_QUANT_FALLBACK: Dict[str, str] = {
    "bf16": "int8",
    "int8": "nf4_safe_all",
    "nf4_safe": "nf4_safe_all",
}


def build_retry_amendment(
    stage_layers: List[Dict[str, Any]],
    ip4_res: IP4Result,
    ip5_res: IP5Result,
) -> str:
    """Build layer-aware FIX NECK / FIX FIT retry prompt amendments.

    Jacket/collar and long-sleeve cuff/wrist clauses are strictly gated on the
    present layer slots so tee-only (inner_top) outfits never receive jacket or
    cuff contamination.
    """
    stage_slots = {str(layer.get("slot", "")) for layer in (stage_layers or [])}
    has_outerwear = "outerwear" in stage_slots
    has_mid_layer = "mid_layer" in stage_slots
    has_inner_top = "inner_top" in stage_slots
    has_one_piece = "one_piece" in stage_slots
    has_bottom = "bottom" in stage_slots
    has_upper = has_outerwear or has_mid_layer or has_inner_top or has_one_piece

    amend_parts: List[str] = []
    if not ip4_res.passed:
        if has_outerwear:
            amend_parts.append(
                "FIX NECK: lower jacket collar to shoulder line so full neck between chin and collar matches Picture 1."
            )
        elif has_upper:
            amend_parts.append(
                "FIX NECK: lower neckline to shoulder line so full neck between chin and neckline matches Picture 1."
            )

    if not ip5_res.passed:
        fit_fixes: List[str] = []
        if not ip5_res.hem_ok:
            if has_outerwear:
                fit_fixes.append("crop jacket hem to hip bone")
            elif has_mid_layer:
                fit_fixes.append("crop top hem to hip bone")
            elif has_inner_top:
                fit_fixes.append("align tee hem at hip bone")
        if not ip5_res.sleeve_ok and (has_outerwear or has_mid_layer):
            fit_fixes.append("shorten sleeves to wrist bone")
        if not ip5_res.width_ok and has_upper:
            fit_fixes.append("tailor chest/waist close (<2cm gap, zero boxy width)")
        if not ip5_res.pant_hem_ok and has_bottom:
            bottom_layers = [l for l in (stage_layers or []) if str(l.get("slot", "")) == "bottom"]
            is_skirt_only = bool(bottom_layers) and all(
                _is_skirt_category(_resolve_layer_category(l)) for l in bottom_layers
            )
            if is_skirt_only:
                fit_fixes.append("clean even skirt hem at natural skirt length")
            else:
                fit_fixes.append("slim-straight jeans, single-break ankle hem")
        if fit_fixes:
            amend_parts.append("FIX FIT: " + ", ".join(fit_fixes) + ".")

    return " ".join(amend_parts)
from .metric_fit_guide import (
    _is_skirt_category,
    _resolve_layer_category,
    build_accessories_post_pass_prompt,
    build_spatial_drape_prompt,
    derive_keyed_fit_deltas,
    filter_fit_deltas_for_layers,
    landmarks_from_keypoints,
    project_garment_metric_bounds,
)
from .perception import (
    SEGFORMER_LEFT_SHOE,
    SEGFORMER_RIGHT_SHOE,
    PerceptionBundle,
    PerceptionSuite,
)
from .pixel_lock import apply_pixel_lock
from .vram_manager import VRAMResidencyManager
from .zindex_compiler import CompiledOutfitPlan, compile_outfit_plan


@dataclass
class Track1SynthesisResult:
    render_rgb: np.ndarray
    engine_used: str
    stages_run: int
    prompt_used: str
    inter_pass_qa: Dict[str, Any]
    pixel_lock_stats: Dict[str, float]
    latency_sec: float
    debug_frames: Dict[str, np.ndarray] = field(default_factory=dict)


def _clamp_garment_mask_to_avatar(
    cand_garment_mask: np.ndarray,
    ref_fg_matte: Optional[np.ndarray],
    *,
    radius_px: int = 45,
) -> Tuple[np.ndarray, int]:
    """TASK 1 (v33, mandatory, always on): clamp candidate garment mask to dilated avatar foreground
    (`cand_garment_mask &= dilate(ref_perc.foreground_matte, 45px)`). Eliminates off-body leaks
    (such as wall-portrait garment fragments) deterministically.
    """
    if ref_fg_matte is None or not np.any(ref_fg_matte > 0.5):
        return cand_garment_mask, 0
    from scipy.ndimage import distance_transform_edt

    fg_bool = ref_fg_matte > 0.5
    if fg_bool.shape != cand_garment_mask.shape[:2]:
        fg_pil = Image.fromarray((fg_bool.astype(np.uint8) * 255)).resize(
            (cand_garment_mask.shape[1], cand_garment_mask.shape[0]), Image.NEAREST
        )
        fg_bool = np.asarray(fg_pil) > 127
    dilated_fg = distance_transform_edt(~fg_bool) <= float(radius_px)
    before_px = int(np.sum(cand_garment_mask > 0.5))
    clamped = cand_garment_mask * dilated_fg.astype(cand_garment_mask.dtype)
    after_px = int(np.sum(clamped > 0.5))
    return clamped, max(0, before_px - after_px)


def _extract_cutout_fg_mask(garment_rgb: np.ndarray) -> np.ndarray:
    """Extract solid foreground silhouette of a garment cutout flattened onto white,
    using border-connected flood fill so white interior prints/graphics stay solid.
    """
    from scipy.ndimage import binary_fill_holes, label

    rgb = garment_rgb[:, :, :3]
    near_white = (rgb[:, :, 0] > 243) & (rgb[:, :, 1] > 243) & (rgb[:, :, 2] > 243)
    labeled, _ = label(near_white)
    border_labels = set()
    if labeled.size > 0:
        border_labels.update(np.unique(labeled[0, :]).tolist())
        border_labels.update(np.unique(labeled[-1, :]).tolist())
        border_labels.update(np.unique(labeled[:, 0]).tolist())
        border_labels.update(np.unique(labeled[:, -1]).tolist())
    border_labels.discard(0)
    if border_labels:
        bg = np.isin(labeled, list(border_labels))
    else:
        bg = near_white
    fg = binary_fill_holes(~bg)
    return fg


def _build_warped_top_underlay(
    avatar_resized: np.ndarray,
    ref_perc: PerceptionBundle,
    top_garment_rgb: np.ndarray,
    *,
    ease_ratio: float = 0.08,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """TASK 4 (v33, behind drape_mode='warp'): geometric pre-drape prototype for the TOP garment.
    Warps the top garment cutout onto the avatar skeleton (shoulder alignment + chest ease +
    hip-bone hem clamp), composites onto the avatar, and restores avatar head+neck on top
    so the DiT receives a geometrically scaled pre-dressed edit base.
    """
    from scipy.ndimage import distance_transform_edt, gaussian_filter

    h, w = avatar_resized.shape[:2]
    g_fg = _extract_cutout_fg_mask(top_garment_rgb)
    ys, xs = np.where(g_fg)
    if len(ys) < 40:
        return avatar_resized.copy(), {"warped": False, "reason": "empty_garment_fg"}

    gy0, gy1 = int(ys.min()), int(ys.max())
    gx0, gx1 = int(xs.min()), int(xs.max())
    gh = max(1, gy1 - gy0 + 1)
    gw = max(1, gx1 - gx0 + 1)

    crop_rgb = top_garment_rgb[gy0 : gy1 + 1, gx0 : gx1 + 1, :3]
    crop_fg = g_fg[gy0 : gy1 + 1, gx0 : gx1 + 1]

    # Measure flat-lay torso tube width (below outstretched flat-lay sleeves) + horizontal center
    torso_widths: List[float] = []
    torso_centers: List[float] = []
    for frac in (0.50, 0.60, 0.70, 0.80):
        r = max(0, min(gh - 1, int(round(gh * frac))))
        rxs = np.where(crop_fg[r])[0]
        if len(rxs) >= 4:
            torso_widths.append(float(rxs.max() - rxs.min()))
            torso_centers.append(0.5 * (float(rxs.min()) + float(rxs.max())))
    cutout_torso_w = float(np.median(torso_widths)) if torso_widths else float(gw) * 0.60
    cutout_torso_cx = float(np.median(torso_centers)) if torso_centers else float(gw) * 0.50

    # Avatar landmarks
    kps = ref_perc.keypoints or {}
    ls, rs = kps.get("left_shoulder"), kps.get("right_shoulder")
    lh, rh = kps.get("left_hip"), kps.get("right_hip")
    if ls is not None and rs is not None:
        shoulder_cx = 0.5 * (float(ls[0]) + float(rs[0]))
        shoulder_y = 0.5 * (float(ls[1]) + float(rs[1]))
        shoulder_joint_px = max(40.0, abs(float(rs[0]) - float(ls[0])))
    else:
        shoulder_cx = w * 0.50
        shoulder_y = h * 0.29
        shoulder_joint_px = w * 0.20

    if lh is not None and rh is not None:
        hip_y = 0.5 * (float(lh[1]) + float(rh[1]))
    else:
        hip_y = shoulder_y + h * 0.23

    # Target torso width hugs body torso inside hanging arms (fitted, not overhanging hands)
    target_torso_w = shoulder_joint_px * 0.94 * (1.0 + float(ease_ratio))
    sx = target_torso_w / max(cutout_torso_w, 1.0)
    # Target vertical placement: collar top right at base of neck / trapezius slope
    # (shoulder joint is acromion center; trapezius top sits ~0.24 * shoulder_joint_px above it).
    dest_top_y = max(0.0, shoulder_y - max(28.0, shoulder_joint_px * 0.24))
    target_hem_y = hip_y + 12.0
    desired_h = max(60.0, target_hem_y - dest_top_y)
    # Preserve near-isotropic graphic proportions and trim any excess flat-lay length at hip bone
    sy = max(sx * 0.85, min(sx * 1.10, desired_h / max(float(gh), 1.0)))

    scaled_w = max(8, int(round(gw * sx)))
    scaled_h = max(8, int(round(gh * sy)))
    warped_rgb = np.asarray(
        Image.fromarray(crop_rgb).resize((scaled_w, scaled_h), Image.LANCZOS),
        dtype=np.float32,
    )
    warped_fg = (
        np.asarray(
            Image.fromarray((crop_fg.astype(np.uint8) * 255)).resize((scaled_w, scaled_h), Image.BILINEAR),
            dtype=np.float32,
        )
        / 255.0
    )

    paste_x = int(round(shoulder_cx - cutout_torso_cx * sx))
    paste_y = int(round(dest_top_y))

    canvas_rgb = np.zeros((h, w, 3), dtype=np.float32)
    canvas_alpha = np.zeros((h, w), dtype=np.float32)

    dst_x0 = max(0, paste_x)
    dst_y0 = max(0, paste_y)
    dst_x1 = min(w, paste_x + scaled_w)
    dst_y1 = min(h, paste_y + scaled_h)
    src_x0 = dst_x0 - paste_x
    src_y0 = dst_y0 - paste_y
    src_x1 = src_x0 + (dst_x1 - dst_x0)
    src_y1 = src_y0 + (dst_y1 - dst_y0)

    if dst_x1 > dst_x0 and dst_y1 > dst_y0:
        canvas_rgb[dst_y0:dst_y1, dst_x0:dst_x1] = warped_rgb[src_y0:src_y1, src_x0:src_x1]
        canvas_alpha[dst_y0:dst_y1, dst_x0:dst_x1] = warped_fg[src_y0:src_y1, src_x0:src_x1]

    # Clamp flat-lay sleeve protrusion tightly to avatar foreground (+6px) and hem to hip_y + 14px
    ref_fg = getattr(ref_perc, "foreground_matte", None)
    if ref_fg is not None and np.any(ref_fg > 0.5):
        fg_b = ref_fg > 0.5
        if fg_b.shape != (h, w):
            fg_b = np.asarray(
                Image.fromarray((fg_b.astype(np.uint8) * 255)).resize((w, h), Image.NEAREST)
            ) > 127
        allowed_fg = distance_transform_edt(~fg_b) <= 6.0
        canvas_alpha *= allowed_fg.astype(np.float32)

    hem_clip_y = min(h, int(round(hip_y + 14.0)))
    if hem_clip_y < h:
        canvas_alpha[hem_clip_y:, :] = 0.0

    # Smooth 2px feather on garment edge
    canvas_alpha = np.clip(gaussian_filter(canvas_alpha, sigma=1.2), 0.0, 1.0)

    # Composite warped top onto avatar
    base_f = avatar_resized.astype(np.float32)
    underlay = base_f * (1.0 - canvas_alpha[:, :, None]) + canvas_rgb * canvas_alpha[:, :, None]

    # Composite avatar head + visible upper neck + lower forearms/hands cleanly ON TOP.
    # Clip HAT|HAIR|FACE strictly above collar_cut_y so SegFormer's bare-chest-as-FACE (class 11)
    # on shirtless avatars never pokes through the warped tee!
    collar_cut_y = min(h, int(round(dest_top_y + max(16.0, shoulder_joint_px * 0.12))))
    preserve_top = np.zeros((h, w), dtype=bool)
    parsing = getattr(ref_perc, "parsing_map", None)
    if parsing is not None and parsing.shape == (h, w):
        preserve_top[:collar_cut_y, :] |= np.isin(parsing[:collar_cut_y, :], (1, 2, 11))  # hat, hair, face
        # Keep lower forearms & hands below short-sleeve line intact
        forearm_y = int(round(shoulder_y + 0.42 * (hip_y - shoulder_y)))
        preserve_top[forearm_y:, :] |= np.isin(parsing[forearm_y:, :], (14, 15))
    neck_m = getattr(ref_perc, "neck_mask", None)
    if neck_m is not None and neck_m.shape == (h, w):
        preserve_top[:collar_cut_y, :] |= neck_m[:collar_cut_y, :] > 0.5
    if np.any(preserve_top):
        pt_alpha = np.clip(gaussian_filter(preserve_top.astype(np.float32), sigma=1.5), 0.0, 1.0)
        underlay = underlay * (1.0 - pt_alpha[:, :, None]) + base_f * pt_alpha[:, :, None]

    out = np.clip(np.round(underlay), 0, 255).astype(np.uint8)
    meta = {
        "warped": True,
        "cutout_torso_w": round(cutout_torso_w, 1),
        "target_torso_w": round(target_torso_w, 1),
        "sx": round(sx, 3),
        "sy": round(sy, 3),
        "paste_xy": (paste_x, paste_y),
        "scaled_wh": (scaled_w, scaled_h),
        "hem_clip_y": hem_clip_y,
        "warp_px": int(np.sum(canvas_alpha > 0.5)),
    }
    return out, meta


def _align_candidate_vertical_landmarks(
    cand_rgb: np.ndarray,
    ref_perc: PerceptionBundle,
    cand_perc: PerceptionBundle,
) -> Tuple[np.ndarray, bool]:
    """Piecewise-linear vertical landmark alignment (v32b): when the generator lifts
    or compresses the upper body relative to the avatar (e.g. raising shoulders/collar
    20px up into the chin while hips/feet stay anchored), smoothly remap y so the
    generated shoulder & hip lines align 1:1 with the avatar before neck-aware pixel-lock.
    """
    from scipy.ndimage import map_coordinates

    rk, ck = ref_perc.keypoints or {}, cand_perc.keypoints or {}
    r_ls, r_rs = rk.get("left_shoulder"), rk.get("right_shoulder")
    c_ls, c_rs = ck.get("left_shoulder"), ck.get("right_shoulder")
    if not (r_ls and r_rs and c_ls and c_rs):
        return cand_rgb, False

    ref_sh = 0.5 * (float(r_ls[1]) + float(r_rs[1]))
    cand_sh = 0.5 * (float(c_ls[1]) + float(c_rs[1]))
    dy_sh = ref_sh - cand_sh
    if abs(dy_sh) <= 4.0:
        return cand_rgb, False

    h, w = cand_rgb.shape[:2]
    # Clamp max shoulder correction to [-28, +36] px so geometry stays natural
    dy_clamped = max(-28.0, min(36.0, dy_sh))
    target_cand_sh = max(20.0, min(float(h - 100), ref_sh - dy_clamped))

    r_lh, r_rh = rk.get("left_hip"), rk.get("right_hip")
    c_lh, c_rh = ck.get("left_hip"), ck.get("right_hip")
    if r_lh and r_rh and c_lh and c_rh:
        ref_hip = 0.5 * (float(r_lh[1]) + float(r_rh[1]))
        cand_hip = 0.5 * (float(c_lh[1]) + float(c_rh[1]))
        # Clamp hip shift to <= 20 px
        cand_hip = max(target_cand_sh + 60.0, min(float(h - 40), ref_hip - max(-20.0, min(20.0, ref_hip - cand_hip))))
    else:
        ref_hip = float(h) * 0.52
        cand_hip = ref_hip

    if not (0.0 < ref_sh < ref_hip < float(h - 1)) or not (0.0 < target_cand_sh < cand_hip < float(h - 1)):
        return cand_rgb, False

    ref_anchors = np.array([0.0, ref_sh, ref_hip, float(h - 1)], dtype=np.float32)
    cand_anchors = np.array([0.0, target_cand_sh, cand_hip, float(h - 1)], dtype=np.float32)
    y_map = np.interp(np.arange(h, dtype=np.float32), ref_anchors, cand_anchors)
    yy = np.broadcast_to(y_map[:, None], (h, w))
    xx = np.broadcast_to(np.arange(w, dtype=np.float32)[None, :], (h, w))
    aligned = np.stack(
        [
            map_coordinates(cand_rgb[:, :, c].astype(np.float32), [yy, xx], order=1, mode="nearest")
            for c in range(3)
        ],
        axis=2,
    )
    print(
        f"[track1A] VERTICAL_ALIGN: shoulder_y {cand_sh:.1f}->{ref_sh:.1f} (dy={dy_clamped:+.1f}px) "
        f"hip_y {cand_hip:.1f}->{ref_hip:.1f}"
    )
    return np.clip(np.round(aligned), 0, 255).astype(np.uint8), True


def _resize_pil(img_rgb: np.ndarray, width: int, height: int) -> Image.Image:
    return Image.fromarray(img_rgb).convert("RGB").resize((width, height), Image.LANCZOS)


def _sample_studio_bg_rgb(img_rgb: np.ndarray) -> Tuple[int, int, int]:
    """Sample actual studio background color from the four corners of an avatar capture."""
    arr = img_rgb[:, :, :3] if img_rgb.ndim == 3 and img_rgb.shape[2] >= 3 else img_rgb
    h, w = arr.shape[:2]
    p = max(4, min(20, h // 10, w // 10))
    corners = np.concatenate(
        [
            arr[:p, :p].reshape(-1, 3),
            arr[:p, -p:].reshape(-1, 3),
            arr[-p:, :p].reshape(-1, 3),
            arr[-p:, -p:].reshape(-1, 3),
        ],
        axis=0,
    )
    med = np.median(corners, axis=0)
    return (int(round(float(med[0]))), int(round(float(med[1]))), int(round(float(med[2]))))


def _pillarbox_avatar(
    avatar_rgb: np.ndarray,
    width: int,
    height: int,
) -> Tuple[Image.Image, Dict[str, Any]]:
    """Aspect-preserving avatar prep (v31): pad narrow axis with sampled studio bg color
    to match render canvas aspect BEFORE uniform resize (zero horizontal/vertical stretch).
    Returns `(canvas_pil, transform_meta)` so keypoints and px_per_cm map cleanly back
    to the un-padded source coordinate space.
    """
    img = Image.fromarray(avatar_rgb).convert("RGB")
    src_w, src_h = img.width, img.height
    bg_rgb = _sample_studio_bg_rgb(np.asarray(img, dtype=np.uint8))

    scale = min(width / max(src_w, 1), height / max(src_h, 1))
    new_w = max(1, min(width, int(round(src_w * scale))))
    new_h = max(1, min(height, int(round(src_h * scale))))
    pad_x = (width - new_w) // 2
    pad_y = (height - new_h) // 2

    resized = img.resize((new_w, new_h), Image.LANCZOS)
    canvas = Image.new("RGB", (width, height), bg_rgb)
    canvas.paste(resized, (pad_x, pad_y))
    meta: Dict[str, Any] = {
        "src_w": src_w,
        "src_h": src_h,
        "canvas_w": width,
        "canvas_h": height,
        "scale": scale,
        "pad_x": pad_x,
        "pad_y": pad_y,
        "new_w": new_w,
        "new_h": new_h,
        "bg_rgb": bg_rgb,
        "aspect_fix": True,
    }
    return canvas, meta


def _unpad_keypoints_to_source(
    canvas_keypoints: Dict[str, Tuple[float, float]],
    meta: Dict[str, Any],
) -> Dict[str, Tuple[float, float]]:
    """Map keypoints detected on the pillarboxed render canvas back to un-padded source pixels."""
    s = max(float(meta.get("scale", 1.0)), 1e-6)
    pad_x = float(meta.get("pad_x", 0.0))
    pad_y = float(meta.get("pad_y", 0.0))
    return {
        k: ((float(pt[0]) - pad_x) / s, (float(pt[1]) - pad_y) / s)
        for k, pt in (canvas_keypoints or {}).items()
    }


def _measure_garment_anchor_px(garment_rgb: np.ndarray, slot: str) -> Optional[float]:
    """Measure the garment cutout's implied shoulder/chest (top) or waist/hip (bottom) pixel width."""
    if garment_rgb.ndim != 3 or garment_rgb.shape[2] < 3:
        return None
    fg = np.min(garment_rgb[:, :, :3], axis=2) < 245
    ys = np.where(np.any(fg, axis=1))[0]
    if len(ys) < 4:
        return None
    y0, y1 = int(ys.min()), int(ys.max())
    gh = max(1, y1 - y0)
    # Sample multiple horizontal rows across the anchor band and take median width
    if slot == "bottom":
        fracs = (0.10, 0.16, 0.22, 0.28)
    else:
        # Upper shoulder/chest band (avoids wide outstretched tee-sleeve tips at extreme top)
        fracs = (0.20, 0.28, 0.36, 0.44)
    widths: List[float] = []
    for f in fracs:
        yr = max(y0, min(y1, int(y0 + gh * f)))
        xs = np.where(fg[yr])[0]
        if len(xs) >= 2:
            widths.append(float(xs.max() - xs.min()))
    if not widths:
        return None
    return float(np.median(widths))


def _letterbox_reference(
    garment_rgb: np.ndarray,
    width: int,
    height: int,
    *,
    ref_keypoints: Optional[Dict[str, Tuple[float, float]]] = None,
    slot: Optional[str] = None,
    ease: float = 0.08,
    calibrated: bool = False,
    avatar_scale: Optional[float] = None,
) -> Image.Image:
    """H8 (v26) + TASK B (v30) + v31 consistent coord-space telemetry:
    letterbox a garment cutout onto a white canvas at NATIVE aspect, with optional
    body-scale calibration when `calibrated=True` and avatar keypoints are available.

    Coordinate space: both `garm_lb_px` and `body_anchor_canvas_px` are measured on the
    exact same `(width, height)` render canvas (where `ref_keypoints` live). When
    `avatar_scale` (uniform source->canvas scale from `_pillarbox_avatar`) is supplied,
    we also compute and log `body_anchor_src_px = body_anchor_canvas_px / avatar_scale`
    so source and canvas anchors are both audited.
    """
    img = Image.fromarray(garment_rgb).convert("RGB")
    base_scale = min(width / img.width, height / img.height)
    cal_factor = 1.0

    if calibrated and ref_keypoints:
        slot_str = str(slot or "inner_top")
        body_anchor_px: Optional[float] = None
        if slot_str == "bottom":
            lh, rh = ref_keypoints.get("left_hip"), ref_keypoints.get("right_hip")
            if lh is not None and rh is not None:
                # Hip joint span * 1.80 ~= anatomical hip breadth
                body_anchor_px = abs(float(rh[0]) - float(lh[0])) * 1.80
        else:
            ls, rs = ref_keypoints.get("left_shoulder"), ref_keypoints.get("right_shoulder")
            if ls is not None and rs is not None:
                # Biacromial shoulder span * 1.28 ~= bideltoid / garment shoulder width
                body_anchor_px = abs(float(rs[0]) - float(ls[0])) * 1.28

        garm_raw_anchor = _measure_garment_anchor_px(garment_rgb, slot_str)
        if body_anchor_px and body_anchor_px > 10.0 and garm_raw_anchor and garm_raw_anchor > 10.0:
            lb_garment_px = garm_raw_anchor * base_scale
            target_px = body_anchor_px * (1.0 + float(ease))
            raw_ratio = target_px / max(lb_garment_px, 1.0)
            cal_factor = max(0.85, min(1.15, raw_ratio))
            src_anchor_str = (
                f"{body_anchor_px / avatar_scale:.1f}"
                if avatar_scale and avatar_scale > 1e-6
                else "n/a(stretched)"
            )
            print(
                f"[track1A] REF_SCALE=calibrated slot={slot_str} coord_space=canvas({width}x{height}) "
                f"garm_lb_px={lb_garment_px:.1f} body_anchor_canvas_px={body_anchor_px:.1f} "
                f"body_anchor_src_px={src_anchor_str} ease={ease:.2f} "
                f"raw_ratio={raw_ratio:.3f} cal_factor={cal_factor:.3f}"
            )
        else:
            print(
                f"[track1A] REF_SCALE=calibrated slot={slot_str} fallback to plain letterbox "
                f"(body_anchor_px={body_anchor_px}, garm_raw_anchor={garm_raw_anchor})"
            )

    scale = base_scale * cal_factor
    new_w, new_h = max(1, int(round(img.width * scale))), max(1, int(round(img.height * scale)))
    resized = img.resize((new_w, new_h), Image.LANCZOS)
    canvas = Image.new("RGB", (width, height), (255, 255, 255))
    canvas.paste(resized, ((width - new_w) // 2, (height - new_h) // 2))
    return canvas


# v79: module-level prompt constant for the polish reconstruction pass
# (translated from J's v78 reconstruction spec; installed verbatim intent).
PROMPT_POLISH_RECONSTRUCTION = (
    "HIGH-END PHOTOREALISTIC PORTRAIT RECONSTRUCTION of the man in this reference photograph. "
    "This is a complete photographic reconstruction guided by the original image, not a simple retouch. "
    "IDENTITY (highest priority): the same recognizable individual - identical facial identity, "
    "facial structure and proportions, eye shape and spacing, nose, mouth, jawline, naturally curly "
    "dark hair, full beard and natural facial hair pattern, apparent age. Broad substantial build, "
    "thick arms, wide shoulders. Do NOT replace him with a different, generic, idealized male model; "
    "keep realistic facial asymmetry and natural anatomy. "
    "SUBTLE ENHANCEMENTS: cleaner even skin tone with authentic pores and fine lines preserved; "
    "slightly refined jawline; groomed, well-maintained beard with natural curls enhanced; clear eyes; "
    "serious confident composed expression; subtly improved chest, shoulder, deltoid, arm and natural "
    "abdominal definition; slightly better waist and torso definition while preserving realistic body "
    "fat; upright relaxed confident posture. Moderately more fit and photogenic - never exaggerated "
    "bodybuilding anatomy, artificial six-pack, or extreme fat loss. "
    "WARDROBE (unchanged in character): shirtless upper body, dark indigo denim jeans with natural "
    "creases and fading, visible stitching and authentic fabric texture, dark brown leather belt with "
    "realistic buckle, rugged tan leather work boots with laces and leather grain. "
    "ENVIRONMENT: reconstruct his unfinished basement into an elegant clean minimalist industrial "
    "portrait setting - exposed natural wood ceiling joists, light-gray painted masonry walls, smooth "
    "polished concrete floor with realistic contact shadows, natural perspective; remove all clutter, "
    "cords, boxes, tool cabinets and screens; upscale industrial atmosphere, NOT a generic studio. "
    "LIGHTING: professional editorial arrangement - large diffused softbox key from 45 degrees "
    "camera-left, soft frontal fill preserving facial detail, subtle warm rim light on hair shoulders "
    "and contours, warm architectural ambient on the background; natural dimensional facial "
    "illumination, soft shadow gradients, warm lifelike skin tones, slightly cooler neutral-gray "
    "background, balanced exposure, no harsh overhead glare, no flat flash, no glowing outlines. "
    "CAMERA: full-frame 50-70mm look, eye-level, moderate depth of field, face and body sharp, "
    "background softly diffused but recognizable, excellent dynamic range, no distorted proportions. "
    "COLOR: restrained premium editorial grade - warm natural skin tones, muted cooler grays in the "
    "environment, rich wood tones, deep but detailed shadows, controlled highlights, realistic denim "
    "and leather textures, natural subsurface skin scattering, no HDR, no oversaturation, no waxy or "
    "airbrushed skin. "
    "TEXTURES: visible natural skin pores, individual beard hairs, realistic curly hair strands, "
    "natural chest and arm hair, accurate hands and fingers, believable floor contact shadows, "
    "consistent perspective - must withstand close inspection without visible AI artifacts. "
    "Vertical 3:5 full-body portrait, subject centered, facing camera, feet shoulder-width, arms "
    "relaxed at sides, direct eye contact, entire head to footwear visible with balanced negative "
    "space. The result must read as the same man professionally photographed under ideal lighting in "
    "a beautifully prepared version of his original environment."
)

class _BaseTrack1Engine:
    group_name: str = "track1_qwen"
    model_id: str = MODEL_IDS["track1_qwen"]

    def __init__(
        self,
        vram: VRAMResidencyManager,
        perception: PerceptionSuite,
        *,
        synthetic_mode: bool = False,
    ) -> None:
        self.vram = vram
        self.perception = perception
        self.synthetic_mode = synthetic_mode
        self.debug_flags: Dict[str, Any] = {}
        self.last_debug_frames: Dict[str, np.ndarray] = {}

    def _load_pipeline(self) -> Any:
        raise NotImplementedError

    def _run_multiref_edit(
        self,
        images: List[Image.Image],
        prompt: str,
        *,
        seed: int = 42,
        width: int = DEFAULT_RENDER_WIDTH,
        height: int = DEFAULT_RENDER_HEIGHT,
    ) -> np.ndarray:
        raise NotImplementedError

    def _synthetic_composite(
        self,
        avatar_rgb: np.ndarray,
        garment_rgbs: List[np.ndarray],
        width: int,
        height: int,
    ) -> np.ndarray:
        base = np.array(_resize_pil(avatar_rgb, width, height), dtype=np.float32)
        # Subtle deterministic tint in torso region so dry-run output is visually distinct
        if garment_rgbs:
            mean_col = np.mean(
                [np.mean(g.reshape(-1, 3), axis=0) for g in garment_rgbs], axis=0
            )
            y0, y1 = int(height * 0.24), int(height * 0.68)
            x0, x1 = int(width * 0.34), int(width * 0.66)
            base[y0:y1, x0:x1] = base[y0:y1, x0:x1] * 0.72 + mean_col * 0.28
        return np.clip(np.round(base), 0, 255).astype(np.uint8)

    def polish_subject_light(
        self,
        front_rgb: np.ndarray,
        *,
        seed: int = 42,
    ) -> Optional[np.ndarray]:
        """v69 Level 2: light generative polish for body uploads. Returns None
        in synthetic mode (caller ships the original). Identity is QA-gated
        by the caller via ArcFace — a failed gate ships the original."""
        return None

    def normalize_avatar_mode3b(
        self,
        front_rgb: np.ndarray,
        *,
        seed: int = 42,
    ) -> np.ndarray:
        """Stage 3 Mode 3B: Self-hosted studio normalization for bulky-capture subjects."""
        h, w = DEFAULT_RENDER_HEIGHT, DEFAULT_RENDER_WIDTH
        if self.synthetic_mode:
            return np.array(_resize_pil(front_rgb, w, h), dtype=np.uint8)
        prompt = (
            "Convert into a clean, neutral studio cyclorama full-body photograph of the exact same person "
            "wearing fitted neutral athletic base layers (dark fitted tee and leggings/shorts), "
            "preserving exact face, hair, body proportions, silhouette width, and standing pose verbatim."
        )
        return self._run_multiref_edit([_resize_pil(front_rgb, w, h)], prompt, seed=seed, width=w, height=h)

    def polish_subject_light(
        self,
        front_rgb: np.ndarray,
        *,
        seed: int = 42,
        extra_refs: Optional[List[np.ndarray]] = None,
        ref_roles: str = "",
        prompt_override: Optional[str] = None,
    ) -> Optional[np.ndarray]:
        """v79 (Qwen): portrait reconstruction polish - aspect-preserving.

        Phase 1 (J 2026-12-22): NO forced 1024x1024 stretch. Generation runs
        on a native landscape/portrait canvas matched to the input's aspect
        (1024x1536 for portrait, 1536x1024 for landscape, capped at 1.5MP
        classes the pipeline handles well). Dimensions logged at every stage.
        Control-mode 40 steps, real negative prompt (J's list).
        """
        if self.synthetic_mode:
            return None
        import cv2  # type: ignore

        ih, iw = front_rgb.shape[:2]
        aspect = ih / max(iw, 1)
        # Native canvas classes (multiples of 16 for VAE):
        if aspect >= 1.15:
            W, H = 1024, 1536
        elif aspect <= 0.87:
            W, H = 1536, 1024
        else:
            W, H = 1328, 1328  # near-square class
        # Fit INSIDE the canvas, preserving aspect (letterbox math, no stretch):
        scale = min(W / iw, H / ih)
        rw, rh = max(64, int(round(iw * scale / 16)) * 16), max(64, int(round(ih * scale / 16)) * 16)
        rw, rh = min(rw, W), min(rh, H)
        resized = cv2.resize(front_rgb, (rw, rh), interpolation=cv2.INTER_LANCZOS4)
        print(f"[polish L2] stage-dims: input={iw}x{ih} aspect={aspect:.3f} canvas={W}x{H} conditioned_at={rw}x{rh}", flush=True)
        print(f"[polish L2] stage-dims: NO geometric distortion (pure resize {iw}x{ih} -> {rw}x{rh})", flush=True)

        # Phase 2/3 (J 2026-12-22): optional extra reference images.
        # extra_refs[0] = face crop (experiment A3) or ChatGPT-styled target
        # (experiment B, ref_roles declares which).
        imgs = [_resize_pil(resized, rw, rh)]
        prepped_extra = []
        for idx, ex in enumerate(extra_refs or []):
            eh, ew = ex.shape[:2]
            e_aspect = eh / max(ew, 1)
            if e_aspect >= 1.15:
                eW, eH = 1024, 1536
            elif e_aspect <= 0.87:
                eW, eH = 1536, 1024
            else:
                eW, eH = 1328, 1328
            esc = min(eW / ew, eH / eh)
            erw, erh = min(max(64, int(round(ew * esc / 16)) * 16), eW), min(max(64, int(round(eh * esc / 16)) * 16), eH)
            er = cv2.resize(ex, (erw, erh), interpolation=cv2.INTER_LANCZOS4)
            prepped_extra.append(_resize_pil(er, erw, erh))
            print(f"[polish L2] stage-dims: extra_ref[{idx}] {ew}x{eh} -> {erw}x{erh} (no distortion)", flush=True)
        imgs.extend(prepped_extra)
        # v80 (J directive): verbatim spec passthrough - ZERO translation.
        prompt_text = str(prompt_override) if prompt_override else PROMPT_POLISH_RECONSTRUCTION
        if prompt_override:
            print(f"[polish L2] USING VERBATIM override prompt ({len(prompt_text)} chars) - not the built-in translation", flush=True)
        if ref_roles:
            prompt_text = ref_roles + " " + prompt_text
            print(f"[polish L2] ref-roles prefix applied ({len(ref_roles)} chars)", flush=True)
        print(f"[polish L2] conditioning images: {len(imgs)} (main={rw}x{rh})", flush=True)
        saved_flags = dict(getattr(self, "debug_flags", None) or {})
        self.debug_flags = {**saved_flags, "lora_off_40step": True}
        try:
            out = self._run_multiref_edit(
                imgs, prompt_text, seed=seed, width=rw, height=rh
            )
        finally:
            self.debug_flags = saved_flags
        oh, ow = out.shape[:2]
        print(f"[polish L2] stage-dims: generated={ow}x{oh} -> resize-back target={iw}x{ih}", flush=True)
        back = cv2.resize(out, (iw, ih), interpolation=cv2.INTER_AREA) if (ow, oh) != (iw, ih) else out
        print(f"[polish L2] stage-dims: final_output={back.shape[1]}x{back.shape[0]} (matches input aspect: {abs((back.shape[0]/back.shape[1]) - aspect) < 0.02})", flush=True)
        return back


    def generate_avatar_pose(
        self,
        neutral_rgb: np.ndarray,
        pose_spec: Any,
        *,
        seed: int = 42,
    ) -> np.ndarray:
        """Generate a posed studio twin from the canonical neutral avatar via Track-1 Qwen."""
        src_h, src_w = neutral_rgb.shape[:2]
        if self.synthetic_mode:
            # Preserve dimensions & identity in synthetic dry-runs with deterministic subtle shift
            return neutral_rgb[:, :, :3].copy().astype(np.uint8)
        h, w = DEFAULT_RENDER_HEIGHT, DEFAULT_RENDER_WIDTH
        prompt = (
            getattr(pose_spec, "prompt_template", None)
            or (pose_spec.get("prompt_template") if isinstance(pose_spec, dict) else None)
            or (
                "Reposition the person from Picture 1 into a distinct natural standing studio pose "
                "while preserving the EXACT clothing worn in Picture 1 (same t-shirt/top and pants, "
                "same colors, same fit) and keeping the exact face, hair, skin tone, body proportions, "
                "height, lighting, and plain #EEF0F3 studio backdrop from Picture 1 verbatim. "
                "Do NOT remove or change any clothing. Do NOT cross the legs/ankles unless specified."
            )
        )
        av_pil, av_meta = _pillarbox_avatar(neutral_rgb, w, h)
        print(
            f"[track1A] AVATAR_POSE PILLARBOX src={av_meta['src_w']}x{av_meta['src_h']} "
            f"-> canvas={w}x{h} scale={av_meta['scale']:.4f} "
            f"pad=({av_meta['pad_x']},{av_meta['pad_y']}) bg={av_meta['bg_rgb']}"
        )
        prev_dbg = dict(getattr(self, "debug_flags", None) or {})
        pose_dbg = dict(prev_dbg)
        if not str(pose_dbg.get("quant_mode") or "").strip():
            env_prec = str(os.environ.get("APPROACH2_QWEN_PRECISION") or "").strip().lower()
            gpu_default_qm = default_pose_quant_mode_for_gpu()
            if env_prec in ("nf8", "int8", "bf16"):
                pose_dbg["quant_mode"] = "int8" if env_prec == "nf8" else env_prec
            else:
                pose_dbg["quant_mode"] = gpu_default_qm
        if "lightning_scheduler" not in pose_dbg:
            pose_dbg["lightning_scheduler"] = POSE_TRACK1_DEFAULT_LIGHTNING_SCHEDULER
        pose_dbg["pose_require_mosaic_free"] = True
        self.debug_flags = pose_dbg
        try:
            out = self._run_multiref_edit(
                [av_pil],
                str(prompt),
                seed=seed,
                width=w,
                height=h,
            )
        finally:
            self.debug_flags = prev_dbg
        pad_x = int(av_meta["pad_x"])
        pad_y = int(av_meta["pad_y"])
        new_w = int(av_meta["new_w"])
        new_h = int(av_meta["new_h"])
        if (
            out.shape[0] == h
            and out.shape[1] == w
            and (pad_x > 0 or pad_y > 0)
            and pad_y + new_h <= h
            and pad_x + new_w <= w
        ):
            out = out[pad_y : pad_y + new_h, pad_x : pad_x + new_w]
        if out.shape[0] != src_h or out.shape[1] != src_w:
            out = np.array(_resize_pil(out, src_w, src_h), dtype=np.uint8)
        return out

    def de_occlude_garment(
        self,
        garment_rgb: np.ndarray,
        slot: str,
        *,
        seed: int = 42,
    ) -> Optional[np.ndarray]:
        """v68: generative de-occlusion for crossed-arms / obstructed shots.

        Removes the wearer's arms/hands/watch, reconstructs the garment fabric
        they hid, and returns the garment ALONE as RGBA on pure white.
        Fabric-structure preservation (placket, buttons, seams, collar, hem,
        weave) is required in the prompt; the caller QA-gates the result, so a
        bad generation never ships silently. Synthetic mode returns None.
        """
        return None

    def normalize_garment_flatlay(
        self,
        garment_rgb: np.ndarray,
        slot: str,
        *,
        seed: int = 42,
    ) -> np.ndarray:
        """Stage 4a optional self-hosted flat-lay garment normalization."""
        h, w = 768, 768
        if self.synthetic_mode:
            return np.array(_resize_pil(garment_rgb, w, h), dtype=np.uint8)
        prompt = (
            f"Clean studio product flat-lay photograph of this exact {slot} garment on a pure white background, "
            "preserving exact color, fabric weave, logos, stripes, seams, and buttons."
        )
        return self._run_multiref_edit([_resize_pil(garment_rgb, w, h)], prompt, seed=seed, width=w, height=h)

    def de_occlude_garment(
        self,
        garment_rgb: np.ndarray,
        slot: str,
        *,
        seed: int = 42,
    ) -> Optional[np.ndarray]:
        """v68 (Qwen): remove wearer arms/hands/watch from an on-model garment
        shot and reconstruct the fabric they hide; garment alone on white."""
        h, w = 1024, 1024
        if self.synthetic_mode:
            return None
        prompt = (
            f"Remove the person's arms, hands, wrists, watch, and jewelry from this photograph entirely. "
            f"Output ONLY the {slot} garment itself, laid flat, on a pure white background. "
            "Reconstruct the garment fabric wherever the arms or hands covered it, matching the surrounding "
            "color and fabric weave exactly and continuously. "
            "PRESERVE every garment detail exactly as photographed: necklines, collars, hems, cuffs, seams, "
            "pleats, button plackets, buttons, zippers, prints, logos, and graphics must remain in their "
            "exact positions, sizes, and colors. Do not add, remove, or restyle any garment feature."
        )
        out = self._run_multiref_edit(
            [_resize_pil(garment_rgb, w, h)], prompt, seed=seed, width=w, height=h
        )
        return out

    def apply_accessories_post_pass(
        self,
        compiled_rgb: np.ndarray,
        accessory_images_by_id: Dict[str, np.ndarray],
        accessory_items: List[Dict[str, Any]],
        *,
        seed: int = 42,
        width: Optional[int] = None,
        height: Optional[int] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Run ONE combined non-destructive Qwen edit pass adding all accessories onto `compiled_rgb` (P4)."""
        h, w = compiled_rgb.shape[:2]
        out_w = int(width or w)
        out_h = int(height or h)

        valid_items: List[Tuple[str, Dict[str, Any], np.ndarray]] = []
        for idx, item in enumerate(accessory_items or []):
            gid = str(item.get("garment_id") or f"acc_{idx}")
            acc_rgb = accessory_images_by_id.get(gid)
            if acc_rgb is not None:
                valid_items.append((gid, item, acc_rgb))

        if not valid_items:
            return compiled_rgb, {"ran": False, "pass_count": 0, "garment_ids": []}

        prompt = build_accessories_post_pass_prompt([it for _, it, _ in valid_items])
        gids = [gid for gid, _, _ in valid_items]

        if self.synthetic_mode:
            base = np.array(_resize_pil(compiled_rgb, out_w, out_h), dtype=np.float32)
            # Subtle deterministic accessory highlight band (1 combined pass)
            mean_col = np.mean(
                [np.mean(rgb[:, :, :3].reshape(-1, 3), axis=0) for _, _, rgb in valid_items],
                axis=0,
            )
            y0, y1 = int(out_h * 0.22), int(out_h * 0.30)
            x0, x1 = int(out_w * 0.42), int(out_w * 0.58)
            base[y0:y1, x0:x1] = base[y0:y1, x0:x1] * 0.85 + mean_col * 0.15
            out_rgb = np.clip(np.round(base), 0, 255).astype(np.uint8)
        else:
            base_pil = _resize_pil(compiled_rgb, out_w, out_h)
            ref_pils = [
                _letterbox_reference(acc_rgb, out_w, out_h) for _, _, acc_rgb in valid_items
            ]
            out_rgb = self._run_multiref_edit(
                [base_pil] + ref_pils,
                prompt,
                seed=seed,
                width=out_w,
                height=out_h,
            )
            if out_rgb.shape[:2] != (h, w):
                out_rgb = np.array(
                    Image.fromarray(out_rgb).convert("RGB").resize((w, h), Image.LANCZOS),
                    dtype=np.uint8,
                )

        print(
            f"[track1A] ACCESSORIES POST-PASS: 1 combined Qwen edit pass for "
            f"{len(valid_items)} item(s) ({gids})"
        )
        return out_rgb, {
            "ran": True,
            "pass_count": 1,
            "backend": self.group_name,
            "garment_ids": gids,
            "item_count": len(valid_items),
            "prompt_used": prompt,
        }

    def render_outfit(
        self,
        avatar_rgb: np.ndarray,
        garment_images_by_id: Dict[str, np.ndarray],
        raw_layers: List[Dict[str, Any]],
        raw_styling: Dict[str, Any],
        *,
        px_per_cm: float = 4.8,
        fit_deltas: Optional[List[Dict[str, Any]]] = None,
        seed: int = 42,
        width: int = DEFAULT_RENDER_WIDTH,
        height: int = DEFAULT_RENDER_HEIGHT,
        allow_shoes_retry: bool = True,
    ) -> Track1SynthesisResult:
        """Execute Outfit-First Track 1 synthesis (1 pass for <=3 garments, 2 stages for 4)."""
        t0 = time.time()

        # H8-control (v26/v28): avatar-only render — ZERO garment references. If this
        # produces a clean (unchanged) avatar, the DiT itself is fine and the
        # mosaic is definitively a garment-reference-latent phenomenon.
        # Optional TASK 3 flag `apply_lock_control` runs perception + apply_pixel_lock
        # on the control output to verify face/hair/hands/feet/bg identity restoration.
        if not raw_layers:
            _dbg = getattr(self, "debug_flags", None) or {}
            _apply_lock = bool(_dbg.get("apply_lock_control"))
            _aspect_fix = bool(_dbg.get("aspect_fix"))
            print(
                f"[track1A] H8-CONTROL: avatar-only render (no garment references, "
                f"apply_lock_control={_apply_lock}, aspect_fix={_aspect_fix})"
            )
            if _aspect_fix:
                _av_pil, _av_meta = _pillarbox_avatar(avatar_rgb, width, height)
                avatar_resized = np.array(_av_pil, dtype=np.uint8)
                print(
                    f"[track1A] ASPECT_FIX=True (H8-control) src={_av_meta['src_w']}x{_av_meta['src_h']} "
                    f"-> canvas={width}x{height} scale={_av_meta['scale']:.4f} "
                    f"pad=({_av_meta['pad_x']},{_av_meta['pad_y']}) bg={_av_meta['bg_rgb']}"
                )
            else:
                avatar_resized = np.array(_resize_pil(avatar_rgb, width, height), dtype=np.uint8)
            pil_inputs = [Image.fromarray(avatar_resized)]
            prompt = (
                "The exact same person from Picture 1 standing unchanged, "
                "preserving face, pose, body proportions, and studio background verbatim."
            )
            cand_rgb = self._run_multiref_edit(pil_inputs, prompt, seed=seed, width=width, height=height)
            self.last_debug_frames = {
                "debug_avatar.png": avatar_resized,
                "debug_cand_raw.png": cand_rgb,
            }
            if _apply_lock:
                print("[track1A] H8-CONTROL: running perception + apply_pixel_lock")
                ref_perc: PerceptionBundle = self.perception.analyze_person(avatar_resized)
                cand_perc: PerceptionBundle = self.perception.analyze_person(cand_rgb)
                clamped_ctrl_garm, ctrl_dropped = _clamp_garment_mask_to_avatar(
                    cand_perc.garment_mask, ref_perc.foreground_matte, radius_px=45
                )
                print(f"[track1A] H8-CONTROL GARMENT_MASK_CLAMP (r=45px): dropped_offbody_px={ctrl_dropped}")
                locked = apply_pixel_lock(
                    original_rgb=avatar_resized,
                    rendered_rgb=cand_rgb,
                    original_identity_mask=ref_perc.identity_lock_mask,
                    rendered_garment_mask=clamped_ctrl_garm,
                    feather_px=8,
                    neck_band_mask=ref_perc.neck_mask,
                )
                locked_perc: PerceptionBundle = self.perception.analyze_person(locked.composited)
                ip1_raw = evaluate_ip1_identity_anatomy(
                    ref_perc.face_embedding,
                    cand_perc.face_embedding,
                    ref_perc.keypoints,
                    cand_perc.keypoints,
                    ref_perc.body_height_px,
                )
                ip1_locked = evaluate_ip1_identity_anatomy(
                    ref_perc.face_embedding,
                    locked_perc.face_embedding,
                    ref_perc.keypoints,
                    locked_perc.keypoints,
                    ref_perc.body_height_px,
                )
                ip2_locked = evaluate_ip2_occlusion_preservation(
                    avatar_resized,
                    locked.composited,
                    locked.lock_alpha > 0.9,
                )
                self.last_debug_frames["debug_locked.png"] = locked.composited
                print(
                    f"[track1A] H8-CONTROL LOCK QA: raw_arcface={ip1_raw.arcface_cosine:.4f} "
                    f"locked_arcface={ip1_locked.arcface_cosine:.4f} "
                    f"locked_kp_drift={ip1_locked.keypoint_drift_pct:.3f}% "
                    f"ip2_psnr={ip2_locked.psnr_db:.2f}dB ip2_l1={ip2_locked.l1_error:.5f} "
                    f"lock_stats={locked.stats}"
                )
                qa_warnings = []
                if not ip1_locked.passed:
                    qa_warnings.append(f"IP-1: {ip1_locked.reason}")
                if not ip2_locked.passed:
                    qa_warnings.append(f"IP-2: {ip2_locked.reason}")
                return Track1SynthesisResult(
                    render_rgb=locked.composited,
                    engine_used=self.group_name,
                    stages_run=0,
                    prompt_used=prompt,
                    inter_pass_qa={
                        "passed": bool(ip1_locked.passed and ip2_locked.passed),
                        "pass_count": 0,
                        "control": "avatar_only_locked",
                        "ip1_arcface_raw": round(ip1_raw.arcface_cosine, 4),
                        "ip1_arcface": round(ip1_locked.arcface_cosine, 4),
                        "ip1_keypoint_drift_pct": round(ip1_locked.keypoint_drift_pct, 3),
                        "ip2_psnr_db": round(ip2_locked.psnr_db, 2),
                        "ip2_l1": round(ip2_locked.l1_error, 5),
                        "warnings": qa_warnings,
                    },
                    pixel_lock_stats=locked.stats,
                    latency_sec=round(time.time() - t0, 2),
                    debug_frames=dict(self.last_debug_frames) if _dbg.get("upload_debug_images") else {},
                )
            # NOTE: no perception/QA when apply_lock_control is False — QA is unused
            # for the raw control and analyze_person takes extra time on fresh pods.
            return Track1SynthesisResult(
                render_rgb=cand_rgb,
                engine_used=self.group_name,
                stages_run=0,
                prompt_used=prompt,
                inter_pass_qa={"passed": True, "pass_count": 0, "control": "avatar_only"},
                pixel_lock_stats={},
                latency_sec=round(time.time() - t0, 2),
                debug_frames=dict(self.last_debug_frames) if _dbg.get("upload_debug_images") else {},
            )

        # Small-VRAM GPUs (T4 15GB): 768x1024 4-image conditioning OOMs.
        # Drop to 512x680 - alpha-fix still testable, resolution later on L4.
        import torch as _torch

        try:
            _vram_gb = _torch.cuda.get_device_properties(0).total_memory / 1e9
        except Exception:
            _vram_gb = 24.0
        if _vram_gb < 18.0:
            render_width, render_height = 512, 680
            print(
                f"[track1A] small-VRAM GPU ({_vram_gb:.1f}GB): render "
                f"{render_width}x{render_height} (was 768x1024)"
            )
        elif (getattr(self, "debug_flags", {}) or {}).get("render_size"):
            # H9 diagnostic (v27): payload-driven resolution override, e.g.
            # "1024x1024" — tests whether non-square non-native sizes break
            # the RoPE/positional grid and produce full-frame mosaic.
            try:
                _w, _h = str((getattr(self, "debug_flags", {}) or {}).get("render_size")).lower().split("x")
                render_width, render_height = int(_w), int(_h)
                print(f"[track1A] H9: render size override {render_width}x{render_height}")
            except Exception as _e:
                render_width, render_height = DEFAULT_RENDER_WIDTH, DEFAULT_RENDER_HEIGHT
                print(f"[track1A] H9 override parse failed ({_e}) - default size")
        else:
            render_width, render_height = DEFAULT_RENDER_WIDTH, DEFAULT_RENDER_HEIGHT
        self.debug_flags = dict(getattr(self, "debug_flags", {}) or {})
        _aspect_fix = bool(self.debug_flags.get("aspect_fix"))
        avatar_meta: Optional[Dict[str, Any]] = None
        if _aspect_fix:
            _av_pil, avatar_meta = _pillarbox_avatar(avatar_rgb, render_width, render_height)
            avatar_resized = np.array(_av_pil, dtype=np.uint8)
            _src_ppc = float(px_per_cm) / max(float(avatar_meta["scale"]), 1e-6)
            print(
                f"[track1A] ASPECT_FIX=True src={avatar_meta['src_w']}x{avatar_meta['src_h']} "
                f"(aspect={avatar_meta['src_w']/max(avatar_meta['src_h'],1):.3f}) -> "
                f"canvas={render_width}x{render_height} (aspect={render_width/render_height:.3f}) "
                f"scale={avatar_meta['scale']:.4f} pad=({avatar_meta['pad_x']},{avatar_meta['pad_y']}) "
                f"bg={avatar_meta['bg_rgb']} src_px_per_cm={_src_ppc:.3f} canvas_px_per_cm={px_per_cm:.3f}"
            )
        else:
            avatar_resized = np.array(
                _resize_pil(avatar_rgb, render_width, render_height), dtype=np.uint8
            )
            print(
                f"[track1A] ASPECT_FIX=False (legacy stretch) src={avatar_rgb.shape[1]}x{avatar_rgb.shape[0]} "
                f"-> canvas={render_width}x{render_height}"
            )
        ref_perc: PerceptionBundle = self.perception.analyze_person(avatar_resized)

        plan: CompiledOutfitPlan = compile_outfit_plan("track1_outfit", raw_layers, raw_styling)
        layer_by_id = {str(l.get("garment_id")): l for l in raw_layers}

        current_rgb = avatar_resized
        prompts_used: List[str] = []
        last_qa: Optional[InterPassQAReport] = None

        # H4 debug observability (v24): keep raw pre-pixel-lock frame + flattened
        # garment inputs for the worker to upload — full-frame vs clothing-only
        # mosaic becomes visually decidable.
        self.last_debug_frames = {"debug_avatar.png": avatar_resized}
        for gid, rgb in garment_images_by_id.items():
            self.last_debug_frames[f"debug_input_{gid}.png"] = rgb

        # TASK A (v30) + v31 aspect_fix + v33 TASK 3 landmark %: derive real metric fit_deltas on the
        # UN-PADDED source image coordinates when aspect_fix=True (isotropic scale
        # maps canvas keypoints back to source pixels and scales px_per_cm cleanly).
        _fit_mode = str(self.debug_flags.get("fit_mode") or "").strip().lower()
        effective_fit_deltas = filter_fit_deltas_for_layers(fit_deltas, raw_layers)
        _ref_fg_ys = (
            np.where(ref_perc.foreground_matte > 0.5)[0]
            if ref_perc.foreground_matte is not None and np.any(ref_perc.foreground_matte > 0.5)
            else np.array([], dtype=np.int64)
        )
        _canvas_body_top = float(_ref_fg_ys.min()) if len(_ref_fg_ys) > 0 else None
        _canvas_body_h = (
            float(_ref_fg_ys.max() - _ref_fg_ys.min()) if len(_ref_fg_ys) > 10 else float(ref_perc.body_height_px)
        )
        if _fit_mode == "keyed" and not effective_fit_deltas:
            if avatar_meta is not None:
                src_kps = _unpad_keypoints_to_source(ref_perc.keypoints, avatar_meta)
                _av_s = max(float(avatar_meta["scale"]), 1e-6)
                src_ppc = float(px_per_cm) / _av_s
                _src_body_top = (
                    (_canvas_body_top - float(avatar_meta["pad_y"])) / _av_s
                    if _canvas_body_top is not None
                    else None
                )
                _src_body_h = _canvas_body_h / _av_s if _canvas_body_h > 10.0 else None
                effective_fit_deltas = derive_keyed_fit_deltas(
                    raw_layers,
                    src_kps,
                    int(avatar_meta["src_w"]),
                    int(avatar_meta["src_h"]),
                    src_ppc,
                    None,
                    body_top_y=_src_body_top,
                    body_height_px=_src_body_h,
                )
                print(
                    f"[track1A] FIT_MODE=keyed (un-padded source coords {avatar_meta['src_w']}x{avatar_meta['src_h']}, "
                    f"src_px_per_cm={src_ppc:.3f}) derived {len(effective_fit_deltas)} layer delta(s): "
                    + " ; ".join(
                        f"{d.get('garment_id')}={d.get('verdict')}({d.get('primary_ease_cm')}cm)"
                        for d in effective_fit_deltas
                    )
                )
            else:
                effective_fit_deltas = derive_keyed_fit_deltas(
                    raw_layers,
                    ref_perc.keypoints,
                    render_width,
                    render_height,
                    px_per_cm,
                    ref_perc.silhouette_widths_px,
                    body_top_y=_canvas_body_top,
                    body_height_px=_canvas_body_h,
                )
                print(
                    f"[track1A] FIT_MODE=keyed (canvas coords {render_width}x{render_height}, "
                    f"px_per_cm={px_per_cm:.3f}) derived {len(effective_fit_deltas)} layer delta(s): "
                    + " ; ".join(
                        f"{d.get('garment_id')}={d.get('verdict')}({d.get('primary_ease_cm')}cm)"
                        for d in effective_fit_deltas
                    )
                )
        else:
            print(f"[track1A] FIT_MODE={_fit_mode or 'legacy'} fit_deltas_count={len(effective_fit_deltas)}")

        last_shoes_qa: Optional[ShoesQAResult] = None
        rendered_layers_so_far: List[Dict[str, Any]] = []
        for stage in plan.track1_stages:
            stage_layers = [layer_by_id[gid] for gid in stage.garment_ids if gid in layer_by_id]
            rendered_layers_so_far.extend(stage_layers)
            # H5 (v24): optional clean prompt override for A/B testing prompt
            # conditioning interference. Set via track1 debug_flags.
            _dbg = getattr(self, "debug_flags", None) or {}
            if _dbg.get("clean_prompt"):
                wear_items: List[str] = []
                for p_idx, lyr in enumerate(stage_layers, start=2):
                    sl = str(lyr.get("slot", ""))
                    if sl == "shoes":
                        wear_items.append(f"the shoes from Picture {p_idx}")
                    elif sl == "legwear":
                        wear_items.append(f"the skin-tight legwear from Picture {p_idx}")
                    elif sl == "base_layer":
                        wear_items.append(f"the fitted base layer from Picture {p_idx}")
                    elif sl == "bottom":
                        if _is_skirt_category(_resolve_layer_category(lyr)):
                            wear_items.append(f"the skirt from Picture {p_idx}")
                        else:
                            wear_items.append(f"the jeans from Picture {p_idx}")
                    elif sl == "inner_top":
                        wear_items.append(f"the graphic t-shirt from Picture {p_idx} worn untucked")
                    elif sl == "outerwear":
                        wear_items.append(f"the open jacket from Picture {p_idx}")
                    elif sl == "mid_layer":
                        wear_items.append(f"the mid-layer from Picture {p_idx}")
                    else:
                        wear_items.append(f"the garment from Picture {p_idx}")
                wear_txt = ", ".join(wear_items) if wear_items else "the garment from Picture 2"
                prompt = (
                    f"The person in Picture 1 is wearing {wear_txt}. "
                    "Keep the person's face, pose, body proportions, and studio background from Picture 1 unchanged."
                )
            else:
                prompt = build_spatial_drape_prompt(stage_layers, plan.styling, effective_fit_deltas)
                if stage.preserve_inner_center_chest:
                    prompt += " Keep the central 36% chest graphic and tucked waistband from image 1 completely intact."

            # TASK 2 (v32): vertical_qa (default ON; set vertical_qa=false in payload for control)
            _vertical_qa = bool(_dbg.get("vertical_qa", True))
            if _vertical_qa and "single person alone" not in prompt.lower():
                prompt = f"{prompt} {VERTICAL_PROPORTION_PROMPT_CLAUSE}"

            # TASK 4 (v33b): optional geometric pre-drape prototype behind drape_mode='warp'
            # NOTE: stage.stage_index is 1-indexed in zindex_compiler.py (stage 1 = first stage).
            _drape_mode = str(_dbg.get("drape_mode") or "").strip().lower()

            garm_items = [
                (gid, layer_by_id[gid], garment_images_by_id[gid])
                for gid in stage.garment_ids
                if gid in garment_images_by_id and gid in layer_by_id
            ]
            garm_rgbs = [item[2] for item in garm_items]

            stage_base_rgb = current_rgb
            if _drape_mode == "warp" and stage.stage_index <= 1:
                top_item = next(
                    (it for it in garm_items if str(it[1].get("slot")) == "inner_top"),
                    None,
                )
                if top_item is not None:
                    top_gid, _, top_rgb = top_item
                    warped_underlay, warp_meta = _build_warped_top_underlay(
                        current_rgb, ref_perc, top_rgb, ease_ratio=0.08
                    )
                    if warp_meta.get("warped"):
                        stage_base_rgb = warped_underlay
                        self.last_debug_frames["debug_warp_underlay.png"] = warped_underlay
                        warp_slots = {str(l.get("slot", "")) for l in stage_layers}
                        has_warp_outer = "outerwear" in warp_slots
                        has_warp_bottom = "bottom" in warp_slots
                        if has_warp_outer and has_warp_bottom:
                            warp_clause = "keep that exact tee fit while naturally draping the open jacket and slim jeans around it."
                        elif has_warp_outer:
                            warp_clause = "keep that exact tee fit while naturally draping the open jacket around it."
                        elif has_warp_bottom:
                            warp_clause = "keep that exact tee fit while naturally draping the slim jeans below it."
                        else:
                            warp_clause = "keep that exact tee fit naturally draped on the torso."
                        prompt = (
                            f"{prompt} Picture 1 already has the inner tee fitted to exact target width and hip-bone hem; "
                            f"{warp_clause}"
                        )
                    print(f"[track1A] DRAPE_MODE=warp top_gid={top_gid} meta={warp_meta}")
                else:
                    print("[track1A] DRAPE_MODE=warp skipped (no inner_top garment in stage)")

            print(f"[track1A] VERTICAL_QA={_vertical_qa} DRAPE_MODE={_drape_mode or 'none'}")
            print(f"[track1A] PROMPT: {prompt}")
            prompts_used.append(prompt)

            prepared_refs: List[Image.Image] = []
            pil_inputs: List[Image.Image] = []
            if not self.synthetic_mode:
                # H8 (v26) + TASK B (v30): letterbox garment references at native aspect,
                # with optional body-scale calibration when ref_scale='calibrated'.
                _use_letterbox = bool(_dbg.get("letterbox_refs", True))
                _ref_scale_mode = str(_dbg.get("ref_scale") or "").strip().lower()
                _use_calibrated = _use_letterbox and (_ref_scale_mode == "calibrated")
                if _use_calibrated:
                    print("[track1A] TASK B: garment refs calibrated to avatar keypoints (ease=0.08, clamp=[0.85,1.15])")
                elif _use_letterbox:
                    print("[track1A] H8: garment refs letterboxed at native aspect (native-aspect reference prep)")

                _av_scale = float(avatar_meta["scale"]) if avatar_meta is not None else None
                for gid, layer_meta, g_rgb in garm_items:
                    if _use_letterbox:
                        ref_pil = _letterbox_reference(
                            g_rgb,
                            render_width,
                            render_height,
                            ref_keypoints=ref_perc.keypoints,
                            slot=str(layer_meta.get("slot", "inner_top")),
                            ease=0.08,
                            calibrated=_use_calibrated,
                            avatar_scale=_av_scale,
                        )
                    else:
                        ref_pil = _resize_pil(g_rgb, render_width, render_height)
                    prepared_refs.append(ref_pil)
                    self.last_debug_frames[f"debug_ref_prep_{gid}.png"] = np.array(ref_pil, dtype=np.uint8)

                avatar_stage_pil = (
                    Image.fromarray(stage_base_rgb).convert("RGB")
                    if stage_base_rgb.shape[:2] == (render_height, render_width)
                    else (
                        _pillarbox_avatar(stage_base_rgb, render_width, render_height)[0]
                        if _aspect_fix
                        else _resize_pil(stage_base_rgb, render_width, render_height)
                    )
                )
                pil_inputs = [avatar_stage_pil] + prepared_refs

            landmarks = landmarks_from_keypoints(ref_perc.keypoints, render_width, render_height, px_per_cm)
            target_slot = stage.slots[-1] if stage.slots else "inner_top"
            target_bounds = project_garment_metric_bounds(landmarks, target_slot)

            def _eval_attempt(attempt_num: int, attempt_prompt: str, attempt_seed: int):
                if self.synthetic_mode:
                    c_rgb = self._synthetic_composite(stage_base_rgb, garm_rgbs, render_width, render_height)
                else:
                    c_rgb = self._run_multiref_edit(
                        pil_inputs,
                        attempt_prompt,
                        seed=attempt_seed,
                        width=render_width,
                        height=render_height,
                    )
                c_perc = self.perception.analyze_person(c_rgb)
                if _vertical_qa:
                    c_rgb_aligned, did_align = _align_candidate_vertical_landmarks(c_rgb, ref_perc, c_perc)
                    if did_align:
                        c_rgb = c_rgb_aligned
                        c_perc = self.perception.analyze_person(c_rgb)
                # TASK 1 (v33, mandatory, always on): clamp candidate garment mask to dilated avatar foreground (45px)
                cand_garm_for_lock = c_perc.garment_mask
                stage_slots_set = {str(l.get("slot", "")) for l in stage_layers}
                if "shoes" in stage_slots_set and getattr(c_perc, "parsing_map", None) is not None:
                    shoe_m = np.isin(
                        c_perc.parsing_map, (SEGFORMER_LEFT_SHOE, SEGFORMER_RIGHT_SHOE)
                    ).astype(np.float32)
                    cand_garm_for_lock = np.maximum(cand_garm_for_lock, shoe_m)
                clamped_garm, dropped_offbody_px = _clamp_garment_mask_to_avatar(
                    cand_garm_for_lock, ref_perc.foreground_matte, radius_px=45
                )
                print(
                    f"[track1A] TASK 1 GARMENT_MASK_CLAMP (attempt {attempt_num}, r=45px): "
                    f"dropped_offbody_px={dropped_offbody_px}"
                )
                lck = apply_pixel_lock(
                    original_rgb=avatar_resized,
                    rendered_rgb=c_rgb,
                    original_identity_mask=ref_perc.identity_lock_mask,
                    rendered_garment_mask=clamped_garm,
                    feather_px=8,
                    neck_band_mask=ref_perc.neck_mask,
                )
                lck_perc = self.perception.analyze_person(lck.composited)
                lck_garm_clamped, _ = _clamp_garment_mask_to_avatar(
                    lck_perc.garment_mask, ref_perc.foreground_matte, radius_px=45
                )
                raw_arc = cosine_similarity(ref_perc.face_embedding, c_perc.face_embedding)
                a_ip1 = evaluate_ip1_identity_anatomy(
                    ref_perc.face_embedding,
                    lck_perc.face_embedding,
                    ref_perc.keypoints,
                    c_perc.keypoints,
                    ref_perc.body_height_px,
                )
                a_ip2 = evaluate_ip2_occlusion_preservation(
                    avatar_resized,
                    lck.composited,
                    lck.lock_alpha > 0.9,
                )
                a_seam = (lck.lock_alpha > 0.08) & (lck.lock_alpha < 0.92)
                a_ip3 = evaluate_ip3_boundary_coherence(
                    lck.composited,
                    clamped_garm,
                    target_bounds,
                    a_seam,
                    ref_perc.body_height_px,
                )
                a_ip4 = evaluate_ip4_vertical_proportions(ref_perc, lck_perc, render_height)
                a_ip5 = evaluate_ip5_garment_fit(
                    ref_perc,
                    lck_perc,
                    render_height,
                    fit_deltas=effective_fit_deltas,
                    clamped_garment_mask=lck_garm_clamped,
                    layers=rendered_layers_so_far,
                )
                print(
                    f"[track1A] IP-4 VERTICAL QA (attempt {attempt_num}): "
                    f"head_ratio={a_ip4.cand.head_height_ratio_pct:.2f}%(ref={a_ip4.ref.head_height_ratio_pct:.2f}%,drift={a_ip4.head_drift_pct:.2f}%) "
                    f"neck_visible={a_ip4.cand.neck_visible_px:.1f}px(ref={a_ip4.ref.neck_visible_px:.1f}px,drift={a_ip4.neck_drift_pct:.2f}%) "
                    f"shoulder_line={a_ip4.cand.shoulder_line_pct:.2f}%(ref={a_ip4.ref.shoulder_line_pct:.2f}%,drift={a_ip4.shoulder_drift_pct:.2f}%) "
                    f"hip_split={a_ip4.cand.leg_vs_torso_split_pct:.2f}%(ref={a_ip4.ref.leg_vs_torso_split_pct:.2f}%,drift={a_ip4.hip_split_drift_pct:.2f}%) "
                    f"max_drift={a_ip4.max_drift_pct:.2f}% passed={a_ip4.passed} | "
                    f"locked_arcface={a_ip1.arcface_cosine:.4f} raw_arcface={raw_arc:.4f} kp_drift={a_ip1.keypoint_drift_pct:.3f}%"
                )
                print(
                    f"[track1A] IP-5 GARMENT FIT QA (attempt {attempt_num}): "
                    f"jacket_hem_y={a_ip5.jacket_hem_y:.1f}(target={a_ip5.target_hem_y:.1f},err={a_ip5.hem_err_px:.1f}px,ok={a_ip5.hem_ok}) "
                    f"sleeve_end_y={a_ip5.sleeve_end_y:.1f}(wrist={a_ip5.wrist_y:.1f},err={a_ip5.sleeve_err_px:.1f}px,ok={a_ip5.sleeve_ok}) "
                    f"chest_w={a_ip5.chest_w_px:.1f}/{a_ip5.max_chest_w_px:.1f}px "
                    f"waist_w={a_ip5.waist_w_px:.1f}/{a_ip5.max_waist_w_px:.1f}px(ok={a_ip5.width_ok}) "
                    f"pant_hem_y={a_ip5.pant_hem_y:.1f}(ankle={a_ip5.ankle_y:.1f},err={a_ip5.pant_hem_err_px:.1f}px,ok={a_ip5.pant_hem_ok}) "
                    f"upper_checked={a_ip5.upper_checked} lower_checked={a_ip5.lower_checked} "
                    f"passed={a_ip5.passed}"
                )
                a_shoes_qa: Optional[ShoesQAResult] = None
                if "shoes" in stage_slots_set and not self.synthetic_mode:
                    a_shoes_qa = evaluate_shoes_qa(lck_perc, ref_perc, img_h=render_height)
                    print(
                        f"[track1A] SHOES QA (attempt {attempt_num}): "
                        f"passed={a_shoes_qa.passed} error_code={a_shoes_qa.error_code} "
                        f"classes={a_shoes_qa.shoe_classes_detected} px={a_shoes_qa.shoe_pixel_count} "
                        f"shoe_bottom_y={a_shoes_qa.shoe_bottom_y} person_lowest_y={a_shoes_qa.person_lowest_y} "
                        f"delta_px={a_shoes_qa.floor_delta_px} tol_px={a_shoes_qa.floor_tolerance_px:.1f}"
                    )
                a_qa = evaluate_inter_pass_gates(
                    ip1=a_ip1,
                    ip2=a_ip2,
                    ip3=a_ip3,
                    ip4=a_ip4,
                    ip5=a_ip5,
                    ip1_arcface_raw=raw_arc,
                    shoes_qa=a_shoes_qa,
                    attempt=attempt_num,
                )
                return c_rgb, lck, a_qa, a_ip1, a_ip4, a_ip5, a_shoes_qa

            stage_retried = False
            attempt1_seed = seed + stage.stage_index
            cand_rgb, locked, last_qa, ip1_res, ip4_res, ip5_res, shoes_qa_res = _eval_attempt(
                1, prompt, attempt1_seed
            )
            _shoes_failed = (shoes_qa_res is not None) and (not shoes_qa_res.passed)
            _need_retry = (
                (_vertical_qa and ((not ip4_res.passed) or (ip1_res.keypoint_drift_pct > IP1_MAX_KEYPOINT_DRIFT_PCT)))
                or (not ip5_res.passed)
                or (allow_shoes_retry and _shoes_failed)
            )
            if _need_retry:
                stage_retried = True
                self.last_debug_frames["debug_attempt1_raw.png"] = cand_rgb
                self.last_debug_frames["debug_attempt1_locked.png"] = locked.composited
                retry_seed = (attempt1_seed + 1) if _shoes_failed else (attempt1_seed + 101)
                print(
                    f"[track1A] IP-4/IP-5/IP-1/SHOES RETRY triggered (attempt 1 -> 2, seed={attempt1_seed}->{retry_seed}): "
                    f"ip4_passed={ip4_res.passed} ({ip4_res.reason}) "
                    f"ip5_passed={ip5_res.passed} ({ip5_res.reason}) "
                    f"shoes_qa_passed={shoes_qa_res.passed if shoes_qa_res is not None else 'na'} "
                    f"({shoes_qa_res.error_code if shoes_qa_res is not None else None}) "
                    f"kp_drift={ip1_res.keypoint_drift_pct:.3f}% (limit {IP1_MAX_KEYPOINT_DRIFT_PCT}%)"
                )
                amend_txt = build_retry_amendment(stage_layers, ip4_res, ip5_res)
                retry_prompt = f"{prompt} {amend_txt}".strip() if amend_txt else prompt
                prompts_used.append(retry_prompt)
                cand2, locked2, qa2, ip1_2, ip4_2, ip5_2, shoes_qa_2 = _eval_attempt(
                    2, retry_prompt, retry_seed
                )

                def _attempt_score(
                    r1, r4: IP4Result, r5: IP5Result, r_shoes: Optional[ShoesQAResult]
                ) -> float:
                    ip5_fails = sum(1 for ok in (r5.hem_ok, r5.sleeve_ok, r5.width_ok, r5.pant_hem_ok) if not ok)
                    ip5_excess = (
                        r5.hem_err_px
                        + r5.sleeve_err_px
                        + r5.pant_hem_err_px
                        + max(0.0, r5.chest_w_px - r5.max_chest_w_px)
                        + max(0.0, r5.waist_w_px - r5.max_waist_w_px)
                    )
                    shoes_penalty = 0.0 if (r_shoes is None or r_shoes.passed) else 200.0
                    return (
                        (0.0 if r4.passed else 100.0)
                        + r4.max_drift_pct
                        + r1.keypoint_drift_pct
                        + ip5_fails * 25.0
                        + ip5_excess * 0.20
                        + shoes_penalty
                    )

                score1 = _attempt_score(ip1_res, ip4_res, ip5_res, shoes_qa_res)
                score2 = _attempt_score(ip1_2, ip4_2, ip5_2, shoes_qa_2)
                if score2 <= score1:
                    print(f"[track1A] RETRY SELECTED attempt 2 (score2={score2:.2f} <= score1={score1:.2f})")
                    cand_rgb, locked, last_qa, shoes_qa_res = cand2, locked2, qa2, shoes_qa_2
                else:
                    print(f"[track1A] RETRY KEPT attempt 1 (score1={score1:.2f} < score2={score2:.2f})")
            if shoes_qa_res is not None:
                last_shoes_qa = shoes_qa_res

            # H4 debug: stash the winning raw pre-pixel-lock candidate frame.
            self.last_debug_frames["debug_cand_raw.png"] = cand_rgb
            current_rgb = locked.composited

        if plan.accessories_post_pass and plan.accessories_post_pass.items:
            acc_dicts = [
                {
                    "garment_id": it.garment_id,
                    "slot": "accessories",
                    "category": it.category,
                    "size": it.size,
                }
                for it in plan.accessories_post_pass.items
            ]
            current_rgb, acc_meta = self.apply_accessories_post_pass(
                current_rgb,
                garment_images_by_id,
                acc_dicts,
                seed=seed + 777,
                width=render_width,
                height=render_height,
            )
            if acc_meta.get("prompt_used"):
                prompts_used.append(str(acc_meta["prompt_used"]))

        qa_dict = (
            last_qa.to_metrics_dict(retried=stage_retried if plan.track1_stages else False, pass_count=len(plan.track1_stages))
            if last_qa is not None
            else {"passed": True, "pass_count": 0}
        )
        if last_shoes_qa is not None and "shoes_qa_passed" not in qa_dict:
            qa_dict.update(
                {
                    "shoes_qa_passed": last_shoes_qa.passed,
                    "shoes_qa_error_code": last_shoes_qa.error_code,
                    "shoes_qa_shoe_classes": list(last_shoes_qa.shoe_classes_detected),
                    "shoes_qa_shoe_pixel_count": last_shoes_qa.shoe_pixel_count,
                    "shoes_qa_shoe_bottom_y": (
                        round(last_shoes_qa.shoe_bottom_y, 1)
                        if last_shoes_qa.shoe_bottom_y is not None
                        else None
                    ),
                    "shoes_qa_person_lowest_y": (
                        round(last_shoes_qa.person_lowest_y, 1)
                        if last_shoes_qa.person_lowest_y is not None
                        else None
                    ),
                    "shoes_qa_floor_delta_px": (
                        round(last_shoes_qa.floor_delta_px, 1)
                        if last_shoes_qa.floor_delta_px is not None
                        else None
                    ),
                    "shoes_qa_floor_tolerance_px": round(last_shoes_qa.floor_tolerance_px, 1),
                }
            )
        return Track1SynthesisResult(
            render_rgb=current_rgb,
            debug_frames=dict(self.last_debug_frames) if getattr(self, "debug_flags", {}) else {},
            engine_used=self.group_name,
            stages_run=len(plan.track1_stages),
            prompt_used=" | ".join(prompts_used),
            inter_pass_qa=qa_dict,
            pixel_lock_stats=locked.stats if plan.track1_stages else {},
            latency_sec=round(time.time() - t0, 2),
        )


class Track1QwenEngine(_BaseTrack1Engine):
    """Track 1A: `Qwen/Qwen-Image-Edit-2511` NF4 + `Qwen-Image-Lightning` 8-step LoRA."""

    group_name = "track1_qwen"
    model_id = MODEL_IDS["track1_qwen"]

    def _resolve_quant_mode(self) -> str:
        """Resolve effective quantization mode from payload `quant_mode` (v34) or legacy env precision."""
        _dbg = getattr(self, "debug_flags", None) or {}
        qm = str(_dbg.get("quant_mode") or "").strip().lower()
        if qm in ("nf4", "nf4_safe", "nf4_safe_all", "nf8", "int8", "bf16"):
            return "int8" if qm == "nf8" else qm
        return str(os.environ.get("APPROACH2_QWEN_PRECISION", "nf4")).strip().lower()

    def _load_pipeline(self) -> Any:
        import torch
        from diffusers import QwenImageEditPlusPipeline  # type: ignore

        # diffusers >= 0.33 requires quantization_config to be a
        # PipelineQuantizationConfig on from_pretrained; older versions
        # accept BitsAndBytesConfig directly. Build whichever this
        # runtime supports so the worker works on both.

        # GPU capability: Turing (T4) and older have NO native bf16 - PyTorch
        # emulates it in fp32 and doubles memory (OOM at 15GB). fp16 is the
        # correct weight dtype there. Ampere+ (L4, A100, 4090) keeps bf16.
        def _gpu_supports_bf16() -> bool:
            try:
                import torch as _t

                if not _t.cuda.is_available():
                    return True
                major, _ = _t.cuda.get_device_capability(0)
                return major >= 8
            except Exception:
                return True

        bf16_ok = _gpu_supports_bf16()
        weight_dtype = torch.bfloat16 if bf16_ok else torch.float16
        print(f"[track1A] GPU bf16-capable: {bf16_ok} -> weight dtype {weight_dtype}")

        quant_mode = self._resolve_quant_mode()
        self._loaded_quant_mode = quant_mode
        print(f"[track1A] QUANT_MODE={quant_mode}")

        if quant_mode == "bf16":
            # Diagnosis-only: NO quantization. PROVEN to OOM on L4-24GB during
            # transformer forward (22.0 GiB in use) - use int8 instead.
            print("[track1A] loading BF16 (no quantization)")
            pipe = QwenImageEditPlusPipeline.from_pretrained(
                self.model_id,
                torch_dtype=torch.bfloat16,
            )
        elif quant_mode in ("int8", "nf8"):
            # v34b: 8-bit transformer (with sensitive BF16 skip modules) + 4-bit text_encoder via quant_mapping.
            # Keeps image DiT at INT8 fidelity (~20GB) while keeping host RAM safe (~25GB total) on 4090 containers.
            print(
                f"[track1A] loading NF8/INT8 via quant_mapping: transformer=8bit(skip={SENSITIVE_SKIP_MODULES}), "
                "text_encoder=nf4"
            )
            int8_cfg: Any
            try:
                from diffusers import BitsAndBytesConfig as DiffusersBnBConfig  # type: ignore
                from diffusers import PipelineQuantizationConfig  # type: ignore
                from transformers import BitsAndBytesConfig as TransformersBnBConfig  # type: ignore

                int8_cfg = PipelineQuantizationConfig(
                    quant_mapping={
                        "transformer": DiffusersBnBConfig(
                            load_in_8bit=True,
                            llm_int8_skip_modules=SENSITIVE_SKIP_MODULES,
                        ),
                        "text_encoder": TransformersBnBConfig(
                            load_in_4bit=True,
                            bnb_4bit_quant_type="nf4",
                            bnb_4bit_compute_dtype=torch.bfloat16,
                            bnb_4bit_use_double_quant=True,
                        ),
                    }
                )
            except Exception as qmap_exc:
                print(f"[track1A] WARN quant_mapping init failed ({qmap_exc}); falling back to uniform 8-bit")
                from diffusers import PipelineQuantizationConfig  # type: ignore

                int8_cfg = PipelineQuantizationConfig(
                    quant_backend="bitsandbytes_8bit",
                    quant_kwargs={
                        "load_in_8bit": True,
                        "llm_int8_skip_modules": SENSITIVE_SKIP_MODULES,
                    },
                    components_to_quantize=["transformer", "text_encoder"],
                )
            pipe = QwenImageEditPlusPipeline.from_pretrained(
                self.model_id,
                quantization_config=int8_cfg,
                torch_dtype=torch.bfloat16,
            )
        elif quant_mode == "nf4_safe":
            # v34 TASK 1: transformer-only NF4 (text_encoder stays unquantized BF16 via CPU offload)
            # + skip list for sensitive transformer input/output/timestep projections.
            print(
                f"[track1A] loading NF4_SAFE: components_to_quantize=['transformer'] "
                f"(text_encoder=BF16), llm_int8_skip_modules={SENSITIVE_SKIP_MODULES}"
            )
            from diffusers import PipelineQuantizationConfig  # type: ignore

            safe_cfg = PipelineQuantizationConfig(
                quant_backend="bitsandbytes_4bit",
                quant_kwargs={
                    "load_in_4bit": True,
                    "bnb_4bit_quant_type": "nf4",
                    "bnb_4bit_compute_dtype": torch.bfloat16,
                    "bnb_4bit_use_double_quant": True,
                    "llm_int8_skip_modules": SENSITIVE_SKIP_MODULES,
                },
                components_to_quantize=["transformer"],
            )
            pipe = QwenImageEditPlusPipeline.from_pretrained(
                self.model_id,
                quantization_config=safe_cfg,
                torch_dtype=weight_dtype,
            )
        elif quant_mode == "nf4_safe_all":
            # Fallback if unquantized BF16 text_encoder OOMs: quantize transformer+text_encoder
            # while still skipping sensitive transformer projections.
            print(
                f"[track1A] loading NF4_SAFE_ALL (OOM fallback): components=['transformer','text_encoder'], "
                f"llm_int8_skip_modules={SENSITIVE_SKIP_MODULES}"
            )
            from diffusers import PipelineQuantizationConfig  # type: ignore

            safe_all_cfg = PipelineQuantizationConfig(
                quant_backend="bitsandbytes_4bit",
                quant_kwargs={
                    "load_in_4bit": True,
                    "bnb_4bit_quant_type": "nf4",
                    "bnb_4bit_compute_dtype": torch.bfloat16,
                    "bnb_4bit_use_double_quant": True,
                    "llm_int8_skip_modules": SENSITIVE_SKIP_MODULES,
                },
                components_to_quantize=["transformer", "text_encoder"],
            )
            pipe = QwenImageEditPlusPipeline.from_pretrained(
                self.model_id,
                quantization_config=safe_all_cfg,
                torch_dtype=weight_dtype,
            )
        else:
            quant_cfg: Any
            try:
                from diffusers import PipelineQuantizationConfig  # type: ignore

                quant_cfg = PipelineQuantizationConfig(
                    quant_backend="bitsandbytes_4bit",
                    quant_kwargs={
                        "bnb_4bit_quant_type": "nf4",
                        "bnb_4bit_compute_dtype": torch.bfloat16,
                        "bnb_4bit_use_double_quant": True,
                    },
                )
            except ImportError:
                from diffusers import BitsAndBytesConfig  # type: ignore

                quant_cfg = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=torch.bfloat16,
                    bnb_4bit_use_double_quant=True,
                )
            pipe = QwenImageEditPlusPipeline.from_pretrained(
                self.model_id,
                quantization_config=quant_cfg,
                torch_dtype=weight_dtype,
            )
        # Load off-the-shelf 8-step Lightning LoRA (REQUIRED for 8-step cfg;
        # log loudly if it fails - silent loss means 8 steps on the base
        # distillation-free model = degraded output).
        # Lightning distill LoRA: repo ships per-step-count safetensors.
        # Load the explicit 8-step variant and VERIFY an adapter is active.
        # H3 control mode (lora_off_40step) skips the LoRA entirely.
        lora_note = "not-loaded"
        _dbg = getattr(self, "debug_flags", None) or {}
        if _dbg.get("lora_off_40step"):
            lora_note = "skipped (H3 control)"
            print(f"[track1A] Lightning LoRA status: {lora_note}")
            self.last_lora_note = lora_note
            self._default_scheduler_config = dict(getattr(pipe.scheduler, "config", {}) or {})
            pipe.enable_model_cpu_offload()
            self._loaded_pipe = pipe
            return pipe
        try:
            import glob as _glob
            import huggingface_hub as _hf

            lora_repo = MODEL_IDS["track1_qwen_lightning_lora"]
            # Resolve the exact 8-step safetensors. Broad match: "8" +
            # "step" anywhere in the filename (handles 8steps / 8-steps /
            # 8_steps). Log the full file list so mismatches are debuggable.
            fname = None
            try:
                files = _hf.list_repo_files(lora_repo)
                print(f"[track1A] LoRA repo {lora_repo} files: {files}")
                # EXACT match with strict preference order. Naive substring
                # matching traps on "2511" in every filename and resolves the
                # ComfyUI-format checkpoint (Invalid LoRA checkpoint error).
                preferred = [
                    "Qwen-Image-Edit-2511-Lightning-8steps-V1.0-bf16.safetensors",
                    "Qwen-Image-Edit-2511-Lightning-8steps-V1.0-fp32.safetensors",
                ]
                fname = next((f for f in preferred if f in files), None)
                if fname is None:
                    # fallback: any 8steps file that is NOT comfyui format
                    candidates = [
                        f for f in files
                        if "8steps" in f.lower() and "comfyui" not in f.lower()
                        and not f.startswith("qwen_image_edit_2511_fp8")
                        and f.endswith(".safetensors")
                    ]
                    candidates.sort()
                    fname = candidates[0] if candidates else None
                print(f"[track1A] LoRA resolved weight_name={fname}")
            except Exception:
                pass
            if fname:
                pipe.load_lora_weights(
                    lora_repo, weight_name=fname, adapter_name="lightning8"
                )
            else:
                pipe.load_lora_weights(lora_repo, adapter_name="lightning8")
            pipe.set_adapters(["lightning8"], adapter_weights=[1.0])
            adapters = getattr(pipe, "get_list_adapters", lambda: [])()
            lora_note = f"loaded:{adapters or 'lightning8'} fname={fname}"
        except Exception as lora_exc:
            lora_note = f"FAILED: {lora_exc}"
            print(f"[track1A] WARN Lightning LoRA load failed: {lora_note}")
        print(f"[track1A] Lightning LoRA status: {lora_note}")
        self.last_lora_note = lora_note
        self._default_scheduler_config = dict(getattr(pipe.scheduler, "config", {}) or {})
        pipe.enable_model_cpu_offload()
        self._loaded_pipe = pipe
        return pipe

    def _upload_debug_png(self, arr_or_img, name: str) -> str:
        """H4 (v24): upload a debug image (ndarray or PIL) to the job's artifact folder."""
        import io as _io
        img = arr_or_img if isinstance(arr_or_img, Image.Image) else Image.fromarray(arr_or_img)
        buf = _io.BytesIO()
        img.convert("RGB").save(buf, format="PNG")
        return self.artifact_store.upload_png(name, buf.getvalue()) if hasattr(self, "artifact_store") and self.artifact_store else "(no store)"

    def _run_multiref_edit(
        self,
        images: List[Image.Image],
        prompt: str,
        *,
        seed: int = 42,
        width: int = DEFAULT_RENDER_WIDTH,
        height: int = DEFAULT_RENDER_HEIGHT,
    ) -> np.ndarray:
        import torch

        _dbg = getattr(self, "debug_flags", None) or {}
        _is_control = bool(_dbg.get("lora_off_40step"))
        _pose_strict = bool(_dbg.get("pose_require_mosaic_free"))

        desired_qm = self._resolve_quant_mode()
        if _pose_strict and _is_below_mosaic_free_floor(desired_qm):
            print(
                f"[track1A] FAIL-FAST {POSE_REQUIRES_L40_ERROR}: QUANT_MODE={desired_qm!r} "
                "is below mosaic-free floor ('int8') on pose path"
            )
            raise PoseRequiresL40Error(
                f"quant_mode={desired_qm!r} is below mosaic-free floor ('int8'); "
                "pose jobs require 48GB NVIDIA L40 or 80GB NVIDIA A100"
            )
        if getattr(self, "_loaded_quant_mode", None) not in (None, desired_qm):
            print(f"[track1A] quant_mode changed ({self._loaded_quant_mode} -> {desired_qm}); evicting cached pipe")
            self.vram.evict(self.group_name)
        elif not _is_control and str(getattr(self, "last_lora_note", "")).startswith("skipped"):
            print("[track1A] cached pipe skipped Lightning LoRA (H3 control); evicting to reload with LoRA")
            self.vram.evict(self.group_name)

        def _evict_qwen(p: Any) -> None:
            try:
                if hasattr(p, "maybe_free_model_hooks"):
                    p.maybe_free_model_hooks()
            except Exception:
                pass
            self._loaded_pipe = None
            self._loaded_quant_mode = None

        def _handle_oom_or_raise(exc: RuntimeError, phase: str, cur_qm: str) -> str:
            if "out of memory" not in str(exc).lower():
                raise exc
            next_qm = _OOM_QUANT_FALLBACK.get(cur_qm)
            peak_gb = torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0
            if _pose_strict and (not next_qm or _is_below_mosaic_free_floor(next_qm)):
                print(
                    f"[track1A] FAIL-FAST {POSE_REQUIRES_L40_ERROR}: QUANT_MODE={cur_qm} "
                    f"OOM during {phase} (peak={peak_gb:.2f}GB): {exc}; "
                    f"refusing fallback to {next_qm or 'none'} on pose path"
                )
                self.vram.evict(self.group_name)
                raise PoseRequiresL40Error(
                    f"QUANT_MODE={cur_qm} OOM during {phase} (peak={peak_gb:.2f}GB); "
                    f"refusing mosaic-prone fallback '{next_qm or 'none'}' on pose path"
                ) from exc
            if next_qm:
                print(
                    f"[track1A] WARN QUANT_MODE={cur_qm} OOM during {phase} (peak={peak_gb:.2f}GB): {exc} "
                    f"-> retrying with {next_qm}"
                )
                self.vram.evict(self.group_name)
                self.debug_flags = dict(getattr(self, "debug_flags", None) or {}, quant_mode=next_qm)
                return next_qm
            raise exc

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        while True:
            try:
                pipe = self.vram.acquire(self.group_name, self._load_pipeline, evict_fn=_evict_qwen)
                break
            except RuntimeError as load_exc:
                desired_qm = _handle_oom_or_raise(load_exc, "load", desired_qm)
        gen = torch.Generator(device="cuda" if torch.cuda.is_available() else "cpu").manual_seed(seed)
        # H3 (v24): payload-driven base-model control — no Lightning LoRA,
        # 40 steps, true guidance. QwenImageEditPlusPipeline silently disables
        # true_cfg_scale when negative_prompt is None, so pass " " explicitly
        # whenever _is_control or _cfg > 1.0.
        _dbg = getattr(self, "debug_flags", None) or {}
        _is_control = bool(_dbg.get("lora_off_40step"))
        _use_lightning_sched = bool(_dbg.get("lightning_scheduler")) and not _is_control
        _ref_mode = str(_dbg.get("ref_mode") or "").strip().lower()
        _steps = 40 if _is_control else 8
        _cfg = 4.0 if _is_control else float(os.environ.get("APPROACH2_QWEN_CFG", "1.0"))
        _need_neg_prompt = _is_control or (_cfg > 1.0)
        # v79 (J Phase 1.8): pass a REAL negative prompt in control mode instead
        # of the empty-string placeholder. Content from env or the reconstruction
        # default (J's spec negative list).
        _neg_content = os.environ.get("APPROACH2_NEGATIVE_PROMPT", "").strip()
        if not _neg_content and _need_neg_prompt:
            _neg_content = (
                "cartoon, illustration, 3D render, CGI, game character, plastic skin, waxy complexion, "
                "airbrushed skin, generic handsome male face, different person, identity drift, altered "
                "facial bone structure, exaggerated facial symmetry, unnatural eyes, distorted pupils, "
                "excessively muscular body, extreme six-pack abs, unrealistic weight loss, distorted limbs, "
                "oversized hands, extra fingers, missing fingers, deformed anatomy, unnatural posture, "
                "artificial lighting, oversaturated colors, harsh HDR, excessive sharpening, uncanny valley, "
                "unrealistic clothing, blurry face, fake background, incorrect perspective, floating feet, "
                "inconsistent shadows, visible AI artifacts, low-resolution details, cluttered environment"
            )
        os.environ["APPROACH2_NEGATIVE_PROMPT"] = _neg_content
        # Per-job LoRA toggle (works even when pipeline is cached across jobs)
        if _is_control:
            if hasattr(pipe, "disable_lora"):
                try:
                    pipe.disable_lora()
                except Exception:
                    pass
            print("[track1A] H3 CONTROL: LoRA disabled, steps=40, true_cfg_scale=4.0")
        else:
            if hasattr(pipe, "enable_lora"):
                try:
                    pipe.enable_lora()
                except Exception:
                    pass
        # Per-job scheduler toggle (Lightning shift=3, shift_terminal=None vs default)
        try:
            import math as _math
            from diffusers import FlowMatchEulerDiscreteScheduler  # type: ignore

            if _use_lightning_sched:
                _sched_cfg = {
                    "base_image_seq_len": 256,
                    "base_shift": _math.log(3),
                    "invert_sigmas": False,
                    "max_image_seq_len": 8192,
                    "max_shift": _math.log(3),
                    "num_train_timesteps": 1000,
                    "shift": 1.0,
                    "shift_terminal": None,
                    "stochastic_sampling": False,
                    "time_shift_type": "exponential",
                    "use_beta_sigmas": False,
                    "use_dynamic_shifting": True,
                    "use_exponential_sigmas": False,
                    "use_karras_sigmas": False,
                }
                pipe.scheduler = FlowMatchEulerDiscreteScheduler.from_config(_sched_cfg)
                print("[track1A] scheduler=lightning (base_shift=max_shift=ln(3), shift_terminal=None)")
            elif getattr(self, "_default_scheduler_config", None):
                pipe.scheduler = FlowMatchEulerDiscreteScheduler.from_config(self._default_scheduler_config)
        except Exception as _sched_exc:
            print(f"[track1A] WARN scheduler toggle failed: {_sched_exc}")
        print(
            f"[track1A] render params: steps={_steps} cfg={_cfg} quant_mode={desired_qm} "
            f"lora={getattr(self, 'last_lora_note', 'unknown')} "
            f"imgs={len(images)} ref_mode={_ref_mode or 'joint'} lightning_sched={_use_lightning_sched} res={width}x{height} seed={seed}"
        )

        if _ref_mode == "indices" and len(images) > 1:
            # TASK 2 (v29): verified diffusers 0.43 QwenImageEditPlusPipeline.__call__
            # signature has NO reference_image kwarg; `image=` feeds BOTH VLM
            # condition_images (Picture 1..N) AND VAE image_latents (concatenated).
            # In ref_mode='indices', encode ALL images [avatar, garment_1, ...] via
            # pipe.encode_prompt into prompt_embeds (so VLM sees Picture 1..N indices),
            # then pass ONLY image=[images[0]] (avatar) to pipe(...) so VAE
            # reference_latents=1 (avatar edit target only).
            from diffusers.pipelines.qwenimage.pipeline_qwenimage_edit_plus import (  # type: ignore
                CONDITION_IMAGE_SIZE,
                calculate_dimensions,
            )

            cond_imgs = []
            for img in images:
                iw, ih = img.size
                cw, ch = calculate_dimensions(CONDITION_IMAGE_SIZE, iw / ih)
                cond_imgs.append(pipe.image_processor.resize(img, ch, cw))
            exec_dev = getattr(pipe, "_execution_device", None) or (
                torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
            )
            # v80: long verbatim prompts must NOT be truncated. 512 tokens would
            # cut a ~12KB J-spec to ~1/6. Qwen2.5-VL's text encoder supports far
            # longer contexts; scale with prompt length.
            _max_seq = 512
            if len(prompt or "") > 1500:
                _max_seq = 4096
                print(f"[track1A] long-prompt mode: max_sequence_length={_max_seq} (prompt {len(prompt or '')} chars)", flush=True)
            with torch.no_grad():
                prompt_embeds, prompt_embeds_mask = pipe.encode_prompt(
                    image=cond_imgs,
                    prompt=prompt,
                    device=exec_dev,
                    num_images_per_prompt=1,
                    max_sequence_length=_max_seq,
                )
                neg_embeds, neg_embeds_mask = None, None
                if _need_neg_prompt:
                    neg_embeds, neg_embeds_mask = pipe.encode_prompt(
                        image=cond_imgs,
                        prompt=_neg_content,
                        device=exec_dev,
                        num_images_per_prompt=1,
                        max_sequence_length=512,
                    )
                if prompt_embeds_mask is None:
                    prompt_embeds_mask = torch.ones(
                        prompt_embeds.shape[:2], dtype=torch.long, device=prompt_embeds.device
                    )
                if neg_embeds is not None and neg_embeds_mask is None:
                    neg_embeds_mask = torch.ones(
                        neg_embeds.shape[:2], dtype=torch.long, device=neg_embeds.device
                    )
            if hasattr(pipe, "maybe_free_model_hooks"):
                pipe.maybe_free_model_hooks()
            print(
                f"[track1A] REF_MODE=indices: vlm_cond_imgs={len(cond_imgs)} vae_target_imgs=1 "
                f"prompt_embeds={tuple(prompt_embeds.shape)}"
            )
            print(f"[track1A] PIPE CALL: cfg={_cfg} steps={_steps} imgs=1(vlm={len(images)}) res={width}x{height}")
            call_kwargs: Dict[str, Any] = {
                "image": [images[0]],
                "prompt": None,
                "prompt_embeds": prompt_embeds,
                "prompt_embeds_mask": prompt_embeds_mask,
                "num_inference_steps": _steps,
                "true_cfg_scale": _cfg,
                "width": width,
                "height": height,
                "generator": gen,
            }
            if _need_neg_prompt and neg_embeds is not None:
                call_kwargs["negative_prompt"] = None
                call_kwargs["negative_prompt_embeds"] = neg_embeds
                call_kwargs["negative_prompt_embeds_mask"] = neg_embeds_mask
            else:
                call_kwargs["negative_prompt"] = None
            try:
                result = pipe(**call_kwargs)
            except RuntimeError as fwd_exc:
                loaded_qm = str(getattr(self, "_loaded_quant_mode", None) or desired_qm)
                _handle_oom_or_raise(fwd_exc, "forward", loaded_qm)
                return self._run_multiref_edit(images, prompt, seed=seed, width=width, height=height)
        else:
            print(f"[track1A] PIPE CALL: cfg={_cfg} steps={_steps} imgs={len(images)} res={width}x{height}")
            try:
                result = pipe(
                    image=images,
                    prompt=prompt,
                    num_inference_steps=_steps,
                    # Lightx2v Lightning is DISTILLED for cfg=1.0; the old 4.0 guidance
                    # corrupted generation into mosaic texture (attempts 2-10) — but the
                    # H3 control run deliberately uses the BASE model at cfg=4.0.
                    true_cfg_scale=_cfg,
                    # negative_prompt=" " is MANDATORY whenever true_cfg_scale > 1.0 (or H3
                    # control) — passing None makes QwenImageEditPlusPipeline silently
                    # disable true_cfg_scale.
                    negative_prompt=(_neg_content if _need_neg_prompt else None),
                    width=width,
                    height=height,
                    generator=gen,
                )
            except RuntimeError as fwd_exc:
                loaded_qm = str(getattr(self, "_loaded_quant_mode", None) or desired_qm)
                _handle_oom_or_raise(fwd_exc, "forward", loaded_qm)
                return self._run_multiref_edit(images, prompt, seed=seed, width=width, height=height)
        out = np.array(result.images[0].convert("RGB"), dtype=np.uint8)
        import hashlib as _hashlib
        peak_alloc_gb = torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0
        peak_res_gb = torch.cuda.max_memory_reserved() / 1e9 if torch.cuda.is_available() else 0.0
        print(
            f"[track1A] RENDER OUT: sha1={_hashlib.sha1(out.tobytes()).hexdigest()[:12]} "
            f"shape={out.shape} quant_mode={getattr(self, '_loaded_quant_mode', 'nf4')} "
            f"cuda_peak_alloc={peak_alloc_gb:.2f}GB cuda_peak_reserved={peak_res_gb:.2f}GB"
        )
        return out


class Track1Flux2KleinEngine(_BaseTrack1Engine):
    """Track 1B: `black-forest-labs/FLUX.2-klein-4B` fast Apache-2.0 co-benchmark sibling."""

    group_name = "track1_flux2_klein"
    model_id = MODEL_IDS["track1_flux2_klein"]

    def _load_pipeline(self) -> Any:
        import torch
        from diffusers import Flux2KleinPipeline  # type: ignore

        pipe = Flux2KleinPipeline.from_pretrained(
            self.model_id,
            torch_dtype=torch.bfloat16,
        )
        if torch.cuda.is_available():
            pipe.to("cuda")
        return pipe

    def polish_subject_light(
        self,
        front_rgb: np.ndarray,
        *,
        seed: int = 42,
        extra_refs: Optional[List[np.ndarray]] = None,
        ref_roles: str = "",
        prompt_override: Optional[str] = None,
    ) -> Optional[np.ndarray]:
        """FLUX.2-klein variant of the polish test (J directive: run the flux test).

        Native aspect canvas (no stretch), same reconstruction prompt as the
        Qwen comparison runs, 28 steps / cfg 3.5 (the checkpoints's tested
        defaults in this repo)."""
        if self.synthetic_mode:
            return None
        import cv2  # type: ignore

        ih, iw = front_rgb.shape[:2]
        aspect = ih / max(iw, 1)
        if aspect >= 1.15:
            W, H = 1024, 1536
        elif aspect <= 0.87:
            W, H = 1536, 1024
        else:
            W, H = 1328, 1328
        scale = min(W / iw, H / ih)
        rw = min(max(64, int(round(iw * scale / 16)) * 16), W)
        rh = min(max(64, int(round(ih * scale / 16)) * 16), H)
        resized = cv2.resize(front_rgb, (rw, rh), interpolation=cv2.INTER_LANCZOS4)
        print(f"[flux-polish] stage-dims: input={iw}x{ih} -> {rw}x{rh} (no distortion)", flush=True)
        imgs = [_resize_pil(resized, rw, rh)]
        prompt_text = str(prompt_override) if prompt_override else PROMPT_POLISH_RECONSTRUCTION
        if ref_roles:
            prompt_text = ref_roles + " " + prompt_text
        out = self._run_multiref_edit(imgs, prompt_text, seed=seed, width=rw, height=rh)
        back = cv2.resize(out, (iw, ih), interpolation=cv2.INTER_AREA) if (out.shape[1], out.shape[0]) != (iw, ih) else out
        return back

    def _run_multiref_edit(
        self,
        images: List[Image.Image],
        prompt: str,
        *,
        seed: int = 42,
        width: int = DEFAULT_RENDER_WIDTH,
        height: int = DEFAULT_RENDER_HEIGHT,
    ) -> np.ndarray:
        import torch

        pipe = self.vram.acquire(self.group_name, self._load_pipeline)
        gen = torch.Generator(device="cuda" if torch.cuda.is_available() else "cpu").manual_seed(seed)
        print(
            f"[track1A] render params: steps=8 cfg=1.0 lora={getattr(self, 'last_lora_note', 'unknown')} "
            f"imgs={len(images)} res={width}x{height} seed={seed}"
        )
        result = pipe(
            image=images,
            prompt=prompt,
            num_inference_steps=28,
            guidance_scale=3.5,
            width=width,
            height=height,
            generator=gen,
        )
        return np.array(result.images[0].convert("RGB"), dtype=np.uint8)
