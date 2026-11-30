"""Gate M0b: Meta MHR -> Naver Anny topology conversion scaffold.

Converts the M0a Meta MHR mesh/parameters onto the commercially-permissive
Naver Anny body topology (Apache 2.0: 14K vertices, 163 bones, 11 semantic
phenotype parameters, 256 local blendshapes).

Two-stage differentiable conversion:
  1. Optimize Anny's 11 semantic phenotype params + global alignment to minimize
     bidirectional Chamfer distance against the MHR surface.
  2. Refine Anny's 256 local blendshapes with L2 regularization to reduce
     surface conversion error toward clad.you's ~10mm benchmark.

Usage (Colab GPU):
    python spike/m0_mhr_to_anny.py --mhr-npz spike/runs/public_test/mhr_params.npz --subject-id public_test

Usage (local smoke test):
    python spike/m0_mhr_to_anny.py --mhr-npz spike/runs/smoke_test/mhr_params.npz --subject-id smoke_test --synthetic
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from common import (
    DEFAULT_EXPORTS_DIR,
    CheckpointManager,
    StageTimer,
    atomic_write_json,
    create_synthetic_body_mesh,
    ensure_drive_cache,
    ensure_upright_y_up,
    export_glb,
    hash_inputs,
    is_mesh_head_up,
    render_mesh_panels,
    sha256_file,
    set_deterministic,
    update_exports_manifest,
)

# Naver Anny semantic phenotype parameters (valid range: [0.0, 1.0])
ANNY_SEMANTIC_PARAM_NAMES: List[str] = [
    "gender",
    "age",
    "muscle",
    "weight",
    "height",
    "proportions",
    "cupsize",
    "firmness",
    "african",
    "asian",
    "caucasian",
]


def default_semantic_params() -> Dict[str, float]:
    return {
        "gender": 0.5,
        "age": 0.5,
        "muscle": 0.5,
        "weight": 0.5,
        "height": 0.5,
        "proportions": 0.5,
        "cupsize": 0.3,
        "firmness": 0.5,
        "african": 0.33,
        "asian": 0.33,
        "caucasian": 0.34,
    }


def chamfer_distance_torch(
    src: "torch.Tensor",
    tgt: "torch.Tensor",
    subsample: int = 4096,
    w_src: Optional["torch.Tensor"] = None,
    w_tgt: Optional["torch.Tensor"] = None,
) -> "torch.Tensor":
    """Bidirectional Chamfer distance between two 3D point clouds (meters).

    Optional per-point weights (v12): w_src weights the src->tgt mean, w_tgt
    the tgt->src mean. Weights are subsampled with the same deterministic
    linspace indices as their point clouds. None = uniform (v<=11 behavior).
    """
    import torch

    if src.shape[0] > subsample:
        idx_s = torch.linspace(0, src.shape[0] - 1, subsample, device=src.device).long()
        src = src[idx_s]
        if w_src is not None:
            w_src = w_src[idx_s]
    if tgt.shape[0] > subsample:
        idx_t = torch.linspace(0, tgt.shape[0] - 1, subsample, device=tgt.device).long()
        tgt = tgt[idx_t]
        if w_tgt is not None:
            w_tgt = w_tgt[idx_t]

    dists = torch.cdist(src, tgt, p=2.0)  # (N_s, N_t)
    d_s2t = dists.min(dim=1).values
    d_t2s = dists.min(dim=0).values
    ws = w_src if w_src is not None else torch.ones_like(d_s2t)
    wt = w_tgt if w_tgt is not None else torch.ones_like(d_t2s)
    s2t = (ws * d_s2t).sum() / ws.sum().clamp(min=1e-8)
    t2s = (wt * d_t2s).sum() / wt.sum().clamp(min=1e-8)
    return 0.5 * (s2t + t2s)


def _detect_arm_indices(
    verts_np: np.ndarray,
    y_frac_lo: float = 0.36,
    y_frac_hi: float = 0.90,
    x_gap_m: float = 0.025,
    slice_m: float = 0.018,
    max_cluster_frac: float = 1.0,  # v21: cap removed — dense hands at hip level ARE arms
) -> np.ndarray:
    """Geometric arm-region detection on an UPRIGHT (Y-up, feet~0) body mesh.

    v12: arm points are pose-dominated noise for body-shape fitting (v10 data:
    Anny rest pose abducts the arms; the 23.68mm residual is concentrated in
    arm/torso silhouette mismatch, and the MHR hips-band measurement reads
    206cm because the band catches the abducted arms). Per 2cm height slice in
    the arm corridor (above the legs, below the head), split points into x-gap
    clusters; the cluster containing the slice's median-x is the torso, small
    lateral clusters are arm points. Anny's fixed 14K topology means the
    detected indices stay valid for every pose the fit predicts.

    v13: corridor lowered to 0.38H so forearms/wrists/hands at hip level
    (0.49-0.55H) are inspected; separated thighs below 0.54H are protected
    by requiring the cluster centroid to sit well outside the torso
    centerline (> 0.145 * height laterally).
    Returns a boolean mask (True = arm-region point).
    """
    v = np.asarray(verts_np, dtype=np.float64)
    mask = np.zeros(len(v), dtype=bool)
    if len(v) < 50:
        return mask
    ymin = float(v[:, 1].min())
    height = float(v[:, 1].max() - ymin)
    if height < 0.5:
        return mask
    y0 = ymin + y_frac_lo * height
    y1 = ymin + y_frac_hi * height
    thigh_guard_y = ymin + 0.54 * height
    # Median torso centerline from upper-chest/waist core (immune to asymmetric arms)
    core_sel = (v[:, 1] >= ymin + 0.58 * height) & (v[:, 1] <= ymin + 0.80 * height)
    body_cx = float(np.median(v[core_sel, 0])) if core_sel.any() else float(np.median(v[:, 0]))
    step = slice_m
    edges = np.arange(y0, y1 + step, step)
    for e0, e1 in zip(edges[:-1], edges[1:]):
        sel = np.where((v[:, 1] >= e0) & (v[:, 1] < e1))[0]
        if len(sel) < 8:
            continue
        pts = v[sel]
        order = np.argsort(pts[:, 0])
        xs = pts[order, 0]
        breaks = [0] + [i for i in range(1, len(xs)) if xs[i] - xs[i - 1] > x_gap_m] + [len(xs)]
        clusters = [order[b0:b1] for b0, b1 in zip(breaks[:-1], breaks[1:])]
        if len(clusters) <= 1:
            continue
        med_x = float(np.median(pts[:, 0]))
        torso = None
        # v21: torso cluster STRADDLES the robust centerline (above 0.50H) —
        # dense hand clusters no longer displace med_x (the v13 med_x test
        # missed 88.8% of s01 hands because they dominated the slice median).
        for c in clusters:
            cmin, cmax = float(pts[c, 0].min()), float(pts[c, 0].max())
            c_cx = float(np.mean(pts[c, 0]))
            if cmin <= body_cx <= cmax and abs(c_cx - body_cx) <= 0.22 * height:
                torso = c
                break
        if torso is None:
            # inner-edge proximity fallback (sparse rings / separated thighs)
            for c in clusters:
                if float(pts[c, 0].min()) <= 0.11 * height and abs(float(np.mean(pts[c, 0])) - body_cx) <= 0.155 * height:
                    torso = c
                    break
        if torso is None:
            torso = max(clusters, key=len)
        for c in clusters:
            if c is torso:
                continue
            if len(c) > max_cluster_frac * len(sel):
                continue
            # Below hip level, separated legs can form 2 clusters; only flag
            # a lateral cluster there if its centroid is well outside thigh
            # width (|x - body_cx| > 0.145 * height, ~25cm on a 1.75m body).
            if e1 <= thigh_guard_y:
                c_cx = float(np.mean(pts[c, 0]))
                if abs(c_cx - body_cx) <= 0.145 * height:
                    continue
            mask[sel[c]] = True
    return mask


def _torso_ellipse_inliers_2d(
    pts_xz: np.ndarray,
    body_cx: float,
    height_m: float,
    resid_thr_m: float = 0.022,
    n_iter: int = 1200,
    rng_seed: int = 42,
) -> np.ndarray:
    """Return boolean mask of torso-core points in a 2D (X, Z) girth slice.

    v13: MHR hip/waist slices can have arms FUSED with zero x-gap (raw hull
    210cm). Fits a strict ellipse (b^2 - 4ac < 0) centered near body_cx via
    RANSAC; points outside the ellipse (or beyond the lateral envelope) are
    marked False so arm-contaminated target points NEVER receive girth-band
    upweighting in the fit loss.
    """
    n = len(pts_xz)
    if n < 24:
        return np.abs(pts_xz[:, 0] - body_cx) <= 0.14 * height_m

    # Lateral plausibility envelope: even broad hips/chest sit within ~26cm
    # half-width on a 1.75m adult; abducted arms extend 25-45cm laterally.
    max_half_x = 0.15 * height_m
    near_core = np.abs(pts_xz[:, 0] - body_cx) <= max_half_x
    cand_idx = np.where(near_core)[0]
    if len(cand_idx) < 16:
        return near_core

    rng = np.random.default_rng(rng_seed)
    A_full = np.column_stack(
        [
            pts_xz[:, 0] ** 2,
            pts_xz[:, 0] * pts_xz[:, 1],
            pts_xz[:, 1] ** 2,
            pts_xz[:, 0],
            pts_xz[:, 1],
        ]
    )
    best_inl: Optional[np.ndarray] = None
    best_cnt = 0
    sample_pool = cand_idx
    for _ in range(n_iter):
        idx = rng.choice(sample_pool, 8, replace=False)
        try:
            sol, *_ = np.linalg.lstsq(A_full[idx], np.ones(8), rcond=None)
        except Exception:
            continue
        if not np.all(np.isfinite(sol)):
            continue
        a, b, c, d, e = sol
        # Strict ellipse check: b^2 - 4ac < 0 (rejects 2-branch hyperbolas!)
        disc = b * b - 4.0 * a * c
        if disc >= -1e-6:
            continue
        # Ellipse center must sit near the torso centerline
        cx = (2.0 * c * d - b * e) / disc
        if abs(cx - body_cx) > 0.08 * height_m:
            continue
        r = A_full @ sol - 1.0
        gx = 2.0 * a * pts_xz[:, 0] + b * pts_xz[:, 1] + d
        gy = b * pts_xz[:, 0] + 2.0 * c * pts_xz[:, 1] + e
        dist = np.abs(r) / (np.sqrt(gx * gx + gy * gy) + 1e-9)
        inl = (dist < resid_thr_m) & near_core
        cnt = int(inl.sum())
        if cnt >= 12 and cnt > best_cnt:
            best_inl, best_cnt = inl, cnt
            if best_cnt >= int(0.80 * len(sample_pool)):
                break

    return best_inl if best_inl is not None else near_core


def _build_target_weights_and_arm_mask(
    target_verts_np: np.ndarray,
    target_height_m: float,
    girth_band_weight: float = 1.75,
    arm_region_weight: float = 0.25,
    half_width_frac: float = 0.03,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    """Build v13 torso-clean target weights and arm mask on feet-at-zero verts.

    1. Detect separated arms across [0.38H, 0.90H] via _detect_arm_indices.
    2. In each girth band (0.52H, 0.62H, 0.74H), fit a strict torso ellipse:
       - Verified torso inliers get girth_band_weight.
       - Band outliers (arm-fused hips/waist points!) are added to arm_mask
         and downweighted to arm_region_weight, NEVER upweighted.
    3. In the rest of the arm corridor [0.40H, 0.84H], any point laterally
       beyond 0.165 * height_m from the torso centerline is also marked arm.
    """
    v = np.asarray(target_verts_np, dtype=np.float64)
    n = len(v)
    arm_mask = _detect_arm_indices(v, y_frac_lo=0.38, y_frac_hi=0.90)
    core_sel = (v[:, 1] >= 0.58 * target_height_m) & (v[:, 1] <= 0.80 * target_height_m)
    body_cx = float(np.median(v[core_sel, 0])) if core_sel.any() else float(np.median(v[:, 0]))

    # Catch fused/wide lateral arm points anywhere in arm corridor [0.40H, 0.84H]
    corridor = (v[:, 1] >= 0.40 * target_height_m) & (v[:, 1] <= 0.84 * target_height_m)
    arm_mask |= corridor & (np.abs(v[:, 0] - body_cx) > 0.165 * target_height_m)

    w = np.ones(n, dtype=np.float32)
    band_inlier_count = 0
    band_outlier_count = 0
    half = half_width_frac * target_height_m
    for ratio in (0.52, 0.62, 0.74):
        level = ratio * target_height_m
        sel = np.where(np.abs(v[:, 1] - level) <= half)[0]
        if len(sel) < 8:
            continue
        inl = _torso_ellipse_inliers_2d(v[sel][:, [0, 2]], body_cx, target_height_m)
        # Also exclude points already flagged as separated arms
        inl = inl & (~arm_mask[sel])
        w[sel[inl]] = girth_band_weight
        arm_mask[sel[~inl]] = True
        band_inlier_count += int(inl.sum())
        band_outlier_count += int((~inl).sum())

    w[arm_mask] = arm_region_weight
    stats = {
        "target_arm_frac": round(float(arm_mask.mean()), 4),
        "target_band_inliers": band_inlier_count,
        "target_band_outliers_masked": band_outlier_count,
    }
    return w, arm_mask, stats




def _vertical_silhouette_smoothness_loss_v2(
    pred_verts: torch.Tensor,
    torso_mask: torch.Tensor,
    height_m: float,
    y_lo: float = 0.40,
    y_hi: float = 0.70,
    n_slices: int = 16,
    slope_cap_per_1pct_m: float = 0.010,
    env_tau_m: float = 0.014,
) -> torch.Tensor:
    import torch  # v21 fix: function-level import (file style) — NameError on Colab otherwise
    """Differentiable OUTER-ENVELOPE vertical silhouette smoothness regularizer (v21).

    Measures the 4 cardinal outer silhouettes (+X right, -X left, +Z front, -Z back)
    at n_slices heights across [y_lo, y_hi]H using Gaussian-weighted soft-max
    (temperature env_tau_m). Because it tracks the outer silhouette envelope rather
    than raw vertex means, it is 100% IMMUNE to inner-thigh / crotch vertex density
    spikes while giving exact, clean gradients into any horizontal hip/waist shelf!

    Penalizes:
      1. Second derivative (d2) of each outer silhouette + mean half-width/half-depth
         -> suppresses horizontal steps/creases while allowing smooth anatomical curves.
      2. First-derivative slope excess beyond anatomical slope cap (~10mm per 1%H).
    Returns scalar loss in m^2.
    """
    vt = pred_verts[torso_mask]
    if vt.shape[0] < 32:
        return torch.tensor(0.0, device=pred_verts.device, dtype=pred_verts.dtype)

    y_min = pred_verts[:, 1].min()
    y_rel = vt[:, 1] - y_min
    step_frac = (y_hi - y_lo) / max(n_slices - 1, 1)
    y_centers = torch.linspace(y_lo * height_m, y_hi * height_m, n_slices, device=vt.device, dtype=vt.dtype)
    sigma = 0.60 * step_frac * height_m  # ~0.012*H for 2% step

    # Log-Gaussian slice kernel: (K, N_torso)
    diff_y = (y_rel[None, :] - y_centers[:, None]) / max(sigma, 1e-6)
    log_g = -0.5 * diff_y * diff_y  # (K, N)

    # Center coordinates around torso median for numerical stability
    cx = vt[:, 0].mean().detach()
    cz = vt[:, 2].mean().detach()
    x_c = vt[:, 0] - cx
    z_c = vt[:, 2] - cz

    # 4 cardinal outer silhouettes via soft-max inside each vertical Gaussian band
    inv_tau = 1.0 / max(env_tau_m, 1e-4)
    profs = []
    for coord in (x_c, -x_c, z_c, -z_c):
        # Soft-max weight combines slice membership (log_g) + outer-ness (coord / tau)
        # Mask out far-away slices cleanly (log_g already <= -8 beyond 4*sigma)
        logits = log_g + coord[None, :] * inv_tau
        w = torch.softmax(logits, dim=1)
        env = (w * coord[None, :]).sum(dim=1)  # (K,)
        profs.append(env)

    # Stack (4, K): [+X, -X, +Z, -Z] outer silhouette curves
    P = torch.stack(profs, dim=0)
    # Also track half-width hw = 0.5*(+X + -X) and half-depth hd = 0.5*(+Z + -Z)
    hw = 0.5 * (P[0] + P[1])
    hd = 0.5 * (P[2] + P[3])
    r_eq = 0.5 * (hw + hd)

    # Second-derivative (curvature / horizontal-shelf edge) penalty
    d2_P = P[:, 2:] - 2.0 * P[:, 1:-1] + P[:, :-2]
    d2_r = r_eq[2:] - 2.0 * r_eq[1:-1] + r_eq[:-2]
    curv_loss = d2_P.pow(2).mean() + d2_r.pow(2).mean()

    # First-derivative anatomical slope cap (~10mm per 1%H -> 20mm per 2%H)
    cap = slope_cap_per_1pct_m * (step_frac / 0.01)
    d1_P = (P[:, 1:] - P[:, :-1]).abs()
    d1_r = (r_eq[1:] - r_eq[:-1]).abs()
    slope_loss = torch.nn.functional.relu(d1_P - cap).pow(2).mean() + torch.nn.functional.relu(d1_r - 0.85 * cap).pow(2).mean()

    return curv_loss + 3.0 * slope_loss


def compute_silhouette_continuity(
    vertices: np.ndarray,
    faces: Optional[np.ndarray] = None,
    y_lo: float = 0.40,
    y_hi: float = 0.70,
    step: float = 0.02,
) -> Dict[str, Any]:
    """Adjacent-slice radius-jump profile of a fitted body (v21, WARN-only).

    Measures the silhouette staircase that etched the hips shelf J flagged:
    per 2%-height slice (0.40-0.70H, |x|<0.20 torso filter), the median
    lateral radius; reports mean/max adjacent-slice jumps in mm.
    Logged to anny_params.json — NOT a hard gate (the bar lives in the
    M3a visual + this round's validation).
    """
    v = np.asarray(vertices, dtype=np.float64)
    H = float(v[:, 1].max() - v[:, 1].min())
    y0 = float(v[:, 1].min())
    rows = []
    for frac in np.arange(y_lo, y_hi + 1e-9, step):
        yv = y0 + frac * H
        band = v[(np.abs(v[:, 1] - yv) <= 0.008 * H) & (np.abs(v[:, 0]) < 0.20)]
        if len(band) < 6:
            continue
        rows.append(float(np.median(np.hypot(band[:, 0], band[:, 2]))))
    if len(rows) < 3:
        return {"valid": False, "passed": False, "warn": True}
    jumps = [abs(rows[i + 1] - rows[i]) for i in range(len(rows) - 1)]
    mean_mm = float(np.mean(jumps) * 1000.0)
    max_mm = float(np.max(jumps) * 1000.0)
    passed = bool(mean_mm < 10.0 and max_mm < 25.0)
    return {
        "valid": True,
        "passed": passed,
        "warn": not passed,
        "r_eq_mean_jump_mm": round(mean_mm, 2),
        "r_eq_max_jump_mm": round(max_mm, 2),
        "thresholds_mm": {"mean_lt": 10.0, "max_lt": 25.0},
    }


def _girth_band_weights_torch(
    y: "torch.Tensor",
    height_m: float,
    band_weight: float = 1.75,
    half_width_frac: float = 0.045,
) -> "torch.Tensor":
    """Per-point loss weights emphasizing torso girth bands.

    v21 (Neon): cosine-graduated bands replace the flat narrow rings — the
    flat 2x/±3% weighting slammed individual height slices and etched
    silhouette shelves (the hips line J flagged). Center weight ~1.75 with
    C1 cosine falloff over ±4.5% H spreads matching pressure smoothly.
    """
    import torch

    w = torch.ones_like(y)
    for ratio in (0.52, 0.62, 0.74):
        level = ratio * height_m
        half = half_width_frac * height_m
        u = ((y - level).abs() / half).clamp(0.0, 1.0)
        cos_w = 1.0 + (band_weight - 1.0) * 0.5 * (1.0 + torch.cos(np.pi * u))
        w = torch.maximum(w, cos_w)
    return w


def _anny_base_mesh(
    model: Any,
    pose_eye: "torch.Tensor",
    pheno_kwargs: Dict[str, "torch.Tensor"],
    parameterization: str,
) -> "torch.Tensor":
    """Render the model's neutral-pose base mesh under a pose parameterization.

    parameterization=None uses the model's class-default parameterization.
    """
    extra = {} if parameterization is None else {"pose_parameterization": parameterization}
    out = model(pose_parameters=pose_eye, phenotype_kwargs=pheno_kwargs, **extra)
    return out["vertices"].squeeze(0).detach()


def _mesh_plausibility(verts: "torch.Tensor") -> Dict[str, Any]:
    v = verts.detach().clone()
    v = v - v.mean(dim=0, keepdim=True)
    v[:, 1] -= v[:, 1].min()
    h = float(v[:, 1].max().item())
    w = float((v[:, 0].max() - v[:, 0].min()).item())
    d = float((v[:, 2].max() - v[:, 2].min()).item())
    h_over_w = h / max(w, 1e-6)
    h_over_d = h / max(d, 1e-6)
    # v16 (Neon H0): a flipped body has IDENTICAL h/w + h/d ratios — the old
    # gate could not tell up from down, so M0b's rotation sweep and v15's
    # tuner both selected upside-down frames matching the upside-down input.
    head_up = bool(is_mesh_head_up(v.cpu().numpy()))
    return {
        "height_m": round(h, 4),
        "h_over_w": round(h_over_w, 3),
        "h_over_d": round(h_over_d, 3),
        "head_up": head_up,
        "plausible": bool(0.8 <= h <= 3.0 and h_over_d >= 2.0 and h_over_w >= 0.7 and head_up),
    }


def _yaw_rotate(verts: "torch.Tensor", theta) -> "torch.Tensor":
    """Rotate vertices about the Y axis by theta radians (differentiable).

    Accepts a Python float OR a torch tensor for theta. Floats are coerced:
    torch 2.14's torch.cos/torch.sin require Tensor input (the v8 brute-force
    yaw init passed `frac * 2.0 * torch.pi`, a float — crashed the job).
    """
    import torch

    if not torch.is_tensor(theta):
        theta = torch.tensor(float(theta), device=verts.device, dtype=verts.dtype)
    c = torch.cos(theta)
    s = torch.sin(theta)
    zero = torch.zeros_like(c)
    one = torch.ones_like(c)
    R = torch.stack(
        [
            torch.stack([c, zero, s]),
            torch.stack([zero, one, zero]),
            torch.stack([-s, zero, c]),
        ]
    )
    return verts @ R.transpose(0, 1)


def _axis_aligned_rotations(device) -> List["torch.Tensor"]:
    """All 24 axis-aligned proper rotations (which axis is up x 4 yaws)."""
    import itertools

    import torch

    rots = []
    for p in itertools.permutations(range(3)):
        for sx, sy, sz in itertools.product((1, -1), repeat=3):
            R = torch.zeros(3, 3)
            R[0, p[0]] = sx
            R[1, p[1]] = sy
            R[2, p[2]] = sz
            if torch.det(R) > 0:
                rots.append(R.to(device))
    return rots


def _rotvec_to_rotmat(v: "torch.Tensor") -> "torch.Tensor":
    """Differentiable Rodrigues rotation-vector -> 3x3 rotation matrix."""
    import torch

    theta = torch.norm(v) + 1e-8
    k = v / theta
    zero = torch.zeros_like(k[0])
    K = torch.stack(
        [
            torch.stack([zero, -k[2], k[1]]),
            torch.stack([k[2], zero, -k[0]]),
            torch.stack([-k[1], k[0], zero]),
        ]
    )
    I = torch.eye(3, device=v.device, dtype=v.dtype)
    outer = torch.outer(k, k)
    cos_t, sin_t = torch.cos(theta), torch.sin(theta)
    return cos_t * I + sin_t * K + (1.0 - cos_t) * outer


def convert_mhr_to_anny_pytorch(
    mhr_vertices: np.ndarray,
    stage1_steps: int = 300,
    stage2_steps: int = 250,
    stage3_steps: int = 150,
    lr_stage1: float = 0.03,
    lr_stage2: float = 0.01,
    lr_stage3: float = 0.002,
    local_reg_weight: float = 0.008,
    girth_band_weight: float = 1.75,
    arm_region_weight: float = 0.25,
    arm_reg_weight: float = 0.015,
    max_arm_rad: float = 0.75,
    silhouette_smooth_weight: float = 6.0,
) -> Dict[str, Any]:
    """Fit Naver Anny semantic + local blendshape params to an MHR mesh.

    Anny is a Blender-rigged model and its rest body does NOT arrive in the
    pipeline's Y-up convention (2026-11-28 v7 gate data: neutral base is a
    human lying along Z — h=0.46m, w=1.16m, d=1.83m — identical under every
    pose parameterization). The blob/dwarf meshes of earlier runs were that
    lying body crushed into the standing Y-up target by a scale+translation-
    only fit. The rest orientation is now auto-detected by enumerating the 24
    axis-aligned rotations, keeping the ones that make the neutral base a
    standing human, and choosing the best by chamfer alignment to the (known
    upright) MHR target. Both base and fitted meshes remain gated.
    """
    import torch

    try:
        import anny  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "Naver Anny (`naver/anny`) is not installed in this Python environment.\n"
            "In Colab, run:\n"
            "  pip install git+https://github.com/naver/anny.git\n"
            "Or pass --synthetic for a local dry-run smoke test."
        ) from exc

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = anny.Anny(local_changes="default").to(device=device, dtype=torch.float32)

    target_verts = torch.tensor(mhr_vertices, dtype=torch.float32, device=device)
    target_verts = target_verts - target_verts.mean(dim=0, keepdim=True)
    target_verts[:, 1] -= target_verts[:, 1].min()

    # Target height (meters, feet at y=0)
    target_height_m = float(target_verts[:, 1].max().item())

    # --- v13: torso-clean girth-band weighting + full-corridor arm masking ---
    # v12 weighted the raw hips band (0.52H) by 3.0x while _detect_arm_indices
    # started at 0.58H — so arm-fused MHR hip points (210cm hull) received 3.0x
    # weight and inflated Anny waist/hips to 140-154cm. v13 fits a strict torso
    # ellipse per band so ONLY verified torso points get girth_band_weight (2.0),
    # and all arm/hand points across [0.38H, 0.90H] get arm_region_weight (0.25).
    with torch.no_grad():
        target_w_np, target_arm_mask, target_mask_stats = _build_target_weights_and_arm_mask(
            target_verts.detach().cpu().numpy(),
            target_height_m,
            girth_band_weight=girth_band_weight,
            arm_region_weight=arm_region_weight,
        )
        target_w = torch.from_numpy(target_w_np).to(device=device, dtype=torch.float32)

    labels = list(getattr(model, "phenotype_labels", ANNY_SEMANTIC_PARAM_NAMES))
    bone_count = int(getattr(model, "bone_count", 163))
    pose_eye = torch.eye(4, device=device)[None, None].repeat(1, bone_count, 1, 1)

    # --- Rest-orientation + parameterization auto-detect, gated ---
    # Anny is a Blender-rigged model (Blender = Z-up); the pipeline is Y-up.
    # The v7 gate proved the neutral base is a human lying along Z
    # (h=0.46m, w=1.16m, d=1.83m) IDENTICALLY under every pose
    # parameterization — so the earlier blob/dwarf meshes were this lying
    # body crushed into the standing target by a scale+translation-only fit.
    # Fix: render the neutral base, enumerate the 24 axis-aligned proper
    # rotations, keep the (parameterization, rotation) that makes the base a
    # standing human AND best aligns with the known-upright MHR target. If
    # nothing passes, fail loudly instead of shipping a blob.
    with torch.no_grad():
        default_kwargs = {k: torch.tensor(0.5, device=device) for k in labels}
        # Adult age init, per AnnyInverter._init_pose_macro_local
        default_kwargs["age"] = torch.tensor(0.8, device=device)
        base_stats = {}
        chosen_param = None
        base_R = None
        base_verts_chosen = None
        for param in ("local-bone", "local-ref", "local-bone-world", None):
            key = param or "class-default"
            try:
                cand_verts = _anny_base_mesh(model, pose_eye, default_kwargs, param)
            except Exception as exc:  # unsupported parameterization in this anny build
                base_stats[key] = {"error": str(exc)[:200]}
                continue
            raw_stats = _mesh_plausibility(cand_verts)
            if raw_stats["plausible"]:
                # Rest body already Y-up under this parameterization
                chosen_param, base_R = param, torch.eye(3, device=device)
                base_verts_chosen = cand_verts
                base_stats[key] = {**raw_stats, "rest_rotation": "identity"}
                break
            # Rest body is in a different orientation: try all 24 axis-aligned
            # proper rotations, keep plausible ones, pick best target alignment
            best = None
            for R in _axis_aligned_rotations(device):
                rv = cand_verts @ R.transpose(0, 1)
                st = _mesh_plausibility(rv)
                if not st["plausible"]:
                    continue
                rv = rv - rv.mean(dim=0, keepdim=True)
                rv[:, 1] -= rv[:, 1].min()
                cd = float(chamfer_distance_torch(rv, target_verts, w_tgt=target_w))
                if best is None or cd < best[0]:
                    best = (cd, R, rv, st)
            if best is not None:
                cd, R, rv, st = best
                chosen_param, base_R, base_verts_chosen = param, R, rv
                base_stats[key] = {
                    **st,
                    "rest_rotation": "axis-aligned",
                    "align_chamfer_m": round(cd, 4),
                }
                break
            base_stats[key] = raw_stats
        if base_verts_chosen is None:
            raise RuntimeError(
                "Anny neutral base mesh failed the human-plausibility check "
                f"under every pose parameterization AND every axis-aligned "
                f"rest rotation: {base_stats}. Refusing to fit a garbled "
                "base body (this produced the blob/dwarf meshes of "
                "2026-11-28); check the installed naver/anny version."
            )
        anny_height_m = float(
            (base_verts_chosen[:, 1].max() - base_verts_chosen[:, 1].min()).item()
        )
    # Global scale knob (Anny canonical height vs MHR target gap)
    scale_init = 1.0
    if anny_height_m > 1e-4 and target_height_m > 1e-4:
        scale_init = max(0.1, min(10.0, target_height_m / anny_height_m))
    pp_kwargs = {"pose_parameterization": chosen_param} if chosen_param is not None else {}

    # Learnable arm-bone pose deltas: Anny's rest pose abducts the arms while
    # MHR captures have arms at the sides — a pose gap no phenotype can close
    # (v9 data: err ~40.25mm, Anny bbox 71.1cm wide vs MHR 64.1cm; the
    # side-by-side render shows spread Anny vs arms-down MHR). Give arm and
    # shoulder bones learnable local rotvecs (identity init = rest pose, so
    # the fit starts exactly where v9 started and can only adduct from there).
    bone_labels = list(getattr(model, "bone_labels", []))
    arm_idx = [
        i
        for i, b in enumerate(bone_labels)
        if "arm" in str(b).lower() or "shoulder" in str(b).lower()
    ]
    arm_rotvecs = (
        torch.nn.Parameter(torch.zeros(len(arm_idx), 3, device=device))
        if arm_idx
        else None
    )

    def _pose() -> "torch.Tensor":
        """pose_eye + bounded learnable arm-bone local rotations (<= max_arm_rad)."""
        if arm_rotvecs is None:
            return pose_eye
        pose = pose_eye.clone()
        for j, bi in enumerate(arm_idx):
            bounded = max_arm_rad * torch.tanh(arm_rotvecs[j])
            pose[0, bi, :3, :3] = _rotvec_to_rotmat(bounded)
        return pose

    # v14.1: pose-aware alignment sweep (arm abduction x yaw) + warm start.
    # v13 aligned the template at ONE canonical arm pose; a wide-arm capture
    # (subject_01 2026-11-29 M1a: ~30cm abduction -> align_chamfer_m 0.1399 vs
    # 3-5cm healthy) broke the rigid init, the fit started from garbage, and
    # the plausibility gate caught the contorted result. Fix: sweep
    # shoulder-bone abduction deltas (3 local axes x 2 signs x 3 magnitudes,
    # 18 poses + identity) against the target across all 8 yaw fractions,
    # pick the best (delta, yaw) by chamfer, and warm-start the learnable arm
    # rotvecs from the winning delta. Identity is evaluated FIRST and ties
    # win, so a capture v13 handled converges exactly as before — wide-arm
    # captures get absorbed instead of faceplanting.
    with torch.no_grad():
        sweep_idx = (
            [bi for bi, b in enumerate(bone_labels) if "shoulder" in str(b).lower()]
            if bone_labels
            else []
        )
        if not sweep_idx and arm_idx:
            sweep_idx = arm_idx[:2]  # no shoulder labels: sweep the arm roots
        yaw_fracs = (0.0, 0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875)
        variants: List[Dict[int, List[float]]] = [{}]  # identity = exact v13 init
        for axis in range(3):
            for sign in (1.0, -1.0):
                for mag in (0.2, 0.4, 0.6):
                    variants.append(
                        {
                            bi: [sign * mag if a == axis else 0.0 for a in range(3)]
                            for bi in sweep_idx
                        }
                    )
        if not sweep_idx:
            variants = [{}]  # no shoulder/arm labels: identity only (v13 behavior)
        best_yaw, best_cd = 0.0, float("inf")
        best_delta: Dict[int, List[float]] = {}
        best_base_verts = base_verts_chosen
        identity_cd = None
        n_eval = 0
        for delta_map in variants:
            base_var = base_verts_chosen
            if delta_map:
                try:
                    pose_var = pose_eye.clone()
                    for bi, dv in delta_map.items():
                        pose_var[0, bi, :3, :3] = _rotvec_to_rotmat(
                            torch.tensor(dv, device=device, dtype=torch.float32)
                        )
                    base_var = (
                        _anny_base_mesh(model, pose_var, default_kwargs, chosen_param)
                        @ base_R.transpose(0, 1)
                    )
                except Exception:
                    continue  # unsupported pose tweak in this anny build
                base_var = base_var - base_var.mean(dim=0, keepdim=True)
                base_var[:, 1] -= base_var[:, 1].min()
                if not _mesh_plausibility(base_var)["plausible"]:
                    continue
                var_h = float(base_var[:, 1].max() - base_var[:, 1].min())
                if abs(var_h - anny_height_m) > 0.20:
                    continue  # pose tweak distorted height — skip
            for frac in yaw_fracs:
                theta = frac * 2.0 * torch.pi
                v = _yaw_rotate(base_var, theta) * scale_init
                v = v - v.mean(dim=0, keepdim=True)
                v[:, 1] -= v[:, 1].min()
                cd = float(chamfer_distance_torch(v, target_verts, w_tgt=target_w))
                n_eval += 1
                if not delta_map:
                    identity_cd = cd if identity_cd is None else min(identity_cd, cd)
                if cd < best_cd:
                    best_cd, best_yaw, best_delta = cd, float(theta), delta_map
                    best_base_verts = base_var
        arm_sweep_stats = {
            "poses": len(variants),
            "alignments_eval": n_eval,
            "identity_chamfer_m": round(identity_cd, 4) if identity_cd is not None else None,
            "best_chamfer_m": round(best_cd, 4),
            "best_delta": (
                {str(bone_labels[bi]): [round(x, 3) for x in dv] for bi, dv in best_delta.items()}
                if best_delta and bone_labels
                else "identity"
            ),
        }
        # Warm-start learnable arm rotvecs from the winning sweep delta so the
        # fit begins at the best-aligned pose (bounded: capped to 95% of
        # max_arm_rad so tanh warm-start stays finite).
        if arm_rotvecs is not None and best_delta:
            for j, bi in enumerate(arm_idx):
                dv = best_delta.get(bi)
                if not dv:
                    continue
                capped = np.clip(
                    np.asarray(dv, dtype=np.float64), -0.95 * max_arm_rad, 0.95 * max_arm_rad
                )
                arm_rotvecs[j] = torch.tensor(
                    np.arctanh(capped / max_arm_rad), device=device, dtype=torch.float32
                )
    print(
        f"[m0b] arm-pose sweep: {arm_sweep_stats['alignments_eval']} alignments | "
        f"best chamfer {arm_sweep_stats['best_chamfer_m']}m "
        f"(identity {arm_sweep_stats['identity_chamfer_m']}m) | "
        f"pose {arm_sweep_stats['best_delta']}"
    )

    with torch.no_grad():
        # v13: compute Anny's fixed-topology arm mask AFTER applying best_yaw
        # (so X is guaranteed left-right) AND across the full [0.38H, 0.90H]
        # corridor + torso-ellipse exclusion, so Anny's forearms/hands NEVER
        # receive girth-band upweight. v14.1: built on the SWEEP-WINNING base
        # (best_base_verts) so the mask matches the pose the fit starts from.
        base_aligned = _yaw_rotate(best_base_verts, best_yaw) * scale_init
        base_aligned = base_aligned - base_aligned.mean(dim=0, keepdim=True)
        base_aligned[:, 1] -= base_aligned[:, 1].min()
        base_aligned_h = float(base_aligned[:, 1].max().item())
        _, anny_arm_mask, _ = _build_target_weights_and_arm_mask(
            base_aligned.detach().cpu().numpy(),
            base_aligned_h,
            girth_band_weight=girth_band_weight,
            arm_region_weight=arm_region_weight,
        )
        # Also leverage Anny skinning weights if exposed on the model object
        for attr in ("blend_weights", "lbs_weights", "weights"):
            bw = getattr(model, attr, None)
            if bw is not None and hasattr(bw, "shape") and bw.shape[0] == len(anny_arm_mask) and bw.shape[-1] == bone_count:
                arm_hand_idx = [
                    i for i, b in enumerate(bone_labels)
                    if any(tok in str(b).lower() for tok in ("arm", "shoulder", "wrist", "hand", "finger", "thumb", "elbow"))
                ]
                if arm_hand_idx:
                    bw_np = bw.detach().cpu().numpy() if torch.is_tensor(bw) else np.asarray(bw)
                    anny_arm_mask |= (bw_np[:, arm_hand_idx].sum(axis=1) > 0.35)
                break

    anny_arm_t = torch.from_numpy(anny_arm_mask).to(device)
    target_arm_t = torch.from_numpy(target_arm_mask).to(device)
    # v21: torso-only keep mask for the silhouette smoothness loss
    torso_keep_t = ~anny_arm_t
    y_unit = torch.tensor([0.0, 1.0, 0.0], device=device)

    def _pred_weights(pred: "torch.Tensor") -> "torch.Tensor":
        """Girth-band weights x arm-region downweight in the shared feet-at-zero target frame.

        pred is floor-pinned to y=0 by every stage (v13), so band levels can
        be evaluated directly against target_height_m.
        """
        w = _girth_band_weights_torch(pred[:, 1].detach(), target_height_m, band_weight=girth_band_weight)
        return torch.where(anny_arm_t, torch.full_like(w, arm_region_weight), w)

    # Stage 1: optimize semantic phenotypes in unconstrained logit space -> sigmoid [0, 1]
    pheno_logits = torch.nn.Parameter(torch.zeros(len(labels), device=device))
    translation = torch.nn.Parameter(torch.zeros(3, device=device))
    scale = torch.nn.Parameter(torch.tensor(scale_init, device=device))
    yaw = torch.nn.Parameter(torch.tensor(best_yaw, device=device))

    opt1 = torch.optim.Adam(
        [p for p in (pheno_logits, translation, scale, yaw, arm_rotvecs) if p is not None],
        lr=lr_stage1,
    )
    for _ in range(stage1_steps):
        opt1.zero_grad()
        probs = torch.sigmoid(pheno_logits)
        pheno_kwargs = {k: probs[i : i + 1] for i, k in enumerate(labels)}
        out = model(pose_parameters=_pose(), phenotype_kwargs=pheno_kwargs, **pp_kwargs)
        pred_verts = _yaw_rotate(out["vertices"].squeeze(0) @ base_R.transpose(0, 1), yaw) * scale + translation
        pred_verts = pred_verts - pred_verts[:, 1].min() * y_unit
        loss = chamfer_distance_torch(pred_verts, target_verts, w_src=_pred_weights(pred_verts), w_tgt=target_w)
        if arm_rotvecs is not None:
            loss = loss + arm_reg_weight * arm_rotvecs.pow(2).mean()
        loss.backward()
        opt1.step()

    # Stage 2: refine local blendshapes (256 regions) with L2 regularization
    local_labels = list(getattr(model, "local_change_labels", []))
    local_deltas = torch.nn.Parameter(torch.zeros(len(local_labels), device=device))
    opt2 = torch.optim.Adam(
        [p for p in (pheno_logits, translation, scale, yaw, local_deltas, arm_rotvecs) if p is not None],
        lr=lr_stage2,
    )
    final_chamfer_m = float("nan")
    for _ in range(stage2_steps):
        opt2.zero_grad()
        probs = torch.sigmoid(pheno_logits)
        pheno_kwargs = {k: probs[i : i + 1] for i, k in enumerate(labels)}
        local_kwargs = (
            {k: torch.tanh(local_deltas[i : i + 1]) for i, k in enumerate(local_labels)}
            if local_labels
            else None
        )
        out = model(
            pose_parameters=_pose(),
            phenotype_kwargs=pheno_kwargs,
            local_changes_kwargs=local_kwargs,
            **pp_kwargs,
        )
        pred_verts = _yaw_rotate(out["vertices"].squeeze(0) @ base_R.transpose(0, 1), yaw) * scale + translation
        pred_verts = pred_verts - pred_verts[:, 1].min() * y_unit
        chamfer_m = chamfer_distance_torch(pred_verts, target_verts, w_src=_pred_weights(pred_verts), w_tgt=target_w)
        reg = local_reg_weight * (local_deltas.pow(2).mean() if len(local_labels) else 0.0)
        if arm_rotvecs is not None:
            reg = reg + arm_reg_weight * arm_rotvecs.pow(2).mean()
        # v21 (Neon): outer-envelope silhouette smoothness — penalizes ring
        # shelves (the hips line) at the SOURCE. Weight 6.0 calibrated.
        smooth_m = _vertical_silhouette_smoothness_loss_v2(pred_verts, torso_keep_t, target_height_m)
        (chamfer_m + silhouette_smooth_weight * smooth_m + reg).backward()
        opt2.step()
        final_chamfer_m = float(chamfer_m.detach().cpu().item())

    # Stage 3: low-LR polish — long slow tail closes the residual girth/width
    # gap (v9 data: Anny 71.1cm wide vs MHR 64.1 target, chest 136.8cm vs
    # ~100cm-class target; coarse-LR stages stall ~7cm out). 4096-pt chamfer
    # resolves torso girths the 2048-pt subsample averaged over.
    opt3 = torch.optim.Adam(
        [p for p in (pheno_logits, translation, scale, yaw, local_deltas, arm_rotvecs) if p is not None],
        lr=lr_stage3,
    )
    for _ in range(stage3_steps):
        opt3.zero_grad()
        probs = torch.sigmoid(pheno_logits)
        pheno_kwargs = {k: probs[i : i + 1] for i, k in enumerate(labels)}
        local_kwargs = (
            {k: torch.tanh(local_deltas[i : i + 1]) for i, k in enumerate(local_labels)}
            if local_labels
            else None
        )
        out = model(
            pose_parameters=_pose(),
            phenotype_kwargs=pheno_kwargs,
            local_changes_kwargs=local_kwargs,
            **pp_kwargs,
        )
        pred_verts = _yaw_rotate(out["vertices"].squeeze(0) @ base_R.transpose(0, 1), yaw) * scale + translation
        pred_verts = pred_verts - pred_verts[:, 1].min() * y_unit
        chamfer_m = chamfer_distance_torch(pred_verts, target_verts, w_src=_pred_weights(pred_verts), w_tgt=target_w)
        reg = local_reg_weight * (local_deltas.pow(2).mean() if len(local_labels) else 0.0)
        if arm_rotvecs is not None:
            reg = reg + arm_reg_weight * arm_rotvecs.pow(2).mean()
        # v21 (Neon): outer-envelope silhouette smoothness — penalizes ring
        # shelves (the hips line) at the SOURCE. Weight 6.0 calibrated.
        smooth_m = _vertical_silhouette_smoothness_loss_v2(pred_verts, torso_keep_t, target_height_m)
        (chamfer_m + silhouette_smooth_weight * smooth_m + reg).backward()
        opt3.step()
        final_chamfer_m = float(chamfer_m.detach().cpu().item())

    with torch.no_grad():
        probs = torch.sigmoid(pheno_logits).cpu().numpy()
        semantic_params = {k: round(float(probs[i]), 4) for i, k in enumerate(labels)}
        local_vals = torch.tanh(local_deltas).cpu().numpy() if len(local_labels) else np.array([])
        local_blendshapes = {
            k: round(float(local_vals[i]), 4)
            for i, k in enumerate(local_labels)
            if abs(float(local_vals[i])) > 0.01
        }
        verts_np = pred_verts.detach().cpu().numpy().astype(np.float32)
        arm_pose_out = (
            {
                str(bone_labels[bi]): [
                    round(float(x), 4)
                    for x in (max_arm_rad * torch.tanh(arm_rotvecs[j])).detach().cpu().tolist()
                ]
                for j, bi in enumerate(arm_idx)
            }
            if arm_rotvecs is not None
            else {}
        )

        # v12: dual error metrics. surface_error_mm stays the FULL-mesh
        # bidirectional chamfer (comparable with the v10 23.68mm figure);
        # torso_surface_error_mm excludes geometrically-detected arm regions on
        # BOTH meshes and upweights girth bands — the body-shape quality signal
        # the M0b gate actually cares about (arm pose is pose, not shape).
        full_err_m = float(chamfer_distance_torch(pred_verts, target_verts).item())
        pred_keep_t = ~anny_arm_t
        if bool(pred_keep_t.any()) and bool((~target_arm_t).any()):
            w_src = _girth_band_weights_torch(
                pred_verts[pred_keep_t, 1].detach(), target_height_m, band_weight=girth_band_weight
            )
            w_tgt = target_w[~target_arm_t]
            torso_err_m = float(
                chamfer_distance_torch(
                    pred_verts[pred_keep_t],
                    target_verts[~target_arm_t],
                    w_src=w_src,
                    w_tgt=w_tgt,
                ).item()
            )
        else:
            torso_err_m = full_err_m
        verts_np[:, 1] -= float(verts_np[:, 1].min())
        faces_np = np.asarray(model.faces, dtype=np.int32)

        # Hard height guarantee: whatever the optimizer reached, uniformly
        # rescale so the exported Anny mesh matches the MHR target height.
        # Body shape lives in the semantic params; absolute height is restored
        # post-fit. Both heights logged so the in-app record shows the numbers.
        fit_height_m = float(verts_np[:, 1].max())
        height_rescale = 1.0
        if fit_height_m > 1e-4 and target_height_m > 1e-4:
            height_rescale = target_height_m / fit_height_m
            if abs(height_rescale - 1.0) > 0.01:
                verts_np = (verts_np * height_rescale).astype(np.float32)
                verts_np[:, 1] -= float(verts_np[:, 1].min())

        # Final human-plausibility gate — a fitted blob can never ship silently.
        final_stats = _mesh_plausibility(torch.from_numpy(verts_np))
        if not final_stats["plausible"]:
            raise RuntimeError(
                "Fitted Anny mesh failed the human-plausibility gate: "
                f"{final_stats} (target height {target_height_m} m, base under "
                f"{chosen_param or 'class-default'}: {base_stats.get(chosen_param or 'class-default')}). "
                "Refusing to export a garbled body — see full traceback in job record."
            )

    return {
        "vertices": verts_np,
        "faces": faces_np,
        "semantic_params": semantic_params,
        "local_blendshapes": local_blendshapes,
        "surface_error_mm": round(full_err_m * 1000.0, 2),
        "torso_surface_error_mm": round(torso_err_m * 1000.0, 2),
        "target_height_m": round(target_height_m, 4),
        "fit_height_m_before_rescale": round(fit_height_m, 4),
        "height_rescale": round(height_rescale, 4),
        "pose_parameterization": chosen_param or "class-default",
        # v16 (Neon H3): M0b->M1b state continuity fields.
        "scale": round(float(scale.detach().cpu().item()), 6),
        "yaw_rad": round(float(yaw.detach().cpu().item()), 6),
        "arm_pose": arm_pose_out,
        "arm_sweep_stats": arm_sweep_stats,
        "arm_mask_stats": {
            **target_mask_stats,
            "anny_arm_frac": round(float(anny_arm_mask.mean()), 4),
        },
        "rest_rotation": "axis-aligned" if base_stats.get(chosen_param or "class-default", {}).get("rest_rotation") == "axis-aligned" else "identity",
        "base_mesh_stats": base_stats,
        "final_mesh_stats": final_stats,
        "backend": "naver-anny-pytorch",
    }


def convert_mhr_to_anny_synthetic(mhr_vertices: np.ndarray) -> Dict[str, Any]:
    """Deterministic local scaffold conversion without Anny weights."""
    # Estimate rough height & girth from the MHR bounding box
    y_span = float(mhr_vertices[:, 1].max() - mhr_vertices[:, 1].min())
    height_m = max(1.45, min(2.05, y_span))
    # Slight deterministic offset to reflect ~6.5mm conversion delta
    verts, faces = create_synthetic_body_mesh(
        height_m=height_m, chest_cm=98.2, waist_cm=83.8, hips_cm=99.6
    )
    params = default_semantic_params()
    params["height"] = round((height_m - 1.45) / 0.60, 4)
    return {
        "vertices": verts,
        "faces": faces,
        "semantic_params": params,
        "local_blendshapes": {"waist_circumference": 0.04, "chest_circumference": 0.02},
        "surface_error_mm": 6.4,
        "backend": "synthetic-placeholder",
    }


def convert_subject(
    mhr_npz: Path,
    subject_id: str,
    out_dir: Path,
    cache_dir: Path,
    synthetic: bool = False,
    force: bool = False,
) -> Dict[str, Any]:
    """Checkpoint-safe M0b conversion from MHR to Anny."""
    set_deterministic(42)
    if not mhr_npz.exists():
        raise FileNotFoundError(f"M0a output not found: {mhr_npz}. Run spike/m0_reconstruct.py first.")

    subject_dir = out_dir / subject_id
    subject_dir.mkdir(parents=True, exist_ok=True)
    ckpt = CheckpointManager(subject_dir / "checkpoints")

    anny_params_path = subject_dir / "anny_params.json"
    anny_npz_path = subject_dir / "anny_mesh.npz"
    anny_glb_path = subject_dir / "anny_mesh.glb"
    preview_path = DEFAULT_EXPORTS_DIR / f"m0b_mhr_vs_anny_{subject_id}.png"

    input_sig = hash_inputs({
        "subject_id": subject_id,
        "algo_version": "m0b_v17",
        # Hash the MHR mesh CONTENTS, not its path: M0a overwrites mhr_params.npz
        # in place on re-runs, so a path-only signature served a stale Anny fit
        # when a new photo regenerated the primary mesh (observed 2026-11-28).
        "mhr_npz": sha256_file(mhr_npz),
        "synthetic": synthetic,
    })

    if not force and ckpt.is_done(
        "m0b_mhr_to_anny", input_sig, [anny_params_path, anny_npz_path, anny_glb_path, preview_path]
    ):
        print(f"[m0b:{subject_id}] Checkpoint hit — skipping conversion.")
        return ckpt.load("m0b_mhr_to_anny") or {}

    mhr_data = np.load(mhr_npz)
    mhr_verts = np.asarray(mhr_data["vertices"], dtype=np.float32)
    mhr_faces = np.asarray(mhr_data["faces"], dtype=np.int32)
    # v16 (Neon H0): cached pre-v16 mhr_params.npz files on Drive are
    # UPSIDE-DOWN (OpenCV +Y-down). Right them before fitting so the M0b
    # refit triggered by the m0b_v16 checkpoint key produces an upright Anny.
    mhr_verts, _mhr_flipped = ensure_upright_y_up(mhr_verts)

    with StageTimer(f"m0b_mhr_to_anny:{subject_id}") as timer:
        ensure_drive_cache(str(cache_dir))
        if synthetic:
            converted = convert_mhr_to_anny_synthetic(mhr_verts)
        else:
            converted = convert_mhr_to_anny_pytorch(mhr_verts)

        # v21: silhouette continuity (WARN-only) — log + persist
        try:
            sil = compute_silhouette_continuity(converted["vertices"])
            if sil.get("warn"):
                print(
                    f"[m0b:{subject_id}] WARN: silhouette continuity "
                    f"mean {sil.get('r_eq_mean_jump_mm')}mm / max {sil.get('r_eq_max_jump_mm')}mm "
                    f"(target <10/<25mm) — fitted mesh carries ring shelves."
                )
            converted["silhouette_continuity"] = sil
            converted["silhouette_warn"] = bool(sil.get("warn"))
        except Exception as exc:
            print(f"[m0b:{subject_id}] silhouette metric failed: {exc}")

        np.savez_compressed(
            anny_npz_path,
            vertices=converted["vertices"],
            faces=converted["faces"],
        )
        export_glb(
            [("anny_body", converted["vertices"], converted["faces"], (206, 178, 156, 255))],
            anny_glb_path,
        )
        atomic_write_json(
            anny_params_path,
            {
                "subject_id": subject_id,
                "topology": "naver-anny-14k",
                "license": "Apache-2.0",
                "semantic_params": converted["semantic_params"],
                "local_blendshapes": converted["local_blendshapes"],
                "arm_pose": converted.get("arm_pose", {}),
                "arm_mask_stats": converted.get("arm_mask_stats", {}),
                # v16 (Neon H3): M0b->M1b state continuity — the tuner dropped
                # fitted scale/yaw/pose_parameterization and restarted from the
                # raw A-pose (iter-0 height jumped 1.745m -> ~1.88m).
                "pose_parameterization": converted.get("pose_parameterization", "class-default"),
                "silhouette_continuity": converted.get("silhouette_continuity"),
                "silhouette_warn": converted.get("silhouette_warn"),
                "scale": converted.get("scale", 1.0),
                "height_rescale": converted.get("height_rescale", 1.0),
                "yaw_rad": converted.get("yaw_rad", 0.0),
                "surface_error_mm": converted["surface_error_mm"],
                "torso_surface_error_mm": converted.get("torso_surface_error_mm"),
                "backend": converted["backend"],
            },
        )
        render_mesh_panels(
            [
                {
                    "title": "M0a — Meta MHR",
                    "meshes": [{"vertices": mhr_verts, "faces": mhr_faces, "color": "#C9B39B"}],
                    "azim": -90.0,
                },
                {
                    "title": f"M0b — Naver Anny (err ~{converted['surface_error_mm']}mm)",
                    "meshes": [
                        {"vertices": converted["vertices"], "faces": converted["faces"], "color": "#93C5FD"}
                    ],
                    "azim": -90.0,
                },
                {
                    "title": "Overlay — MHR vs Anny (shape diff)",
                    "meshes": [
                        {
                            "vertices": mhr_verts,
                            "faces": mhr_faces,
                            "color": "#C9B39B",
                            "alpha": 0.35,
                        },
                        {
                            "vertices": converted["vertices"],
                            "faces": converted["faces"],
                            "color": "#93C5FD",
                            "alpha": 0.45,
                        },
                    ],
                    "azim": -35.0,
                },
            ],
            preview_path,
            suptitle=f"M0b — MHR to Anny Side-by-Side ({subject_id})",
        )

    outputs = {
        "anny_params_json": str(anny_params_path),
        "anny_mesh_npz": str(anny_npz_path),
        "anny_mesh_glb": str(anny_glb_path),
        "preview_png": str(preview_path),
    }
    metrics = {
        **timer.to_dict(),
        "surface_error_mm": converted["surface_error_mm"],
        "torso_surface_error_mm": converted.get("torso_surface_error_mm"),
        "benchmark_target_mm": 10.0,
        "backend": converted["backend"],
        "silhouette_continuity": converted.get("silhouette_continuity"),
        "synthetic": synthetic,
    }
    ckpt.save("m0b_mhr_to_anny", input_sig, outputs, metrics)

    update_exports_manifest(
        gate_id="M0b",
        status="synthetic_ok" if synthetic else "pass",
        summary=(
            f"Converted {subject_id} MHR -> Anny "
            f"(surface error {converted['surface_error_mm']}mm vs 10mm benchmark)"
        ),
        artifacts={
            "preview_image": str(preview_path),
            "anny_glb": str(anny_glb_path),
            "anny_params": str(anny_params_path),
        },
        metrics=metrics,
    )
    return {"outputs": outputs, "metrics": metrics}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Gate M0b: Meta MHR -> Naver Anny converter")
    parser.add_argument("--mhr-npz", type=Path, required=True, help="Path to mhr_params.npz from M0a")
    parser.add_argument("--subject-id", type=str, default="public_test")
    parser.add_argument("--out-dir", type=Path, default=Path("spike/runs"))
    parser.add_argument("--cache-dir", type=str, default=None)
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cache_dir = ensure_drive_cache(args.cache_dir)
    res = convert_subject(
        mhr_npz=args.mhr_npz,
        subject_id=args.subject_id,
        out_dir=args.out_dir,
        cache_dir=cache_dir,
        synthetic=args.synthetic,
        force=args.force,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
