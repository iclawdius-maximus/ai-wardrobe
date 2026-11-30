"""Gate M0c & M1b (HARD GO/NO-GO): clad-body ISO 8559-1 extraction + measurement tuning.

Wraps `datar-psa/clad-body` to extract ISO 8559-1 circumferences (chest, waist,
hips) on an Anny body mesh and optimizes Anny's semantic parameters + local
blendshapes across multiple seeds so the avatar matches real tape measurements
within the M1b hard gate: MAE < 2.0 cm.

Usage (M0c untuned extraction):
    python spike/m0_measurements.py --anny-dir spike/runs/public_test --subject-id public_test

Usage (M1b measurement tuning against tape ground truth):
    python spike/m0_measurements.py --anny-dir spike/runs/subject_01 --subject-id subject_01 \
        --target-chest 96.5 --target-waist 81.0 --target-hips 98.5
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from common import (
    DEFAULT_EXPORTS_DIR,
    CheckpointManager,
    StageTimer,
    atomic_write_json,
    create_synthetic_body_mesh,
    ensure_drive_cache,
    export_glb,
    hash_inputs,
    render_mesh_panels,
    sha256_file,
    set_deterministic,
    update_exports_manifest,
)
# v15: rest-frame machinery from the M0b fit (proven 24-rotation detection +
# plausibility gate + chamfer) reused by the autograd tuning path.
# v16: + rotation/pose continuity helpers for the M0b->M1b state handoff.
# v21: + silhouette smoothness (calibrated 4.5e4) + hand-complete arm mask.
from m0_mhr_to_anny import (  # noqa: E402
    _axis_aligned_rotations,
    _detect_arm_indices,
    _mesh_plausibility,
    _rotvec_to_rotmat,
    _vertical_silhouette_smoothness_loss_v2,
    _yaw_rotate,
    chamfer_distance_torch,
    compute_silhouette_continuity,
)
from common import ensure_upright_y_up  # noqa: E402

# Relative vertical landmark levels (fraction of total height, Y-up) for
# fallback cross-sectional extraction when clad-body is unavailable locally.
LANDMARK_HEIGHT_RATIOS = {
    "chest_cm": 0.74,
    "waist_cm": 0.62,
    "hips_cm": 0.52,
}

M1B_HARD_GATE_MAE_CM = 2.0
DEFAULT_TUNING_SEEDS: Tuple[int, ...] = (42, 137, 2026)
MIN_TUNING_SEEDS = 3

# Anatomical validity bounds for torso cross-sections (meters; adult range).
# Guards the v12 ellipse-inlier refinement: a "fit" that lands outside these
# is rejected and the raw hull value is kept instead.
_TORSO_CIRC_MIN_M = 0.55
_TORSO_CIRC_MAX_M = 1.60


def _ellipse_inliers_ransac(
    pts_xz: np.ndarray,
    resid_thr_m: float = 0.015,
    n_iter: int = 4000,
    min_inliers: int = 12,
    rng_seed: int = 42,
) -> Optional[np.ndarray]:
    """RANSAC conic fit; returns the inlier subset or None.

    v12: the raw convex-hull perimeter of a chest/waist/hips band catches
    ABDUCTED ARMS (observed 2026-11-28: Anny hips read 206cm because the hip
    band slice included both arms; chest read 144cm for the same reason). The
    torso cross-section is approximately elliptical; arm points are gross
    geometric outliers (25-40cm off the torso ellipse). We RANSAC a general
    conic ax^2+bxy+cy^2+dx+ey=1 over 8-point samples, keep the consensus set,
    and return the inlier points for hull measurement.

    4000 iterations: sparse Anny bands carry only ~64-190 slice points with a
    ~40% torso inlier fraction, so an all-torso 8-point sample is rare
    (300-iteration runs plateaued on arm-contaminated fits, hips stayed 198cm
    vs the 129cm torso hull found at 2000+).
    """
    if len(pts_xz) < max(24, min_inliers):
        return None
    rng = np.random.default_rng(rng_seed)
    n = len(pts_xz)
    A_full = np.column_stack(
        [pts_xz[:, 0] ** 2, pts_xz[:, 0] * pts_xz[:, 1], pts_xz[:, 1] ** 2, pts_xz[:, 0], pts_xz[:, 1]]
    )

    def conic_resid(sol: np.ndarray) -> np.ndarray:
        r = A_full @ sol - 1.0
        # approximate geometric distance: |conic| / |gradient|
        a, b, c, d, e = sol
        x, y = pts_xz[:, 0], pts_xz[:, 1]
        gx = 2 * a * x + b * y + d
        gy = b * x + 2 * c * y + e
        grad = np.sqrt(gx * gx + gy * gy) + 1e-9
        return np.abs(r) / grad

    best_inliers: Optional[np.ndarray] = None
    best_count = 0
    # Early-exit when the consensus set is clearly the torso: >=70% of points
    # inside 1.5cm of a conic is a shape-class win, further samples add little.
    early_exit_count = max(min_inliers, int(0.70 * n))
    for _ in range(n_iter):
        idx = rng.choice(n, 8, replace=False)
        try:
            sol, *_ = np.linalg.lstsq(A_full[idx], np.ones(8), rcond=None)
        except Exception:
            continue
        if not np.all(np.isfinite(sol)):
            continue
        # v13: enforce strict ellipse (b^2 - 4ac < 0) so RANSAC cannot fit a
        # 2-branch hyperbola spanning torso + both abducted arms.
        if sol[1] * sol[1] - 4.0 * sol[0] * sol[2] >= -1e-6:
            continue
        resid = conic_resid(sol)
        inl = resid < resid_thr_m
        if inl.sum() >= min_inliers and inl.sum() > best_count:
            best_inliers, best_count = inl, int(inl.sum())
            if best_count >= early_exit_count:
                break
    if best_inliers is None:
        return None
    # One least-squares refinement pass on the consensus set
    try:
        sol, *_ = np.linalg.lstsq(A_full[best_inliers], np.ones(int(best_inliers.sum())), rcond=None)
        if np.all(np.isfinite(sol)) and (sol[1] * sol[1] - 4.0 * sol[0] * sol[2] < -1e-6):
            resid = conic_resid(sol)
            inl = resid < resid_thr_m
            if inl.sum() >= min_inliers:
                best_inliers = inl
    except Exception:
        pass
    return best_inliers


def _ellipse_inlier_mask_ransac(pts_xz: np.ndarray) -> Optional[np.ndarray]:
    """Boolean inlier MASK over pts_xz (v16 index-tracking factoring).

    Identical RANSAC path to _ellipse_inliers_ransac; returns the mask so
    original mesh vertex indices can be tracked (needed by the tuning loss).
    """
    return _ellipse_inliers_ransac(pts_xz)


def _ellipse_inliers_ransac_mask(pts_xz: np.ndarray) -> Optional[np.ndarray]:
    """Back-compat wrapper: mask -> points."""
    m = _ellipse_inliers_ransac(pts_xz)
    return pts_xz[m] if m is not None else None


def _refine_band_perimeter(
    pts_xz: np.ndarray, raw_perim_m: float, raw_hull_xz: np.ndarray, fallback_halfwidth: float
) -> Tuple[float, np.ndarray, str]:
    """v12/v13 band perimeter: RANSAC-ellipse inlier hull with anatomical gates.

    Returns (perimeter_m, hull_xz, backend_note).
    v13: lowered min ratio from 0.55 to 0.35 so a slim ~100cm torso with
    widely abducted arms (raw hull ~210cm -> ratio ~0.48) is NOT falsely
    rejected; anatomical bounds [0.55m, 1.60m] + strict ellipse check guard
    against degenerate fits.
    """
    inlier_mask = _ellipse_inliers_ransac(pts_xz)
    if inlier_mask is None:
        return raw_perim_m, raw_hull_xz, "raw-hull (too few points)"
    inliers = pts_xz[inlier_mask]
    perim, hull_xz = _convex_hull_perimeter_2d(inliers)
    if perim <= 0.0:
        return raw_perim_m, raw_hull_xz, "raw-hull (degenerate fit)"
    if perim > raw_perim_m:
        return raw_perim_m, raw_hull_xz, "raw-hull (fit larger than raw)"
    if perim < 0.35 * raw_perim_m:
        return raw_perim_m, raw_hull_xz, "raw-hull (fit discarded too much)"
    if not (_TORSO_CIRC_MIN_M <= perim <= _TORSO_CIRC_MAX_M):
        return raw_perim_m, raw_hull_xz, "raw-hull (fit outside anatomical bounds)"
    return perim, hull_xz, "ellipse-inlier hull"


def _convex_hull_perimeter_2d(pts_xz: np.ndarray) -> Tuple[float, np.ndarray]:
    """Compute 2D convex hull perimeter (meters) and ordered hull loop (X, Z)."""
    if len(pts_xz) < 3:
        return 0.0, pts_xz

    # Andrew's monotone chain (deterministic, zero external deps)
    pts = np.unique(np.round(pts_xz, 6), axis=0)
    if len(pts) < 3:
        return 0.0, pts
    order = np.lexsort((pts[:, 1], pts[:, 0]))
    pts = pts[order]

    def cross(o: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
        return float((a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]))

    lower: List[np.ndarray] = []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)

    upper: List[np.ndarray] = []
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)

    hull = np.array(lower[:-1] + upper[:-1], dtype=np.float64)
    closed = np.vstack([hull, hull[0]])
    diffs = np.diff(closed, axis=0)
    perim = float(np.sum(np.linalg.norm(diffs, axis=1)))
    return perim, closed


def extract_iso8559_measurements(
    vertices: np.ndarray,
    faces: np.ndarray,
    prefer_clad_body: bool = True,
) -> Dict[str, Any]:
    """Extract ISO 8559-1 circumferences using clad-body (or cross-section fallback)."""
    y_min = float(vertices[:, 1].min())
    y_max = float(vertices[:, 1].max())
    height_m = max(0.5, y_max - y_min)

    if prefer_clad_body:
        try:
            import clad_body  # type: ignore

            # clad-body provides ISO 8559-1 measurement extraction for Anny meshes
            if hasattr(clad_body, "measure_anny"):
                raw = clad_body.measure_anny(vertices)
                measurements = {
                    "height_cm": round(float(raw.get("stature", height_m * 100.0)), 2),
                    "chest_cm": round(float(raw["chest_girth"]), 2),
                    "waist_cm": round(float(raw["waist_girth"]), 2),
                    "hips_cm": round(float(raw["hip_girth"]), 2),
                }
                return {
                    "measurements": measurements,
                    "rings": _compute_visual_rings(vertices, y_min, height_m, measurements),
                    "backend": "clad-body",
                }
        except Exception as exc:
            print(f"[m0c] clad-body unavailable or incompatible ({exc}); using ISO-band fallback.")

    colors = {"chest_cm": "#38BDF8", "waist_cm": "#FACC15", "hips_cm": "#F472B6"}
    measurements: Dict[str, float] = {"height_cm": round(height_m * 100.0, 2)}
    rings = []
    refine_notes: Dict[str, str] = {}

    # v14.2: torso centerline from the chest band. With abducted arms the
    # hips band is arm-swamped (subject_01 2026-11-29: 1942 of 2098 slice
    # points were arm/hand, the RANSAC ellipse was discarded as "outside
    # anatomical bounds", and the raw-hull fallback read hips at 212cm —
    # the tape wrapped the ARMS). Arms fuse with the torso silhouette at
    # chest height, so the chest band's median-x is a clean centerline.
    y_chest = y_min + LANDMARK_HEIGHT_RATIOS["chest_cm"] * height_m
    chest_sel = np.abs(vertices[:, 1] - y_chest) <= 0.05 * height_m
    body_cx = (
        float(np.median(vertices[chest_sel, 0]))
        if int(chest_sel.sum()) >= 20
        else float(np.median(vertices[:, 0]))
    )

    for key, ratio in LANDMARK_HEIGHT_RATIOS.items():
        y_level = y_min + ratio * height_m
        band_half = 0.025 * height_m
        mask = np.abs(vertices[:, 1] - y_level) <= band_half
        slice_pts = vertices[mask]
        if len(slice_pts) < 6:
            # Expand band slightly if sparse
            mask = np.abs(vertices[:, 1] - y_level) <= band_half * 2.5
            slice_pts = vertices[mask]

        pts_xz = slice_pts[:, [0, 2]]
        # v14.2: strip laterally-separated arm clusters BEFORE any hull or
        # ellipse work (same 0.165*H lateral rule the M0b fit uses). The
        # ellipse refinement alone cannot recover once arms dominate the
        # band — it needs a torso-majority point set.
        lat_keep = np.abs(pts_xz[:, 0] - body_cx) <= 0.165 * height_m
        arm_note = ""
        if 20 <= int(lat_keep.sum()) < len(pts_xz):
            arm_note = f" | arm-stripped {int((~lat_keep).sum())} pts"
            pts_xz = pts_xz[lat_keep]
        elif int(lat_keep.sum()) >= 20:
            arm_note = " | arm-stripped"
            pts_xz = pts_xz[lat_keep]
        raw_perim_m, hull_xz = _convex_hull_perimeter_2d(pts_xz)
        # v12: RANSAC-ellipse refinement strips arm points from the band
        # before measuring (raw hull caught abducted arms: hips 206cm).
        perim_m, refined_hull_xz, refine_note = _refine_band_perimeter(pts_xz, raw_perim_m, hull_xz, band_half)
        circ_cm = round(perim_m * 100.0, 2)
        measurements[key] = circ_cm
        refine_notes[key] = refine_note + arm_note

        ring_pts = np.column_stack([refined_hull_xz[:, 0], np.full(len(refined_hull_xz), y_level), refined_hull_xz[:, 1]])
        label = f"{key.replace('_cm', '').title()}: {circ_cm:.1f} cm"
        rings.append({"name": key, "points": ring_pts, "color": colors[key], "label": label})

    return {
        "measurements": measurements,
        "rings": rings,
        "backend": "iso8559-slice-fallback",
        "refinement": refine_notes,
    }


def _compute_visual_rings(
    vertices: np.ndarray,
    y_min: float,
    height_m: float,
    measurements: Dict[str, float],
) -> List[Dict[str, Any]]:
    colors = {"chest_cm": "#38BDF8", "waist_cm": "#FACC15", "hips_cm": "#F472B6"}
    rings = []
    for key, ratio in LANDMARK_HEIGHT_RATIOS.items():
        y_level = y_min + ratio * height_m
        mask = np.abs(vertices[:, 1] - y_level) <= 0.03 * height_m
        slice_pts = vertices[mask]
        _, hull_xz = _convex_hull_perimeter_2d(slice_pts[:, [0, 2]])
        ring_pts = np.column_stack([hull_xz[:, 0], np.full(len(hull_xz), y_level), hull_xz[:, 1]])
        rings.append({
            "name": key,
            "points": ring_pts,
            "color": colors[key],
            "label": f"{key.replace('_cm', '').title()}: {measurements[key]:.1f} cm",
        })
    return rings


def compute_mae_table(
    predicted: Dict[str, float],
    targets: Dict[str, float],
) -> Dict[str, Any]:
    rows = []
    abs_errors = []
    for key in ("chest_cm", "waist_cm", "hips_cm"):
        if key not in targets or targets[key] is None:
            continue
        pred = float(predicted[key])
        tgt = float(targets[key])
        err = pred - tgt
        abs_errors.append(abs(err))
        rows.append({
            "metric": key,
            "predicted_cm": round(pred, 2),
            "tape_cm": round(tgt, 2),
            "signed_error_cm": round(err, 2),
            "abs_error_cm": round(abs(err), 2),
        })
    mae = float(np.mean(abs_errors)) if abs_errors else 0.0
    passes = bool(abs_errors) and (mae < M1B_HARD_GATE_MAE_CM)
    return {
        "rows": rows,
        "mae_cm": round(mae, 3),
        "passes_hard_gate_lt_2cm": passes,
        "verdict": "PASS" if passes else "FAIL",
    }


def build_before_after_table(
    before_eval: Dict[str, Any],
    after_eval: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """Combine before-tuning and after-tuning rows into a unified comparison table."""
    before_by_metric = {row["metric"]: row for row in before_eval.get("rows", [])}
    after_by_metric = {row["metric"]: row for row in after_eval.get("rows", [])}
    table: List[Dict[str, Any]] = []
    for key in ("chest_cm", "waist_cm", "hips_cm"):
        b_row = before_by_metric.get(key)
        a_row = after_by_metric.get(key)
        if not b_row or not a_row:
            continue
        b_abs = float(b_row["abs_error_cm"])
        a_abs = float(a_row["abs_error_cm"])
        table.append({
            "metric": key,
            "label": key.replace("_cm", "").title(),
            "tape_cm": float(a_row["tape_cm"]),
            "before_cm": float(b_row["predicted_cm"]),
            "before_error_cm": float(b_row["signed_error_cm"]),
            "before_abs_error_cm": b_abs,
            "after_cm": float(a_row["predicted_cm"]),
            "after_error_cm": float(a_row["signed_error_cm"]),
            "after_abs_error_cm": a_abs,
            "improvement_cm": round(b_abs - a_abs, 2),
        })
    return table


def _resolve_tuning_seeds(seeds: Optional[Sequence[int]] = None) -> List[int]:
    """Guarantee at least MIN_TUNING_SEEDS (3) distinct deterministic seeds."""
    resolved: List[int] = []
    for s in (seeds or DEFAULT_TUNING_SEEDS):
        si = int(s)
        if si not in resolved:
            resolved.append(si)
    for fallback in DEFAULT_TUNING_SEEDS:
        if len(resolved) >= MIN_TUNING_SEEDS:
            break
        if fallback not in resolved:
            resolved.append(fallback)
    next_seed = 3001
    while len(resolved) < MIN_TUNING_SEEDS:
        if next_seed not in resolved:
            resolved.append(next_seed)
        next_seed += 1
    return resolved


def _convex_hull_indices_2d(
    pts_xz: np.ndarray,
    orig_indices: np.ndarray,
) -> Tuple[np.ndarray, float, np.ndarray]:
    """Andrew's monotone chain returning ORIGINAL vertex indices on the 2D hull.

    v16 (Neon): index-tracking twin of _convex_hull_perimeter_2d (identical
    algorithm) so the differentiable tuning loss can select the exact hull
    vertices the eval measures.
    """
    if len(pts_xz) < 3:
        return np.array([], dtype=np.int64), 0.0, pts_xz
    rounded = np.round(pts_xz, 6)
    _, uniq_pos = np.unique(rounded, axis=0, return_index=True)
    pts = pts_xz[uniq_pos]
    ids = np.asarray(orig_indices, dtype=np.int64)[uniq_pos]
    if len(pts) < 3:
        return np.array([], dtype=np.int64), 0.0, pts
    order = np.lexsort((pts[:, 1], pts[:, 0]))
    pts = pts[order]
    ids = ids[order]

    def cross(o: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
        return float((a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]))

    lower: List[int] = []
    for k in range(len(pts)):
        while len(lower) >= 2 and cross(pts[lower[-2]], pts[lower[-1]], pts[k]) <= 0:
            lower.pop()
        lower.append(k)

    upper: List[int] = []
    for k in range(len(pts) - 1, -1, -1):
        while len(upper) >= 2 and cross(pts[upper[-2]], pts[upper[-1]], pts[k]) <= 0:
            upper.pop()
        upper.append(k)

    hull_local = lower[:-1] + upper[:-1]
    hull_ids = ids[np.asarray(hull_local, dtype=np.int64)]
    hull_pts = pts[np.asarray(hull_local, dtype=np.int64)].astype(np.float64)
    closed = np.vstack([hull_pts, hull_pts[0]])
    perim = float(np.sum(np.linalg.norm(np.diff(closed, axis=0), axis=1)))
    return hull_ids, perim, closed


def _select_band_hull_and_inliers(vertices: np.ndarray) -> Dict[str, Dict[str, Any]]:
    """Select eval-matched torso inlier + hull VERTEX INDICES per ISO band.

    v16 (Neon): mirrors extract_iso8559_measurements VERBATIM (chest-band
    centerline, 0.165*H lateral arm strip, RANSAC strict-ellipse inliers,
    anatomical gates) so the differentiable active-hull loss has 0.00 cm bias
    against the eval. ~10ms per full refresh, ~0.4ms per band hull update.
    """
    v = np.asarray(vertices, dtype=np.float64)
    y_min = float(v[:, 1].min())
    height_m = max(0.5, float(v[:, 1].max()) - y_min)
    y_chest = y_min + LANDMARK_HEIGHT_RATIOS["chest_cm"] * height_m
    chest_sel = np.abs(v[:, 1] - y_chest) <= 0.05 * height_m
    body_cx = (
        float(np.median(v[chest_sel, 0]))
        if int(chest_sel.sum()) >= 20
        else float(np.median(v[:, 0]))
    )

    bands: Dict[str, Dict[str, Any]] = {}
    for key, ratio in LANDMARK_HEIGHT_RATIOS.items():
        y_level = y_min + ratio * height_m
        band_half = 0.025 * height_m
        idx = np.where(np.abs(v[:, 1] - y_level) <= band_half)[0]
        if len(idx) < 6:
            idx = np.where(np.abs(v[:, 1] - y_level) <= band_half * 2.5)[0]
        pts_xz = v[idx][:, [0, 2]]
        lat_keep = np.abs(pts_xz[:, 0] - body_cx) <= 0.165 * height_m
        if int(lat_keep.sum()) >= 20:
            idx = idx[lat_keep]
            pts_xz = pts_xz[lat_keep]

        raw_hull_ids, raw_perim_m, _ = _convex_hull_indices_2d(pts_xz, idx)
        inl_mask = _ellipse_inliers_ransac(pts_xz)
        if inl_mask is not None:
            inl_ids = idx[inl_mask]
            hull_ids, perim_m, _ = _convex_hull_indices_2d(pts_xz[inl_mask], inl_ids)
            valid = (
                perim_m > 0.0
                and perim_m <= raw_perim_m
                and perim_m >= 0.35 * raw_perim_m
                and (_TORSO_CIRC_MIN_M <= perim_m <= _TORSO_CIRC_MAX_M)
            )
            if not valid:
                hull_ids, inl_ids, perim_m = raw_hull_ids, idx, raw_perim_m
        else:
            hull_ids, inl_ids, perim_m = raw_hull_ids, idx, raw_perim_m

        bands[key] = {
            "hull_ids": hull_ids,
            "inlier_ids": inl_ids,
            "perim_cm": perim_m * 100.0,
            "body_cx": body_cx,
        }
    return bands


# v16 (Neon H3): torso/girth-only local blendshape allowlist — freezes facial,
# hand, foot, and asymmetric limb blendshapes at their M0b photo-fit values
# (the v15 run optimized all 256 with 0.05*mean() reg, erasing the M0b fit and
# distorting face/feet/knees: l-leg-valgus=-0.84, measure-thigh-circ=+0.62).
_GIRTH_TUNING_LOCAL_EXACT = frozenset({
    "measure-bust-circ-incr",
    "measure-underbust-circ-incr",
    "measure-frontchest-dist-incr",
    "measure-waist-circ-incr",
    "measure-hips-circ-incr",
    "measure-waisttohip-dist-incr",
    "measure-shoulder-dist-incr",
    "torso-scale-depth-incr",
    "torso-scale-horiz-incr",
    "torso-vshape-incr",
    "torso-muscle-pectoral-incr",
    "torso-muscle-dorsi-incr",
    "stomach-tone-incr",
    "stomach-pregnant-incr",
    "hip-scale-depth-incr",
    "hip-scale-horiz-incr",
    "buttocks-volume-incr",
    "pelvis-tone-incr",
    "breast-volume-vert-up",
})


def _is_girth_tuning_blendshape(label: str) -> bool:
    """True for bilaterally-symmetric torso/girth blendshapes safe to tune in M1b."""
    low = str(label).lower()
    if low in _GIRTH_TUNING_LOCAL_EXACT:
        return True
    if low.startswith(("measure-bust", "measure-underbust", "measure-waist", "measure-hip", "measure-frontchest")):
        return True
    return False


def tune_anny_to_measurements(
    anny_vertices: np.ndarray,
    anny_faces: np.ndarray,
    anny_params: Dict[str, Any],
    targets: Dict[str, float],
    max_iters: int = 60,
    synthetic: bool = False,
    seed: int = 42,
    init_jitter_scale: float = 0.0,
) -> Dict[str, Any]:
    """Optimize Anny semantic params & local blendshapes toward tape targets for one seed.

    In Colab with `anny` + `clad-body` installed, uses PyTorch autograd through
    Anny's differentiable mesh forward pass. In local/fallback mode, applies a
    smooth localized radial deformation (mirroring Anny's chest/waist/hips
    local blendshapes) and updates semantic weight/height/local delta params so
    the tuning loop, error table, and overlay visuals can be validated end-to-end.
    """
    set_deterministic(seed)
    semantic = dict(anny_params.get("semantic_params", {}))
    local_deltas = dict(anny_params.get("local_blendshapes", {}))

    if not synthetic:
        try:
            import anny  # type: ignore
            import torch

            # Full differentiable PyTorch tuning path when Naver Anny is installed
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            model = anny.Anny(local_changes="default").to(device=device, dtype=torch.float32)
            labels = list(getattr(model, "phenotype_labels", list(semantic.keys())))
            init_vals = [float(np.clip(semantic.get(k, 0.5), 0.02, 0.98)) for k in labels]
            init_logits = torch.logit(torch.tensor(init_vals, dtype=torch.float32, device=device))
            start_logits = init_logits.clone()
            if init_jitter_scale > 0.0:
                gen = torch.Generator(device=device).manual_seed(seed)
                start_logits = start_logits + torch.randn(
                    start_logits.shape, generator=gen, device=device, dtype=torch.float32
                ) * (init_jitter_scale * 2.5)
            pheno_logits = torch.nn.Parameter(start_logits)

            local_labels = list(getattr(model, "local_change_labels", []))
            init_local = [float(np.clip(local_deltas.get(k, 0.0), -0.95, 0.95)) for k in local_labels]
            local_param = (
                torch.nn.Parameter(torch.atanh(torch.tensor(init_local, dtype=torch.float32, device=device)))
                if local_labels
                else None
            )
            pose_eye = torch.eye(4, device=device)[None, None].repeat(1, model.bone_count, 1, 1)

            # v15: REST-FRAME FIX. Anny's Blender rest pose is NOT Y-up (the
            # M0b lesson: the neutral base lies along Z — h~0.46m on Y). The
            # M0b fit auto-detects the rest rotation before anything; the v14
            # tuner did NOT, so it read the body's DEPTH as "height", the
            # height loss stretched the wrong axis toward the target (M1b
            # 2026-11-29: tuned heights hit the 0.50m floor clamp, seeds
            # diverged 9-55cm MAE), and the returned raw-frame mesh measured
            # as garbage. Fix: detect the rotation ONCE on the first forward
            # pass (plausibility-gated 24-rotation sweep, best-aligned to the
            # known-Y-up input Anny mesh by chamfer), then rotate EVERY
            # forward pass into Y-up + floor-pin before computing losses.
            base_R = None

            def _yup_frame(v_raw: "torch.Tensor") -> "torch.Tensor":
                """Rotate the raw rest-frame forward pass into pipeline Y-up + floor-pin."""
                nonlocal base_R
                if base_R is None:
                    st = _mesh_plausibility(v_raw.detach())
                    if st["plausible"]:
                        base_R = torch.eye(3, device=device, dtype=v_raw.dtype)
                    else:
                        best = None
                        for R in _axis_aligned_rotations(device):
                            rv = (v_raw @ R.transpose(0, 1)).detach()
                            st = _mesh_plausibility(rv)
                            if not st["plausible"]:
                                continue
                            rv = rv - rv.mean(dim=0, keepdim=True)
                            rv[:, 1] -= rv[:, 1].min()
                            cd = float(chamfer_distance_torch(rv, ref_verts_t))
                            if best is None or cd < best[0]:
                                best = (cd, R)
                        base_R = best[1] if best is not None else torch.eye(3, device=device, dtype=v_raw.dtype)
                v = v_raw @ base_R.transpose(0, 1)
                v = v - v.mean(dim=0, keepdim=True)
                v = v - v[:, 1].min() * torch.tensor([0.0, 1.0, 0.0], device=device, dtype=v.dtype)
                return v

            ref_verts_t = torch.tensor(
                np.asarray(anny_vertices, dtype=np.float32), device=device
            )
            ref_verts_t = ref_verts_t - ref_verts_t.mean(dim=0, keepdim=True)
            ref_verts_t[:, 1] -= ref_verts_t[:, 1].min()

            # ── v16 (Neon): M0b continuity, torso-only locals, exact-hull loss ──
            # M0b->M1b state handoff: reuse the fitted pose parameterization,
            # arm pose, yaw, and scale so iter-0 matches anny_mesh.npz instead
            # of jumping to the raw A-pose (v15 iter-0: 1.745m -> ~1.88m).
            pose_param_name = anny_params.get("pose_parameterization")
            pp_kwargs = (
                {"pose_parameterization": pose_param_name}
                if (pose_param_name and pose_param_name != "class-default")
                else {}
            )
            arm_pose = anny_params.get("arm_pose") or {}
            bone_labels = list(getattr(model, "bone_labels", []))
            pose_fixed = pose_eye.clone()
            for b_idx, b_name in enumerate(bone_labels):
                rv = arm_pose.get(str(b_name))
                if rv:
                    pose_fixed[0, b_idx, :3, :3] = _rotvec_to_rotmat(
                        torch.tensor(rv, device=device, dtype=torch.float32)
                    )
            yaw_rad = float(anny_params.get("yaw_rad", 0.0))

            # Anchor upright + floor-pinned reference
            ref_up_np, _ = ensure_upright_y_up(anny_vertices)
            ref_verts_t = torch.tensor(np.asarray(ref_up_np, dtype=np.float32), device=device)
            # v21: torso keep mask for the silhouette smoothness loss
            _am = _detect_arm_indices(np.asarray(ref_up_np, dtype=np.float64))
            torso_keep_mask_t = torch.from_numpy(~_am).to(device)
            ref_verts_t = ref_verts_t - ref_verts_t.mean(dim=0, keepdim=True)
            ref_verts_t[:, 1] -= ref_verts_t[:, 1].min()
            ref_h = float(ref_verts_t[:, 1].max().item())

            # Torso-only local blendshapes (v16): freeze face/hands/feet/limbs
            active_local_idx = [i for i, k in enumerate(local_labels) if _is_girth_tuning_blendshape(k)]
            if not active_local_idx:
                active_local_idx = list(range(len(local_labels)))
            frozen_local_vals = torch.tensor(init_local, dtype=torch.float32, device=device)
            active_local_param = (
                torch.nn.Parameter(
                    torch.atanh(frozen_local_vals[active_local_idx].clamp(-0.95, 0.95)).clone()
                )
                if active_local_idx
                else None
            )
            init_active_local = active_local_param.detach().clone() if active_local_param is not None else None

            # Mesh scale continuity: reproduce anny_mesh.npz height at iter-0
            mesh_scale = 1.0
            if anny_params.get("scale") is not None:
                mesh_scale = float(anny_params["scale"]) * float(anny_params.get("height_rescale", 1.0))
            else:
                with torch.no_grad():
                    out0 = model(
                        pose_parameters=pose_fixed,
                        phenotype_kwargs={k: torch.sigmoid(init_logits)[i : i + 1] for i, k in enumerate(labels)},
                        local_changes_kwargs=(
                            {k: torch.tanh(frozen_local_vals[i : i + 1]) for i, k in enumerate(local_labels)}
                            if local_labels
                            else None
                        ),
                        **pp_kwargs,
                    )
                    v0 = _yup_frame(out0["vertices"].squeeze(0))
                    base_h0 = float(v0[:, 1].max().item())
                    mesh_scale = float(np.clip(ref_h / max(base_h0, 0.5), 0.5, 1.8))

            def _forward_mesh():
                probs = torch.sigmoid(pheno_logits)
                pheno_kwargs = {k: probs[i : i + 1] for i, k in enumerate(labels)}
                local_kwargs = None
                if local_labels:
                    local_kwargs = {}
                    ai = 0
                    for i, k in enumerate(local_labels):
                        if i in active_local_idx:
                            local_kwargs[k] = torch.tanh(active_local_param[ai : ai + 1])
                            ai += 1
                        else:
                            local_kwargs[k] = torch.tanh(frozen_local_vals[i : i + 1])
                out = model(
                    pose_parameters=pose_fixed,
                    phenotype_kwargs=pheno_kwargs,
                    local_changes_kwargs=local_kwargs,
                    **pp_kwargs,
                )
                verts = _yup_frame(out["vertices"].squeeze(0))
                verts = _yaw_rotate(verts, torch.tensor(yaw_rad, device=device)) * mesh_scale
                verts = verts - verts.mean(dim=0, keepdim=True)
                verts = verts - verts[:, 1].min() * torch.tensor(
                    [0.0, 1.0, 0.0], device=device, dtype=verts.dtype
                )
                return verts

            # H2: clamp height target to +-5cm of the reconstruction (tape height
            # can differ from monocular stature by shoes/posture; v15's 11cm
            # growth demand outweighed all girth losses combined).
            height_target_clamped_cm = None
            if targets.get("height_cm"):
                ref_h_cm = ref_h * 100.0
                height_target_clamped_cm = float(
                    np.clip(float(targets["height_cm"]), ref_h_cm - 5.0, ref_h_cm + 5.0)
                )

            opt_params = [pheno_logits] + ([active_local_param] if active_local_param is not None else [])
            # H3: damped Adam + cosine annealing (v15: lr=0.04, betas=(0.9,0.999)
            # saturated phenotype params and overshot past any good iterate).
            opt = torch.optim.Adam(opt_params, lr=0.012, betas=(0.5, 0.99))
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_iters, eta_min=0.001)

            eval_every = 4
            band_cache: Dict[str, Dict[str, Any]] = {}
            best_mae = float("inf")
            best_state: Dict[str, Any] = {}
            faces_np = np.asarray(model.faces, dtype=np.int32)

            def _snapshot(verts_t_now, tag: str):
                nonlocal best_mae, best_state
                v_np = verts_t_now.detach().cpu().numpy().astype(np.float32)
                meas = extract_iso8559_measurements(v_np, faces_np, prefer_clad_body=not synthetic)
                ev = compute_mae_table(meas["measurements"], targets)
                mae = float(ev["mae_cm"])
                st = _mesh_plausibility(verts_t_now)
                if mae < best_mae and st["plausible"]:
                    best_mae = mae
                    probs_np = torch.sigmoid(pheno_logits).detach().cpu().numpy()
                    best_state = {
                        "verts": v_np,
                        "semantic": {k: round(float(probs_np[i]), 4) for i, k in enumerate(labels)},
                        "local": {},
                        "iter": tag,
                    }
                    if active_local_param is not None:
                        act_np = torch.tanh(active_local_param).detach().cpu().numpy()
                        loc = {}
                        ai = 0
                        for i, k in enumerate(local_labels):
                            if i in active_local_idx:
                                if abs(float(act_np[ai])) > 0.01:
                                    loc[k] = round(float(act_np[ai]), 4)
                                ai += 1
                        best_state["local"] = loc
                return mae

            for it in range(max_iters):
                opt.zero_grad()
                verts_t = _forward_mesh()
                y_min = verts_t[:, 1].min()
                y_span = (verts_t[:, 1].max() - y_min).clamp(min=0.5)

                # Refresh eval-matched hull/inlier indices every eval_every iters
                if it % eval_every == 0 or not band_cache:
                    verts_np_i = verts_t.detach().cpu().numpy().astype(np.float32)
                    band_cache = _select_band_hull_and_inliers(verts_np_i)

                # Exact active-hull differentiable perimeter (v16, H1): the
                # loss differentiates through the SAME hull vertices the eval
                # measures — 0.00cm objective/eval bias (v15's circle
                # surrogate was arm-swamped: +52 to +175cm off on waist/hips).
                loss = torch.tensor(0.0, device=device)
                for key in LANDMARK_HEIGHT_RATIOS:
                    if key not in targets or targets[key] is None:
                        continue
                    band = band_cache.get(key) or {}
                    hull_ids = band.get("hull_ids")
                    if hull_ids is not None and len(hull_ids) >= 3:
                        # fast hull-index refresh on intermediate iters
                        if it % eval_every != 0:
                            inl_ids = band.get("inlier_ids")
                            if inl_ids is not None and len(inl_ids) >= 3:
                                v_np_i = verts_t.detach().cpu().numpy().astype(np.float32)
                                pts_xz = v_np_i[inl_ids][:, [0, 2]]
                                hull_ids, _, _ = _convex_hull_indices_2d(pts_xz, inl_ids)
                        hull_idx_t = torch.as_tensor(hull_ids, dtype=torch.long, device=device)
                        hull_xz = verts_t[hull_idx_t][:, [0, 2]]
                        diffs = torch.roll(hull_xz, shifts=-1, dims=0) - hull_xz
                        pred_circ_cm = torch.sqrt((diffs * diffs).sum(dim=1) + 1e-12).sum() * 100.0
                        loss = loss + (pred_circ_cm - float(targets[key])) ** 2
                    else:
                        # Fallback: lateral arm-masked Ramanujan ellipse (never
                        # the unmasked v15 circle surrogate)
                        y_lvl = y_min + LANDMARK_HEIGHT_RATIOS[key] * y_span
                        band_sel = (verts_t[:, 1] - y_lvl).abs() <= 0.025 * y_span
                        if bool(band_sel.any()):
                            xz = verts_t[band_sel][:, [0, 2]]
                            body_cx = float(np.median(verts_t.detach().cpu().numpy()[band_sel.detach().cpu().numpy()][:, 0])) if band_sel.any() else 0.0
                            lat_mask = (xz[:, 0] - body_cx).abs() <= 0.165 * y_span
                            xz_m = xz[lat_mask] if bool(lat_mask.any()) else xz
                            c = (xz_m.mean(dim=0, keepdim=True))
                            cov = ((xz_m - c).T @ (xz_m - c)) / max(len(xz_m) - 1, 1)
                            var = torch.diagonal(cov)
                            a = torch.sqrt(var.clamp(min=1e-8))
                            approx = np.pi * (3.0 * (a[0] + a[1]) - torch.sqrt(((3.0 * a[0] + a[1]) * (a[0] + 3.0 * a[1])).clamp(min=1e-8))) * 100.0
                            loss = loss + (approx - float(targets[key])) ** 2

                if height_target_clamped_cm is not None:
                    loss = loss + 0.02 * torch.nn.functional.smooth_l1_loss(
                        y_span * 100.0,
                        torch.tensor(height_target_clamped_cm, device=device, dtype=verts_t.dtype),
                        beta=2.0,
                    )

                # H3: anchor to the M0b init (not zero) + trust region
                loss = loss + 0.50 * (pheno_logits - init_logits.detach()).pow(2).sum()
                if active_local_param is not None:
                    loss = loss + 0.25 * (active_local_param - init_active_local).pow(2).sum()
                # v21 (calibrated): outer-envelope silhouette smoothness,
                # 4.5e4 — the morning sweep's winning config (tape MAE
                # 0.33-0.6cm s01 / 0.7-1.2cm s02, all seeds).
                smooth_t = _vertical_silhouette_smoothness_loss_v2(
                    verts_t, torso_keep_mask_t, ref_h
                )
                loss = loss + 4.5e4 * smooth_t
                loss.backward()
                torch.nn.utils.clip_grad_norm_(opt_params, max_norm=2.0)
                opt.step()
                sched.step()
                with torch.no_grad():
                    pheno_logits.clamp_(
                        torch.clamp(init_logits - 1.5, min=-3.0),
                        torch.clamp(init_logits + 1.5, max=3.0),
                    )
                    if active_local_param is not None:
                        active_local_param.clamp_(
                            torch.clamp(init_active_local - 1.2, min=-2.0),
                            torch.clamp(init_active_local + 1.2, max=2.0),
                        )

                # Best-measured backtracking (H3): snapshot with the REAL eval
                if it % eval_every == 0 or it == max_iters - 1:
                    mae_now = _snapshot(verts_t, it)
                    # v21: require >=16 iters before early exit so the
                    # smoothness regularization always has time to work.
                    if best_mae < 0.35 and it >= 16:
                        break

            # final snapshot after the last step (off-by-one fix: v15 returned
            # pre-step verts with post-step params)
            with torch.no_grad():
                verts_final = _forward_mesh()
                _snapshot(verts_final, "final")

            if best_state:
                best_verts = best_state["verts"]
                semantic = dict(semantic)
                semantic.update(best_state["semantic"])
                local_deltas = dict(local_deltas)
                local_deltas.update(best_state["local"])
            else:
                best_verts = verts_final.detach().cpu().numpy().astype(np.float32)
            tuning_diagnostics = {
                "iter0_mae_cm": None,
                "best_mae_cm": round(best_mae, 3) if best_mae < float("inf") else None,
                "best_iter": best_state.get("iter"),
                "n_active_local": len(active_local_idx),
                "mesh_scale": round(mesh_scale, 4),
                "height_target_clamped_cm": height_target_clamped_cm,
            }
            return {
                "vertices": best_verts,
                "faces": np.asarray(model.faces, dtype=np.int32),
                "semantic_params": semantic,
                "local_blendshapes": local_deltas,
                "tuning_backend": "anny-autograd-adam",
                "seed": seed,
                "tuning_diagnostics": tuning_diagnostics,
            }
        except ImportError:
            pass

    # Smooth region-weighted radial blendshape optimization (deterministic fallback)
    rng = np.random.default_rng(seed)
    verts = anny_vertices.astype(np.float64).copy()
    y_min = float(verts[:, 1].min())
    y_span = max(0.5, float(verts[:, 1].max()) - y_min)

    if targets.get("height_cm"):
        target_h = float(targets["height_cm"]) / 100.0
        scale_y = target_h / y_span
        verts[:, 1] = y_min + (verts[:, 1] - y_min) * scale_y
        y_span = target_h
        semantic["height"] = round(float(np.clip((target_h - 1.45) / 0.60, 0.0, 1.0)), 4)

    sigma = 0.065 * y_span

    # Apply small seeded initial perturbation on non-canonical seeds to test convergence robustness
    if init_jitter_scale > 0.0:
        for ratio in LANDMARK_HEIGHT_RATIOS.values():
            jitter_factor = float(np.clip(1.0 + rng.normal(0.0, init_jitter_scale), 0.94, 1.06))
            y_center = y_min + ratio * y_span
            w = np.exp(-0.5 * ((verts[:, 1] - y_center) / sigma) ** 2)
            band_scale = 1.0 + w * (jitter_factor - 1.0)
            verts[:, 0] *= band_scale
            verts[:, 2] *= band_scale

    landmark_items = list(LANDMARK_HEIGHT_RATIOS.items())
    step_gain = 0.55 if init_jitter_scale == 0.0 else float(np.clip(0.55 + rng.uniform(-0.08, 0.08), 0.42, 0.65))

    for _ in range(max_iters):
        cur = extract_iso8559_measurements(verts.astype(np.float32), anny_faces, prefer_clad_body=False)
        meas = cur["measurements"]
        max_err = 0.0
        iter_order = list(landmark_items)
        if init_jitter_scale > 0.0:
            perm = rng.permutation(len(iter_order))
            iter_order = [iter_order[int(i)] for i in perm]

        for key, ratio in iter_order:
            if key not in targets or targets[key] is None:
                continue
            err_cm = float(targets[key]) - float(meas[key])
            max_err = max(max_err, abs(err_cm))
            if abs(err_cm) < 0.08:
                continue
            ratio_step = np.clip(1.0 + step_gain * (err_cm / max(meas[key], 30.0)), 0.94, 1.06)
            y_center = y_min + ratio * y_span
            w = np.exp(-0.5 * ((verts[:, 1] - y_center) / sigma) ** 2)
            band_scale = 1.0 + w * (ratio_step - 1.0)
            verts[:, 0] *= band_scale
            verts[:, 2] *= band_scale
            delta_key = f"{key.replace('_cm', '')}_circumference"
            local_deltas[delta_key] = round(float(local_deltas.get(delta_key, 0.0)) + float(ratio_step - 1.0), 4)
        if max_err < 0.15:
            break

    # Update semantic weight proxy smoothly based on average relative girth adjustment
    girth_deltas = [
        float(local_deltas.get(f"{k.replace('_cm', '')}_circumference", 0.0))
        for k in LANDMARK_HEIGHT_RATIOS
        if k in targets and targets[k] is not None
    ]
    if girth_deltas:
        base_weight = float(semantic.get("weight", 0.5))
        semantic["weight"] = round(float(np.clip(base_weight + float(np.mean(girth_deltas)), 0.05, 0.95)), 4)

    return {
        "vertices": verts.astype(np.float32),
        "faces": anny_faces,
        "semantic_params": semantic,
        "local_blendshapes": local_deltas,
        "tuning_backend": "local-blendshape-coord-opt",
        "seed": seed,
    }


def tune_anny_multi_seed(
    anny_vertices: np.ndarray,
    anny_faces: np.ndarray,
    anny_params: Dict[str, Any],
    targets: Dict[str, float],
    seeds: Optional[Sequence[int]] = None,
    max_iters: int = 40,
    synthetic: bool = False,
) -> Dict[str, Any]:
    """Run Anny measurement tuning across >= 3 seeds and return best + robustness stats."""
    seed_list = _resolve_tuning_seeds(seeds)
    candidates: List[Dict[str, Any]] = []
    per_seed_records: List[Dict[str, Any]] = []

    for idx, seed in enumerate(seed_list):
        jitter = 0.0 if idx == 0 else 0.025
        tuned = tune_anny_to_measurements(
            anny_vertices=anny_vertices,
            anny_faces=anny_faces,
            anny_params=anny_params,
            targets=targets,
            max_iters=max_iters,
            synthetic=synthetic,
            seed=seed,
            init_jitter_scale=jitter,
        )
        after = extract_iso8559_measurements(
            tuned["vertices"], tuned["faces"], prefer_clad_body=not synthetic
        )
        after_eval = compute_mae_table(after["measurements"], targets)
        mae_cm = float(after_eval["mae_cm"])
        passed = bool(after_eval["passes_hard_gate_lt_2cm"])
        # v15: per-seed human-plausibility gate — a contorted body can never
        # win the selection, even if its measured MAE looks small (measuring
        # a collapsed mesh is meaningless — see the 0.50m-floor-clamp incident
        # of 2026-11-29). Applied on the autograd backend; the local fallback
        # deformation is inherently sane, and the gate must never mask
        # results when torch is unavailable.
        plausible = True
        tuned_stats = None
        if tuned.get("tuning_backend") == "anny-autograd-adam":
            try:
                import torch as _torch

                tuned_stats = _mesh_plausibility(
                    _torch.from_numpy(np.asarray(tuned["vertices"], dtype=np.float32))
                )
                plausible = bool(tuned_stats["plausible"])
            except Exception:
                tuned_stats = None
                plausible = True
        candidates.append({
            "seed": seed,
            "tuned": tuned,
            "after": after,
            "after_eval": after_eval,
            "mae_cm": mae_cm,
            "plausible": plausible,
        })
        per_seed_records.append({
            "seed": seed,
            "mae_cm": round(mae_cm, 3),
            "passes_hard_gate_lt_2cm": passed,
            "plausible": plausible,
            "mesh_stats": tuned_stats,
            "verdict": "PASS" if passed else "FAIL",
            "measurements_after": after["measurements"],
            "tuning_backend": tuned["tuning_backend"],
        })

    # Select lowest MAE deterministically (tie-break by seed list order).
    # v15: implausible seeds are disqualified first; if every seed produced a
    # contorted body, fall back to the raw best (verdict will FAIL honestly).
    eligible = [c for c in candidates if c["plausible"]] or candidates
    best = min(eligible, key=lambda c: c["mae_cm"])
    maes = [c["mae_cm"] for c in candidates]
    all_passed = all(c["after_eval"]["passes_hard_gate_lt_2cm"] for c in candidates)

    multi_seed_summary = {
        "seeds": seed_list,
        "num_seeds": len(seed_list),
        "best_seed": int(best["seed"]),
        "best_mae_cm": round(float(best["mae_cm"]), 3),
        "mean_mae_cm": round(float(np.mean(maes)), 3),
        "std_mae_cm": round(float(np.std(maes)), 3),
        "max_mae_cm": round(float(np.max(maes)), 3),
        "all_seeds_passed": bool(all_passed),
        "per_seed": per_seed_records,
    }
    return {
        "best_tuned": best["tuned"],
        "best_after": best["after"],
        "best_eval": best["after_eval"],
        "multi_seed": multi_seed_summary,
    }


def render_mae_table_image(
    subject_id: str,
    before_after_table: Sequence[Dict[str, Any]],
    mae_before_cm: float,
    mae_after_cm: float,
    verdict: str,
    multi_seed: Dict[str, Any],
    out_path: Path,
    threshold_cm: float = M1B_HARD_GATE_MAE_CM,
    dpi: int = 140,
) -> Path:
    """Render a deterministic matplotlib before/after circumference MAE table PNG."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    is_pass = verdict == "PASS"
    go_no_go = "GO" if is_pass else "NO-GO"
    badge_bg = "#14532D" if is_pass else "#7F1D1D"
    badge_fg = "#86EFAC" if is_pass else "#FCA5A5"
    badge_border = "#22C55E" if is_pass else "#EF4444"

    fig = plt.figure(figsize=(9.2, 4.6), dpi=dpi, facecolor="#111318")
    ax = fig.add_axes([0.03, 0.04, 0.94, 0.92], facecolor="#111318")
    ax.set_axis_off()

    # Title & Hard-Gate Badge
    ax.text(
        0.01,
        0.94,
        f"M1b Circumference Accuracy Table — {subject_id}",
        color="#F8FAFC",
        fontsize=13,
        fontweight="bold",
        va="top",
        ha="left",
        transform=ax.transAxes,
    )
    ax.text(
        0.99,
        0.94,
        f" HARD GATE: {verdict} ({go_no_go}) ",
        color=badge_fg,
        fontsize=10.5,
        fontweight="bold",
        va="top",
        ha="right",
        transform=ax.transAxes,
        bbox={
            "boxstyle": "round,pad=0.35",
            "facecolor": badge_bg,
            "edgecolor": badge_border,
            "linewidth": 1.4,
        },
    )

    mae_delta = round(mae_before_cm - mae_after_cm, 2)
    ax.text(
        0.01,
        0.83,
        (
            f"MAE Before: {mae_before_cm:.2f} cm   →   MAE After: {mae_after_cm:.2f} cm   "
            f"(Δ {mae_delta:+.2f} cm improved | Hard Gate Threshold < {threshold_cm:.1f} cm)"
        ),
        color="#CBD5E1",
        fontsize=9.5,
        va="top",
        ha="left",
        transform=ax.transAxes,
    )

    col_labels = [
        "Metric",
        "Tape (cm)",
        "Before (cm)",
        "Before Err",
        "After (cm)",
        "After Err",
        "Improved",
    ]
    cell_text: List[List[str]] = []
    for row in before_after_table:
        cell_text.append([
            str(row.get("label") or row["metric"].replace("_cm", "").title()),
            f"{float(row['tape_cm']):.1f}",
            f"{float(row['before_cm']):.1f}",
            f"{float(row['before_error_cm']):+.2f}",
            f"{float(row['after_cm']):.1f}",
            f"{float(row['after_error_cm']):+.2f}",
            f"{float(row['improvement_cm']):+.2f}",
        ])
    cell_text.append([
        "OVERALL MAE",
        "—",
        "—",
        f"{mae_before_cm:.2f} cm",
        "—",
        f"{mae_after_cm:.2f} cm",
        f"{mae_delta:+.2f} cm",
    ])

    table = ax.table(
        cellText=cell_text,
        colLabels=col_labels,
        cellLoc="center",
        colLoc="center",
        bbox=[0.01, 0.22, 0.98, 0.54],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9.5)

    n_data_rows = len(cell_text)
    for (r, c), cell in table.get_celld().items():
        cell.set_edgecolor("#334155")
        cell.set_linewidth(0.8)
        if r == 0:
            cell.set_facecolor("#1E293B")
            cell.set_text_props(color="#F8FAFC", fontweight="bold")
        elif r == n_data_rows:
            # Summary MAE row
            cell.set_facecolor("#172554" if is_pass else "#450A0A")
            text_color = badge_fg if c == 5 else "#F8FAFC"
            cell.set_text_props(color=text_color, fontweight="bold")
        else:
            row_bg = "#0F172A" if r % 2 == 1 else "#161E2E"
            cell.set_facecolor(row_bg)
            if c == 0:
                cell.set_text_props(color="#E2E8F0", fontweight="bold")
            elif c == 5:
                abs_err = float(before_after_table[r - 1]["after_abs_error_cm"])
                cell.set_text_props(
                    color="#86EFAC" if abs_err < threshold_cm else "#FCA5A5",
                    fontweight="bold",
                )
            elif c == 6:
                imp = float(before_after_table[r - 1]["improvement_cm"])
                cell.set_text_props(color="#38BDF8" if imp >= 0 else "#FBBF24", fontweight="bold")
            else:
                cell.set_text_props(color="#CBD5E1")

    seeds_str = ", ".join(str(s) for s in multi_seed.get("seeds", []))
    all_ok_str = "YES" if multi_seed.get("all_seeds_passed") else "NO"
    footer_line_1 = (
        f"Multi-Seed Robustness ({multi_seed.get('num_seeds', 0)} seeds: {seeds_str})  |  "
        f"Best: {float(multi_seed.get('best_mae_cm', mae_after_cm)):.2f} cm (seed {multi_seed.get('best_seed')})  |  "
        f"Mean ± SD: {float(multi_seed.get('mean_mae_cm', mae_after_cm)):.2f} ± "
        f"{float(multi_seed.get('std_mae_cm', 0.0)):.2f} cm  |  "
        f"Max: {float(multi_seed.get('max_mae_cm', mae_after_cm)):.2f} cm  |  "
        f"All < {threshold_cm:.1f} cm: {all_ok_str}"
    )
    ax.text(
        0.01,
        0.12,
        footer_line_1,
        color="#94A3B8",
        fontsize=8.2,
        va="center",
        ha="left",
        transform=ax.transAxes,
    )

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        out_path,
        dpi=dpi,
        facecolor=fig.get_facecolor(),
        metadata={"Software": "ai-wardrobe-spike-deterministic"},
    )
    plt.close(fig)
    return out_path


def run_measurements_and_tuning(
    anny_dir: Path,
    subject_id: str,
    targets: Optional[Dict[str, float]] = None,
    synthetic: bool = False,
    force: bool = False,
    seeds: Optional[Sequence[int]] = None,
) -> Dict[str, Any]:
    """Run M0c extraction and (when targets provided) M1b multi-seed measurement tuning."""
    set_deterministic(42)
    anny_npz = anny_dir / "anny_mesh.npz"
    anny_params_path = anny_dir / "anny_params.json"
    if not anny_npz.exists():
        raise FileNotFoundError(f"M0b mesh not found: {anny_npz}. Run spike/m0_mhr_to_anny.py first.")

    ckpt = CheckpointManager(anny_dir / "checkpoints")
    m0c_img = DEFAULT_EXPORTS_DIR / f"m0c_measurements_{subject_id}.png"
    m1b_img = DEFAULT_EXPORTS_DIR / f"m1b_tuning_overlay_{subject_id}.png"
    m1b_table_img = DEFAULT_EXPORTS_DIR / f"m1b_mae_table_{subject_id}.png"
    tuned_glb = anny_dir / "anny_tuned.glb"
    tuned_npz = anny_dir / "anny_tuned.npz"
    tuned_params_path = anny_dir / "anny_tuned_params.json"
    report_path = DEFAULT_EXPORTS_DIR / f"m1b_accuracy_{subject_id}.json"

    has_targets = bool(targets and any(v is not None for v in targets.values()))
    resolved_seeds = _resolve_tuning_seeds(seeds) if has_targets else []
    input_sig = hash_inputs({
        "subject_id": subject_id,
        "algo_version": "m0c_v17",
        # Content hash: Anny mesh is overwritten in place upstream
        "anny_npz": sha256_file(anny_npz),
        "targets": targets,
        "seeds": resolved_seeds,
        "synthetic": synthetic,
    })
    required = [m0c_img] + (
        [m1b_img, m1b_table_img, tuned_glb, tuned_npz, tuned_params_path, report_path]
        if has_targets
        else []
    )
    if not force and ckpt.is_done("m0c_m1b_measurements", input_sig, required):
        print(f"[m0c/m1b:{subject_id}] Checkpoint hit — skipping.")
        return ckpt.load("m0c_m1b_measurements") or {}

    mesh_data = np.load(anny_npz)
    verts = np.asarray(mesh_data["vertices"], dtype=np.float32)
    faces = np.asarray(mesh_data["faces"], dtype=np.int32)
    # v16 (Neon H0): legacy anny_mesh.npz files (pre-m0b_v16) are UPSIDE-DOWN —
    # right them so direct CLI runs on cached meshes also evaluate + tune upright.
    verts, _legacy_flipped = ensure_upright_y_up(verts)
    anny_params = json.loads(anny_params_path.read_text()) if anny_params_path.exists() else {}

    with StageTimer(f"m0c_m1b:{subject_id}") as timer:
        before = extract_iso8559_measurements(verts, faces, prefer_clad_body=not synthetic)
        render_mesh_panels(
            [
                {
                    "title": f"Untuned Anny ({before['backend']})",
                    "meshes": [{"vertices": verts, "faces": faces, "color": "#CBD5E1", "alpha": 0.9}],
                    "rings": before["rings"],
                    "azim": -90.0,
                },
                {
                    "title": "Side / 3-Quarter Bands",
                    "meshes": [{"vertices": verts, "faces": faces, "color": "#CBD5E1", "alpha": 0.9}],
                    "rings": before["rings"],
                    "azim": -35.0,
                },
            ],
            m0c_img,
            suptitle=f"M0c — ISO 8559-1 Circumference Bands ({subject_id})",
        )

        update_exports_manifest(
            gate_id="M0c",
            status="synthetic_ok" if synthetic else "pass",
            summary=(
                f"{subject_id} untuned: chest={before['measurements']['chest_cm']}cm, "
                f"waist={before['measurements']['waist_cm']}cm, hips={before['measurements']['hips_cm']}cm"
            ),
            artifacts={"preview_image": str(m0c_img)},
            metrics={"measurements": before["measurements"], "backend": before["backend"]},
        )

        m1b_payload: Optional[Dict[str, Any]] = None
        if has_targets and targets is not None:
            before_eval = compute_mae_table(before["measurements"], targets)
            ms_result = tune_anny_multi_seed(
                anny_vertices=verts,
                anny_faces=faces,
                anny_params=anny_params,
                targets=targets,
                seeds=resolved_seeds,
                synthetic=synthetic,
            )
            tuned = ms_result["best_tuned"]
            after = ms_result["best_after"]
            after_eval = ms_result["best_eval"]
            multi_seed = ms_result["multi_seed"]

            before_after_table = build_before_after_table(before_eval, after_eval)
            mae_before = float(before_eval["mae_cm"])
            mae_after = float(after_eval["mae_cm"])
            mae_reduction = round(mae_before - mae_after, 3)
            passed = bool(after_eval["passes_hard_gate_lt_2cm"])
            verdict = "PASS" if passed else "FAIL"
            go_no_go = "GO" if passed else "NO-GO"

            np.savez_compressed(
                tuned_npz,
                vertices=tuned["vertices"],
                faces=tuned["faces"],
                best_seed=np.array(int(multi_seed["best_seed"]), dtype=np.int32),
                mae_after_cm=np.array(mae_after, dtype=np.float32),
            )
            export_glb(
                [("anny_tuned_body", tuned["vertices"], tuned["faces"], (208, 182, 160, 255))],
                tuned_glb,
            )
            atomic_write_json(
                tuned_params_path,
                {
                    "subject_id": subject_id,
                    "semantic_params": tuned["semantic_params"],
                    "local_blendshapes": tuned["local_blendshapes"],
                    "measurements_before": before["measurements"],
                    "measurements_after": after["measurements"],
                    "targets": targets,
                    "tuning_backend": tuned["tuning_backend"],
                    "best_seed": multi_seed["best_seed"],
                    "multi_seed": multi_seed,
                    "verdict": verdict,
                    "go_no_go": go_no_go,
                },
            )

            # 3-panel visual confirmation: Before | After | Direct Overlay
            before_overlay_rings = [
                {
                    "name": f"before_{r['name']}",
                    "points": r["points"],
                    "color": "#94A3B8",
                    "label": f"Before {r['label']}",
                }
                for r in before["rings"]
            ]
            render_mesh_panels(
                [
                    {
                        "title": f"Before Tuning (MAE {mae_before:.2f} cm)",
                        "meshes": [{"vertices": verts, "faces": faces, "color": "#94A3B8", "alpha": 0.85}],
                        "rings": before["rings"],
                        "azim": -90.0,
                    },
                    {
                        "title": f"After Tuning (MAE {mae_after:.2f} cm · {verdict})",
                        "meshes": [
                            {"vertices": tuned["vertices"], "faces": tuned["faces"], "color": "#86EFAC", "alpha": 0.9}
                        ],
                        "rings": after["rings"],
                        "azim": -90.0,
                    },
                    {
                        "title": "Before/After Overlay (3/4 View)",
                        "meshes": [
                            {"vertices": verts, "faces": faces, "color": "#94A3B8", "alpha": 0.32},
                            {"vertices": tuned["vertices"], "faces": tuned["faces"], "color": "#86EFAC", "alpha": 0.72},
                        ],
                        "rings": before_overlay_rings + after["rings"],
                        "azim": -45.0,
                    },
                ],
                m1b_img,
                suptitle=(
                    f"M1b — Measurement Tuning Overlay ({subject_id}) | "
                    f"Gate < {M1B_HARD_GATE_MAE_CM:.1f} cm: {verdict} ({go_no_go})"
                ),
            )

            render_mae_table_image(
                subject_id=subject_id,
                before_after_table=before_after_table,
                mae_before_cm=mae_before,
                mae_after_cm=mae_after,
                verdict=verdict,
                multi_seed=multi_seed,
                out_path=m1b_table_img,
                threshold_cm=M1B_HARD_GATE_MAE_CM,
            )

            m1b_payload = {
                "subject_id": subject_id,
                "hard_gate_threshold_cm": M1B_HARD_GATE_MAE_CM,
                "verdict": verdict,
                "hard_gate_verdict": verdict,
                "go_no_go": go_no_go,
                "passed": passed,
                "mae_before_cm": mae_before,
                "mae_after_cm": mae_after,
                "mae_reduction_cm": mae_reduction,
                "before_tuning": before_eval,
                "after_tuning": after_eval,
                "before_after_table": before_after_table,
                "multi_seed": multi_seed,
                "tuning_backend": tuned["tuning_backend"],
                "synthetic": synthetic,
            }
            atomic_write_json(report_path, m1b_payload)

            gate_status = (
                "synthetic_ok"
                if (synthetic and passed)
                else ("pass" if passed else "fail")
            )
            update_exports_manifest(
                gate_id="M1b",
                status=gate_status,
                summary=(
                    f"{subject_id} MAE {mae_before:.2f}cm -> {mae_after:.2f}cm "
                    f"[{verdict}/{go_no_go}] ({multi_seed['num_seeds']} seeds, "
                    f"threshold < {M1B_HARD_GATE_MAE_CM:.1f}cm)"
                ),
                artifacts={
                    "preview_image": str(m1b_img),
                    "mae_table_image": str(m1b_table_img),
                    "accuracy_report": str(report_path),
                    "tuned_glb": str(tuned_glb),
                    "tuned_npz": str(tuned_npz),
                },
                metrics={
                    "mae_before_cm": mae_before,
                    "mae_after_cm": mae_after,
                    "mae_reduction_cm": mae_reduction,
                    "passed_hard_gate": passed,
                    "verdict": verdict,
                    "go_no_go": go_no_go,
                    "multi_seed": multi_seed,
                    "before_after_table": before_after_table,
                    "rows_after": after_eval["rows"],
                },
            )

    outputs = {
        "m0c_preview_png": str(m0c_img),
        "m1b_preview_png": str(m1b_img) if has_targets else None,
        "m1b_mae_table_png": str(m1b_table_img) if has_targets else None,
        "tuned_glb": str(tuned_glb) if has_targets else None,
        "tuned_npz": str(tuned_npz) if has_targets else None,
        "tuned_params_json": str(tuned_params_path) if has_targets else None,
        "accuracy_report_json": str(report_path) if has_targets else None,
    }
    metrics = {
        **timer.to_dict(),
        "untuned_measurements": before["measurements"],
        "refinement": before.get("refinement"),
        "m1b": m1b_payload,
    }
    ckpt.save("m0c_m1b_measurements", input_sig, outputs, metrics)
    return {"outputs": outputs, "metrics": metrics}


def _parse_seeds_arg(raw: Optional[str]) -> Optional[List[int]]:
    if not raw:
        return None
    seeds = [int(tok.strip()) for tok in raw.split(",") if tok.strip()]
    return seeds or None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Gate M0c & M1b: clad-body ISO 8559-1 extraction + tuning")
    parser.add_argument("--anny-dir", type=Path, required=True, help="Directory containing anny_mesh.npz")
    parser.add_argument("--subject-id", type=str, default="public_test")
    parser.add_argument("--target-chest", type=float, default=None, help="Tape chest circumference (cm)")
    parser.add_argument("--target-waist", type=float, default=None, help="Tape waist circumference (cm)")
    parser.add_argument("--target-hips", type=float, default=None, help="Tape hips circumference (cm)")
    parser.add_argument("--target-height", type=float, default=None, help="Tape height (cm)")
    parser.add_argument(
        "--seeds",
        type=str,
        default=None,
        help="Comma-separated RNG seeds for multi-seed tuning (default: 42,137,2026; min 3)",
    )
    parser.add_argument("--cache-dir", type=str, default=None)
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ensure_drive_cache(args.cache_dir)
    targets = {
        "chest_cm": args.target_chest,
        "waist_cm": args.target_waist,
        "hips_cm": args.target_hips,
        "height_cm": args.target_height,
    }
    res = run_measurements_and_tuning(
        anny_dir=args.anny_dir,
        subject_id=args.subject_id,
        targets={k: v for k, v in targets.items() if v is not None} or None,
        synthetic=args.synthetic,
        force=args.force,
        seeds=_parse_seeds_arg(args.seeds),
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
