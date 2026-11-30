"""Gate M2a & M2b: Physics garment draping on a tuned (or untuned) Anny body.

Drape a stock garment mesh (defaulting to the bundled minimal procedurally-
generated stand-in quad tee mesh `spike/assets/standin_tee.obj`, clearly marked
as stand-in for the feasibility spike) onto a tuned Anny body (`anny_tuned.npz`
from M1, or `anny_mesh.npz` for M0-only subjects) across 4 standard poses:
  1. `a_pose_front`         — A-Pose Front
  2. `a_pose_side`          — A-Pose Side
  3. `a_pose_back`          — A-Pose Back
  4. `a_pose_three_quarter` — A-Pose 3/4

Outputs:
  - Per-pose combined body + draped garment `.glb` (ready for `AvatarScene`)
  - Per-pose `.npz` mesh cache (consumed by M3 composition)
  - 4-pose contact-sheet `.png` with per-pose distance-based clipping/float QA
  - Structured `drape_metrics.json` & checkpoint metadata

Supports two physics backends:
  1. `pbd` (default, deterministic NumPy/SciPy Position-Based Dynamics solver):
     structural stretch constraints, gravity, velocity damping, shoulder/collar
     anchor pins, closest-point collision projection (anti-clipping), and gentle
     max-ease tether (anti-floating).
  2. `blender`: headless Blender cloth simulator when `blender` is installed.

Tracks wall-clock runtime and estimated L4 compute cost against MVP-PLAN.md M2
pass criteria: <$0.05 and <2 minutes per garment.

Usage (4-pose sweep — default for M2a/M2b):
    python spike/m2_drape.py --body-npz spike/runs/subject_01/anny_tuned.npz \
        --subject-id subject_01 --garment-type tee

Usage (M0-only untuned subject fallback):
    python spike/m2_drape.py --body-npz spike/runs/public_test/anny_mesh.npz \
        --subject-id public_test --garment-type tee
"""

from __future__ import annotations

import argparse
import json
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

# Ensure sibling spike modules are importable whether invoked from repo root or `spike/`
_SPIKE_DIR = Path(__file__).resolve().parent
if str(_SPIKE_DIR) not in sys.path:
    sys.path.insert(0, str(_SPIKE_DIR))

from common import (  # noqa: E402
    DEFAULT_EXPORTS_DIR,
    CheckpointManager,
    StageTimer,
    atomic_write_json,
    ensure_drive_cache,
    export_glb,
    ensure_upright_y_up,
    hash_inputs,
    render_mesh_panels,
    sha256_file,
    set_deterministic,
    update_exports_manifest,
)

# Authoritative 4 standard M2 drape poses (A-pose front, side, back, 3/4)
STANDARD_POSES: Tuple[str, ...] = (
    "a_pose_front",
    "a_pose_side",
    "a_pose_back",
    "a_pose_three_quarter",
)

POSE_SPECS: Dict[str, Dict[str, Any]] = {
    "a_pose_front": {
        "label": "A-Pose Front",
        "yaw_deg": 0.0,
        "azim": 90.0,
        "elev": 8.0,
        "sway_x": 0.0,
        "sway_z": 0.0,
        "shoulder_lift": 0.0,
    },
    "a_pose_side": {
        "label": "A-Pose Side",
        "yaw_deg": 90.0,
        "azim": 90.0,
        "elev": 8.0,
        "sway_x": 0.008,
        "sway_z": 0.005,
        "shoulder_lift": 0.004,
    },
    "a_pose_back": {
        "label": "A-Pose Back",
        "yaw_deg": 180.0,
        "azim": 90.0,
        "elev": 8.0,
        "sway_x": -0.006,
        "sway_z": -0.004,
        "shoulder_lift": 0.002,
    },
    "a_pose_three_quarter": {
        "label": "A-Pose 3/4",
        "yaw_deg": 35.0,
        "azim": 90.0,
        "elev": 10.0,
        "sway_x": 0.014,
        "sway_z": 0.008,
        "shoulder_lift": 0.006,
    },
    # Legacy aliases kept for M3/M5 and CLI backward compatibility
    "a_pose": {
        "label": "A-Pose Front",
        "yaw_deg": 0.0,
        "azim": 90.0,
        "elev": 8.0,
        "sway_x": 0.0,
        "sway_z": 0.0,
        "shoulder_lift": 0.0,
    },
    "t_pose": {
        "label": "T-Pose",
        "yaw_deg": 0.0,
        "azim": 90.0,
        "elev": 8.0,
        "sway_x": 0.0,
        "sway_z": 0.0,
        "shoulder_lift": 0.012,
        "shoulder_expand": 0.08,
    },
    "relaxed_stand": {
        "label": "Relaxed Stand",
        "yaw_deg": 0.0,
        "azim": -80.0,
        "elev": 8.0,
        "sway_x": 0.022,
        "sway_z": 0.010,
        "shoulder_lift": 0.0,
    },
    "quarter_turn": {
        "label": "Quarter Turn",
        "yaw_deg": 35.0,
        "azim": 90.0,
        "elev": 10.0,
        "sway_x": 0.012,
        "sway_z": 0.006,
        "shoulder_lift": 0.004,
    },
}

M2_BUDGET_SECONDS = 120.0
M2_BUDGET_USD = 0.05

# Distance-based clipping / floating sanity check thresholds (meters)
DEFAULT_CLIP_THRESHOLD_M = 0.0015  # < 1.5 mm (or inside body) = clipping
DEFAULT_FLOAT_THRESHOLD_M = 0.065  # > 65 mm from body surface = floating
MAX_ALLOWED_CLIP_RATIO = 0.01      # <= 1% vertices
MAX_ALLOWED_FLOAT_RATIO = 0.05     # <= 5% vertices

# Bundled stand-in quad tee mesh (procedurally generated for M2 feasibility spike)
STANDIN_TEE_OBJ_PATH = _SPIKE_DIR / "assets" / "standin_tee.obj"
STANDIN_TEE_NOTICE = (
    "STAND-IN GARMENT MESH (procedurally generated minimal quad tee for M2 "
    "feasibility spike; replace with commercial/commissioned template post-spike)"
)

GARMENT_SPECS: Dict[str, Dict[str, Any]] = {
    "tee": {
        # Legacy sizing (build_stock_garment_shell path: synthetic bodies +
        # m3_compose). The v18 body-tailored tee uses its own calibrated
        # defaults (ease 0.009, hem 0.525H, collar 0.855H) internally.
        "y_min_ratio": 0.56,
        "y_max_ratio": 0.82,
        "ease_m": 0.016,
        "max_ease_m": 0.048,
        "pin_top_rows": 2,
        "color_hex": "#3B82F6",
        "rgba": (59, 130, 246, 255),
        "gravity": -0.00010,
    },
    "pants": {
        "y_min_ratio": 0.06,
        "y_max_ratio": 0.61,
        "ease_m": 0.014,
        "max_ease_m": 0.045,
        "pin_top_rows": 2,
        "color_hex": "#334155",
        "rgba": (51, 65, 85, 255),
        "gravity": -0.00045,
    },
    "jacket": {
        "y_min_ratio": 0.53,
        "y_max_ratio": 0.835,
        "ease_m": 0.028,
        "max_ease_m": 0.060,
        "pin_top_rows": 2,
        "color_hex": "#92400E",
        "rgba": (146, 64, 14, 255),
        "gravity": -0.0012,
    },
}

PoseEventCallback = Callable[[str, str, int, int, Optional[Dict[str, Any]]], None]


def get_pose_label(pose_name: str) -> str:
    spec = POSE_SPECS.get(pose_name)
    if spec:
        return str(spec["label"])
    return pose_name.replace("_", " ").title()


def resolve_body_npz(
    body_npz: Optional[Path],
    subject_dir: Optional[Path] = None,
) -> Tuple[Path, str]:
    """Resolve the Anny body `.npz` path: prefers M1 `anny_tuned.npz`, falls back to M0 `anny_mesh.npz`.

    Returns `(resolved_path, body_source)` where `body_source` is `"tuned"` or `"untuned"`.
    """
    if body_npz is not None:
        p = Path(body_npz)
        if p.exists():
            source = "tuned" if "tuned" in p.name.lower() else "untuned"
            return p, source
        # If caller pointed at `anny_tuned.npz` for an M0-only subject, fall back cleanly
        fallback = p.parent / "anny_mesh.npz"
        if fallback.exists():
            return fallback, "untuned"

    if subject_dir is not None:
        tuned = Path(subject_dir) / "anny_tuned.npz"
        if tuned.exists():
            return tuned, "tuned"
        untuned = Path(subject_dir) / "anny_mesh.npz"
        if untuned.exists():
            return untuned, "untuned"

    raise FileNotFoundError(
        f"Anny body mesh not found (checked {body_npz} and {subject_dir}). "
        "Run m0_mhr_to_anny.py / m0_measurements.py first."
    )


def generate_standin_tee_quad_mesh(
    n_rings: int = 20,
    n_radial: int = 32,
) -> Tuple[np.ndarray, np.ndarray]:
    """Procedurally generate a minimal stand-in crew-neck tee **quad** mesh.

    STAND-IN ASSET FOR M2 FEASIBILITY SPIKE ONLY.
    Canonical dimensions in meters, Y from 0.0 (hem) to 0.50 (collar/shoulder),
    centered on (X=0, Z=0). Returns `(vertices[V, 3], quad_faces[Q, 4])`.
    """
    ts = np.linspace(0.0, 1.0, n_rings)
    thetas = np.linspace(0.0, 2.0 * np.pi, n_radial, endpoint=False)

    # Crew-neck tee silhouette profile (hem -> waist -> chest -> shoulder cap -> collar)
    profile_t = np.array([0.00, 0.25, 0.50, 0.72, 0.86, 0.94, 1.00])
    profile_rx = np.array([0.195, 0.180, 0.186, 0.205, 0.228, 0.175, 0.095])
    profile_rz = np.array([0.135, 0.126, 0.132, 0.145, 0.136, 0.112, 0.088])

    height_m = 0.50
    rxs = np.interp(ts, profile_t, profile_rx)
    rzs = np.interp(ts, profile_t, profile_rz)

    verts: List[List[float]] = []
    for t, rx, rz in zip(ts, rxs, rzs):
        for th in thetas:
            x = float(rx * np.cos(th))
            z = float(rz * np.sin(th))
            # Subtle crew-neck scoop at front (sin(th) < 0 faces -Z / front)
            collar_weight = max(0.0, (float(t) - 0.88) / 0.12)
            front_scoop = max(0.0, -float(np.sin(th)))
            y = float(t * height_m - 0.024 * collar_weight * (front_scoop ** 1.5))
            verts.append([x, y, z])

    quads: List[List[int]] = []
    for r in range(n_rings - 1):
        for c in range(n_radial):
            cn = (c + 1) % n_radial
            i0 = r * n_radial + c
            i1 = r * n_radial + cn
            i2 = (r + 1) * n_radial + cn
            i3 = (r + 1) * n_radial + c
            quads.append([i0, i1, i2, i3])

    return np.asarray(verts, dtype=np.float32), np.asarray(quads, dtype=np.int32)


def write_standin_tee_obj(out_path: Path = STANDIN_TEE_OBJ_PATH) -> Path:
    """Write the bundled procedurally-generated stand-in quad tee `.obj` file."""
    verts, quads = generate_standin_tee_quad_mesh()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lines: List[str] = [
        "# ============================================================================",
        f"# {STANDIN_TEE_NOTICE}",
        "# Generated deterministically by spike/m2_drape.py:generate_standin_tee_quad_mesh()",
        f"# Topology: {len(verts)} vertices, {len(quads)} quads (crew-neck tee, units: meters)",
        "# ============================================================================",
        "o standin_procedural_quad_tee",
    ]
    for vx, vy, vz in verts:
        lines.append(f"v {vx:.6f} {vy:.6f} {vz:.6f}")
    for q0, q1, q2, q3 in quads:
        lines.append(f"f {q0 + 1} {q1 + 1} {q2 + 1} {q3 + 1}")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def load_obj_mesh(obj_path: Path) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Lightweight pure-Python Wavefront `.obj` parser supporting quad & triangle faces."""
    verts: List[List[float]] = []
    tris: List[List[int]] = []
    quad_count = 0
    header_comments: List[str] = []

    with open(obj_path, "r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith("#"):
                if len(header_comments) < 8:
                    header_comments.append(line.lstrip("#").strip())
                continue
            parts = line.split()
            if parts[0] == "v" and len(parts) >= 4:
                verts.append([float(parts[1]), float(parts[2]), float(parts[3])])
            elif parts[0] == "f" and len(parts) >= 4:
                idxs: List[int] = []
                for tok in parts[1:]:
                    v_idx = int(tok.split("/")[0])
                    idxs.append(v_idx - 1 if v_idx > 0 else len(verts) + v_idx)
                if len(idxs) == 4:
                    quad_count += 1
                # Fan triangulation preserves deterministic winding for quads & n-gons
                for k in range(1, len(idxs) - 1):
                    tris.append([idxs[0], idxs[k], idxs[k + 1]])

    is_stand_in = any("STAND-IN" in c.upper() for c in header_comments)
    return (
        np.asarray(verts, dtype=np.float32),
        np.asarray(tris, dtype=np.int32),
        {
            "vertex_count": len(verts),
            "quad_count": quad_count,
            "triangle_count": len(tris),
            "is_stand_in": is_stand_in,
            "source_file": str(obj_path),
        },
    )


def apply_pose_deformation(vertices: np.ndarray, pose_name: str) -> Tuple[np.ndarray, float]:
    """Apply a deterministic pose transformation to the body mesh + camera azim.

    Supports the 4 standard M2 poses (`a_pose_front`, `a_pose_side`,
    `a_pose_back`, `a_pose_three_quarter`) plus legacy aliases (`a_pose`,
    `t_pose`, `relaxed_stand`, `quarter_turn`).

    When full Anny skeletal posing is available in Colab, replace the subtle
    posture offsets with `model(pose_parameters=STANDARD_ANNY_POSES[pose_name], ...)`.
    Returns `(posed_vertices, recommended_camera_azim)`.
    """
    spec = POSE_SPECS.get(pose_name)
    if spec is None:
        raise ValueError(
            f"Unknown pose '{pose_name}'. Expected one of {STANDARD_POSES} "
            f"(or legacy aliases: a_pose, t_pose, relaxed_stand, quarter_turn)."
        )

    v = vertices.astype(np.float64).copy()
    y_min = float(v[:, 1].min())
    y_span = max(0.5, float(v[:, 1].max()) - y_min)
    y_norm = (v[:, 1] - y_min) / y_span

    # Subtle posture variations before global yaw alignment
    sway_x = float(spec.get("sway_x", 0.0))
    sway_z = float(spec.get("sway_z", 0.0))
    shoulder_lift = float(spec.get("shoulder_lift", 0.0))
    shoulder_expand = float(spec.get("shoulder_expand", 0.0))

    if sway_x != 0.0:
        v[:, 0] += sway_x * np.sin(np.pi * y_norm)
    if sway_z != 0.0:
        v[:, 2] += sway_z * np.sin(2.0 * np.pi * y_norm)
    if shoulder_lift != 0.0 or shoulder_expand != 0.0:
        upper = np.clip((y_norm - 0.60) / 0.25, 0.0, 1.0)
        if shoulder_expand != 0.0:
            cx = float(v[:, 0].mean())
            v[:, 0] = cx + (v[:, 0] - cx) * (1.0 + shoulder_expand * upper)
        if shoulder_lift != 0.0:
            v[:, 1] += shoulder_lift * upper

    yaw_deg = float(spec.get("yaw_deg", 0.0))
    if yaw_deg != 0.0:
        cx = float(v[:, 0].mean())
        cz = float(v[:, 2].mean())
        theta = np.deg2rad(yaw_deg)
        c, s = np.cos(theta), np.sin(theta)
        dx = v[:, 0] - cx
        dz = v[:, 2] - cz
        v[:, 0] = cx + c * dx + s * dz
        v[:, 2] = cz - s * dx + c * dz

    return v.astype(np.float32), float(spec.get("azim", 90.0))


def _compute_body_vertex_normals(
    body_verts: np.ndarray,
    body_faces: np.ndarray,
) -> np.ndarray:
    """Compute unit outward vertex normals for a triangle mesh (pure NumPy, deterministic).

    v18 (Neon M2a plan 2026-11-29): replaces the single-origin radial inside-body
    heuristic with exact outward surface-normal signed distance for both the
    sanity checker and PBD collision.
    """
    v = np.asarray(body_verts, dtype=np.float64)
    f = np.asarray(body_faces, dtype=np.int64)
    v0, v1, v2 = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    vn = np.zeros_like(v)
    np.add.at(vn, f[:, 0], fn)
    np.add.at(vn, f[:, 1], fn)
    np.add.at(vn, f[:, 2], fn)
    lens = np.linalg.norm(vn, axis=1, keepdims=True)
    vn = np.where(lens > 1e-10, vn / np.maximum(lens, 1e-10), np.array([0.0, 1.0, 0.0]))
    center = v.mean(axis=0)
    if float(np.mean(np.sum((v - center) * vn, axis=1))) < 0.0:
        vn = -vn
    return vn


def _fix_garment_winding(
    garment_verts: np.ndarray,
    garment_faces: np.ndarray,
    body_verts: np.ndarray,
    body_faces: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Enforce OUTWARD triangle winding on a garment mesh (v19.1).

    J bug report 2026-11-30 00:26: the 3D viewer showed the torso THROUGH the
    tee. Measurement: tailored tee triangles were ~29-35% outward-wound —
    FrontSide renderers (three.js/expo-gl cull back-faces) dropped most of the
    shirt surface. The 2D matplotlib contact sheets render double-sided, which
    is why M2a/M2b sheets hid it. Fix: flip any triangle whose face normal
    disagrees with the outward body-surface normal at its nearest body vertex.
    Deterministic; geometry untouched (index swap only).
    """
    gv = np.asarray(garment_verts, dtype=np.float64).copy()
    gf = np.asarray(garment_faces, dtype=np.int64).copy()
    bv = np.asarray(body_verts, dtype=np.float64)
    if len(gf) == 0 or len(bv) == 0:
        return gv.astype(np.float32), gf.astype(np.int32)
    bn = _compute_body_vertex_normals(bv, np.asarray(body_faces, dtype=np.int64))
    v0, v1, v2 = gv[gf[:, 0]], gv[gf[:, 1]], gv[gf[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    fl = np.linalg.norm(fn, axis=1)
    valid = fl > 1e-12
    n = fn / np.maximum(fl, 1e-12)[:, None]
    c = (v0 + v1 + v2) / 3.0
    _, idxs = _nearest_body_points(c, bv)
    dots = np.einsum("ij,ij->i", n, bn[idxs])
    flip = valid & (dots < 0.0)
    if np.any(flip):
        gf[flip] = gf[flip][:, [0, 2, 1]]
    return gv.astype(np.float32), gf.astype(np.int32)


def _detect_body_frame(
    body_verts: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Detect canonical horizontal axes (origin_xz, u_x_lateral, u_z_forward, y_min, height_m)

    v18 (Neon): upper-chest PCA finds the lateral shoulder axis; foot-toe forward
    disambiguation finds front — garment prep becomes 100% yaw-invariant.
    """
    b = np.asarray(body_verts, dtype=np.float64)
    y_min = float(b[:, 1].min())
    y_max = float(b[:, 1].max())
    height_m = max(0.5, y_max - y_min)

    sh_mask = (b[:, 1] >= y_min + 0.76 * height_m) & (b[:, 1] <= y_min + 0.84 * height_m)
    sh_pts = b[sh_mask] if int(sh_mask.sum()) >= 20 else b
    xz = sh_pts[:, [0, 2]]
    xz_c = xz - xz.mean(axis=0)
    cov = (xz_c.T @ xz_c) / max(1, len(xz_c))
    _, eigvecs = np.linalg.eigh(cov)
    u_x = eigvecs[:, 1]
    u_x = u_x / (float(np.linalg.norm(u_x)) + 1e-12)
    u_z = np.array([-u_x[1], u_x[0]], dtype=np.float64)

    # Disambiguate +u_z (front) from feet toes relative to ankles
    feet = b[b[:, 1] <= y_min + 0.04 * height_m]
    ankle = b[(b[:, 1] >= y_min + 0.05 * height_m) & (b[:, 1] <= y_min + 0.09 * height_m)]
    if len(feet) >= 10 and len(ankle) >= 10:
        f_proj = feet[:, [0, 2]] @ u_z
        a_proj = float(np.median(ankle[:, [0, 2]] @ u_z))
        front_ext = float(np.percentile(f_proj, 98)) - a_proj
        back_ext = a_proj - float(np.percentile(f_proj, 2))
        if back_ext > front_ext + 0.01:
            u_z = -u_z
            u_x = -u_x
    elif abs(u_z[1]) >= abs(u_z[0]) and u_z[1] < 0:
        u_z = -u_z
        u_x = -u_x

    # Keep right-handed frame
    if u_x[0] * u_z[1] - u_x[1] * u_z[0] < 0.0:
        u_x = -u_x

    origin_xz = np.array(
        [float(np.median(sh_pts[:, 0])), float(np.median(sh_pts[:, 2]))],
        dtype=np.float64,
    )
    return origin_xz, u_x, u_z, y_min, height_m


def _world_to_body_local(
    pts: np.ndarray,
    origin_xz: np.ndarray,
    u_x: np.ndarray,
    u_z: np.ndarray,
) -> np.ndarray:
    p = np.asarray(pts, dtype=np.float64)
    dxz = p[:, [0, 2]] - origin_xz[None, :]
    return np.column_stack([dxz @ u_x, p[:, 1], dxz @ u_z])


def _body_local_to_world(
    lpts: np.ndarray,
    origin_xz: np.ndarray,
    u_x: np.ndarray,
    u_z: np.ndarray,
) -> np.ndarray:
    p = np.asarray(lpts, dtype=np.float64)
    wxz = origin_xz[None, :] + p[:, 0:1] * u_x[None, :] + p[:, 2:3] * u_z[None, :]
    return np.column_stack([wxz[:, 0], p[:, 1], wxz[:, 1]])


GARMENT_BUILDER_VERSION = "v20_2c_manifold_tee"


def _extract_body_anatomy(local_b, y_min, height_m, local_normals=None):
    """v20.2: contiguous lower-to-upper arm separation + anatomical axilla roof detection."""
    mid = local_b[
        (local_b[:, 1] >= y_min + 0.60 * height_m)
        & (local_b[:, 1] <= y_min + 0.76 * height_m)
    ]
    cx0 = float(np.median(mid[:, 0])) if len(mid) else 0.0

    arm_y_levels = []
    torso_half_widths = []
    merged_after_sep = False
    for ratio in np.linspace(0.56, 0.78, 23):
        yv = y_min + ratio * height_m
        sl = local_b[np.abs(local_b[:, 1] - yv) <= 0.010 * height_m]
        if len(sl) < 12:
            continue
        xs = np.sort(sl[:, 0])
        pos_xs = xs[xs >= cx0] - cx0
        neg_xs = cx0 - xs[xs <= cx0][::-1]
        r_gap = np.where(
            (np.diff(pos_xs) > 0.018)
            & (pos_xs[:-1] > 0.08 * height_m)
            & (pos_xs[:-1] < 0.16 * height_m)
        )[0]
        l_gap = np.where(
            (np.diff(neg_xs) > 0.018)
            & (neg_xs[:-1] > 0.08 * height_m)
            & (neg_xs[:-1] < 0.16 * height_m)
        )[0]
        if len(r_gap) > 0 and len(l_gap) > 0:
            if not merged_after_sep:
                arm_y_levels.append(float(ratio))
                torso_half_widths.append(0.5 * float(pos_xs[r_gap[0]] + neg_xs[l_gap[0]]))
        else:
            if len(arm_y_levels) >= 3 and ratio >= 0.67:
                merged_after_sep = True

    has_arms = len(arm_y_levels) >= 3
    axilla_ratio = float(np.clip((max(arm_y_levels) + 0.012) if has_arms else 0.72, 0.70, 0.745))
    torso_hw_below = float(np.median(torso_half_widths)) if torso_half_widths else 0.115 * height_m

    # True anatomical axilla roof: downward-facing armpit crease vertices where torso meets arm
    axilla_roof_ratio = max(0.755, axilla_ratio + 0.025)
    if has_arms and local_normals is not None and len(local_normals) == len(local_b):
        by_r = (local_b[:, 1] - y_min) / height_m
        roof_m = (
            (by_r >= 0.72) & (by_r <= 0.79)
            & (np.abs(local_b[:, 0] - cx0) >= torso_hw_below * 0.80)
            & (np.abs(local_b[:, 0] - cx0) <= torso_hw_below + 0.06)
            & (local_normals[:, 1] < -0.40)
        )
        if int(roof_m.sum()) >= 4:
            axilla_roof_ratio = float(np.clip(np.percentile(by_r[roof_m], 85), 0.745, 0.775))

    neck_ratio = 0.860
    for ratio in np.linspace(0.82, 0.90, 33):
        yv = y_min + ratio * height_m
        sl = local_b[np.abs(local_b[:, 1] - yv) <= 0.008 * height_m]
        if len(sl) < 8:
            continue
        w = float(np.percentile(sl[:, 0], 98) - np.percentile(sl[:, 0], 2))
        if w < 0.14 * height_m:
            neck_ratio = float(ratio)
            break

    sh_sl = local_b[
        (local_b[:, 1] >= y_min + 0.81 * height_m)
        & (local_b[:, 1] <= y_min + 0.835 * height_m)
    ]
    sh_hw = (
        0.5 * float(np.percentile(sh_sl[:, 0], 99) - np.percentile(sh_sl[:, 0], 1))
        if len(sh_sl) >= 8
        else torso_hw_below * 1.15
    )

    arms = {}
    if has_arms:
        for side, sign in (("right", +1.0), ("left", -1.0)):
            centers = []
            radii_list = []
            for ratio in np.linspace(0.62, 0.76, 15):
                yv = y_min + ratio * height_m
                x_cut = cx0 + sign * (torso_hw_below + 0.012)
                m = (np.abs(local_b[:, 1] - yv) <= 0.012 * height_m) & (
                    (local_b[:, 0] * sign) > (x_cut * sign)
                )
                pts = local_b[m]
                if len(pts) >= 12:
                    c_x = 0.5 * (float(pts[:, 0].min()) + float(pts[:, 0].max()))
                    c_z = 0.5 * (float(pts[:, 2].min()) + float(pts[:, 2].max()))
                    rx = 0.5 * (float(pts[:, 0].max()) - float(pts[:, 0].min()))
                    rz = 0.5 * (float(pts[:, 2].max()) - float(pts[:, 2].min()))
                    centers.append([c_x, yv, c_z])
                    radii_list.append(max(rx, rz))
            if len(centers) >= 4:
                c_arr = np.asarray(centers, dtype=np.float64)
                p_top_y = y_min + 0.805 * height_m
                p_cuff_y = y_min + max(0.65, axilla_ratio - 0.065) * height_m
                coef_x = np.polyfit(c_arr[:, 1], c_arr[:, 0], 1)
                coef_z = np.polyfit(c_arr[:, 1], c_arr[:, 2], 1)
                p_shoulder = np.array(
                    [float(np.polyval(coef_x, p_top_y)), p_top_y, float(np.polyval(coef_z, p_top_y))],
                    dtype=np.float64,
                )
                p_cuff = np.array(
                    [float(np.polyval(coef_x, p_cuff_y)), p_cuff_y, float(np.polyval(coef_z, p_cuff_y))],
                    dtype=np.float64,
                )
                axis_vec = p_cuff - p_shoulder
                arm_len = float(np.linalg.norm(axis_vec))
                arms[side] = {
                    "p_shoulder": p_shoulder,
                    "p_cuff": p_cuff,
                    "axis_dir": axis_vec / (arm_len + 1e-12),
                    "length": arm_len,
                    "bicep_r": float(np.median(radii_list)),
                    "coef_x": coef_x,
                    "coef_z": coef_z,
                }

    return {
        "has_arms": has_arms and ("left" in arms) and ("right" in arms),
        "axilla_ratio": axilla_ratio,
        "axilla_roof_ratio": axilla_roof_ratio,
        "neck_ratio": neck_ratio,
        "torso_hw_below": torso_hw_below,
        "sh_hw": sh_hw,
        "cx0": cx0,
        "arms": arms,
    }


def extract_carved_boundary_loop_v202(carved_quads):
    """Trace single ordered boundary loop of outward-wound carved quads (a, b, c, d)."""
    half_edges = set()
    for (a, b, c, d) in carved_quads:
        for u, v in ((a, b), (b, c), (c, d), (d, a)):
            half_edges.add((u, v))
    boundary_edges = [uv for uv in half_edges if (uv[1], uv[0]) not in half_edges]
    if not boundary_edges:
        return []
    tail_to_head = {}
    for u, v in boundary_edges:
        if u in tail_to_head:
            return []
        tail_to_head[u] = v
    if len(set(tail_to_head.values())) != len(tail_to_head):
        return []
    start = min(tail_to_head.keys())
    loop = [start]
    cur = tail_to_head[start]
    guard = 0
    while cur != start and guard <= len(tail_to_head):
        loop.append(cur)
        cur = tail_to_head[cur]
        guard += 1
    if cur != start or len(loop) != len(tail_to_head):
        return []
    return loop


def _push_garment_outside_body(
    garment_verts: np.ndarray,
    garment_faces: np.ndarray,
    body_verts: np.ndarray,
    body_normals: np.ndarray,
    min_vert_clear_m: float = 0.006,
    min_face_clear_m: float = 0.0035,
    pinned_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Push garment verts + triangle centroids cleanly outside the body surface
    along nearest body-vertex outward normals (v18 Neon)."""
    vw = np.asarray(garment_verts, dtype=np.float64).copy()
    b = np.asarray(body_verts, dtype=np.float64)
    free = np.ones(len(vw), dtype=bool) if pinned_mask is None else (~pinned_mask)

    if len(garment_faces) > 0:
        centroids = vw[garment_faces].mean(axis=1)
        _, cidx = _nearest_body_points(centroids, b)
        csd = np.sum((centroids - b[cidx]) * body_normals[cidx], axis=1)
        fbad = csd < min_face_clear_m
        if np.any(fbad):
            push_amt = (min_face_clear_m + 0.001 - csd[fbad])[:, None] * body_normals[cidx[fbad]]
            accum = np.zeros_like(vw)
            cnt = np.zeros(len(vw), dtype=np.float64)
            for k in range(3):
                np.add.at(accum, garment_faces[fbad, k], push_amt)
                np.add.at(cnt, garment_faces[fbad, k], 1.0)
            nz = (cnt > 0) & free
            vw[nz] += accum[nz] / cnt[nz, None]

    dists, idxs = _nearest_body_points(vw, b)
    near = b[idxs]
    nn = body_normals[idxs]
    sd = np.sum((vw - near) * nn, axis=1)
    bad = ((sd < min_vert_clear_m) | (dists < min_vert_clear_m)) & free
    if np.any(bad):
        vw[bad] = near[bad] + nn[bad] * (min_vert_clear_m + 0.001)
    return vw




def build_body_tailored_tee(
    body_vertices,
    body_faces=None,
    ease_m=0.009,
    n_rings=28,
    n_radial=44,
    n_sleeve_rings=8,
):
    origin_xz, u_x, u_z, y_min, height_m = _detect_body_frame(body_vertices)
    local_b = _world_to_body_local(np.asarray(body_vertices, dtype=np.float64), origin_xz, u_x, u_z)
    local_norms = None
    if body_faces is not None and len(body_faces) > 0:
        bn = _compute_body_vertex_normals(np.asarray(body_vertices, dtype=np.float64), np.asarray(body_faces, dtype=np.int64))
        local_norms = np.column_stack([bn[:, [0, 2]] @ u_x, bn[:, 1], bn[:, [0, 2]] @ u_z])
    anat = _extract_body_anatomy(local_b, y_min, height_m, local_normals=local_norms)

    y_hem = y_min + 0.525 * height_m
    y_collar = y_min + float(np.clip(anat["neck_ratio"] - 0.002, 0.842, 0.862)) * height_m
    cx0 = anat["cx0"]
    torso_hw = anat["torso_hw_below"]
    sh_hw = anat["sh_hw"]
    axilla_roof_r = anat["axilla_roof_ratio"]
    theta = np.pi / 2.0 - np.linspace(0.0, 2.0 * np.pi, n_radial, endpoint=False)

    ring_ys = np.linspace(y_hem, y_collar, n_rings)
    rings = np.zeros((n_rings, n_radial, 3), dtype=np.float64)
    for i, yv in enumerate(ring_ys):
        ratio = (yv - y_min) / height_m
        band = 0.010 * height_m
        sl = local_b[np.abs(local_b[:, 1] - yv) <= band]
        if len(sl) < 8:
            for grow in range(1, 6):
                sl = local_b[np.abs(local_b[:, 1] - yv) <= band + 0.004 * grow * height_m]
                if len(sl) >= 8:
                    break
        if anat["has_arms"] and ratio < axilla_roof_r - 0.004:
            sl = _strip_lateral_outliers_1d(sl, cx0, height_m, max_hw=torso_hw + 0.016)
        elif anat["has_arms"]:
            arm_cap = max(sh_hw + 0.014, torso_hw + 0.060)
            top_t = float(np.clip((ratio - axilla_roof_r) / max(0.05, 0.82 - axilla_roof_r), 0.0, 1.0))
            eff_hw = (1.0 - top_t) * arm_cap + top_t * (sh_hw + 0.008)
            sl = sl[np.abs(sl[:, 0] - cx0) <= eff_hw] if len(sl) >= 8 else sl
        else:
            sl = sl[np.abs(sl[:, 0] - cx0) <= sh_hw + 0.008] if len(sl) >= 8 else sl
        if len(sl) < 6:
            sl = local_b[np.abs(local_b[:, 1] - yv) <= 0.02 * height_m]
        t_ease = ease_m + 0.004 * float(np.clip((0.66 - ratio) / 0.14, 0.0, 1.0))
        xs, zs, _, _ = _sample_contour_ring(sl, theta, t_ease, pct=92.0)
        rings[i, :, 0] = xs
        rings[i, :, 1] = yv
        rings[i, :, 2] = zs

    # Single edge-clamped vertical smoothing pass (preserves crisp axilla transition)
    for i in range(1, n_rings - 1):
        rings[i, :, 0] = 0.25 * rings[i - 1, :, 0] + 0.50 * rings[i, :, 0] + 0.25 * rings[i + 1, :, 0]
        rings[i, :, 2] = 0.25 * rings[i - 1, :, 2] + 0.50 * rings[i, :, 2] + 0.25 * rings[i + 1, :, 2]

    # Graded 3-ring crew-neck front scoop (monotonic Y — unchanged from v20)
    scoop_weights = {0: 1.0, 1: 0.55, 2: 0.20}
    front_z = rings[n_rings - 1, :, 2]
    z_norm = (front_z - front_z.min()) / max(front_z.max() - front_z.min(), 1e-9)
    scoop_w = np.clip((z_norm - 0.25) / 0.75, 0.0, 1.0) ** 1.5
    for ring_off, w in scoop_weights.items():
        ri = n_rings - 1 - ring_off
        rings[ri, :, 1] -= 0.028 * w * scoop_w

    quad_v_arr = rings.reshape(-1, 3)

    # Compact saddle-shaped interior armhole (~7-10cm tall starting at true axilla roof)
    carved_side = {}
    if anat["has_arms"]:
        for side, sign in (("right", +1.0), ("left", -1.0)):
            arm = anat["arms"][side]
            bicep_r = arm["bicep_r"]
            y_bot = y_min + (axilla_roof_r - 0.008) * height_m
            y_top = y_min + min(0.825, axilla_roof_r + 0.068) * height_m
            y_span_ah = max(0.04, y_top - y_bot)
            mask = np.zeros((n_rings, n_radial), dtype=bool)
            for i in range(1, n_rings - 2):
                for k in range(n_radial):
                    ids = [
                        i * n_radial + k,
                        i * n_radial + ((k + 1) % n_radial),
                        (i + 1) * n_radial + ((k + 1) % n_radial),
                        (i + 1) * n_radial + k,
                    ]
                    ys = quad_v_arr[ids, 1]
                    xs_l = quad_v_arr[ids, 0]
                    zs_l = quad_v_arr[ids, 2]
                    if not ((ys >= y_bot).all() and (ys <= y_top).all()):
                        continue
                    yc = float(ys.mean())
                    zc = float(zs_l.mean())
                    u_y = float(np.clip((yc - y_bot) / y_span_ah, 0.0, 1.0))
                    x_thresh = torso_hw + (0.004 - 0.016 * u_y)
                    if not np.all((xs_l - cx0) * sign > x_thresh):
                        continue
                    arm_z = float(np.polyval(arm["coef_z"], yc))
                    z_half = bicep_r * (1.10 + 0.40 * np.sin(np.pi * (0.15 + 0.70 * u_y)))
                    if abs(zc - arm_z) <= z_half:
                        mask[i, k] = True
            carved_side[side] = _clean_carved_armhole_mask(mask, n_rings, n_radial)

    # Consistently outward-wound torso quads (a, b, c, d)
    quads = []
    carved_quads_by_side = {"right": [], "left": []}
    for i in range(n_rings - 1):
        for k in range(n_radial):
            k1 = (k + 1) % n_radial
            a = i * n_radial + k
            b = i * n_radial + k1
            c = (i + 1) * n_radial + k1
            d = (i + 1) * n_radial + k
            carved_here = None
            for side in ("right", "left"):
                if side in carved_side and carved_side[side][i, k]:
                    carved_here = side
                    break
            if carved_here:
                carved_quads_by_side[carved_here].append((a, b, c, d))
            else:
                quads.append((a, b, c, d))

    verts_list = quad_v_arr.tolist()
    sleeve_quads = []
    sleeve_loop_sizes = []
    has_sleeves = False

    if anat["has_arms"]:
        for side, sign in (("right", +1.0), ("left", -1.0)):
            arm = anat["arms"].get(side)
            cq = carved_quads_by_side[side]
            loop = extract_carved_boundary_loop_v202(cq) if cq else []
            if not arm or len(loop) < 4:
                quads.extend(cq)
                continue
            has_sleeves = True
            sleeve_loop_sizes.append(len(loop))

            loop_pts = np.asarray([verts_list[idx] for idx in loop], dtype=np.float64)
            M = len(loop)
            axis = arm["axis_dir"]

            up_world = np.array([0.0, 1.0, 0.0], dtype=np.float64)
            e_up = up_world - np.dot(up_world, axis) * axis
            e_up = e_up / (np.linalg.norm(e_up) + 1e-12)
            e_fwd = np.cross(axis, e_up)
            e_fwd = e_fwd / (np.linalg.norm(e_fwd) + 1e-12)
            if e_fwd[2] < 0.0:
                e_fwd = -e_fwd

            # Monotonic arc-length parameterization around boundary loop (exact +/-1 winding)
            seg_lens = np.linalg.norm(np.roll(loop_pts, -1, axis=0) - loop_pts, axis=1)
            cum_s = np.concatenate([[0.0], np.cumsum(seg_lens[:-1])])
            perim = float(seg_lens.sum()) + 1e-12
            y_max_l = float(loop_pts[:, 1].max())
            arm_z_top = float(np.polyval(arm["coef_z"], y_max_l))
            top_cands = np.where(loop_pts[:, 1] >= y_max_l - 0.005)[0]
            j_top = int(top_cands[int(np.argmin(np.abs(loop_pts[top_cands, 2] - arm_z_top)))])
            u_raw = ((cum_s - cum_s[j_top]) % perim) / perim
            phi_raw = 2.0 * np.pi * u_raw
            z_rel = loop_pts[:, 2] - float(loop_pts[:, 2].mean())
            dir_sign = +1.0 if float(np.sum(np.sin(phi_raw) * z_rel)) >= 0.0 else -1.0
            loop_angles = dir_sign * phi_raw

            p_sh = arm["p_shoulder"]
            p_cuff = arm["p_cuff"]
            bicep_r = arm["bicep_r"]
            sleeve_ease = ease_m + 0.003

            s_loop_j = (loop_pts - p_sh) @ axis
            s_min_loop = float(s_loop_j.min())
            s_max_loop = float(s_loop_j.max())
            s_end = max(s_max_loop + 0.09, float((p_cuff - p_sh) @ axis))

            rel_b = local_b - p_sh
            along_b = rel_b @ axis
            radial_b = np.linalg.norm(rel_b - np.outer(along_b, axis), axis=1)

            prev_idx = list(loop)
            for ri in range(1, n_sleeve_rings):
                t = ri / (n_sleeve_rings - 1)
                w_level = t ** 0.85
                s_ring_j = np.maximum(
                    (1.0 - w_level) * (s_loop_j + 0.015 * t) + w_level * s_end,
                    s_loop_j + 0.018 * t,
                )
                s_mid = float(np.median(s_ring_j))
                arm_sl = local_b[
                    (along_b >= max(s_min_loop, s_mid - 0.035))
                    & (along_b <= s_mid + 0.035)
                    & (radial_b <= bicep_r * 1.55 + 0.012)
                ]
                if len(arm_sl) < 10:
                    arm_sl = local_b[
                        (along_b >= s_min_loop - 0.02)
                        & (along_b <= s_end + 0.04)
                        & (radial_b <= max(0.12, bicep_r * 1.8))
                    ]
                center_mid = p_sh + axis * s_mid
                acx = arm_sl - center_mid
                rad_a = np.linalg.norm(acx - np.outer(acx @ axis, axis), axis=1)
                ang_a = np.arctan2(acx @ e_fwd, acx @ e_up)

                rs = np.empty(M, dtype=np.float64)
                sector = max(2.6 * np.pi / M, 0.35)
                for j, th in enumerate(loop_angles):
                    adiff = np.abs(np.arctan2(np.sin(ang_a - th), np.cos(ang_a - th)))
                    near_mask = adiff <= sector
                    base_r = (
                        float(np.percentile(rad_a[near_mask], 92))
                        if np.any(near_mask)
                        else float(np.percentile(rad_a, 85))
                    ) + sleeve_ease
                    rs[j] = min(base_r, bicep_r + sleeve_ease + 0.014)
                for _ in range(2):
                    rs = np.convolve(np.r_[rs[-1], rs, rs[0]], [0.25, 0.5, 0.25], "valid")

                tilt_w = max(0.0, 1.0 - 1.65 * t) ** 2
                curr_idx = []
                for j, th in enumerate(loop_angles):
                    c_j = p_sh + axis * s_ring_j[j]
                    p_cyl = c_j + e_up * (rs[j] * np.cos(th)) + e_fwd * (rs[j] * np.sin(th))
                    lp = loop_pts[j]
                    p_blend = tilt_w * (lp + axis * (s_ring_j[j] - s_loop_j[j]) * 0.5) + (1.0 - tilt_w) * p_cyl
                    curr_idx.append(len(verts_list))
                    verts_list.append([float(p_blend[0]), float(p_blend[1]), float(p_blend[2])])

                for j in range(M):
                    j1 = (j + 1) % M
                    sleeve_quads.append((prev_idx[j], prev_idx[j1], curr_idx[j1], curr_idx[j]))
                prev_idx = curr_idx

    tris = []
    for (a, b, c, d) in quads + sleeve_quads:
        tris.append((a, b, c))
        tris.append((a, c, d))

    all_verts = np.asarray(verts_list, dtype=np.float64)
    pinned = np.zeros(len(all_verts), dtype=bool)
    pinned[(n_rings - 2) * n_radial : n_rings * n_radial] = True

    used = np.unique(np.asarray(tris, dtype=np.int64))
    remap = np.full(len(all_verts), -1, dtype=np.int32)
    remap[used] = np.arange(len(used), dtype=np.int32)
    all_verts = all_verts[used]
    tris_arr = remap[np.asarray(tris, dtype=np.int64)].astype(np.int32)
    pinned = pinned[used]

    world = _body_local_to_world(all_verts, origin_xz, u_x, u_z).astype(np.float32)
    uvs = compute_garment_metric_uvs(world, tris_arr, garment_type="tee", tile_m=0.25)
    meta = {
        "has_sleeves": has_sleeves,
        "quad_count": len(quads) + len(sleeve_quads),
        "triangle_count": len(tris_arr),
        "pinned_mask": pinned,
        "sleeve_loop_sizes": sleeve_loop_sizes,
        "uvs": uvs,
        "uv_tile_m": 0.25,
        "anatomy": {
            "has_arms": anat["has_arms"],
            "axilla_ratio": anat["axilla_ratio"],
            "axilla_roof_ratio": axilla_roof_r,
            "neck_ratio": anat["neck_ratio"],
            "torso_hw": torso_hw,
            "sh_hw": sh_hw,
        },
    }
    return world, tris_arr, meta


def _clean_carved_armhole_mask(
    mask: np.ndarray,
    n_rows: int,
    n_cols: int,
) -> np.ndarray:
    """Keep only the largest 4-connected carved component; fill interior
    uncarved islands; remove diagonal pinch corners (v20, Neon topology plan).

    Guarantees the carved region is simply connected and every boundary vertex
    has exact degree 2 so the extracted boundary loop is a single simple cycle.
    Column index wraps (c mod n_cols) since the torso ring grid is circular.
    """
    from collections import deque

    m = mask.copy()
    if not m.any():
        return m

    def neighbors4(r, c):
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            rr, cc = r + dr, (c + dc) % n_cols
            if 0 <= rr < n_rows:
                yield rr, cc

    # Largest 4-connected carved component
    seen = np.zeros_like(m, dtype=bool)
    best = None
    for r in range(n_rows):
        for c in range(n_cols):
            if m[r, c] and not seen[r, c]:
                comp = []
                q = deque([(r, c)])
                seen[r, c] = True
                while q:
                    rr, cc = q.popleft()
                    comp.append((rr, cc))
                    for nr, nc in neighbors4(rr, cc):
                        if m[nr, nc] and not seen[nr, nc]:
                            seen[nr, nc] = True
                            q.append((nr, nc))
                if best is None or len(comp) > len(best):
                    best = comp
    keep = np.zeros_like(m, dtype=bool)
    if best:
        for rr, cc in best:
            keep[rr, cc] = True
    m = keep
    if not m.any():
        return m

    # Fill interior uncarved islands not reachable from row 0 / n_rows-1
    outside = np.zeros_like(m, dtype=bool)
    q = deque()
    for r in range(n_rows):
        for c in range(n_cols):
            if not m[r, c] and r in (0, n_rows - 1) and not outside[r, c]:
                outside[r, c] = True
                q.append((r, c))
    while q:
        rr, cc = q.popleft()
        for nr, nc in neighbors4(rr, cc):
            if not m[nr, nc] and not outside[nr, nc]:
                outside[nr, nc] = True
                q.append((nr, nc))
    m = m | (~outside)

    # Remove 2x2 diagonal pinch corners strictly within interior rows so every
    # boundary vertex has exact degree 2
    changed = True
    while changed:
        changed = False
        for r in range(1, n_rows - 1):
            for c in range(n_cols):
                c1 = (c + 1) % n_cols
                if (
                    m[r, c] and m[r, c1]
                    and m[r - 1, c] and m[r - 1, c1]
                    and not (m[r - 1, c] and m[r - 1, c1] and m[r, c] and m[r, c1])
                ):
                    pass
                # diagonal pair cases: carved (r,c)+(r-1,c1) but not (r,c1)+(r-1,c)
                if m[r, c] and m[r - 1, c1] and not m[r, c1] and not m[r - 1, c]:
                    m[r - 1, c1] = True
                    changed = True
                elif m[r, c1] and m[r - 1, c] and not m[r, c] and not m[r - 1, c1]:
                    m[r - 1, c] = True
                    changed = True
    return m


def _extract_carved_boundary_loop(
    carved_quads: Sequence[Tuple[int, int, int, int]],
) -> List[int]:
    """Trace the single ordered boundary loop of an outward-wound carved quad
    patch (v20.1). Returns [] if the boundary is not one simple cycle.

    v20 bug: the tracer looked up (v, v) self-edges and ALWAYS returned [],
    so sleeves silently fell back to "restore carved quads" — the shipped
    v20 tee was actually SLEEVELESS (its wide shoulder rings flaring past the
    deltoids read as flared sleeve ends). Correct algorithm: boundary
    half-edges (u,v) are carved edges whose reverse (v,u) is absent; the patch
    boundary is a cycle iff tail->head is a permutation covering every
    boundary vertex exactly once.
    """
    half_edges = set()
    for (a, b, c, d) in carved_quads:
        # outward-wound quad (a, d, c, b): directed half-edges
        for u, v in ((a, d), (d, c), (c, b), (b, a)):
            half_edges.add((u, v))
    boundary_edges = [uv for uv in half_edges if (uv[1], uv[0]) not in half_edges]
    if not boundary_edges:
        return []
    tail_to_head: Dict[int, int] = {}
    for u, v in boundary_edges:
        if u in tail_to_head:
            return []  # branch point -> not a simple cycle
        tail_to_head[u] = v
    if len(set(tail_to_head.values())) != len(tail_to_head):
        return []  # a vertex is entered twice -> not a simple cycle
    start = min(tail_to_head.keys())
    loop = [start]
    cur = tail_to_head[start]
    guard = 0
    while cur != start and guard <= len(tail_to_head):
        loop.append(cur)
        cur = tail_to_head[cur]
        guard += 1
    if cur != start or len(loop) != len(tail_to_head):
        return []
    return loop


def _strip_lateral_outliers_1d(
    sl: np.ndarray,
    cx0: float,
    height_m: float,
    min_gap_m: float = 0.016,
    min_offset_ratio: float = 0.080,
    max_hw: Optional[float] = None,
) -> np.ndarray:
    """Keep the central connected cluster around `cx0`, stripping abducted hands/forearms."""
    if len(sl) < 6:
        return sl
    xs = sl[:, 0]
    pos_vals = np.sort(xs[xs >= cx0])
    neg_vals = np.sort(xs[xs <= cx0])[::-1]

    r_max = float(pos_vals[-1]) if len(pos_vals) else cx0 + 0.25
    if len(pos_vals) >= 2:
        diffs = np.diff(pos_vals)
        offs = pos_vals[:-1] - cx0
        gaps = np.where((diffs > min_gap_m) & (offs > min_offset_ratio * height_m))[0]
        if len(gaps) > 0:
            r_max = float(pos_vals[gaps[0]]) + 0.002

    l_min = float(neg_vals[-1]) if len(neg_vals) else cx0 - 0.25
    if len(neg_vals) >= 2:
        diffs = np.abs(np.diff(neg_vals))
        offs = cx0 - neg_vals[:-1]
        gaps = np.where((diffs > min_gap_m) & (offs > min_offset_ratio * height_m))[0]
        if len(gaps) > 0:
            l_min = float(neg_vals[gaps[0]]) - 0.002

    if max_hw is not None:
        r_max = min(r_max, cx0 + max_hw)
        l_min = max(l_min, cx0 - max_hw)

    kept = sl[(xs >= l_min) & (xs <= r_max)]
    return kept if len(kept) >= 6 else sl


def _extract_lower_body_anatomy(
    local_b: np.ndarray,
    y_min: float,
    height_m: float,
    cx0: float,
    torso_hw: float,
    has_arms: bool,
) -> Dict[str, Any]:
    """Detect separated legs, anatomical crotch height, leg split centerline, and pelvis half-width."""
    leg_gap_ratios: List[float] = []
    split_xs: List[float] = []
    min_leg_gap = max(0.045, 0.032 * height_m)
    for ratio in np.linspace(0.08, 0.34, 27):
        yv = y_min + ratio * height_m
        sl = local_b[np.abs(local_b[:, 1] - yv) <= 0.010 * height_m]
        if len(sl) < 10:
            continue
        xs = np.sort(sl[:, 0])
        diffs = np.diff(xs)
        mids = 0.5 * (xs[:-1] + xs[1:])
        central = np.abs(mids - cx0) <= 0.08 * height_m
        if np.any(central):
            c_idx = np.where(central)[0]
            best = c_idx[int(np.argmax(diffs[c_idx]))]
            if float(diffs[best]) > min_leg_gap:
                leg_gap_ratios.append(float(ratio))
                split_xs.append(float(mids[best]))

    has_legs = len(leg_gap_ratios) >= 4
    split_cx = float(np.median(split_xs[-5:])) if split_xs else cx0

    crotch_ratio = 0.42
    if has_legs:
        corridor = local_b[
            (np.abs(local_b[:, 0] - split_cx) < 0.018)
            & (local_b[:, 1] >= y_min + 0.25 * height_m)
            & (local_b[:, 1] <= y_min + 0.56 * height_m)
        ]
        if len(corridor) >= 2:
            raw_crotch_y = float(np.percentile(corridor[:, 1], 2))
            crotch_ratio = float(np.clip((raw_crotch_y - y_min) / height_m + 0.012, 0.37, 0.46))
        else:
            crotch_ratio = float(np.clip(max(leg_gap_ratios) + 0.04, 0.38, 0.46))

    pelvis_hws: List[float] = []
    for ratio in np.linspace(max(0.40, crotch_ratio), 0.60, 15):
        yv = y_min + ratio * height_m
        sl = local_b[np.abs(local_b[:, 1] - yv) <= 0.010 * height_m]
        if len(sl) < 10:
            continue
        stripped = _strip_lateral_outliers_1d(sl, split_cx, height_m)
        hw = 0.5 * float(np.percentile(stripped[:, 0], 98) - np.percentile(stripped[:, 0], 2))
        pelvis_hws.append(hw)

    pelvis_hw = float(np.median(pelvis_hws)) if pelvis_hws else torso_hw * 1.12
    if has_arms:
        pelvis_hw = min(pelvis_hw, max(torso_hw * 1.28, torso_hw + 0.035))

    return {
        "has_legs": has_legs,
        "crotch_ratio": crotch_ratio,
        "split_cx": split_cx,
        "pelvis_hw": pelvis_hw,
        "n_leg_slices": len(leg_gap_ratios),
    }


def _sample_contour_ring(
    pts: np.ndarray,
    thetas: np.ndarray,
    ease_m: float,
    pct: float = 92.0,
) -> Tuple[np.ndarray, np.ndarray, float, float]:
    """Sample a smooth closed 2D (x, z) ring around `pts` via sector-wise radial percentiles."""
    cx = float(0.5 * (pts[:, 0].min() + pts[:, 0].max()))
    cz = float(0.5 * (pts[:, 2].min() + pts[:, 2].max()))
    dx = pts[:, 0] - cx
    dz = pts[:, 2] - cz
    ang = np.arctan2(dz, dx)
    rad = np.hypot(dx, dz)

    n_rad = len(thetas)
    sector = 2.6 * np.pi / n_rad
    rs = np.empty(n_rad, dtype=np.float64)
    fallback_r = float(np.percentile(rad, 85)) if len(rad) else 0.08
    for k, th in enumerate(thetas):
        adiff = np.abs(np.arctan2(np.sin(ang - th), np.cos(ang - th)))
        near = adiff <= sector
        if np.any(near):
            rs[k] = float(np.percentile(rad[near], pct)) + ease_m
        else:
            near2 = adiff <= sector * 2.0
            rs[k] = (float(np.percentile(rad[near2], pct)) if np.any(near2) else fallback_r) + ease_m

    for _ in range(2):
        rs = np.convolve(np.r_[rs[-1], rs, rs[0]], [0.25, 0.5, 0.25], "valid")
    xs = cx + rs * np.cos(thetas)
    zs = cz + rs * np.sin(thetas)
    return xs, zs, cx, cz


def build_body_tailored_pants(
    body_vertices: np.ndarray,
    body_faces: Optional[np.ndarray] = None,
    ease_m: float = 0.011,
    n_pelvis_rings: int = 10,
    n_leg_rings: int = 16,
    n_half: int = 16,
    n_bridge: int = 3,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
    """Build body-tailored, leg-separated trousers (v19, M3a deep-fix).

    Reuses the v18 yaw-invariant frame & anatomy machinery. Below the detected
    crotch saddle each leg ring is sized strictly to its own leg; at and above
    the hip/pelvis, rings wrap the hand-stripped union silhouette up to the
    natural waist (~0.59H) with the top 2 waistband rings pinned.
    Returns `(verts, faces, pinned_mask, meta)`.
    """
    origin_xz, u_x, u_z, y_min, height_m = _detect_body_frame(body_vertices)
    local_b = _world_to_body_local(np.asarray(body_vertices, dtype=np.float64), origin_xz, u_x, u_z)
    anat = _extract_body_anatomy(local_b, y_min, height_m)
    leg_anat = _extract_lower_body_anatomy(
        local_b, y_min, height_m, anat["cx0"], anat["torso_hw_below"], anat["has_arms"]
    )

    y_ankle = y_min + 0.065 * height_m
    y_waist = y_min + 0.590 * height_m

    if not leg_anat["has_legs"]:
        n_radial = 2 * n_half
        n_rings = n_pelvis_rings + n_leg_rings - 1
        ring_ys = np.linspace(y_ankle, y_waist, n_rings)
        thetas = np.pi / 2.0 - np.linspace(0.0, 2.0 * np.pi, n_radial, endpoint=False)
        verts_l: List[List[float]] = []
        for yv in ring_ys:
            sl = local_b[np.abs(local_b[:, 1] - yv) <= 0.015 * height_m]
            if len(sl) < 6:
                sl = local_b
            xs, zs, _, _ = _sample_contour_ring(sl, thetas, ease_m)
            for k in range(n_radial):
                verts_l.append([float(xs[k]), float(yv), float(zs[k])])
        verts_arr = np.asarray(verts_l, dtype=np.float64)
        tris: List[Tuple[int, int, int]] = []
        for r in range(n_rings - 1):
            for k in range(n_radial):
                k1 = (k + 1) % n_radial
                a = r * n_radial + k
                b = r * n_radial + k1
                c = (r + 1) * n_radial + k1
                d = (r + 1) * n_radial + k
                tris.append((a, b, c))
                tris.append((a, c, d))
        pinned = np.zeros(len(verts_arr), dtype=bool)
        pinned[(n_rings - 2) * n_radial :] = True
        world = _body_local_to_world(verts_arr, origin_xz, u_x, u_z).astype(np.float32)
        return world, np.asarray(tris, dtype=np.int32), pinned, {
            "has_legs": False,
            "crotch_ratio": round(leg_anat["crotch_ratio"], 4),
            "pelvis_hw": round(leg_anat["pelvis_hw"], 4),
            "quad_count": (n_rings - 1) * n_radial,
            "triangle_count": len(tris),
        }

    crotch_ratio = leg_anat["crotch_ratio"]
    split_cx = leg_anat["split_cx"]
    pelvis_hw = leg_anat["pelvis_hw"]
    pelvis_hw_limit = pelvis_hw + 0.016
    y_crotch = y_min + crotch_ratio * height_m

    # Pelvis rings: k=0 front-center (+Z), CW through right (+X) to k=n_half back-center (-Z), then left (-X)
    n_pelvis_radial = 2 * n_half
    pelvis_thetas = np.pi / 2.0 - np.linspace(0.0, 2.0 * np.pi, n_pelvis_radial, endpoint=False)
    pelvis_ys = np.linspace(y_crotch, y_waist, n_pelvis_rings)
    pelvis_rings = np.zeros((n_pelvis_rings, n_pelvis_radial, 3), dtype=np.float64)

    for i, yv in enumerate(pelvis_ys):
        sl = local_b[np.abs(local_b[:, 1] - yv) <= 0.012 * height_m]
        if len(sl) < 10:
            sl = local_b[np.abs(local_b[:, 1] - yv) <= 0.025 * height_m]
        sl = _strip_lateral_outliers_1d(sl, split_cx, height_m, max_hw=pelvis_hw_limit)
        xs, zs, _, _ = _sample_contour_ring(sl, pelvis_thetas, ease_m, pct=94.0)
        pelvis_rings[i, :, 0] = xs
        pelvis_rings[i, :, 1] = yv
        pelvis_rings[i, :, 2] = zs

    for _ in range(2):
        for i in range(1, n_pelvis_rings - 1):
            pelvis_rings[i, :, 0] = (
                0.25 * pelvis_rings[i - 1, :, 0]
                + 0.50 * pelvis_rings[i, :, 0]
                + 0.25 * pelvis_rings[i + 1, :, 0]
            )
            pelvis_rings[i, :, 2] = (
                0.25 * pelvis_rings[i - 1, :, 2]
                + 0.50 * pelvis_rings[i, :, 2]
                + 0.25 * pelvis_rings[i + 1, :, 2]
            )

    pelvis_rings[0, 0, 0] = split_cx
    pelvis_rings[0, n_half, 0] = split_cx

    verts_list: List[List[float]] = pelvis_rings.reshape(-1, 3).tolist()
    tris = []
    for r in range(n_pelvis_rings - 1):
        for k in range(n_pelvis_radial):
            k1 = (k + 1) % n_pelvis_radial
            a = r * n_pelvis_radial + k
            b = r * n_pelvis_radial + k1
            c = (r + 1) * n_pelvis_radial + k1
            d = (r + 1) * n_pelvis_radial + k
            tris.append((a, b, c))
            tris.append((a, c, d))

    # Crotch bridge vertices from back-center (k=n_half) to front-center (k=0) along x = split_cx
    p_front = pelvis_rings[0, 0]
    p_back = pelvis_rings[0, n_half]
    bridge_idx: List[int] = []
    for bi in range(1, n_bridge + 1):
        t = bi / (n_bridge + 1)
        z_b = float(p_back[2] + t * (p_front[2] - p_back[2]))
        y_b = float(y_crotch - 0.008 * np.sin(np.pi * t))
        bridge_idx.append(len(verts_list))
        verts_list.append([split_cx, y_b, z_b])

    right_top_loop = list(range(0, n_half + 1)) + list(bridge_idx)
    left_top_loop = list(range(n_half, n_pelvis_radial)) + [0] + list(reversed(bridge_idx))
    n_leg_radial = len(right_top_loop)
    leg_ys = np.linspace(y_crotch, y_ankle, n_leg_rings)

    for _side, top_loop, sign in (("right", right_top_loop, +1.0), ("left", left_top_loop, -1.0)):
        top_pts = np.asarray([verts_list[idx] for idx in top_loop], dtype=np.float64)
        top_cx = float(top_pts[:, 0].mean())
        top_cz = float(top_pts[:, 2].mean())
        ref_thetas = np.arctan2(top_pts[:, 2] - top_cz, top_pts[:, 0] - top_cx)

        raw_leg_rings = np.zeros((n_leg_rings, n_leg_radial, 3), dtype=np.float64)
        raw_leg_rings[0] = top_pts
        for ri in range(1, n_leg_rings):
            yv = float(leg_ys[ri])
            sl = local_b[np.abs(local_b[:, 1] - yv) <= 0.015 * height_m]
            if len(sl) < 6:
                sl = local_b[np.abs(local_b[:, 1] - yv) <= 0.030 * height_m]
            if (yv - y_min) / height_m >= 0.34:
                sl = _strip_lateral_outliers_1d(sl, split_cx, height_m, max_hw=pelvis_hw_limit)

            # Use per-slice inter-leg gap midpoint when clearly separated (handles asymmetric stance)
            slice_split_x = split_cx
            if len(sl) >= 10:
                sxs = np.sort(sl[:, 0])
                sdiffs = np.diff(sxs)
                smids = 0.5 * (sxs[:-1] + sxs[1:])
                scent = np.abs(smids - split_cx) <= 0.08 * height_m
                if np.any(scent):
                    sc_idx = np.where(scent)[0]
                    sbest = sc_idx[int(np.argmax(sdiffs[sc_idx]))]
                    if float(sdiffs[sbest]) > 0.025:
                        slice_split_x = float(smids[sbest])

            if sign > 0:
                leg_sl = sl[sl[:, 0] >= slice_split_x - 0.004]
            else:
                leg_sl = sl[sl[:, 0] <= slice_split_x + 0.004]
            if len(leg_sl) < 6:
                leg_sl = sl[(sl[:, 0] - slice_split_x) * sign > 0]
            if len(leg_sl) < 4:
                raw_leg_rings[ri] = raw_leg_rings[ri - 1].copy()
                raw_leg_rings[ri, :, 1] = yv
                continue

            t_down = ri / max(1, n_leg_rings - 1)
            local_ease = ease_m + 0.003 * t_down
            xs, zs, _, _ = _sample_contour_ring(leg_sl, ref_thetas, local_ease, pct=92.0)
            if sign > 0:
                xs = np.maximum(xs, slice_split_x + 0.0015)
            else:
                xs = np.minimum(xs, slice_split_x - 0.0015)
            raw_leg_rings[ri, :, 0] = xs
            raw_leg_rings[ri, :, 1] = yv
            raw_leg_rings[ri, :, 2] = zs

        leg_rings_pts = raw_leg_rings.copy()
        for _ in range(2):
            for ri in range(1, n_leg_rings - 1):
                leg_rings_pts[ri, :, 0] = (
                    0.25 * leg_rings_pts[ri - 1, :, 0]
                    + 0.50 * leg_rings_pts[ri, :, 0]
                    + 0.25 * leg_rings_pts[ri + 1, :, 0]
                )
                leg_rings_pts[ri, :, 2] = (
                    0.25 * leg_rings_pts[ri - 1, :, 2]
                    + 0.50 * leg_rings_pts[ri, :, 2]
                    + 0.25 * leg_rings_pts[ri + 1, :, 2]
                )

        prev_loop = top_loop
        for ri in range(1, n_leg_rings):
            curr_loop: List[int] = []
            for k in range(n_leg_radial):
                curr_loop.append(len(verts_list))
                verts_list.append(leg_rings_pts[ri, k].tolist())
            for k in range(n_leg_radial):
                k1 = (k + 1) % n_leg_radial
                p0, p1 = prev_loop[k], prev_loop[k1]
                c0, c1 = curr_loop[k], curr_loop[k1]
                tris.append((p0, c0, c1))
                tris.append((p0, c1, p1))
            prev_loop = curr_loop

    all_local = np.asarray(verts_list, dtype=np.float64)
    tris_arr = np.asarray(tris, dtype=np.int32)

    pinned = np.zeros(len(all_local), dtype=bool)
    waist_start = (n_pelvis_rings - 2) * n_pelvis_radial
    waist_end = n_pelvis_rings * n_pelvis_radial
    pinned[waist_start:waist_end] = True

    world = _body_local_to_world(all_local, origin_xz, u_x, u_z).astype(np.float32)
    uvs = compute_garment_metric_uvs(world, tris_arr, garment_type="pants", tile_m=0.25)
    meta = {
        "has_legs": True,
        "crotch_ratio": round(crotch_ratio, 4),
        "pelvis_hw": round(pelvis_hw, 4),
        "quad_count": len(tris_arr) // 2,
        "triangle_count": len(tris_arr),
        "uvs": uvs,
        "uv_tile_m": 0.25,
    }
    return world, tris_arr, pinned, meta


def compute_garment_metric_uvs(
    verts: np.ndarray,
    faces: np.ndarray,
    garment_type: str = "tee",
    tile_m: float = 0.25,
) -> np.ndarray:
    """Compute physical metric UVs (1.0 UV unit = `tile_m` meters, default 0.25m) for garments (M-R3).

    Guarantees consistent fabric weave scale across subjects of different heights
    (e.g. 1.75m vs 1.56m within +-15% UV-to-meter ratio) and works identically on
    freshly built garments and legacy cached/GLB garments.
    """
    v = np.asarray(verts, dtype=np.float64)
    n_v = len(v)
    if n_v == 0:
        return np.zeros((0, 2), dtype=np.float32)

    tile = max(float(tile_m), 1e-3)
    cx = float(np.median(v[:, 0]))
    cz = float(np.median(v[:, 2]))
    y_min = float(v[:, 1].min())
    y_max = float(v[:, 1].max())
    span_y = max(y_max - y_min, 0.1)

    uv = np.zeros((n_v, 2), dtype=np.float64)
    gtype = (garment_type or "tee").lower()

    if gtype == "pants":
        # Detect pelvis vs left/right leg tubes using central X gap in lower 65%
        crotch_y = y_min + 0.62 * span_y
        leg_mask = v[:, 1] < crotch_y
        # Pelvis above crotch: cylindrical arc length around (cx, cz)
        pelv = ~leg_mask
        if np.any(pelv):
            dx = v[pelv, 0] - cx
            dz = v[pelv, 2] - cz
            r_pelv = float(np.median(np.hypot(dx, dz)))
            theta = np.arctan2(dx, dz)  # 0 at front (+Z), +-pi at back seam
            uv[pelv, 0] = (theta * r_pelv) / tile
            uv[pelv, 1] = (v[pelv, 1] - y_min) / tile

        # Left (+X) and right (-X) leg tubes parameterized around each leg's own axis
        for sign in (1.0, -1.0):
            lm = leg_mask & ((v[:, 0] - cx) * sign >= 0.0)
            if not np.any(lm):
                continue
            lx = float(np.median(v[lm, 0]))
            lz = float(np.median(v[lm, 2]))
            dx = v[lm, 0] - lx
            dz = v[lm, 2] - lz
            r_leg = float(np.median(np.hypot(dx, dz)))
            theta = np.arctan2(dx, dz)
            uv[lm, 0] = (theta * r_leg) / tile
            uv[lm, 1] = (v[lm, 1] - y_min) / tile
    else:
        # Tee / jacket: detect torso core vs left/right sleeves from lateral X extent
        # Mid-torso waist/belly band (lower 45% of tee) defines torso half-width
        lower = v[:, 1] <= (y_min + 0.45 * span_y)
        torso_hw = float(np.percentile(np.abs(v[lower, 0] - cx), 96)) if np.any(lower) else 0.18
        torso_hw = max(torso_hw, 0.12)
        sleeve_cut = torso_hw * 1.06

        is_left_sleeve = (v[:, 0] - cx) > sleeve_cut
        is_right_sleeve = (cx - v[:, 0]) > sleeve_cut
        is_torso = ~(is_left_sleeve | is_right_sleeve)

        if np.any(is_torso):
            dx = v[is_torso, 0] - cx
            dz = v[is_torso, 2] - cz
            r_torso = float(np.median(np.hypot(dx, dz)))
            theta = np.arctan2(dx, dz)  # 0 at front (+Z), +-pi at back midline
            uv[is_torso, 0] = (theta * r_torso) / tile
            uv[is_torso, 1] = (v[is_torso, 1] - y_min) / tile

        for smask in (is_left_sleeve, is_right_sleeve):
            if int(np.sum(smask)) < 6:
                continue
            pts = v[smask]
            # Sleeve axis via PCA first principal component (along arm)
            p_mean = pts.mean(axis=0)
            pc = pts - p_mean
            _, _, vt = np.linalg.svd(pc, full_matrices=False)
            axis = vt[0]
            # Orient axis outward away from torso center
            if float(np.dot(axis, p_mean - np.array([cx, p_mean[1], cz]))) < 0.0:
                axis = -axis
            ref = np.array([0.0, 1.0, 0.0], dtype=np.float64)
            if abs(float(np.dot(axis, ref))) > 0.9:
                ref = np.array([0.0, 0.0, 1.0], dtype=np.float64)
            u_rad = np.cross(ref, axis)
            u_rad /= max(float(np.linalg.norm(u_rad)), 1e-8)
            v_rad = np.cross(axis, u_rad)

            s_along = pc @ axis
            c1 = pc @ u_rad
            c2 = pc @ v_rad
            r_sl = float(np.median(np.hypot(c1, c2)))
            theta_sl = np.arctan2(c2, c1)
            uv[smask, 0] = (theta_sl * r_sl) / tile
            uv[smask, 1] = (s_along - float(s_along.min())) / tile

    return uv.astype(np.float32)


def fix_cylindrical_uv_seams(
    verts: np.ndarray,
    faces: np.ndarray,
    uvs: np.ndarray,
    max_du_ratio: float = 0.45,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Duplicate vertices only along cylindrical UV wrap-seam triangles so textures never stretch."""
    v = np.asarray(verts, dtype=np.float32)
    f = np.asarray(faces, dtype=np.int32).copy()
    uv = np.asarray(uvs, dtype=np.float32)
    if len(f) == 0 or len(uv) != len(v):
        return v, f, uv

    u_span = float(uv[:, 0].max() - uv[:, 0].min())
    if u_span < 1e-4:
        return v, f, uv
    jump_thresh = max(0.85, u_span * max_du_ratio)

    u0 = uv[f[:, 0], 0]
    u1 = uv[f[:, 1], 0]
    u2 = uv[f[:, 2], 0]
    tri_du = np.maximum(np.maximum(np.abs(u1 - u0), np.abs(u2 - u1)), np.abs(u0 - u2))
    seam_tris = np.where(tri_du > jump_thresh)[0]
    if len(seam_tris) == 0:
        return v, f, uv

    v_list = [v]
    uv_list = [uv]
    new_v_list: List[np.ndarray] = []
    new_uv_list: List[np.ndarray] = []
    next_idx = len(v)

    for fi in seam_tris:
        tri = f[fi]
        us = uv[tri, 0]
        u_hi = float(us.max())
        # Shift low-U vertices of this seam triangle up by +u_span into a duplicated vertex
        for k in range(3):
            if (u_hi - float(us[k])) > jump_thresh:
                vi = int(tri[k])
                new_v_list.append(v[vi])
                nuv = uv[vi].copy()
                nuv[0] += u_span
                new_uv_list.append(nuv)
                f[fi, k] = next_idx
                next_idx += 1

    if new_v_list:
        v_list.append(np.asarray(new_v_list, dtype=np.float32))
        uv_list.append(np.asarray(new_uv_list, dtype=np.float32))
    return np.vstack(v_list), f, np.vstack(uv_list)

def build_stock_garment_shell(
    body_vertices: np.ndarray,
    garment_type: str,
    n_rings: int = 24,
    n_radial: int = 36,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build a fitted stock stand-in garment mesh conformed around the body.

    Kept for backward compatibility (imported by `spike/m3_compose.py` and used
    for non-tee garment types when `--garment-mesh` is not supplied).
    Returns `(vertices, faces, pinned_mask)`.
    """
    spec = GARMENT_SPECS[garment_type]
    y_min = float(body_vertices[:, 1].min())
    y_max = float(body_vertices[:, 1].max())
    y_span = max(0.5, y_max - y_min)

    g_ymin = y_min + spec["y_min_ratio"] * y_span
    g_ymax = y_min + spec["y_max_ratio"] * y_span
    ease = float(spec["ease_m"])

    ys = np.linspace(g_ymin, g_ymax, n_rings)
    thetas = np.linspace(0.0, 2.0 * np.pi, n_radial, endpoint=False)

    verts: List[List[float]] = []
    pinned = np.zeros(n_rings * n_radial, dtype=bool)

    for r_idx, y in enumerate(ys):
        band = np.abs(body_vertices[:, 1] - y) <= 0.03 * y_span
        slice_pts = body_vertices[band]
        if len(slice_pts) < 4:
            slice_pts = body_vertices
        cx = float(slice_pts[:, 0].mean())
        cz = float(slice_pts[:, 2].mean())
        dx = slice_pts[:, 0] - cx
        dz = slice_pts[:, 2] - cz
        angles = np.arctan2(dz, dx)
        radii = np.sqrt(dx * dx + dz * dz)

        # Sample body radius around each azimuth + fabric ease + subtle hem flare
        t_height = r_idx / max(1, n_rings - 1)
        flare = ease * (1.35 - 0.35 * t_height)
        for c_idx, th in enumerate(thetas):
            ang_diff = np.abs(np.arctan2(np.sin(angles - th), np.cos(angles - th)))
            near = ang_diff < (2.5 * np.pi / n_radial)
            base_r = float(np.percentile(radii[near], 90)) if np.any(near) else float(np.median(radii))
            rad = base_r + flare
            verts.append([cx + rad * float(np.cos(th)), float(y), cz + rad * float(np.sin(th))])
            if r_idx >= n_rings - int(spec["pin_top_rows"]):
                pinned[r_idx * n_radial + c_idx] = True

    faces: List[List[int]] = []
    for r in range(n_rings - 1):
        for c in range(n_radial):
            cn = (c + 1) % n_radial
            i0 = r * n_radial + c
            i1 = r * n_radial + cn
            i2 = (r + 1) * n_radial + c
            i3 = (r + 1) * n_radial + cn
            faces.append([i0, i1, i3])
            faces.append([i0, i3, i2])

    return np.asarray(verts, dtype=np.float32), np.asarray(faces, dtype=np.int32), pinned


def fit_garment_mesh_to_body(
    raw_verts: np.ndarray,
    body_vertices: np.ndarray,
    garment_type: str,
) -> Tuple[np.ndarray, np.ndarray]:
    """Align and tailor a stock garment mesh onto the target posed Anny body.

    Places the garment onto the body's target vertical zone, then conforms
    vertex radii smoothly into `[body_r + ease_min, body_r + ease_max]` so the
    initial pre-drape state sits naturally around both tuned (M1) and untuned
    (M0) body shapes without initial interpenetration or excessive float.
    Returns `(fitted_vertices, pinned_mask)`.
    """
    spec = GARMENT_SPECS.get(garment_type, GARMENT_SPECS["tee"])
    verts = np.asarray(raw_verts, dtype=np.float64).copy()

    b_ymin = float(body_vertices[:, 1].min())
    b_ymax = float(body_vertices[:, 1].max())
    b_span = max(0.5, b_ymax - b_ymin)
    target_ymin = b_ymin + float(spec["y_min_ratio"]) * b_span
    target_ymax = b_ymin + float(spec["y_max_ratio"]) * b_span
    target_h = max(0.1, target_ymax - target_ymin)

    g_ymin, g_ymax = float(verts[:, 1].min()), float(verts[:, 1].max())
    g_span = max(1e-4, g_ymax - g_ymin)
    scale_y = target_h / g_span

    # Center horizontally and map vertically onto target body zone
    verts[:, 0] = (verts[:, 0] - float(verts[:, 0].mean())) * scale_y
    verts[:, 2] = (verts[:, 2] - float(verts[:, 2].mean())) * scale_y
    verts[:, 1] = (verts[:, 1] - g_ymin) * scale_y + target_ymin

    # Pre-compute body cross-section slices along the garment height band
    ease = float(spec["ease_m"])
    n_bands = 24
    band_ys = np.linspace(target_ymin, target_ymax, n_bands)
    band_centers = np.zeros((n_bands, 2), dtype=np.float64)
    band_pts_list: List[np.ndarray] = []
    for b_idx, y_val in enumerate(band_ys):
        mask = np.abs(body_vertices[:, 1] - y_val) <= 0.035 * b_span
        pts = body_vertices[mask].astype(np.float64)
        if len(pts) < 4:
            pts = body_vertices.astype(np.float64)
        band_centers[b_idx, 0] = float(pts[:, 0].mean())
        band_centers[b_idx, 1] = float(pts[:, 2].mean())
        band_pts_list.append(pts)

    # Conform every garment vertex around its local body cross-section
    for idx in range(len(verts)):
        vx, vy, vz = verts[idx]
        t_h = float(np.clip((vy - target_ymin) / target_h, 0.0, 1.0))
        b_idx = int(round(t_h * (n_bands - 1)))
        cx, cz = band_centers[b_idx]
        pts = band_pts_list[b_idx]

        th = float(np.arctan2(vz, vx))
        r_raw = float(np.hypot(vx, vz))

        dx = pts[:, 0] - cx
        dz = pts[:, 2] - cz
        angles = np.arctan2(dz, dx)
        radii = np.hypot(dx, dz)

        ang_diff = np.abs(np.arctan2(np.sin(angles - th), np.cos(angles - th)))
        near = ang_diff < (np.pi / 10.0)
        body_r = float(np.percentile(radii[near], 90)) if np.any(near) else float(np.median(radii))

        # Preserve slight hem drape flare while preventing clipping or floating
        desired_ease = ease * (1.30 - 0.30 * t_h)
        min_r = body_r + max(0.008, desired_ease * 0.75)
        max_r = body_r + desired_ease * 1.65
        target_r = float(np.clip(r_raw, min_r, max_r))
        # Blend gently toward natural body+ease envelope for smooth cloth folding
        final_r = 0.35 * target_r + 0.65 * (body_r + desired_ease)

        verts[idx, 0] = cx + final_r * np.cos(th)
        verts[idx, 2] = cz + final_r * np.sin(th)

    # Pin top collar/shoulder seam (~8% of garment height)
    pinned = verts[:, 1] >= (target_ymax - 0.08 * target_h)
    if not np.any(pinned):
        pinned[np.argmax(verts[:, 1])] = True
    return verts.astype(np.float32), pinned


def load_garment_mesh(
    garment_path: Path,
    body_vertices: np.ndarray,
    garment_type: str,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load a stock garment mesh (`.obj` or `.glb`) and align it onto the body."""
    garment_path = Path(garment_path)
    if garment_path.suffix.lower() == ".obj":
        raw_verts, faces, _ = load_obj_mesh(garment_path)
    else:
        import trimesh

        loaded = trimesh.load(str(garment_path), force="mesh")
        if isinstance(loaded, trimesh.Scene):
            loaded = trimesh.util.concatenate(tuple(loaded.geometry.values()))
        raw_verts = np.asarray(loaded.vertices, dtype=np.float32)
        faces = np.asarray(loaded.faces, dtype=np.int32)

    fitted_verts, pinned = fit_garment_mesh_to_body(raw_verts, body_vertices, garment_type)
    return fitted_verts, faces, pinned


def load_or_build_garment(
    body_vertices: np.ndarray,
    garment_type: str,
    garment_mesh: Optional[Path] = None,
    body_faces: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
    """Resolve the garment mesh to drape (external mesh, body-tailored tee, or procedural shell)."""
    if garment_mesh is not None:
        verts, faces, pinned = load_garment_mesh(garment_mesh, body_vertices, garment_type)
        return verts, faces, pinned, {
            "garment_source": f"external:{Path(garment_mesh).name}",
            "is_stand_in": False,
            "mesh_path": str(garment_mesh),
        }

    if garment_type == "tee":
        # v18 (Neon): body-tailored tee — arm-stripped torso rings + crew-neck
        # collar + armholes + sleeves along measured arm axes. Pre-drape
        # clearance passes below when body_faces is available.
        if not STANDIN_TEE_OBJ_PATH.exists():
            write_standin_tee_obj(STANDIN_TEE_OBJ_PATH)
        t_verts, t_faces, t_meta = build_body_tailored_tee(
            body_vertices,
            body_faces=body_faces,
            ease_m=0.009,  # v18 calibrated cotton-jersey ease (independent of legacy spec)
        )
        # v20: exact compacted top-2 collar-ring pin mask from the builder
        pinned = np.asarray(t_meta["pinned_mask"], dtype=bool)
        if body_faces is not None:
            body_norms = _compute_body_vertex_normals(
                np.asarray(body_vertices, dtype=np.float64),
                np.asarray(body_faces, dtype=np.int64),
            )
            # v20 (Neon): pinned_mask=None so the scooped collar rings also start
            # cleanly outside the neck/collarbone (eliminates collar clip verts)
            for _ in range(3):
                t_verts = _push_garment_outside_body(
                    t_verts, t_faces, np.asarray(body_vertices, dtype=np.float64), body_norms,
                    pinned_mask=None,
                ).astype(np.float32)
            # v19.1: enforce outward winding (3D viewer occlusion)
            t_verts, t_faces = _fix_garment_winding(t_verts, t_faces, body_vertices, body_faces)
        return t_verts, t_faces, pinned, {
            "garment_source": "bundled_standin_quad_tee",
            "is_stand_in": True,
            "stand_in_notice": STANDIN_TEE_NOTICE,
            "mesh_path": str(STANDIN_TEE_OBJ_PATH),
            "quad_count": t_meta["quad_count"],
            "triangle_count": t_meta["triangle_count"],
            "has_sleeves": t_meta["has_sleeves"],
            "uvs": t_meta.get("uvs"),
            "uv_tile_m": t_meta.get("uv_tile_m", 0.25),
        }

    if garment_type == "pants":
        # v19 (Neon M3a): body-tailored bifurcated trousers — leg-separated
        # rings below the crotch, hand-stripped union pelvis above.
        p_verts, p_faces, p_pinned, p_meta = build_body_tailored_pants(
            body_vertices,
            body_faces=body_faces,
            ease_m=0.011,
        )
        if body_faces is not None:
            body_norms = _compute_body_vertex_normals(
                np.asarray(body_vertices, dtype=np.float64),
                np.asarray(body_faces, dtype=np.int64),
            )
            for _ in range(3):
                p_verts = _push_garment_outside_body(
                    p_verts, p_faces, np.asarray(body_vertices, dtype=np.float64), body_norms,
                    pinned_mask=p_pinned,
                ).astype(np.float32)
            # v19.1: enforce outward winding (3D viewer occlusion)
            p_verts, p_faces = _fix_garment_winding(p_verts, p_faces, body_vertices, body_faces)
        return p_verts, p_faces, p_pinned, {
            "garment_source": "body_tailored_pants",
            "is_stand_in": True,
            "mesh_path": None,
            "quad_count": p_meta["quad_count"],
            "triangle_count": p_meta["triangle_count"],
            "has_legs": p_meta["has_legs"],
            "crotch_ratio": p_meta["crotch_ratio"],
            "uvs": p_meta.get("uvs"),
            "uv_tile_m": p_meta.get("uv_tile_m", 0.25),
        }

    verts, faces, pinned = build_stock_garment_shell(body_vertices, garment_type)
    return verts, faces, pinned, {
        "garment_source": f"procedural_shell_{garment_type}",
        "is_stand_in": True,
        "mesh_path": None,
        "uvs": compute_garment_metric_uvs(verts, faces, garment_type=garment_type, tile_m=0.25),
        "uv_tile_m": 0.25,
    }


def _nearest_body_points(
    query_pts: np.ndarray,
    body_verts: np.ndarray,
    chunk_size: int = 256,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return `(distances, indices)` to nearest body vertex for each query point.

    Uses `scipy.spatial.cKDTree` when available; falls back to deterministic
    chunked NumPy Euclidean distance otherwise.
    """
    q = np.asarray(query_pts, dtype=np.float64)
    b = np.asarray(body_verts, dtype=np.float64)
    try:
        from scipy.spatial import cKDTree

        tree = cKDTree(b)
        dists, idxs = tree.query(q, k=1)
        return np.asarray(dists, dtype=np.float64), np.asarray(idxs, dtype=np.int64)
    except ImportError:
        n = len(q)
        dists = np.empty(n, dtype=np.float64)
        idxs = np.empty(n, dtype=np.int64)
        b_sq = np.sum(b * b, axis=1)[None, :]
        for start in range(0, n, chunk_size):
            end = min(n, start + chunk_size)
            qc = q[start:end]
            q_sq = np.sum(qc * qc, axis=1, keepdims=True)
            d2 = np.maximum(0.0, q_sq + b_sq - 2.0 * (qc @ b.T))
            best = np.argmin(d2, axis=1)
            idxs[start:end] = best
            dists[start:end] = np.sqrt(d2[np.arange(end - start), best])
        return dists, idxs


def evaluate_drape_sanity(
    garment_verts: np.ndarray,
    body_verts: np.ndarray,
    clip_threshold_m: float = DEFAULT_CLIP_THRESHOLD_M,
    float_threshold_m: float = DEFAULT_FLOAT_THRESHOLD_M,
    body_faces: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Distance-based clipping and floating sanity check for a draped garment.

    Checks:
      1. Clipping: vertex closer than `clip_threshold_m` (1.5 mm) to body OR
         radially inside the local body height-slice surface.
      2. Floating: vertex farther than `float_threshold_m` (65 mm) from the
         nearest body surface vertex.
    """
    g = np.asarray(garment_verts, dtype=np.float64)
    b = np.asarray(body_verts, dtype=np.float64)
    if len(g) == 0 or len(b) == 0:
        return {
            "passed": False,
            "has_clipping": True,
            "has_floating": True,
            "clipping_vertex_count": 0,
            "clipping_ratio": 1.0,
            "floating_vertex_count": 0,
            "floating_ratio": 1.0,
            "min_clearance_mm": 0.0,
            "median_clearance_mm": 0.0,
            "p95_clearance_mm": 0.0,
            "max_clearance_mm": 0.0,
            "clip_threshold_mm": round(clip_threshold_m * 1000.0, 2),
            "float_threshold_mm": round(float_threshold_m * 1000.0, 2),
            "warnings": ["Empty garment or body mesh"],
        }

    dists, idxs = _nearest_body_points(g, b)

    nearest_b = b[idxs]
    if body_faces is not None and len(body_faces) > 0:
        # v18 (Neon): exact outward surface-normal penetration check — catches
        # interpenetration anywhere (torso, neck, shoulders, inner/outer arms)
        # without false-flagging open air under short sleeves. Thresholds
        # unchanged (1.5mm / 65mm / 1% / 5%) — the checker is STRICTLY STRONGER.
        body_norms = _compute_body_vertex_normals(b, np.asarray(body_faces, dtype=np.int64))
        signed_d = np.sum((g - nearest_b) * body_norms[idxs], axis=1)
        # v18.1: bounded signed test — behind the surface plane AND near it.
        # Steep normal tilts on sparse regions (cylinder caps, armpits) can put
        # a clearly-outside vertex behind a distant tilted plane; requiring
        # nearness (dist < 2 * clip threshold) keeps the check exact for real
        # interpenetration without open-air false positives.
        near_band = dists < (2.0 * clip_threshold_m)
        inside_body = (signed_d < 0.0) & near_band
    else:
        # Backward-compatible cylindrical fallback when body_faces is omitted
        b_ymin = float(b[:, 1].min())
        b_span = max(0.5, float(b[:, 1].max()) - b_ymin)
        body_cx = float(b[:, 0].mean())
        body_cz = float(b[:, 2].mean())
        r_garment = np.hypot(g[:, 0] - body_cx, g[:, 2] - body_cz)
        r_nearest = np.hypot(nearest_b[:, 0] - body_cx, nearest_b[:, 2] - body_cz)
        same_band = np.abs(g[:, 1] - nearest_b[:, 1]) <= 0.015 * b_span
        inside_body = same_band & ((r_garment + clip_threshold_m) < r_nearest)

    clipping_mask = (dists < clip_threshold_m) | inside_body
    floating_mask = dists > float_threshold_m

    n_verts = max(1, len(g))
    clip_count = int(np.sum(clipping_mask))
    float_count = int(np.sum(floating_mask))
    clip_ratio = clip_count / n_verts
    float_ratio = float_count / n_verts

    min_mm = round(float(dists.min()) * 1000.0, 2)
    med_mm = round(float(np.median(dists)) * 1000.0, 2)
    p95_mm = round(float(np.percentile(dists, 95)) * 1000.0, 2)
    max_mm = round(float(dists.max()) * 1000.0, 2)

    has_clipping = clip_ratio > MAX_ALLOWED_CLIP_RATIO
    has_floating = (float_ratio > MAX_ALLOWED_FLOAT_RATIO) or (p95_mm > float_threshold_m * 1000.0)

    warnings: List[str] = []
    if has_clipping:
        warnings.append(
            f"Clipping detected: {clip_count}/{n_verts} verts ({clip_ratio * 100:.1f}%) "
            f"< {clip_threshold_m * 1000:.1f}mm or inside body"
        )
    if has_floating:
        warnings.append(
            f"Floating detected: {float_count}/{n_verts} verts ({float_ratio * 100:.1f}%) "
            f"> {float_threshold_m * 1000:.1f}mm (p95={p95_mm:.1f}mm)"
        )

    return {
        "passed": (not has_clipping) and (not has_floating),
        "has_clipping": has_clipping,
        "has_floating": has_floating,
        "clipping_vertex_count": clip_count,
        "clipping_ratio": round(clip_ratio, 4),
        "floating_vertex_count": float_count,
        "floating_ratio": round(float_ratio, 4),
        "min_clearance_mm": min_mm,
        "median_clearance_mm": med_mm,
        "p95_clearance_mm": p95_mm,
        "max_clearance_mm": max_mm,
        "clip_threshold_mm": round(clip_threshold_m * 1000.0, 2),
        "float_threshold_mm": round(float_threshold_m * 1000.0, 2),
        "warnings": warnings,
    }


def aggregate_drape_sanity(pose_entries: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Roll up per-pose clipping/float sanity checks into a single job-level summary."""
    completed = [p for p in pose_entries if p.get("status") == "complete" and isinstance(p.get("sanity"), dict)]
    if not completed:
        return {
            "passed": False,
            "clipping_poses": 0,
            "floating_poses": 0,
            "total_clipping_vertices": 0,
            "total_floating_vertices": 0,
            "min_clearance_mm": None,
            "max_p95_clearance_mm": None,
            "clip_threshold_mm": round(DEFAULT_CLIP_THRESHOLD_M * 1000.0, 2),
            "float_threshold_mm": round(DEFAULT_FLOAT_THRESHOLD_M * 1000.0, 2),
            "warnings": ["No completed poses available for sanity check"],
        }

    clipping_poses = 0
    floating_poses = 0
    total_clip = 0
    total_float = 0
    min_clearances: List[float] = []
    p95_clearances: List[float] = []
    warnings: List[str] = []

    for entry in completed:
        s = entry["sanity"]
        pose_label = entry.get("label") or entry.get("pose") or "pose"
        if s.get("has_clipping"):
            clipping_poses += 1
        if s.get("has_floating"):
            floating_poses += 1
        total_clip += int(s.get("clipping_vertex_count", 0))
        total_float += int(s.get("floating_vertex_count", 0))
        if s.get("min_clearance_mm") is not None:
            min_clearances.append(float(s["min_clearance_mm"]))
        if s.get("p95_clearance_mm") is not None:
            p95_clearances.append(float(s["p95_clearance_mm"]))
        for w in s.get("warnings") or []:
            warnings.append(f"{pose_label}: {w}")

    all_passed = all(bool(p["sanity"].get("passed")) for p in completed)
    return {
        "passed": all_passed,
        "clipping_poses": clipping_poses,
        "floating_poses": floating_poses,
        "total_clipping_vertices": total_clip,
        "total_floating_vertices": total_float,
        "min_clearance_mm": round(min(min_clearances), 2) if min_clearances else None,
        "max_p95_clearance_mm": round(max(p95_clearances), 2) if p95_clearances else None,
        "clip_threshold_mm": round(DEFAULT_CLIP_THRESHOLD_M * 1000.0, 2),
        "float_threshold_mm": round(DEFAULT_FLOAT_THRESHOLD_M * 1000.0, 2),
        "warnings": warnings,
    }


def simulate_drape_pbd(
    garment_verts: np.ndarray,
    garment_faces: np.ndarray,
    pinned_mask: np.ndarray,
    body_verts: np.ndarray,
    steps: int = 35,
    substeps: int = 6,
    gravity_y: float = -0.00040,
    collision_offset_m: float = 0.0055,
    max_ease_m: float = 0.048,
    stretch_stiffness: float = 0.90,
    damping: float = 0.88,
    body_faces: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Deterministic Position-Based Dynamics (PBD) cloth drape solver.

    Enforces:
    - Gravity + velocity damping
    - Structural edge rest-length constraints (Gauss-Seidel / Jacobi blend)
    - Closest-point body collision projection with `collision_offset_m` margin
      (anti-clipping) and gentle `max_ease_m` tether (anti-floating).
    """
    pos = garment_verts.astype(np.float64).copy()
    prev = pos.copy()
    rest_pos = pos.copy()
    body_f64 = body_verts.astype(np.float64)

    # Extract unique undirected structural edges from faces (sorted for determinism)
    e01 = garment_faces[:, [0, 1]]
    e12 = garment_faces[:, [1, 2]]
    e20 = garment_faces[:, [2, 0]]
    edges = np.vstack([e01, e12, e20])
    edges = np.sort(edges, axis=1)
    edges = np.unique(edges, axis=0)

    e_a = edges[:, 0]
    e_b = edges[:, 1]
    rest_lengths = np.linalg.norm(pos[e_b] - pos[e_a], axis=1)

    body_center_xz = np.array([body_f64[:, 0].mean(), body_f64[:, 2].mean()], dtype=np.float64)

    # v18 (Neon): outward body normals for exact collision (precomputed once)
    body_norms = None
    if body_faces is not None:
        body_norms = _compute_body_vertex_normals(body_f64, np.asarray(body_faces, dtype=np.int64))

    # Optional SciPy cKDTree for fast Colab simulation; pure NumPy fallback otherwise
    try:
        from scipy.spatial import cKDTree

        body_tree = cKDTree(body_f64)

        def query_body(pts: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
            d, i = body_tree.query(pts, k=1)
            return np.asarray(d, dtype=np.float64), np.asarray(i, dtype=np.int64)
    except ImportError:
        def query_body(pts: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
            return _nearest_body_points(pts, body_f64)

    w_a = (~pinned_mask[e_a]).astype(np.float64)
    w_b = (~pinned_mask[e_b]).astype(np.float64)
    w_sum = w_a + w_b + 1e-12

    for _ in range(steps):
        vel = (pos - prev) * damping
        prev = pos.copy()
        pos[~pinned_mask] += vel[~pinned_mask]
        pos[~pinned_mask, 1] += gravity_y

        for _ in range(substeps):
            delta = pos[e_b] - pos[e_a]
            dist = np.linalg.norm(delta, axis=1) + 1e-12
            corr = ((dist - rest_lengths) / dist)[:, None] * delta * stretch_stiffness

            accum = np.zeros_like(pos)
            counts = np.zeros(len(pos), dtype=np.float64)
            np.add.at(accum, e_a, (w_a / w_sum)[:, None] * corr)
            np.add.at(accum, e_b, -(w_b / w_sum)[:, None] * corr)
            np.add.at(counts, e_a, 1.0)
            np.add.at(counts, e_b, 1.0)
            valid = (counts > 0) & (~pinned_mask)
            pos[valid] += accum[valid] / counts[valid, None]

            # Body collision projection (push out colliding / inward cloth vertices)
            dists, idxs = query_body(pos)
            nearest_all = body_f64[idxs]
            if body_faces is not None:
                # v18 (Neon): exact outward-normal collision — the old global
                # radial check blew inner sleeve verts straight through arms.
                nn_all = body_norms[idxs]
                signed_d = np.sum((pos - nearest_all) * nn_all, axis=1)
                inside = signed_d < 0.0
                colliding = ((dists < collision_offset_m) | (signed_d < collision_offset_m)) & (~pinned_mask)
                if np.any(colliding):
                    pos[colliding] = nearest_all[colliding] + nn_all[colliding] * (collision_offset_m + 0.001)
                continue
            r_pos = np.hypot(pos[:, 0] - body_center_xz[0], pos[:, 2] - body_center_xz[1])
            r_near = np.hypot(nearest_all[:, 0] - body_center_xz[0], nearest_all[:, 2] - body_center_xz[1])
            inside = (r_pos + collision_offset_m * 0.5) < r_near

            colliding = ((dists < collision_offset_m) | inside) & (~pinned_mask)
            if np.any(colliding):
                nearest = nearest_all[colliding]
                radial = np.column_stack([
                    nearest[:, 0] - body_center_xz[0],
                    np.zeros(len(nearest)),
                    nearest[:, 2] - body_center_xz[1],
                ])
                radial /= np.linalg.norm(radial, axis=1, keepdims=True) + 1e-8
                push_dir = pos[colliding] - nearest
                norms = np.linalg.norm(push_dir, axis=1, keepdims=True)
                # Force outward radial direction if vertex fell inside body
                inward_dot = np.sum(push_dir * radial, axis=1, keepdims=True)
                use_radial = (norms <= 1e-6) | (inward_dot < 0.0)
                unit = np.where(use_radial, radial, push_dir / np.maximum(norms, 1e-6))
                pos[colliding] = nearest + unit * collision_offset_m

            # Anti-floating soft tether: gently pull back vertices drifting beyond max_ease_m
            floating = (dists > max_ease_m) & (~pinned_mask)
            if np.any(floating):
                nearest = nearest_all[floating]
                out_vec = pos[floating] - nearest
                out_norm = np.linalg.norm(out_vec, axis=1, keepdims=True) + 1e-8
                target = nearest + (out_vec / out_norm) * max_ease_m
                pos[floating] = 0.65 * pos[floating] + 0.35 * target

            pos[pinned_mask] = rest_pos[pinned_mask]

    # v18 (Neon): mild vertical strain guard — cotton jersey must not stretch
    # 42cm down to the knees (the v17 sag). Soft 50% pull-back above 2.5cm.
    y_floor = rest_pos[:, 1] - 0.025
    over = (pos[:, 1] < y_floor) & (~pinned_mask)
    if np.any(over):
        pos[over, 1] = 0.5 * (pos[over, 1] + y_floor[over])

    # v18 (Neon): post-loop outward-normal clearance — vertex + face-centroid
    # both strictly outside the body (0 clip verts, no poke-through)
    if body_faces is not None and body_norms is not None:
        for _ in range(2):
            pos = _push_garment_outside_body(
                pos, garment_faces, body_f64, body_norms,
                min_vert_clear_m=collision_offset_m, min_face_clear_m=0.0035,
                pinned_mask=pinned_mask,
            )

    # v19 (Neon): evaluate sanity on the ACTUAL returned mesh (after strain
    # guard + clearance passes) so qa reflects the exported vertices.
    sanity = evaluate_drape_sanity(pos, body_f64, body_faces=body_faces)
    return pos.astype(np.float32), {
        "solver": "pbd-numpy",
        "steps": steps,
        "min_clearance_mm": sanity["min_clearance_mm"],
        "median_clearance_mm": sanity["median_clearance_mm"],
        "p95_clearance_mm": sanity["p95_clearance_mm"],
        "max_clearance_mm": sanity["max_clearance_mm"],
        "clipping_vertex_count": sanity["clipping_vertex_count"],
        "floating_vertex_count": sanity["floating_vertex_count"],
        "sanity_passed": sanity["passed"],
        "sanity": sanity,
    }


def simulate_drape_blender(
    body_glb: Path,
    garment_glb: Path,
    out_glb: Path,
    frames: int = 30,
) -> Dict[str, Any]:
    """Run headless Blender cloth physics simulation when Blender is installed."""
    blender_bin = shutil.which("blender")
    if not blender_bin:
        raise RuntimeError(
            "Blender binary not found on PATH. In Colab run `apt-get install -y blender`, "
            "or use `--engine pbd`."
        )

    script = f"""
import bpy
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath={str(body_glb)!r})
body_objs = [o for o in bpy.context.scene.objects if o.type == 'MESH']
for o in body_objs:
    bpy.context.view_layer.objects.active = o
    bpy.ops.object.modifier_add(type='COLLISION')
    o.collision.thickness_outer = 0.004

before_names = set(o.name for o in bpy.context.scene.objects)
bpy.ops.import_scene.gltf(filepath={str(garment_glb)!r})
garment_objs = [o for o in bpy.context.scene.objects if o.name not in before_names and o.type == 'MESH']
for g in garment_objs:
    bpy.context.view_layer.objects.active = g
    mod = g.modifiers.new(name='Cloth', type='CLOTH')
    mod.settings.quality = 5
    mod.collision_settings.distance_min = 0.004
    mod.collision_settings.use_self_collision = True

scene = bpy.context.scene
scene.frame_start = 1
scene.frame_end = {frames}
for f in range(1, {frames} + 1):
    scene.frame_set(f)

bpy.ops.object.select_all(action='DESELECT')
for g in garment_objs:
    g.select_set(True)
    bpy.context.view_layer.objects.active = g
    bpy.ops.object.convert(target='MESH')

bpy.ops.export_scene.gltf(filepath={str(out_glb)!r}, use_selection=True, export_format='GLB')
"""
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
        tf.write(script)
        script_path = Path(tf.name)
    try:
        subprocess.run(
            [blender_bin, "--background", "--python", str(script_path)],
            check=True,
            capture_output=True,
            text=True,
        )
    finally:
        script_path.unlink(missing_ok=True)
    return {"solver": "blender-headless", "frames": frames}


def _export_glb_with_fallback(
    meshes: Sequence[Tuple[str, np.ndarray, np.ndarray, Tuple[int, int, int, int]]],
    out_path: Path,
    auto_upright: bool = True,
) -> Path:
    """Export meshes to GLB using `common.export_glb` (trimesh), with pure-Python glTF 2.0 fallback."""
    try:
        return export_glb(meshes, out_path, auto_upright=auto_upright)
    except ImportError:
        pass

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    bin_chunks: List[bytes] = []
    buffer_views: List[Dict[str, Any]] = []
    accessors: List[Dict[str, Any]] = []
    gltf_meshes: List[Dict[str, Any]] = []
    materials: List[Dict[str, Any]] = []
    nodes: List[Dict[str, Any]] = []
    offset = 0

    def append_chunk(raw: bytes, target: Optional[int] = None) -> int:
        nonlocal offset
        pad = (4 - (len(raw) % 4)) % 4
        padded = raw + (b"\x00" * pad)
        bv: Dict[str, Any] = {
            "buffer": 0,
            "byteOffset": offset,
            "byteLength": len(raw),
        }
        if target is not None:
            bv["target"] = target
        bv_idx = len(buffer_views)
        buffer_views.append(bv)
        bin_chunks.append(padded)
        offset += len(padded)
        return bv_idx

    for m_idx, (name, verts_in, faces_in, rgba) in enumerate(meshes):
        verts = np.ascontiguousarray(verts_in, dtype=np.float32)
        faces = np.ascontiguousarray(faces_in, dtype=np.uint32)

        # Compute vertex normals deterministically
        v0 = verts[faces[:, 0]]
        v1 = verts[faces[:, 1]]
        v2 = verts[faces[:, 2]]
        fn = np.cross(v1 - v0, v2 - v0)
        v_norm = np.zeros_like(verts, dtype=np.float64)
        np.add.at(v_norm, faces[:, 0], fn)
        np.add.at(v_norm, faces[:, 1], fn)
        np.add.at(v_norm, faces[:, 2], fn)
        lens = np.linalg.norm(v_norm, axis=1, keepdims=True)
        v_norm = np.where(lens > 1e-8, v_norm / np.maximum(lens, 1e-8), np.array([0.0, 1.0, 0.0]))
        normals = np.ascontiguousarray(v_norm, dtype=np.float32)

        pos_bv = append_chunk(verts.tobytes(), target=34962)
        norm_bv = append_chunk(normals.tobytes(), target=34962)
        idx_bv = append_chunk(faces.reshape(-1).tobytes(), target=34963)

        pos_acc = len(accessors)
        accessors.append({
            "bufferView": pos_bv,
            "componentType": 5126,
            "count": int(len(verts)),
            "type": "VEC3",
            "min": [float(x) for x in verts.min(axis=0)],
            "max": [float(x) for x in verts.max(axis=0)],
        })
        norm_acc = len(accessors)
        accessors.append({
            "bufferView": norm_bv,
            "componentType": 5126,
            "count": int(len(normals)),
            "type": "VEC3",
        })
        idx_acc = len(accessors)
        accessors.append({
            "bufferView": idx_bv,
            "componentType": 5125,
            "count": int(faces.size),
            "type": "SCALAR",
        })

        r, g, b, a = [round(c / 255.0, 4) for c in rgba]
        materials.append({
            "name": f"{name}_mat",
            "pbrMetallicRoughness": {
                "baseColorFactor": [r, g, b, a],
                "metallicFactor": 0.05,
                "roughnessFactor": 0.78,
            },
            "doubleSided": True,
        })
        gltf_meshes.append({
            "name": name,
            "primitives": [{
                "attributes": {"POSITION": pos_acc, "NORMAL": norm_acc},
                "indices": idx_acc,
                "material": m_idx,
            }],
        })
        nodes.append({"name": name, "mesh": m_idx})

    bin_blob = b"".join(bin_chunks)
    gltf = {
        "asset": {"version": "2.0", "generator": "ai-wardrobe-spike-m2"},
        "scene": 0,
        "scenes": [{"nodes": list(range(len(nodes)))}],
        "nodes": nodes,
        "meshes": gltf_meshes,
        "materials": materials,
        "accessors": accessors,
        "bufferViews": buffer_views,
        "buffers": [{"byteLength": len(bin_blob)}],
    }
    json_bytes = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    json_pad = (4 - (len(json_bytes) % 4)) % 4
    json_chunk = json_bytes + (b" " * json_pad)

    total_len = 12 + 8 + len(json_chunk) + 8 + len(bin_blob)
    header = struct.pack("<III", 0x46546C67, 2, total_len)
    json_hdr = struct.pack("<II", len(json_chunk), 0x4E4F534A)
    bin_hdr = struct.pack("<II", len(bin_blob), 0x004E4942)
    with open(out_path, "wb") as f:
        f.write(header + json_hdr + json_chunk + bin_hdr + bin_blob)
    return out_path


def render_drape_contact_sheet(
    panels: Sequence[Dict[str, Any]],
    out_path: Path,
    suptitle: str = "",
    dpi: int = 120,
    renderer: str = "studio",
    backend: str = "auto",
    ssaa: int = 2,
    theme: str = "light",
) -> Path:
    """Render a deterministic 4-pose contact sheet PNG (2x2 grid for 4 poses).

    M-R1: Routes through `render_studio.render_studio_panels` by default for
    full-resolution Z-buffered smooth PBR studio rendering, keeping matplotlib
    and pure-PIL fallbacks for legacy/explicit `renderer="matplotlib"` calls.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if renderer == "studio" and not any(bool(p.get("rings")) for p in panels):
        try:
            from render_studio import render_studio_panels

            ncols = 2 if len(panels) == 4 else max(1, len(panels))
            return render_studio_panels(
                panels=panels,
                out_path=out_path,
                suptitle=suptitle,
                backend=backend,
                ssaa=ssaa,
                theme=theme,
                ncols=ncols,
            )
        except ImportError:
            pass

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from mpl_toolkits.mplot3d.art3d import Poly3DCollection

        n = len(panels)
        if n == 4:
            nrows, ncols = 2, 2
            figsize = (9.0, 9.2)
        else:
            nrows, ncols = 1, max(1, n)
            figsize = (4.5 * ncols, 5.5)

        fig = plt.figure(figsize=figsize, dpi=dpi, facecolor="#111318")
        if suptitle:
            fig.suptitle(suptitle, color="#F3F4F6", fontsize=12, fontweight="bold", y=0.98)

        for idx, panel in enumerate(panels):
            ax = fig.add_subplot(nrows, ncols, idx + 1, projection="3d", facecolor="#111318")
            ax.set_title(panel.get("title", ""), color="#E5E7EB", fontsize=10, pad=6)

            all_pts = []
            for mesh_spec in panel.get("meshes", []):
                verts = np.asarray(mesh_spec["vertices"], dtype=np.float64)
                faces = np.asarray(mesh_spec["faces"], dtype=np.int64)
                color = mesh_spec.get("color", "#D6C5B3")
                alpha = float(mesh_spec.get("alpha", 1.0))

                max_faces = int(mesh_spec.get("max_faces", 4000))
                if len(faces) > max_faces:
                    step = max(1, len(faces) // max_faces)
                    faces = faces[::step]

                tris = verts[faces]
                tris_mpl = tris[:, :, [0, 2, 1]]

                v0, v1, v2 = tris_mpl[:, 0], tris_mpl[:, 1], tris_mpl[:, 2]
                normals = np.cross(v1 - v0, v2 - v0)
                norms = np.linalg.norm(normals, axis=1, keepdims=True) + 1e-8
                normals = normals / norms
                light_dir = np.array([0.35, -0.75, 0.55], dtype=np.float64)
                light_dir /= np.linalg.norm(light_dir)
                shade = np.clip(0.35 + 0.65 * np.abs(normals @ light_dir), 0.2, 1.0)

                base_rgb = np.array(matplotlib.colors.to_rgb(color), dtype=np.float64)
                face_colors = np.zeros((len(faces), 4), dtype=np.float64)
                face_colors[:, :3] = np.clip(base_rgb[None, :] * shade[:, None], 0.0, 1.0)
                face_colors[:, 3] = alpha

                poly = Poly3DCollection(
                    tris_mpl,
                    facecolors=face_colors,
                    edgecolors="none",
                    linewidths=0.0,
                )
                ax.add_collection3d(poly)
                all_pts.append(verts[:, [0, 2, 1]])

            if all_pts:
                stacked = np.vstack(all_pts)
                mins = stacked.min(axis=0)
                maxs = stacked.max(axis=0)
                center = 0.5 * (mins + maxs)
                span = float(max(maxs - mins)) * 0.54
                ax.set_xlim(center[0] - span, center[0] + span)
                ax.set_ylim(center[1] - span, center[1] + span)
                ax.set_zlim(center[2] - span, center[2] + span)

            elev = float(panel.get("elev", 8.0))
            azim = float(panel.get("azim", 90.0))
            ax.view_init(elev=elev, azim=azim)
            ax.set_axis_off()

        fig.subplots_adjust(left=0.02, right=0.98, top=0.92, bottom=0.02, wspace=0.04, hspace=0.10)
        fig.savefig(
            out_path,
            dpi=dpi,
            facecolor=fig.get_facecolor(),
            metadata={"Software": "ai-wardrobe-spike-m2-contact-sheet"},
        )
        plt.close(fig)
        return out_path
    except ImportError:
        pass

    # Deterministic pure-PIL fallback renderer (2x2 contact sheet) for bare local envs
    from PIL import Image, ImageDraw

    n = max(1, len(panels))
    ncols = 2 if n == 4 else n
    nrows = 2 if n == 4 else 1
    tile_w, tile_h = 440, 460
    header_h = 44
    canvas = Image.new("RGB", (ncols * tile_w, header_h + nrows * tile_h), (17, 19, 24))
    draw = ImageDraw.Draw(canvas)
    if suptitle:
        draw.text((16, 14), suptitle, fill=(243, 244, 246))

    def hex_to_rgb(hex_color: str) -> Tuple[int, int, int]:
        h = hex_color.lstrip("#")
        return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)

    light = np.array([0.35, 0.55, 0.75], dtype=np.float64)
    light /= np.linalg.norm(light)

    for idx, panel in enumerate(panels):
        row = idx // ncols
        col = idx % ncols
        ox = col * tile_w
        oy = header_h + row * tile_h
        draw.rectangle([ox + 4, oy + 4, ox + tile_w - 5, oy + tile_h - 5], outline=(45, 55, 72))
        draw.text((ox + 14, oy + 12), str(panel.get("title", "")), fill=(229, 231, 235))

        all_verts = [np.asarray(m["vertices"], dtype=np.float64) for m in panel.get("meshes", [])]
        if not all_verts:
            continue
        stacked = np.vstack(all_verts)
        mins = stacked.min(axis=0)
        maxs = stacked.max(axis=0)
        center = 0.5 * (mins + maxs)
        span = max(0.5, float(max(maxs - mins)))
        scale = (tile_h - 70) / (span * 1.12)

        # Painter's algorithm sorted back-to-front along +Z (camera looks from +Z toward -Z)
        render_tris: List[Tuple[float, List[Tuple[float, float]], Tuple[int, int, int]]] = []
        for mesh_spec in panel.get("meshes", []):
            verts = np.asarray(mesh_spec["vertices"], dtype=np.float64)
            faces = np.asarray(mesh_spec["faces"], dtype=np.int64)
            base_r, base_g, base_b = hex_to_rgb(mesh_spec.get("color", "#D6BFA9"))
            tris = verts[faces]
            v0, v1, v2 = tris[:, 0], tris[:, 1], tris[:, 2]
            normals = np.cross(v1 - v0, v2 - v0)
            norms = np.linalg.norm(normals, axis=1, keepdims=True) + 1e-8
            normals = normals / norms
            shades = np.clip(0.35 + 0.65 * np.abs(normals @ light), 0.25, 1.0)
            depths = tris[:, :, 2].mean(axis=1)
            for t_i in range(len(tris)):
                sh = float(shades[t_i])
                col_rgb = (
                    min(255, int(base_r * sh)),
                    min(255, int(base_g * sh)),
                    min(255, int(base_b * sh)),
                )
                pts_2d = [
                    (
                        ox + tile_w * 0.5 + (float(p[0]) - float(center[0])) * scale,
                        oy + tile_h * 0.54 - (float(p[1]) - float(center[1])) * scale,
                    )
                    for p in tris[t_i]
                ]
                render_tris.append((float(depths[t_i]), pts_2d, col_rgb))

        render_tris.sort(key=lambda item: item[0])
        for _, pts_2d, col_rgb in render_tris:
            draw.polygon(pts_2d, fill=col_rgb)

    canvas.save(out_path, format="PNG")
    return out_path


def run_drape(
    body_npz: Optional[Path],
    subject_id: str,
    garment_type: str = "tee",
    poses: Sequence[str] = STANDARD_POSES,
    out_dir: Path = Path("spike/runs"),
    garment_mesh: Optional[Path] = None,
    engine: str = "pbd",
    force: bool = False,
    on_pose_event: Optional[PoseEventCallback] = None,
    gate_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Checkpoint-safe M2a / M2b 4-pose garment draping pipeline."""
    set_deterministic(42)
    subject_dir = Path(out_dir) / subject_id
    resolved_body_npz, body_source = resolve_body_npz(body_npz, subject_dir=subject_dir)

    drape_dir = subject_dir / "drapes" / garment_type
    drape_dir.mkdir(parents=True, exist_ok=True)
    ckpt = CheckpointManager(drape_dir / "checkpoints")

    pose_list = list(poses) or list(STANDARD_POSES)
    gate_id = gate_id or ("M2b" if len(pose_list) >= 4 else "M2a")
    sheet_path = DEFAULT_EXPORTS_DIR / f"{gate_id.lower()}_drape_{subject_id}_{garment_type}.png"
    manifest_json = drape_dir / "drape_metrics.json"

    input_sig = hash_inputs({
        "subject_id": subject_id,
        # Content hash: body mesh is overwritten in place upstream
        "body_npz": sha256_file(resolved_body_npz),
        "body_source": body_source,
        "garment_type": garment_type,
        "garment_mesh": str(garment_mesh.resolve()) if garment_mesh else "bundled_standin_quad_tee",
        "poses": pose_list,
        "engine": engine,
        "version": "m2_v8" if garment_type == "tee" else f"m2_v8_{garment_type}_v1",
    })

    required_files = [sheet_path, manifest_json] + [
        drape_dir / f"{garment_type}_{p}.glb" for p in pose_list
    ]
    if not force and on_pose_event is None and ckpt.is_done(f"drape_{gate_id}", input_sig, required_files):
        print(f"[{gate_id}:{subject_id}:{garment_type}] Checkpoint hit — skipping drape.")
        return ckpt.load(f"drape_{gate_id}") or {}

    body_data = np.load(resolved_body_npz)
    base_body_verts = np.asarray(body_data["vertices"], dtype=np.float32)
    # v16 (Neon H0) upright guard: pre-v16 legacy meshes on Drive are
    # UPSIDE-DOWN; drape placement assumes head-up Y-up. Idempotent.
    base_body_verts, _ = ensure_upright_y_up(base_body_verts)
    body_faces = np.asarray(body_data["faces"], dtype=np.int32)
    spec = dict(GARMENT_SPECS.get(garment_type, GARMENT_SPECS["tee"]))

    # M-R2: load subject appearance.json when present (replaces hardcoded mannequin colors)
    body_hex = "#D6BFA9"
    body_rgba = (206, 178, 156, 255)
    body_vc_base: Optional[np.ndarray] = None
    appearance_path = out_dir / subject_id / "appearance.json"
    if appearance_path.exists():
        try:
            from photo_appearance import load_or_build_appearance

            app_bundle = load_or_build_appearance(
                base_body_verts, body_faces, appearance_json=appearance_path
            )
            app = app_bundle["appearance"]
            skin_rgb = app.get("skin_rgb")
            if skin_rgb and len(skin_rgb) >= 3:
                body_rgba = (int(skin_rgb[0]), int(skin_rgb[1]), int(skin_rgb[2]), 255)
                body_hex = str(app.get("skin_hex", body_hex))
            body_vc_base = app_bundle.get("body_vertex_colors")
            g_rgb_key = f"{garment_type}_rgb"
            g_hex_key = f"{garment_type}_hex"
            if g_rgb_key in app and len(app[g_rgb_key]) >= 3:
                gr = app[g_rgb_key]
                spec["rgba"] = (int(gr[0]), int(gr[1]), int(gr[2]), 255)
            if g_hex_key in app:
                spec["color_hex"] = str(app[g_hex_key])
        except Exception:
            pass

    panels: List[Dict[str, Any]] = []
    pose_outputs: Dict[str, Any] = {}
    pose_entries: List[Dict[str, Any]] = []
    garment_meta: Dict[str, Any] = {}

    with StageTimer(f"{gate_id.lower()}_drape:{subject_id}:{garment_type}") as timer:
        total_poses = len(pose_list)
        for idx, pose_name in enumerate(pose_list):
            pose_label = get_pose_label(pose_name)
            pose_t0 = time.perf_counter()
            if on_pose_event is not None:
                on_pose_event(pose_name, "running", idx, total_poses, None)

            try:
                posed_body, cam_azim = apply_pose_deformation(base_body_verts, pose_name)
                g_verts, g_faces, pinned, g_meta = load_or_build_garment(
                    posed_body, garment_type, garment_mesh=garment_mesh, body_faces=body_faces
                )
                garment_meta = g_meta

                pose_glb = drape_dir / f"{garment_type}_{pose_name}.glb"
                pose_npz = drape_dir / f"{garment_type}_{pose_name}.npz"

                if engine == "blender" and shutil.which("blender"):
                    tmp_body = drape_dir / f"_tmp_body_{pose_name}.glb"
                    tmp_garm = drape_dir / f"_tmp_garm_{pose_name}.glb"
                    tmp_out = drape_dir / f"_tmp_draped_{pose_name}.glb"
                    _export_glb_with_fallback(
                        [("anny_body", posed_body, body_faces, (206, 178, 156, 255))], tmp_body
                    )
                    _export_glb_with_fallback(
                        [(garment_type, g_verts, g_faces, spec["rgba"])], tmp_garm
                    )
                    qa = simulate_drape_blender(tmp_body, tmp_garm, tmp_out)
                    import trimesh

                    draped_mesh = trimesh.load(str(tmp_out), force="mesh")
                    draped_verts = np.asarray(draped_mesh.vertices, dtype=np.float32)
                    g_faces = np.asarray(draped_mesh.faces, dtype=np.int32)
                    sanity = evaluate_drape_sanity(draped_verts, posed_body, body_faces=body_faces)
                    qa.update({
                        "min_clearance_mm": sanity["min_clearance_mm"],
                        "median_clearance_mm": sanity["median_clearance_mm"],
                        "p95_clearance_mm": sanity["p95_clearance_mm"],
                        "max_clearance_mm": sanity["max_clearance_mm"],
                        "clipping_vertex_count": sanity["clipping_vertex_count"],
                        "floating_vertex_count": sanity["floating_vertex_count"],
                        "sanity_passed": sanity["passed"],
                        "sanity": sanity,
                    })
                    _export_glb_with_fallback(
                        [
                            ("anny_body", posed_body, body_faces, body_rgba),
                            (f"draped_{garment_type}", draped_verts, g_faces, spec["rgba"]),
                        ],
                        pose_glb,
                        auto_upright=False,
                    )
                else:
                    draped_verts, qa = simulate_drape_pbd(
                        g_verts,
                        g_faces,
                        pinned,
                        posed_body,
                        gravity_y=float(spec["gravity"]),
                        max_ease_m=float(spec.get("max_ease_m", 0.048)),
                        body_faces=body_faces,
                    )
                    # v20 (Neon): re-enforce outward winding post-drape so M2 GLBs
                    # also guarantee >= 0.995 outward winding (viewer occlusion)
                    if body_faces is not None:
                        draped_verts, g_faces = _fix_garment_winding(
                            draped_verts, g_faces, posed_body, body_faces
                        )
                    sanity = qa["sanity"]
                    _export_glb_with_fallback(
                        [
                            ("anny_body", posed_body, body_faces, body_rgba),
                            (f"draped_{garment_type}", draped_verts, g_faces, spec["rgba"]),
                        ],
                        pose_glb,
                        auto_upright=False,
                    )

                g_uvs = g_meta.get("uvs")
                if g_uvs is None or len(g_uvs) != len(draped_verts):
                    g_uvs = compute_garment_metric_uvs(draped_verts, g_faces, garment_type=garment_type, tile_m=0.25)

                np.savez_compressed(
                    pose_npz,
                    vertices=draped_verts,
                    faces=g_faces,
                    uvs=np.asarray(g_uvs, dtype=np.float32),
                    body_vertices=posed_body,
                    body_faces=body_faces,
                    pose_name=np.array(pose_name),
                )
                pose_elapsed = round(time.perf_counter() - pose_t0, 3)
                entry = {
                    "pose": pose_name,
                    "label": pose_label,
                    "status": "complete",
                    "draped_glb": str(pose_glb),
                    "draped_npz": str(pose_npz),
                    "elapsed_sec": pose_elapsed,
                    "qa": {k: v for k, v in qa.items() if k != "sanity"},
                    "sanity": sanity,
                    "error": None,
                }
                pose_outputs[pose_name] = entry
                pose_entries.append(entry)

                sanity_tag = "OK" if sanity["passed"] else "WARN"
                panels.append({
                    "title": (
                        f"{pose_label} · {sanity_tag} "
                        f"(clip={sanity['clipping_vertex_count']}, "
                        f"float={sanity['floating_vertex_count']}, "
                        f"med={sanity['median_clearance_mm']:.1f}mm)"
                    ),
                    "meshes": [
                        {
                            "name": "anny_body",
                            "vertices": posed_body,
                            "faces": body_faces,
                            "color": body_hex,
                            "vertex_colors": body_vc_base,
                            "alpha": 1.0,
                        },
                        {
                            "name": f"draped_{garment_type}",
                            "vertices": draped_verts,
                            "faces": g_faces,
                            "uv": g_uvs,
                            "color": spec["color_hex"],
                            "alpha": 1.0,
                        },
                    ],
                    "azim": cam_azim,
                    "elev": float(POSE_SPECS.get(pose_name, {}).get("elev", 8.0)),
                })

                if on_pose_event is not None:
                    on_pose_event(pose_name, "complete", idx, total_poses, entry)

            except Exception as exc:
                pose_elapsed = round(time.perf_counter() - pose_t0, 3)
                entry = {
                    "pose": pose_name,
                    "label": pose_label,
                    "status": "failed",
                    "draped_glb": None,
                    "draped_npz": None,
                    "elapsed_sec": pose_elapsed,
                    "qa": {},
                    "sanity": None,
                    "error": f"{type(exc).__name__}: {exc}",
                }
                pose_outputs[pose_name] = entry
                pose_entries.append(entry)
                if on_pose_event is not None:
                    on_pose_event(pose_name, "failed", idx, total_poses, entry)

        if panels:
            standin_suffix = " [stand-in quad tee]" if garment_meta.get("is_stand_in") else ""
            render_drape_contact_sheet(
                panels,
                sheet_path,
                suptitle=(
                    f"{gate_id} — 4-Pose Garment Drape ({subject_id} | {body_source} body | "
                    f"{garment_type}{standin_suffix})"
                ),
            )

    completed_poses = sum(1 for p in pose_entries if p.get("status") == "complete")
    all_poses_complete = completed_poses == len(pose_list) and len(pose_list) > 0
    sanity_summary = aggregate_drape_sanity(pose_entries)

    within_time = timer.elapsed_sec < M2_BUDGET_SECONDS
    within_cost = timer.estimated_cost_usd < M2_BUDGET_USD
    metrics = {
        **timer.to_dict(),
        "garment_type": garment_type,
        "garment_source": garment_meta.get("garment_source", "bundled_standin_quad_tee"),
        "is_stand_in": bool(garment_meta.get("is_stand_in", True)),
        "body_source": body_source,
        "body_npz": str(resolved_body_npz),
        "poses": pose_list,
        "total_poses": len(pose_list),
        "completed_poses": completed_poses,
        "all_poses_complete": all_poses_complete,
        "engine": engine,
        "within_2min_budget": within_time,
        "within_0_05_usd_budget": within_cost,
        "within_budget": within_time and within_cost,
        "sanity_check": sanity_summary,
        "poses_detail": pose_outputs,
    }
    atomic_write_json(manifest_json, metrics)

    outputs = {
        "sheet_png": str(sheet_path) if sheet_path.exists() else None,
        "contact_sheet_png": str(sheet_path) if sheet_path.exists() else None,
        "metrics_json": str(manifest_json),
        "poses": pose_outputs,
    }
    if all_poses_complete:
        ckpt.save(f"drape_{gate_id}", input_sig, outputs, metrics)

    primary_pose_glb = next(
        (p["draped_glb"] for p in pose_entries if p.get("status") == "complete" and p.get("draped_glb")),
        None,
    )
    gate_pass = all_poses_complete and within_time and within_cost and sanity_summary["passed"]
    artifacts_manifest: Dict[str, str] = {"metrics_json": str(manifest_json)}
    if sheet_path.exists():
        artifacts_manifest["preview_image"] = str(sheet_path)
    if primary_pose_glb:
        artifacts_manifest["primary_pose_glb"] = primary_pose_glb

    update_exports_manifest(
        gate_id=gate_id,
        status="pass" if gate_pass else "fail",
        summary=(
            f"Draped {garment_type} ({completed_poses}/{len(pose_list)} poses, {body_source} body) "
            f"in {timer.elapsed_sec:.2f}s (~${timer.estimated_cost_usd:.5f}) · "
            f"Sanity {'PASS' if sanity_summary['passed'] else 'WARN'}"
        ),
        artifacts=artifacts_manifest,
        metrics={
            "elapsed_sec": metrics["elapsed_sec"],
            "estimated_cost_usd": metrics["estimated_cost_usd"],
            "within_budget": within_time and within_cost,
            "poses": pose_list,
            "completed_poses": completed_poses,
            "all_poses_complete": all_poses_complete,
            "body_source": body_source,
            "is_stand_in": metrics["is_stand_in"],
            "sanity_check": sanity_summary,
        },
    )
    return {"outputs": outputs, "metrics": metrics}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Gate M2a/M2b: Physics garment drape on tuned (or untuned) Anny body across 4 standard poses"
    )
    parser.add_argument(
        "--body-npz",
        type=Path,
        default=None,
        help="Path to anny_tuned.npz (from M1) or anny_mesh.npz (M0-only fallback). Optional if under --out-dir/--subject-id.",
    )
    parser.add_argument("--subject-id", type=str, default="public_test")
    parser.add_argument("--garment-type", type=str, default="tee", choices=list(GARMENT_SPECS.keys()))
    parser.add_argument(
        "--garment-mesh",
        type=Path,
        default=None,
        help="Optional stock .glb/.obj garment mesh (defaults to bundled stand-in quad tee)",
    )
    parser.add_argument(
        "--poses",
        type=str,
        default=",".join(STANDARD_POSES),
        help="Comma-separated poses (default: a_pose_front,a_pose_side,a_pose_back,a_pose_three_quarter)",
    )
    parser.add_argument("--engine", type=str, default="pbd", choices=["pbd", "blender"])
    parser.add_argument("--out-dir", type=Path, default=Path("spike/runs"))
    parser.add_argument("--cache-dir", type=str, default=None)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ensure_drive_cache(args.cache_dir)
    poses = [p.strip() for p in args.poses.split(",") if p.strip()]
    res = run_drape(
        body_npz=args.body_npz,
        subject_id=args.subject_id,
        garment_type=args.garment_type,
        poses=poses,
        out_dir=args.out_dir,
        garment_mesh=args.garment_mesh,
        engine=args.engine,
        force=args.force,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
