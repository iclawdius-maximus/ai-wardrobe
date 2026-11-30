"""Gate M-R7a: Deterministic G-buffer exporter from the M-R4 hero detail mesh.

Sits strictly downstream of M0-M3b and M-R1..M-R6 (zero effect on control mesh,
M1b tape MAE, or M3b determinism) and exports synchronized pixel-aligned G-buffers
for 3D-conditioned neural rendering (M-R7b stills / M-R7c turntable video) and
automated geometric lockback QA (`photoreal_qa.py`):

  1. `beauty_rgb.png`   — M-R1..M-R6 PBR studio beauty pass (8-bit RGB PNG)
  2. `depth_16bit.png`  — 16-bit linearized camera-space depth (`uint16`, `I;16`):
                          0 = background, 1..65535 maps [z_far_fg .. z_near_fg]
                          (closer = brighter, standard Depth ControlNet format)
  3. `normal_cam.png`   — smooth camera-space surface normals RGB (`N_cam * 0.5 + 0.5`)
  4. `part_mask.png`    — integer semantic class map (`uint8`, `L`):
                            0 = bg
                            1 = skin (body skin: torso/arms/legs)
                            2 = head (head_face / head_scalp / neck)
                            3 = pants
                            4 = tee
                            5 = jacket
  5. `openpose_2d.json` — projected 18-keypoint BODY_18 2D skeleton in pixel coords
  6. `gbuffer_meta.json`— calibrated camera intrinsics (`fy_px`, `mean_fg_depth_m`,
                          `cm_per_px_at_body`), depth bounds, part counts & SHA-256
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, PngImagePlugin

from common import atomic_write_json, sha256_file
from photo_appearance import DEFAULT_REGIONS_JSON, load_anny_regions, nearest_surface_correspondence
from render_studio import (
    STUDIO_PNG_SOFTWARE,
    infer_material_role,
    render_panel_buffers,
)

# Canonical M-R7a semantic part IDs (exact match to implementation_plan.md)
PART_BG = 0
PART_SKIN = 1
PART_HEAD = 2
PART_PANTS = 3
PART_TEE = 4
PART_JACKET = 5

PART_ID_NAMES: Dict[int, str] = {
    PART_BG: "bg",
    PART_SKIN: "skin",
    PART_HEAD: "head",
    PART_PANTS: "pants",
    PART_TEE: "tee",
    PART_JACKET: "jacket",
}

HEAD_NECK_REGION_NAMES = frozenset({
    "head_face",
    "head_scalp",
    "neck",
    "eyes_mouth_interior",
})

# Standard OpenPose BODY_18 joint names
OPENPOSE_BODY18_NAMES: Tuple[str, ...] = (
    "Nose",
    "Neck",
    "RShoulder",
    "RElbow",
    "RWrist",
    "LShoulder",
    "LElbow",
    "LWrist",
    "RHip",
    "RKnee",
    "RAnkle",
    "LHip",
    "LKnee",
    "LAnkle",
    "REye",
    "LEye",
    "REar",
    "LEar",
)


def _save_deterministic_png(img: Image.Image, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pnginfo = PngImagePlugin.PngInfo()
    pnginfo.add_text("Software", STUDIO_PNG_SOFTWARE)
    img.save(path, format="PNG", pnginfo=pnginfo, compress_level=6, optimize=False)


def _classify_head_neck_pixels(
    pos_world_body: np.ndarray,
    control_body_verts: Optional[np.ndarray],
    regions_path: Optional[Path] = None,
) -> np.ndarray:
    """Return bool mask of `head_neck` pixels among body-mesh pixels.

    Uses exact `anny_regions_v1.json` + nearest-vertex correspondence to the
    untouched 13,718-vert control Anny mesh (so hero 106K Loop-subdivided skin
    pixels get exact anatomical head+neck classification). Falls back cleanly
    to anatomical height fraction (`y_frac >= 0.805`) if control mesh is omitted.
    """
    n = len(pos_world_body)
    if n == 0:
        return np.zeros(0, dtype=bool)

    reg_p = Path(regions_path) if regions_path is not None else DEFAULT_REGIONS_JSON
    if control_body_verts is not None and reg_p.exists():
        cv = np.asarray(control_body_verts, dtype=np.float32)
        regions_obj = load_anny_regions(reg_p)
        regs = regions_obj.get("regions", regions_obj)
        if len(cv) == int(regions_obj.get("vertex_count", len(cv))):
            is_head_v = np.zeros(len(cv), dtype=bool)
            for rname in HEAD_NECK_REGION_NAMES:
                idxs = regs.get(rname)
                if idxs:
                    arr = np.asarray(idxs, dtype=np.int64)
                    arr = arr[(arr >= 0) & (arr < len(cv))]
                    is_head_v[arr] = True

            # Only query pixels in the upper 30% of body height for speed
            y_min = float(cv[:, 1].min())
            y_max = float(cv[:, 1].max())
            h_span = max(y_max - y_min, 0.5)
            upper_cand = pos_world_body[:, 1] >= (y_min + 0.72 * h_span)
            out = np.zeros(n, dtype=bool)
            if np.any(upper_cand):
                _, nn_idx = nearest_surface_correspondence(
                    pos_world_body[upper_cand].astype(np.float32),
                    cv,
                )
                out[upper_cand] = is_head_v[nn_idx]
            return out

    # Height-fraction fallback
    y_min = float(pos_world_body[:, 1].min())
    y_max = float(pos_world_body[:, 1].max())
    h_span = max(y_max - y_min, 0.5)
    return ((pos_world_body[:, 1] - y_min) / h_span) >= 0.805


def _build_part_mask(
    mesh_id_img: np.ndarray,
    pos_world_img: np.ndarray,
    hit_mask: np.ndarray,
    mesh_records: Sequence[Dict[str, Any]],
    control_body_verts: Optional[np.ndarray] = None,
    regions_path: Optional[Path] = None,
) -> np.ndarray:
    """Build exact integer semantic `part_mask` (0=bg, 1=skin, 2=head, 3=pants, 4=tee, 5=jacket)."""
    h, w = mesh_id_img.shape
    part_mask = np.zeros((h, w), dtype=np.uint8)

    role_to_part = {
        "skin": PART_SKIN,
        "pants": PART_PANTS,
        "tee": PART_TEE,
        "jacket": PART_JACKET,
        "garment": PART_TEE,
    }

    body_mesh_ids: List[int] = []
    for m_i, rec in enumerate(mesh_records):
        role = str(rec.get("pbr", {}).get("role") or infer_material_role(rec.get("name", "")))
        pid = role_to_part.get(role, PART_TEE)
        sel = hit_mask & (mesh_id_img == m_i)
        if not np.any(sel):
            continue
        part_mask[sel] = np.uint8(pid)
        if role == "skin":
            body_mesh_ids.append(m_i)

    # Split body skin pixels into `1=skin` vs `2=head` (head_face + head_scalp + neck)
    if body_mesh_ids:
        body_sel = hit_mask & np.isin(mesh_id_img, body_mesh_ids)
        if np.any(body_sel):
            ys, xs = np.where(body_sel)
            is_head = _classify_head_neck_pixels(
                pos_world_img[ys, xs],
                control_body_verts=control_body_verts,
                regions_path=regions_path,
            )
            if np.any(is_head):
                part_mask[ys[is_head], xs[is_head]] = np.uint8(PART_HEAD)

    return part_mask


def _encode_depth_16bit(
    depth_cam: np.ndarray,
    hit_mask: np.ndarray,
) -> Tuple[np.ndarray, float, float]:
    """Encode linearized metric camera-space depth into uint16 [0..65535].

    0 = background; foreground maps [z_max_pad .. z_min_pad] -> [1 .. 65535]
    (closer to camera = brighter, matching Depth ControlNet / DiffusionRenderer).
    """
    h, w = depth_cam.shape
    out = np.zeros((h, w), dtype=np.uint16)
    if not np.any(hit_mask):
        return out, 0.0, 1.0

    fg_z = depth_cam[hit_mask].astype(np.float64)
    z_min = float(fg_z.min()) - 0.04
    z_max = float(fg_z.max()) + 0.04
    span = max(z_max - z_min, 1e-3)

    # Closer = higher value (65535 at z_min, 1 at z_max)
    norm = np.clip((z_max - fg_z) / span, 0.0, 1.0)
    quant = np.round(1.0 + norm * 65534.0).astype(np.uint16)
    out[hit_mask] = quant
    return out, round(z_min, 5), round(z_max, 5)


def _encode_normal_cam_rgb(normal_cam: np.ndarray, hit_mask: np.ndarray) -> np.ndarray:
    """Encode camera-space unit normals [-1, 1] -> uint8 RGB [0, 255]."""
    n = np.asarray(normal_cam, dtype=np.float32)
    rgb = np.round(np.clip(n * 0.5 + 0.5, 0.0, 1.0) * 255.0).astype(np.uint8)
    # Neutral forward-facing normal (128, 128, 255) on background
    rgb[~hit_mask] = np.array([128, 128, 255], dtype=np.uint8)
    return rgb


def _estimate_anny_body18_3d(
    body_verts: np.ndarray,
    regions_path: Optional[Path] = None,
) -> Dict[str, np.ndarray]:
    """Deterministically estimate 18 canonical OpenPose BODY_18 3D joint positions from Anny mesh."""
    v = np.asarray(body_verts, dtype=np.float64)
    y_min = float(v[:, 1].min())
    y_max = float(v[:, 1].max())
    h = max(y_max - y_min, 0.5)
    cx = float(np.median(v[:, 0]))
    cz = float(np.median(v[:, 2]))

    def _band(y_lo: float, y_hi: float, x_side: Optional[int] = None) -> np.ndarray:
        m = (v[:, 1] >= y_min + y_lo * h) & (v[:, 1] <= y_min + y_hi * h)
        if x_side is not None:
            if x_side > 0:
                m &= v[:, 0] > cx + 0.015
            else:
                m &= v[:, 0] < cx - 0.015
        pts = v[m]
        if len(pts) == 0:
            return np.array([cx + (0.12 * x_side if x_side else 0.0), y_min + 0.5 * (y_lo + y_hi) * h, cz])
        return pts

    # Detect front direction (+Z vs -Z) from head centroid
    head_pts = _band(0.86, 0.99)
    front_sign = 1.0 if float(head_pts[:, 2].mean()) >= cz - 0.04 else -1.0

    # Head & face landmarks
    face_pts = _band(0.88, 0.96)
    nose_z = float(np.percentile(face_pts[:, 2], 96 if front_sign > 0 else 4))
    nose = np.array([cx, y_min + 0.915 * h, nose_z], dtype=np.float64)

    # Eye & ear offsets relative to head width
    head_hw = max(0.06, float(np.percentile(np.abs(face_pts[:, 0] - cx), 92)))
    eye_y = y_min + 0.932 * h
    eye_z = cz + front_sign * (0.70 * abs(nose_z - cz))
    ear_y = y_min + 0.922 * h
    # In Y-up front facing +Z: subject's anatomical RIGHT is -X, anatomical LEFT is +X
    r_sign = -1.0 if front_sign > 0 else 1.0
    l_sign = -r_sign

    reye = np.array([cx + r_sign * 0.36 * head_hw, eye_y, eye_z], dtype=np.float64)
    leye = np.array([cx + l_sign * 0.36 * head_hw, eye_y, eye_z], dtype=np.float64)
    rear = np.array([cx + r_sign * 0.92 * head_hw, ear_y, cz], dtype=np.float64)
    lear = np.array([cx + l_sign * 0.92 * head_hw, ear_y, cz], dtype=np.float64)

    neck_pts = _band(0.80, 0.85)
    neck = np.array([float(np.median(neck_pts[:, 0])), y_min + 0.822 * h, float(np.median(neck_pts[:, 2]))])

    # Torso half-width at waist/chest for separating arm vertices from torso
    waist_pts = _band(0.56, 0.64)
    torso_hw = max(0.11, float(np.percentile(np.abs(waist_pts[:, 0] - cx), 92)))

    def _arm_joints(side_sign: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        sh_band = _band(0.78, 0.84)
        s_sel = (sh_band[:, 0] - cx) * side_sign > 0.55 * torso_hw
        sh_pts = sh_band[s_sel] if np.any(s_sel) else sh_band
        sh_x = cx + side_sign * max(torso_hw * 1.10, float(np.percentile(np.abs(sh_pts[:, 0] - cx), 70)))
        shoulder = np.array([sh_x, y_min + 0.812 * h, float(np.median(sh_pts[:, 2]))])

        # Arm vertices lie laterally outside torso_hw * 1.15 in y_frac [0.36, 0.82]
        arm_m = (
            (v[:, 1] >= y_min + 0.36 * h)
            & (v[:, 1] <= y_min + 0.82 * h)
            & (((v[:, 0] - cx) * side_sign) > torso_hw * 1.18)
        )
        arm_pts = v[arm_m]
        if len(arm_pts) >= 20:
            # Distal hand/wrist = lowest & farthest vertices along arm
            dist_from_sh = np.linalg.norm(arm_pts - shoulder[None, :], axis=1)
            q_wrist = np.percentile(dist_from_sh, 86)
            w_pts = arm_pts[(dist_from_sh >= q_wrist * 0.88) & (dist_from_sh <= q_wrist * 1.06)]
            wrist = np.median(w_pts, axis=0) if len(w_pts) > 0 else arm_pts[np.argmax(dist_from_sh)]
            # Elbow ~ 48% along shoulder -> wrist
            q_elb = 0.48 * q_wrist
            e_pts = arm_pts[np.abs(dist_from_sh - q_elb) <= 0.05]
            elbow = np.median(e_pts, axis=0) if len(e_pts) > 0 else 0.52 * shoulder + 0.48 * wrist
        else:
            elbow = np.array([sh_x + side_sign * 0.09, y_min + 0.64 * h, cz])
            wrist = np.array([sh_x + side_sign * 0.16, y_min + 0.48 * h, cz])
        return shoulder, elbow, wrist

    r_sh, r_el, r_wr = _arm_joints(r_sign)
    l_sh, l_el, l_wr = _arm_joints(l_sign)

    def _leg_joints(side_sign: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        sx_int = int(1 if side_sign > 0 else -1)
        hip_pts = _band(0.49, 0.54, x_side=sx_int)
        knee_pts = _band(0.25, 0.31, x_side=sx_int)
        ank_pts = _band(0.04, 0.09, x_side=sx_int)
        hip = np.array([float(np.median(hip_pts[:, 0])), y_min + 0.515 * h, float(np.median(hip_pts[:, 2]))])
        knee = np.array([float(np.median(knee_pts[:, 0])), y_min + 0.280 * h, float(np.median(knee_pts[:, 2]))])
        ankle = np.array([float(np.median(ank_pts[:, 0])), y_min + 0.062 * h, float(np.median(ank_pts[:, 2]))])
        return hip, knee, ankle

    r_hip, r_knee, r_ank = _leg_joints(r_sign)
    l_hip, l_knee, l_ank = _leg_joints(l_sign)

    return {
        "Nose": nose,
        "Neck": neck,
        "RShoulder": r_sh,
        "RElbow": r_el,
        "RWrist": r_wr,
        "LShoulder": l_sh,
        "LElbow": l_el,
        "LWrist": l_wr,
        "RHip": r_hip,
        "RKnee": r_knee,
        "RAnkle": r_ank,
        "LHip": l_hip,
        "LKnee": l_knee,
        "LAnkle": l_ank,
        "REye": reye,
        "LEye": leye,
        "REar": rear,
        "LEar": lear,
    }


def _project_openpose_2d(
    joints_3d: Dict[str, np.ndarray],
    cam: Dict[str, Any],
    width: int,
    height: int,
) -> Dict[str, Any]:
    """Project BODY_18 3D joints into exact studio camera 2D pixel coordinates."""
    keypoints_flat: List[float] = []
    named: Dict[str, List[float]] = {}
    for name in OPENPOSE_BODY18_NAMES:
        p = joints_3d[name]
        rel = p - cam["cam_pos"]
        xc = float(np.dot(rel, cam["right"]))
        yc = float(np.dot(rel, cam["up"]))
        zc = max(float(np.dot(rel, cam["forward"])), float(cam["near"]))
        x_ndc = (xc * float(cam["fx"])) / zc
        y_ndc = (yc * float(cam["fy"])) / zc
        u_px = (x_ndc * 0.5 + 0.5) * float(width)
        v_px = (0.5 - y_ndc * 0.5) * float(height)
        in_frame = (0.0 <= u_px <= float(width)) and (0.0 <= v_px <= float(height))
        conf = 1.0 if in_frame else 0.0
        pt2d = [round(u_px, 2), round(v_px, 2), conf]
        keypoints_flat.extend(pt2d)
        named[name] = pt2d

    return {
        "version": 1.3,
        "format": "BODY_18",
        "width": int(width),
        "height": int(height),
        "people": [{"pose_keypoints_2d": keypoints_flat}],
        "named_keypoints_2d": named,
    }


def export_gbuffer_pack(
    hero_render_specs: Sequence[Dict[str, Any]],
    out_dir: Path,
    control_body_verts: Optional[np.ndarray] = None,
    azim_deg: float = 90.0,
    elev_deg: float = 8.0,
    width: int = 768,
    height: int = 1024,
    theme: str = "light",
    regions_path: Optional[Path] = None,
    view_name: str = "front",
) -> Dict[str, Any]:
    """Export a complete synchronized M-R7a G-buffer pack from the M-R4 hero mesh.

    Writes:
      - `beauty_rgb.png`
      - `depth_16bit.png`
      - `normal_cam.png`
      - `part_mask.png`
      - `openpose_2d.json`
      - `gbuffer_meta.json`
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    panel = {
        "title": view_name,
        "meshes": list(hero_render_specs),
        "azim": float(azim_deg),
        "elev": float(elev_deg),
    }
    # Render exact 1:1 pixel-aligned buffers at target (width, height) for zero mask/depth aliasing
    gbuf = render_panel_buffers(
        panel=panel,
        width=int(width),
        height=int(height),
        ssaa=1,
        theme=theme,
        enable_ssao=True,
        enable_bloom=True,
        enable_grade=True,
    )

    beauty_img: Image.Image = gbuf["beauty_img"]
    depth_cam: np.ndarray = gbuf["depth_cam"]
    normal_cam: np.ndarray = gbuf["normal_cam"]
    mesh_id: np.ndarray = gbuf["mesh_id"]
    pos_world: np.ndarray = gbuf["pos_world"]
    hit_mask: np.ndarray = gbuf["hit_mask"]
    cam = gbuf["cam"]
    mesh_records = gbuf["mesh_records"]

    # Validate zero NaNs in depth & normals
    if np.isnan(depth_cam).any() or np.isnan(normal_cam).any():
        raise ValueError("G-buffer exporter detected NaN values in depth or normal buffers.")

    # Resolve body vertices for OpenPose projection & exact head/neck classification
    body_verts_ref = control_body_verts
    if body_verts_ref is None:
        for mspec in hero_render_specs:
            if infer_material_role(str(mspec.get("name", ""))) == "skin":
                body_verts_ref = np.asarray(mspec["vertices"], dtype=np.float32)
                break

    depth_u16, z_fg_min, z_fg_max = _encode_depth_16bit(depth_cam, hit_mask)
    normal_u8 = _encode_normal_cam_rgb(normal_cam, hit_mask)
    part_mask = _build_part_mask(
        mesh_id_img=mesh_id,
        pos_world_img=pos_world,
        hit_mask=hit_mask,
        mesh_records=mesh_records,
        control_body_verts=body_verts_ref,
        regions_path=regions_path,
    )

    beauty_path = out_dir / "beauty_rgb.png"
    depth_path = out_dir / "depth_16bit.png"
    normal_path = out_dir / "normal_cam.png"
    mask_path = out_dir / "part_mask.png"
    openpose_path = out_dir / "openpose_2d.json"
    meta_path = out_dir / "gbuffer_meta.json"

    _save_deterministic_png(beauty_img, beauty_path)
    _save_deterministic_png(Image.fromarray(depth_u16, mode="I;16"), depth_path)
    _save_deterministic_png(Image.fromarray(normal_u8, mode="RGB"), normal_path)
    _save_deterministic_png(Image.fromarray(part_mask, mode="L"), mask_path)

    # Project OpenPose BODY_18 2D skeleton
    if body_verts_ref is not None and cam is not None:
        joints_3d = _estimate_anny_body18_3d(body_verts_ref, regions_path=regions_path)
        openpose_data = _project_openpose_2d(joints_3d, cam, int(width), int(height))
    else:
        openpose_data = {"version": 1.3, "format": "BODY_18", "width": int(width), "height": int(height), "people": []}
    atomic_write_json(openpose_path, openpose_data)

    # Calibrated pixel-to-cm scale at mean body depth (critical for photoreal_qa.py drift gate!)
    fg_pixels = int(np.sum(hit_mask))
    mean_fg_depth_m = float(np.mean(depth_cam[hit_mask])) if fg_pixels > 0 else 2.5
    fy_px = float(cam["fy"]) * (0.5 * float(height)) if cam is not None else float(height)
    fx_px = float(cam["fx"]) * (0.5 * float(width)) if cam is not None else float(width)
    cm_per_px = (mean_fg_depth_m / max(fy_px, 1.0)) * 100.0

    part_counts = {
        PART_ID_NAMES[pid]: int(np.sum(part_mask == pid))
        for pid in sorted(PART_ID_NAMES.keys())
    }

    meta: Dict[str, Any] = {
        "schema_version": "mr7a_gbuffer_v1",
        "view_name": view_name,
        "azim_deg": float(azim_deg),
        "elev_deg": float(elev_deg),
        "width": int(width),
        "height": int(height),
        "fx_px": round(fx_px, 3),
        "fy_px": round(fy_px, 3),
        "cx": round(0.5 * float(width), 2),
        "cy": round(0.5 * float(height), 2),
        "z_near": round(float(cam["near"]), 5) if cam is not None else 0.1,
        "z_far": round(float(cam["far"]), 5) if cam is not None else 10.0,
        "z_fg_min_m": z_fg_min,
        "z_fg_max_m": z_fg_max,
        "mean_fg_depth_m": round(mean_fg_depth_m, 5),
        "cm_per_px_at_body": round(cm_per_px, 5),
        "foreground_pixels": fg_pixels,
        "foreground_coverage_pct": round(100.0 * fg_pixels / float(max(width * height, 1)), 2),
        "part_pixel_counts": part_counts,
        "nan_count": 0,
        "files": {
            "beauty_rgb": str(beauty_path),
            "depth_16bit": str(depth_path),
            "normal_cam": str(normal_path),
            "part_mask": str(mask_path),
            "openpose_2d": str(openpose_path),
        },
        "sha256": {
            "beauty_rgb": sha256_file(beauty_path),
            "depth_16bit": sha256_file(depth_path),
            "normal_cam": sha256_file(normal_path),
            "part_mask": sha256_file(mask_path),
        },
    }
    atomic_write_json(meta_path, meta)

    return {
        "out_dir": str(out_dir),
        "beauty_rgb_path": str(beauty_path),
        "depth_16bit_path": str(depth_path),
        "normal_cam_path": str(normal_path),
        "part_mask_path": str(mask_path),
        "openpose_2d_path": str(openpose_path),
        "meta_path": str(meta_path),
        "meta": meta,
        "arrays": {
            "depth_cam": depth_cam,
            "depth_u16": depth_u16,
            "normal_cam": normal_cam,
            "part_mask": part_mask,
            "hit_mask": hit_mask,
        },
    }


def export_multiview_gbuffers(
    hero_render_specs: Sequence[Dict[str, Any]],
    out_root: Path,
    control_body_verts: Optional[np.ndarray] = None,
    views: Sequence[Tuple[str, float, float]] = (
        ("front", 90.0, 8.0),
        ("three_quarter", 55.0, 8.0),
        ("back", -90.0, 8.0),
    ),
    width: int = 768,
    height: int = 1024,
    theme: str = "light",
) -> Dict[str, Dict[str, Any]]:
    """Export G-buffer packs for multiple studio camera views (e.g. Front, 3/4, Back)."""
    out_root = Path(out_root)
    results: Dict[str, Dict[str, Any]] = {}
    for vname, azim, elev in views:
        results[vname] = export_gbuffer_pack(
            hero_render_specs=hero_render_specs,
            out_dir=out_root / vname,
            control_body_verts=control_body_verts,
            azim_deg=azim,
            elev_deg=elev,
            width=width,
            height=height,
            theme=theme,
            view_name=vname,
        )
    return results
