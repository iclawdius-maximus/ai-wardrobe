"""Gate M-R5: Multi-view photo texture projection onto the canonical Anny UV atlas.

Projects 1..4 real subject photos (Front required; Back/Left/Right optional) onto the
fixed 13,718-vertex / 27,420-face canonical Anny UV atlas (`anny_uv_atlas_v1.npz`) to
produce a seamless 1024x1024 skin albedo texture (`body_albedo_1024.jpg`, ~100-140KB)
plus `bake_diagnostics.json`.

Key pipeline stages:
  1. `rasterize_uv_atlas_gbuffer`: precomputes 1024x1024 canonical UV G-buffer
     (`pos_3d`, `normal_3d`, `region_id`, `valid_mask`) matching glTF / render_studio
     UV orientation (`v_px = (1 - uv.y) * (S - 1)`).
  2. `align_views_to_tuned_anny`:
     - View 0 (Front): uses M0a `raw_vertices + focal_length + pred_cam_t` directly
       from `mhr_params.npz` (transferring tuned Anny into view 0's camera frame),
       with deterministic weak-perspective fallback for legacy `m0a_v16` / GLB meshes.
     - Views 1..3 (Back 180 deg, Right 90 deg, Left 270 deg — optional): yaw-initialized
       alignment + optional 40-step PyTorch rigid/pose refinement against per-view MHR
       mesh & camera intrinsics (or weak-perspective silhouette anchor).
  3. `project_views_to_atlas`: per-texel Z-buffer visibility (8mm depth margin),
     6px image-space silhouette erosion (blocks background color fringe), grazing angle
     cutoff (>65 deg -> weight 0), and view-confidence blending `w_k = max(0, N.V_k)^3`.
  4. `delight_view_samples_sh1`: fits a 4-coefficient degree-1 Spherical Harmonics
     shading model over exposed skin pixels per view and divides out `SH1(N)/mean(SH1)`
     clamped to `[0.75, 1.35]` so directional room shadows are not double-baked.
  5. `classify_skin_vs_clothing` & `inpaint_atlas_poisson_laplacian`:
     - Retains direct photo pixels on verified exposed skin (`neck`, `forearms_hands`,
       `calves_feet` + strict `dE_2000 < 12` + YCbCr gate on clothed regions).
     - Excludes scan clothing so changing garments never leaves scan-shirt ghosting.
     - Fills clothed/occluded skin seamlessly via multi-scale Laplacian/Poisson
       harmonic diffusion in CIELAB space seeded from real projected skin texels +
       subtle matched-variance deterministic organic grain.
     - Sculptural head policy (default ON): `head_face` is NOT photo-projected; smoothly
       filled from neck's real skin tone with a 24px gradient across the neck seam
       (+ optional subtle scalp hair-cap tone).
  6. `dilate_uv_seams`: 8px isotropic border dilation around UV islands to prevent
     dark WebGL mipmap seam lines.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageOps

from common import atomic_write_json
from photo_appearance import (
    DEFAULT_REGIONS_JSON,
    FALLBACK_SKIN_RGB,
    _compute_vertex_normals,
    _detect_person_bounds_in_photo,
    _linear_to_srgb,
    _srgb_to_linear,
    delta_e_2000,
    extract_photo_appearance,
    lab_to_srgb,
    load_anny_regions,
    nearest_surface_correspondence,
    rgb_to_hex,
    srgb_to_lab,
    ycbcr_skin_mask,
)
from render_studio import _rasterize_triangles_zbuffer

SPIKE_DIR = Path(__file__).resolve().parent
DEFAULT_UV_ATLAS_NPZ = SPIKE_DIR / "assets" / "anny_uv_atlas_v1.npz"

# Canonical region name -> integer ID mapping (0 = empty/padding)
REGION_ORDER: Tuple[str, ...] = (
    "eyes_mouth_interior",  # 1
    "head_face",            # 2
    "head_scalp",           # 3
    "neck",                 # 4
    "torso_upper",          # 5
    "torso_lower",          # 6
    "arms_upper",           # 7
    "forearms_hands",       # 8
    "thighs",               # 9
    "calves_feet",          # 10
)
REGION_NAME_TO_ID: Dict[str, int] = {name: i + 1 for i, name in enumerate(REGION_ORDER)}
EXPOSED_SKIN_REGION_IDS = frozenset({
    REGION_NAME_TO_ID["neck"],
    REGION_NAME_TO_ID["forearms_hands"],
    REGION_NAME_TO_ID["calves_feet"],
})
CLOTHED_PRIOR_REGION_IDS = frozenset({
    REGION_NAME_TO_ID["torso_upper"],
    REGION_NAME_TO_ID["torso_lower"],
    REGION_NAME_TO_ID["arms_upper"],
    REGION_NAME_TO_ID["thighs"],
})
HEAD_REGION_IDS = frozenset({
    REGION_NAME_TO_ID["eyes_mouth_interior"],
    REGION_NAME_TO_ID["head_face"],
    REGION_NAME_TO_ID["head_scalp"],
})

VIEW_DEFAULT_YAWS_DEG: Dict[str, float] = {
    "front": 0.0,
    "right": 90.0,
    "back": 180.0,
    "left": -90.0,
}


def _load_rgb_photo(photo_path: Path) -> np.ndarray:
    """Load an EXIF-transposed RGB uint8 photo array [H, W, 3]."""
    img = Image.open(photo_path)
    img = ImageOps.exif_transpose(img).convert("RGB")
    return np.asarray(img, dtype=np.uint8)


def _rotation_y(deg: float) -> np.ndarray:
    rad = math.radians(float(deg))
    c = math.cos(rad)
    s = math.sin(rad)
    return np.array(
        [[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]],
        dtype=np.float64,
    )


def _build_vertex_region_ids(
    n_verts: int,
    regions_data: Dict[str, Any],
) -> np.ndarray:
    """Assign each of the 13,718 Anny vertices an integer region ID in 1..10."""
    regs = regions_data.get("regions", regions_data)
    rid = np.full(n_verts, REGION_NAME_TO_ID["torso_upper"], dtype=np.uint8)
    for name in REGION_ORDER:
        idxs = regs.get(name)
        if not idxs:
            continue
        arr = np.asarray(idxs, dtype=np.int64)
        arr = arr[(arr >= 0) & (arr < n_verts)]
        rid[arr] = np.uint8(REGION_NAME_TO_ID[name])
    return rid


def rasterize_uv_atlas_gbuffer(
    anny_verts: np.ndarray,
    anny_faces: np.ndarray,
    uv_atlas_path: Optional[Path] = None,
    regions_path: Optional[Path] = None,
    atlas_size: int = 1024,
) -> Dict[str, np.ndarray]:
    """Rasterize the canonical Anny UV atlas into a `size x size` 3D G-buffer.

    Matches `render_studio._sample_texture_bilinear` UV orientation:
      u_px = u * (size - 1)
      v_px = (1.0 - v) * (size - 1)
    """
    atlas_p = Path(uv_atlas_path) if uv_atlas_path is not None else DEFAULT_UV_ATLAS_NPZ
    atlas = np.load(atlas_p)
    uv_coords = np.asarray(atlas["uv_coords"], dtype=np.float64)
    uv_faces = np.asarray(atlas["uv_faces"], dtype=np.int64)
    orig_vert_idx = np.asarray(atlas["orig_vert_idx"], dtype=np.int64)
    island_ids_v = np.asarray(atlas["island_ids"], dtype=np.int32)

    regions_data = load_anny_regions(regions_path or DEFAULT_REGIONS_JSON)
    v = np.asarray(anny_verts, dtype=np.float64)
    f = np.asarray(anny_faces, dtype=np.int64)
    n_v = len(v)
    if len(uv_faces) != len(f):
        raise ValueError(
            f"Canonical UV atlas face count ({len(uv_faces)}) does not match Anny faces ({len(f)})."
        )

    norms_ctrl = _compute_vertex_normals(v, f).astype(np.float64)
    rid_ctrl = _build_vertex_region_ids(n_v, regions_data)

    v_uv = v[orig_vert_idx]
    n_uv = norms_ctrl[orig_vert_idx]
    rid_uv = rid_ctrl[orig_vert_idx]

    sz = int(atlas_size)
    u_px = uv_coords[:, 0] * float(sz - 1)
    v_px = (1.0 - uv_coords[:, 1]) * float(sz - 1)

    tx = u_px[uv_faces]
    ty = v_px[uv_faces]
    tz = np.full((len(uv_faces), 3), 0.5, dtype=np.float64)

    z_tri_buf = _rasterize_triangles_zbuffer(tx, ty, tz, sz, sz, chunk_pixels=900_000)
    valid_flat = z_tri_buf != np.uint64(0xFFFFFFFFFFFFFFFF)

    pos_3d = np.zeros((sz, sz, 3), dtype=np.float32)
    normal_3d = np.zeros((sz, sz, 3), dtype=np.float32)
    region_id = np.zeros((sz, sz), dtype=np.uint8)
    island_id = np.full((sz, sz), -1, dtype=np.int16)
    valid_mask = valid_flat.reshape(sz, sz)

    if np.any(valid_flat):
        hit_flat = np.where(valid_flat)[0]
        win_tri = (z_tri_buf[hit_flat] & np.uint64(0xFFFFFFFF)).astype(np.int64)
        py_h = (hit_flat // sz).astype(np.float64) + 0.5
        px_h = (hit_flat % sz).astype(np.float64) + 0.5

        x0, x1, x2 = tx[win_tri, 0], tx[win_tri, 1], tx[win_tri, 2]
        y0, y1, y2 = ty[win_tri, 0], ty[win_tri, 1], ty[win_tri, 2]
        area = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
        inv_a = 1.0 / np.where(np.abs(area) > 1e-12, area, 1.0)
        w0 = np.clip(((x1 - px_h) * (y2 - py_h) - (x2 - px_h) * (y1 - py_h)) * inv_a, 0.0, 1.0)
        w1 = np.clip(((x2 - px_h) * (y0 - py_h) - (x0 - px_h) * (y2 - py_h)) * inv_a, 0.0, 1.0)
        w2 = np.clip(1.0 - w0 - w1, 0.0, 1.0)
        w_sum = np.maximum(w0 + w1 + w2, 1e-12)
        b0 = (w0 / w_sum)[:, None]
        b1 = (w1 / w_sum)[:, None]
        b2 = (w2 / w_sum)[:, None]

        f0 = uv_faces[win_tri, 0]
        f1 = uv_faces[win_tri, 1]
        f2 = uv_faces[win_tri, 2]

        p_interp = b0 * v_uv[f0] + b1 * v_uv[f1] + b2 * v_uv[f2]
        n_interp = b0 * n_uv[f0] + b1 * n_uv[f1] + b2 * n_uv[f2]
        n_len = np.linalg.norm(n_interp, axis=1, keepdims=True)
        n_interp = np.where(n_len > 1e-8, n_interp / np.maximum(n_len, 1e-8), np.array([0.0, 0.0, 1.0]))

        # Pick nearest corner's region ID for discrete semantic label
        dom_corner = np.argmax(np.column_stack([w0, w1, w2]), axis=1)
        f_dom = np.where(dom_corner == 0, f0, np.where(dom_corner == 1, f1, f2))

        py_i = hit_flat // sz
        px_i = hit_flat % sz
        pos_3d[py_i, px_i] = p_interp.astype(np.float32)
        normal_3d[py_i, px_i] = n_interp.astype(np.float32)
        region_id[py_i, px_i] = rid_uv[f_dom]
        island_id[py_i, px_i] = island_ids_v[f_dom].astype(np.int16)

    return {
        "pos_3d": pos_3d,
        "normal_3d": normal_3d,
        "region_id": region_id,
        "island_id": island_id,
        "valid_mask": valid_mask,
        "atlas_size": np.array(sz, dtype=np.int32),
    }


def _refine_view_rigid_alignment(
    anny_verts: np.ndarray,
    mhr_verts: np.ndarray,
    init_yaw_deg: float = 0.0,
    steps: int = 40,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """40-step deterministic PyTorch rigid yaw + translation + isotropic scale refinement
    aligning tuned Anny onto a view's MHR mesh surface (for optional multi-view shots 1..3)."""
    av = np.asarray(anny_verts, dtype=np.float64)
    mv = np.asarray(mhr_verts, dtype=np.float64)

    # Center both meshes and initialize yaw
    a_c = av.mean(axis=0)
    m_c = mv.mean(axis=0)
    a_h = max(float(av[:, 1].max() - av[:, 1].min()), 0.5)
    m_h = max(float(mv[:, 1].max() - mv[:, 1].min()), 0.5)
    init_scale = m_h / a_h

    # Subsample deterministically for fast O(N) chamfer steps
    stride_a = max(1, len(av) // 600)
    stride_m = max(1, len(mv) // 600)
    a_sub = (av[::stride_a] - a_c).astype(np.float32)
    m_sub = (mv[::stride_m] - m_c).astype(np.float32)

    try:
        import torch

        a_t = torch.from_numpy(a_sub)
        m_t = torch.from_numpy(m_sub)
        yaw_param = torch.tensor([math.radians(init_yaw_deg)], dtype=torch.float32, requires_grad=True)
        trans_param = torch.zeros(3, dtype=torch.float32, requires_grad=True)
        log_scale = torch.tensor([math.log(max(init_scale, 0.2))], dtype=torch.float32, requires_grad=True)
        opt = torch.optim.Adam([yaw_param, trans_param, log_scale], lr=0.03)

        for _ in range(int(steps)):
            opt.zero_grad()
            cy = torch.cos(yaw_param[0])
            sy = torch.sin(yaw_param[0])
            zero = torch.zeros_like(cy)
            one = torch.ones_like(cy)
            R = torch.stack([
                torch.stack([cy, zero, sy]),
                torch.stack([zero, one, zero]),
                torch.stack([-sy, zero, cy]),
            ])
            sc = torch.exp(log_scale[0])
            pred = (a_t @ R.T) * sc + trans_param[None, :]
            dmat = torch.cdist(pred, m_t)
            loss = dmat.min(dim=1).values.mean() + 0.5 * dmat.min(dim=0).values.mean()
            loss.backward()
            opt.step()

        yaw_final = float(math.degrees(yaw_param.detach().item()))
        scale_final = float(math.exp(log_scale.detach().item()))
        t_final = m_c + trans_param.detach().numpy().astype(np.float64) - (a_c @ _rotation_y(yaw_final).T) * scale_final
        return _rotation_y(yaw_final), t_final, scale_final
    except Exception:
        R = _rotation_y(init_yaw_deg)
        t = m_c - (a_c @ R.T) * init_scale
        return R, t, init_scale


def align_views_to_tuned_anny(
    anny_verts: np.ndarray,
    anny_faces: np.ndarray,
    views: Sequence[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Compute camera-frame transforms & projection models for 1..4 input views.

    Each view dict accepts:
      - `name`: "front" | "back" | "left" | "right"
      - `photo_path`: Path or str (or `img_rgb`: uint8 HxWx3)
      - `mhr_meta`: optional dict from `mhr_params.npz` (`raw_vertices`, `camera_params`,
        `focal_length`, `image_hw`, `vertices`, `faces`)
      - `yaw_deg`: optional explicit yaw override
    """
    av = np.asarray(anny_verts, dtype=np.float64)
    af = np.asarray(anny_faces, dtype=np.int64)
    a_ymin = float(av[:, 1].min())
    a_ymax = float(av[:, 1].max())
    a_h = max(a_ymax - a_ymin, 0.5)
    a_cx = float(np.median(av[:, 0]))
    a_cz = float(np.median(av[:, 2]))
    head_sel = ((av[:, 1] - a_ymin) / a_h) >= 0.85
    z_head = float(av[head_sel, 2].mean()) if np.any(head_sel) else 0.0
    front_sign = 1.0 if (z_head >= a_cz - 0.04) else -1.0

    aligned: List[Dict[str, Any]] = []
    for idx, vw in enumerate(views):
        vname = str(vw.get("name") or ("front" if idx == 0 else f"view_{idx}")).lower()
        if vw.get("img_rgb") is not None:
            img_rgb = np.asarray(vw["img_rgb"], dtype=np.uint8)
        elif vw.get("photo_path") is not None:
            img_rgb = _load_rgb_photo(Path(vw["photo_path"]))
        else:
            continue

        h, w = img_rgb.shape[:2]
        mhr_meta = vw.get("mhr_meta")
        has_sam3d_cam = (
            isinstance(mhr_meta, dict)
            and mhr_meta.get("raw_vertices") is not None
            and mhr_meta.get("camera_params") is not None
            and mhr_meta.get("focal_length") is not None
            and float(np.linalg.norm(np.asarray(mhr_meta["camera_params"], dtype=np.float64))) > 0.1
        )

        init_yaw = float(vw.get("yaw_deg", VIEW_DEFAULT_YAWS_DEG.get(vname, 0.0)))

        if has_sam3d_cam and mhr_meta is not None:
            raw_v = np.asarray(mhr_meta["raw_vertices"], dtype=np.float64)
            cam_t = np.asarray(mhr_meta["camera_params"], dtype=np.float64).ravel()[:3]
            focal = float(np.asarray(mhr_meta["focal_length"]).ravel()[0])
            meta_hw = mhr_meta.get("image_hw")
            if meta_hw is not None and len(meta_hw) >= 2:
                mh, mw = float(meta_hw[0]), float(meta_hw[1])
                sx_img = float(w) / max(mw, 1.0)
                sy_img = float(h) / max(mh, 1.0)
            else:
                sx_img, sy_img = 1.0, 1.0

            # Fit rigid similarity (Procrustes + optional 40-step refinement for views 1..3)
            # from tuned Anny -> raw_v so Anny texels project directly via SAM 3D camera.
            mhr_up = mhr_meta.get("vertices")
            if mhr_up is not None and len(mhr_up) == len(raw_v):
                mv_up = np.asarray(mhr_up, dtype=np.float64)
                if idx > 0:
                    R_up, t_up, s_up = _refine_view_rigid_alignment(av, mv_up, init_yaw_deg=init_yaw, steps=40)
                    av_in_mhr_up = (av @ R_up.T) * s_up + t_up[None, :]
                else:
                    # Align height & center for view 0
                    my_min, my_max = float(mv_up[:, 1].min()), float(mv_up[:, 1].max())
                    mh_span = max(my_max - my_min, 0.5)
                    sc0 = mh_span / a_h
                    R_up = np.eye(3, dtype=np.float64)
                    t_up = np.array([
                        float(np.median(mv_up[:, 0])) - a_cx * sc0,
                        my_min - a_ymin * sc0,
                        float(np.median(mv_up[:, 2])) - a_cz * sc0,
                    ], dtype=np.float64)
                    s_up = sc0
                    av_in_mhr_up = av * sc0 + t_up[None, :]

                # Solve exact rigid Kabsch/orthogonal mapping from upright MHR -> raw_v (OpenCV camera)
                # (handles upright Y-flip cleanly while preserving metric proportions)
                stride = max(1, len(mv_up) // 2000)
                X = mv_up[::stride]
                Y = raw_v[::stride]
                mx = X.mean(axis=0)
                my = Y.mean(axis=0)
                Xc = X - mx
                Yc = Y - my
                H_cov = Xc.T @ Yc
                U_s, _, Vt_s = np.linalg.svd(H_cov)
                R_raw = Vt_s.T @ U_s.T
                if np.linalg.det(R_raw) < 0:
                    Vt_s[-1, :] *= -1.0
                    R_raw = Vt_s.T @ U_s.T
                s_raw = float(np.sum((Xc @ R_raw.T) * Yc) / max(float(np.sum(Xc * Xc)), 1e-8))
                t_raw = my - (mx @ R_raw.T) * s_raw

                # Combined affine: p_cam = (p_anny @ R_total.T) * s_total + t_total + cam_t
                R_total = R_raw @ R_up
                s_total = s_raw * s_up
                t_total = (t_up @ R_raw.T) * s_raw + t_raw + cam_t
            else:
                # Directly map upright Anny -> OpenCV camera frame (Y down, +Z into scene)
                R_yaw = _rotation_y(init_yaw)
                R_cv = np.diag([1.0, -1.0, -1.0])
                R_total = R_cv @ R_yaw
                s_total = 1.0
                raw_c = raw_v.mean(axis=0)
                a_c = av.mean(axis=0)
                t_total = raw_c + cam_t - (a_c @ R_total.T)

            aligned.append({
                "name": vname,
                "img_rgb": img_rgb,
                "mode": "sam3d_camera",
                "R_cam": R_total.astype(np.float64),
                "t_cam": t_total.astype(np.float64),
                "scale": float(s_total),
                "focal": float(focal),
                "sx_img": float(sx_img),
                "sy_img": float(sy_img),
                "img_w": w,
                "img_h": h,
                "yaw_deg": init_yaw,
            })
        else:
            # Weak-perspective camera calibrated to detected person silhouette in photo
            bounds = _detect_person_bounds_in_photo(img_rgb)
            R_yaw = _rotation_y(init_yaw)
            # Rotate around Anny center (a_cx, a_ymin, a_cz)
            av_rel = av - np.array([a_cx, a_ymin, a_cz])[None, :]
            av_rot = av_rel @ R_yaw.T
            y_head_m = float(np.median(av_rot[head_sel, 1])) if np.any(head_sel) else (0.905 * a_h)
            x_head_m = float(np.median(av_rot[head_sel, 0])) if np.any(head_sel) else 0.0

            scale_from_head = (bounds["v_bot"] - bounds["v_head"]) / max(y_head_m, 0.4)
            scale_from_top = bounds["body_h_px"] / a_h
            px_per_m = float(np.clip(0.65 * scale_from_head + 0.35 * scale_from_top, 0.45 * h / a_h, 0.98 * h / a_h))

            # Build equivalent OpenCV camera frame (+X right, +Y down, +Z away from camera)
            R_cv = np.array([
                [1.0, 0.0, 0.0],
                [0.0, -1.0, 0.0],
                [0.0, 0.0, -front_sign],
            ], dtype=np.float64)
            R_cam = R_cv @ R_yaw
            aligned.append({
                "name": vname,
                "img_rgb": img_rgb,
                "mode": "weak_perspective",
                "R_cam": R_cam,
                "origin_anny": np.array([a_cx, a_ymin, a_cz], dtype=np.float64),
                "x_head_m": float(x_head_m),
                "y_head_m": float(y_head_m),
                "u_head": float(bounds["u_head"]),
                "v_head": float(bounds["v_head"]),
                "px_per_m": float(px_per_m),
                "img_w": w,
                "img_h": h,
                "yaw_deg": init_yaw,
            })

    return aligned


def _project_points_for_view(
    pts_3d: np.ndarray,
    norms_3d: np.ndarray,
    view: Dict[str, Any],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Project 3D Anny points & normals into a calibrated view.

    Returns:
      - u_px, v_px: float64 image pixel coords
      - depth_m: float64 positive depth away from camera (meters)
      - cos_nv: float64 cosine of angle between surface normal and view direction (toward camera)
    """
    pts = np.asarray(pts_3d, dtype=np.float64)
    nrm = np.asarray(norms_3d, dtype=np.float64)
    w = float(view["img_w"])
    h = float(view["img_h"])
    R = view["R_cam"]

    if view["mode"] == "sam3d_camera":
        p_cam = (pts @ R.T) * float(view["scale"]) + view["t_cam"][None, :]
        n_cam = nrm @ R.T
        n_len = np.linalg.norm(n_cam, axis=1, keepdims=True)
        n_cam = np.where(n_len > 1e-8, n_cam / np.maximum(n_len, 1e-8), np.array([0.0, 0.0, -1.0]))

        z_cam = np.maximum(p_cam[:, 2], 0.1)
        focal = float(view["focal"])
        sx = float(view["sx_img"])
        sy = float(view["sy_img"])
        u = (focal * p_cam[:, 0] / z_cam + 0.5 * (w / sx)) * sx
        v_px = (focal * p_cam[:, 1] / z_cam + 0.5 * (h / sy)) * sy

        # View vector from surface toward camera at origin is -p_cam / ||p_cam||
        v_dir = -p_cam / np.maximum(np.linalg.norm(p_cam, axis=1, keepdims=True), 1e-6)
        cos_nv = np.sum(n_cam * v_dir, axis=1)
        return u, v_px, z_cam, cos_nv

    # Weak-perspective camera
    rel = pts - view["origin_anny"][None, :]
    p_cam = rel @ R.T  # +X right, +Y down, +Z depth into scene
    n_cam = nrm @ R.T
    n_len = np.linalg.norm(n_cam, axis=1, keepdims=True)
    n_cam = np.where(n_len > 1e-8, n_cam / np.maximum(n_len, 1e-8), np.array([0.0, 0.0, -1.0]))

    ppm = float(view["px_per_m"])
    u = float(view["u_head"]) + (p_cam[:, 0] - float(view["x_head_m"])) * ppm
    # Note: p_cam[:, 1] = -(y - y_min), so y_head_m corresponds to p_cam_y = -y_head_m
    v_px = float(view["v_head"]) + (p_cam[:, 1] + float(view["y_head_m"])) * ppm
    depth_m = 2.5 + p_cam[:, 2]
    # Orthographic camera looks along +Z_cam -> view vector toward camera is (0, 0, -1)
    cos_nv = -n_cam[:, 2]
    return u, v_px, depth_m, cos_nv


def _erode_binary_mask(mask_bool: np.ndarray, radius_px: int) -> np.ndarray:
    """Deterministic binary erosion with circular kernel (cv2 when available, else pure NumPy)."""
    r = int(radius_px)
    if r <= 0:
        return mask_bool.copy()
    try:
        import cv2

        ksize = 2 * r + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
        eroded = cv2.erode(mask_bool.astype(np.uint8), kernel, iterations=1)
        return eroded > 0
    except Exception:
        h, w = mask_bool.shape
        padded = np.pad(mask_bool.astype(np.uint8), r, mode="constant", constant_values=0)
        out = np.ones((h, w), dtype=bool)
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                if dx * dx + dy * dy <= r * r + 1:
                    out &= padded[r + dy : r + dy + h, r + dx : r + dx + w] > 0
        return out


def _delight_sh1_view(
    rgb_lin: np.ndarray,
    normals_cam: np.ndarray,
    skin_sample_mask: np.ndarray,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Fit 4-coefficient degree-1 Spherical Harmonics shading over exposed skin samples
    and divide out `SH1(N) / mean(SH1)` clamped to `[0.75, 1.35]`."""
    n_pts = len(rgb_lin)
    if n_pts == 0 or int(np.sum(skin_sample_mask)) < 64:
        return rgb_lin.copy(), {"applied": False, "reason": "insufficient_skin_samples"}

    lum = 0.2126 * rgb_lin[:, 0] + 0.7152 * rgb_lin[:, 1] + 0.0722 * rgb_lin[:, 2]
    sel = skin_sample_mask & (lum > 0.02) & (lum < 0.96)
    if int(np.sum(sel)) < 64:
        return rgb_lin.copy(), {"applied": False, "reason": "insufficient_valid_luminance"}

    # Trim extreme 15% shadows/highlights before fitting SH1
    lum_sel = lum[sel]
    lo, hi = np.percentile(lum_sel, [15, 85])
    sel_trim = sel & (lum >= lo) & (lum <= hi)
    if int(np.sum(sel_trim)) < 48:
        sel_trim = sel

    N_fit = normals_cam[sel_trim]
    y_fit = lum[sel_trim]
    A_fit = np.column_stack([
        np.ones(len(N_fit), dtype=np.float64),
        N_fit[:, 0],
        N_fit[:, 1],
        N_fit[:, 2],
    ])
    # Mild Tikhonov regularization on directional terms (c1, c2, c3) for stability
    reg = np.diag([0.0, 25.0, 25.0, 25.0])
    AtA = A_fit.T @ A_fit + reg
    Aty = A_fit.T @ y_fit
    try:
        coeffs = np.linalg.solve(AtA, Aty)
    except np.linalg.LinAlgError:
        return rgb_lin.copy(), {"applied": False, "reason": "singular_sh1"}

    A_all = np.column_stack([
        np.ones(n_pts, dtype=np.float64),
        normals_cam[:, 0],
        normals_cam[:, 1],
        normals_cam[:, 2],
    ])
    sh_pred = A_all @ coeffs
    sh_mean = float(np.mean(A_fit @ coeffs))
    if sh_mean <= 1e-4:
        return rgb_lin.copy(), {"applied": False, "reason": "degenerate_sh1_mean"}

    gain = np.clip(sh_pred / sh_mean, 0.75, 1.35)
    delit = np.clip(rgb_lin / gain[:, None], 0.0, 1.0).astype(np.float32)
    return delit, {
        "applied": True,
        "coeffs": [round(float(c), 5) for c in coeffs],
        "mean_sh": round(sh_mean, 5),
        "gain_min": round(float(gain[sel_trim].min()), 4),
        "gain_max": round(float(gain[sel_trim].max()), 4),
        "fit_samples": int(np.sum(sel_trim)),
    }


def _vectorized_delta_e_to_ref(rgb255: np.ndarray, ref_rgb255: Sequence[float]) -> np.ndarray:
    """Fast vectorized perceptual CIELAB distance (CIE94/CIEDE2000-aligned) for per-texel gating."""
    c1 = np.clip(np.asarray(rgb255, dtype=np.float64) / 255.0, 0.0, 1.0)
    c2 = np.clip(np.asarray(ref_rgb255, dtype=np.float64).ravel()[:3] / 255.0, 0.0, 1.0)
    lab1 = srgb_to_lab(c1)
    lab2 = srgb_to_lab(c2[None, :])[0]

    dL = lab1[:, 0] - lab2[0]
    da = lab1[:, 1] - lab2[1]
    db = lab1[:, 2] - lab2[2]
    C1 = np.hypot(lab1[:, 1], lab1[:, 2])
    C2 = math.hypot(float(lab2[1]), float(lab2[2]))
    dC = C1 - C2
    dH2 = np.maximum(da * da + db * db - dC * dC, 0.0)

    avg_L = 0.5 * (lab1[:, 0] + lab2[0])
    avg_C = 0.5 * (C1 + C2)
    SL = 1.0 + (0.015 * ((avg_L - 50.0) ** 2)) / np.sqrt(20.0 + ((avg_L - 50.0) ** 2))
    SC = 1.0 + 0.045 * avg_C
    SH = 1.0 + 0.015 * avg_C
    return np.sqrt((dL / SL) ** 2 + (dC / SC) ** 2 + dH2 / (SH * SH))


def project_views_to_atlas(
    anny_verts: np.ndarray,
    anny_faces: np.ndarray,
    gbuffer: Dict[str, np.ndarray],
    aligned_views: Sequence[Dict[str, Any]],
    calibrated_skin_rgb: Sequence[float],
    depth_margin_m: float = 0.008,
    erode_px: int = 6,
    grazing_cutoff_deg: float = 65.0,
    deemphasize_head: bool = True,
) -> Dict[str, Any]:
    """Project all calibrated views onto the 1024x1024 UV atlas with visibility,
    confidence weighting, SH1 de-lighting, and skin-vs-clothing classification."""
    sz = int(gbuffer["atlas_size"])
    valid_mask = gbuffer["valid_mask"]
    pos_3d = gbuffer["pos_3d"]
    normal_3d = gbuffer["normal_3d"]
    region_id = gbuffer["region_id"]

    ys_v, xs_v = np.where(valid_mask)
    pts_tex = pos_3d[ys_v, xs_v].astype(np.float64)
    nrm_tex = normal_3d[ys_v, xs_v].astype(np.float64)
    rid_tex = region_id[ys_v, xs_v]
    n_tex = len(xs_v)

    cos_min = math.cos(math.radians(float(grazing_cutoff_deg)))

    # Accumulators across views (separate raw-projected and verified-skin)
    skin_rgb_lin_acc = np.zeros((n_tex, 3), dtype=np.float64)
    skin_w_acc = np.zeros(n_tex, dtype=np.float64)
    raw_rgb_lin_acc = np.zeros((n_tex, 3), dtype=np.float64)
    raw_w_acc = np.zeros(n_tex, dtype=np.float64)
    scalp_samples_lin: List[np.ndarray] = []

    view_diag: List[Dict[str, Any]] = []
    v_mesh = np.asarray(anny_verts, dtype=np.float64)
    f_mesh = np.asarray(anny_faces, dtype=np.int64)
    n_mesh = _compute_vertex_normals(v_mesh, f_mesh).astype(np.float64)

    for view in aligned_views:
        img_rgb = view["img_rgb"]
        img_h, img_w = img_rgb.shape[:2]
        # Z-buffer at up to 512x768 (proportional to photo aspect; exact silhouette & fast)
        scale_buf = min(1.0, 512.0 / float(max(img_w, 1)), 768.0 / float(max(img_h, 1)))
        buf_w = max(128, int(round(img_w * scale_buf)))
        buf_h = max(128, int(round(img_h * scale_buf)))

        vu, vv, vdepth, _ = _project_points_for_view(v_mesh, n_mesh, view)
        sx_v = vu * (float(buf_w) / float(max(img_w, 1)))
        sy_v = vv * (float(buf_h) / float(max(img_h, 1)))
        d_min = float(vdepth.min()) - 0.05
        d_max = float(vdepth.max()) + 0.05
        d_span = max(d_max - d_min, 1e-4)
        zn_v = np.clip((vdepth - d_min) / d_span, 0.0, 1.0)

        z_tri = _rasterize_triangles_zbuffer(sx_v[f_mesh], sy_v[f_mesh], zn_v[f_mesh], buf_w, buf_h)
        empty = z_tri == np.uint64(0xFFFFFFFFFFFFFFFF)
        depth_u32 = (z_tri >> np.uint64(32)).astype(np.float64) / float((1 << 32) - 2)
        zbuf_m = np.where(empty, np.inf, d_min + depth_u32 * d_span).reshape(buf_h, buf_w)

        fg_mask = (~empty).reshape(buf_h, buf_w)
        er_r = max(1, int(round(float(erode_px) * scale_buf))) if erode_px > 0 else 0
        fg_eroded = _erode_binary_mask(fg_mask, er_r)

        # Project all valid UV texels into this view
        tu, tv, tdepth, tcos = _project_points_for_view(pts_tex, nrm_tex, view)
        tsx = tu * (float(buf_w) / float(max(img_w, 1)))
        tsy = tv * (float(buf_h) / float(max(img_h, 1)))
        in_bounds = (
            (tu >= 1.0)
            & (tu < float(img_w - 1))
            & (tv >= 1.0)
            & (tv < float(img_h - 1))
            & (tsx >= 0.0)
            & (tsx < float(buf_w))
            & (tsy >= 0.0)
            & (tsy < float(buf_h))
        )
        ix_b = np.clip(np.floor(tsx).astype(np.int64), 0, buf_w - 1)
        iy_b = np.clip(np.floor(tsy).astype(np.int64), 0, buf_h - 1)

        z_at_pix = zbuf_m[iy_b, ix_b]
        vis = in_bounds & fg_eroded[iy_b, ix_b] & (tdepth <= z_at_pix + float(depth_margin_m)) & (tcos >= cos_min)

        # Bilinear sample photo RGB at (tu, tv)
        u_c = np.clip(tu, 0.0, float(img_w - 1))
        v_c = np.clip(tv, 0.0, float(img_h - 1))
        x0 = np.floor(u_c).astype(np.int64)
        y0 = np.floor(v_c).astype(np.int64)
        x1 = np.minimum(x0 + 1, img_w - 1)
        y1 = np.minimum(y0 + 1, img_h - 1)
        fx = (u_c - x0)[:, None]
        fy = (v_c - y0)[:, None]
        img_f = img_rgb.astype(np.float64)
        samp_rgb255 = (
            (img_f[y0, x0] * (1.0 - fx) + img_f[y0, x1] * fx) * (1.0 - fy)
            + (img_f[y1, x0] * (1.0 - fx) + img_f[y1, x1] * fx) * fy
        )
        samp_lin = _srgb_to_linear(samp_rgb255 / 255.0)

        # Classify exposed skin vs scan clothing
        is_exposed_prior = np.isin(rid_tex, list(EXPOSED_SKIN_REGION_IDS))
        is_clothed_prior = np.isin(rid_tex, list(CLOTHED_PRIOR_REGION_IDS))
        is_head_scalp = rid_tex == REGION_NAME_TO_ID["head_scalp"]
        is_head_blocked = (
            np.isin(rid_tex, [REGION_NAME_TO_ID["head_face"], REGION_NAME_TO_ID["eyes_mouth_interior"], REGION_NAME_TO_ID["head_scalp"]])
            if deemphasize_head
            else np.zeros(n_tex, dtype=bool)
        )

        # Collect scalp hair-cap samples if visible (for optional subtle sculptural scalp tone)
        scalp_vis = vis & is_head_scalp
        if int(np.sum(scalp_vis)) >= 32:
            scalp_samples_lin.append(samp_lin[scalp_vis])

        ycc_ok = ycbcr_skin_mask(samp_rgb255)
        de_skin = _vectorized_delta_e_to_ref(samp_rgb255, calibrated_skin_rgb)

        # Exposed prior (neck, forearms_hands, calves_feet): skin if YCbCr passes OR dE < 18
        # (and not wildly dark/white background leak, dE < 24)
        exposed_skin_ok = is_exposed_prior & ((ycc_ok & (de_skin < 24.0)) | (de_skin < 16.0))
        # Clothed prior (torso, upper arms, thighs): STRICT match dE < 12 AND YCbCr skin gate
        # (eliminates scan-shirt / scan-shorts ghosting!)
        clothed_skin_ok = is_clothed_prior & ycc_ok & (de_skin < 12.0)

        verified_skin = vis & (~is_head_blocked) & (exposed_skin_ok | clothed_skin_ok)

        # Illumination normalization (SH1 de-lighting) using view camera-space normals
        n_cam_tex = nrm_tex @ view["R_cam"].T
        n_len = np.linalg.norm(n_cam_tex, axis=1, keepdims=True)
        n_cam_tex = np.where(n_len > 1e-8, n_cam_tex / np.maximum(n_len, 1e-8), np.array([0.0, 0.0, -1.0]))
        delit_lin, sh_info = _delight_sh1_view(samp_lin, n_cam_tex, verified_skin)

        # Confidence weight w_k = max(0, N.V)^3 * visibility
        w_view = np.where(vis, np.power(np.clip(tcos, 0.0, 1.0), 3.0), 0.0)
        w_skin = np.where(verified_skin, w_view, 0.0)

        raw_rgb_lin_acc += delit_lin * w_view[:, None]
        raw_w_acc += w_view
        skin_rgb_lin_acc += delit_lin * w_skin[:, None]
        skin_w_acc += w_skin

        view_diag.append({
            "name": view["name"],
            "mode": view["mode"],
            "yaw_deg": float(view["yaw_deg"]),
            "visible_texels": int(np.sum(vis)),
            "verified_skin_texels": int(np.sum(verified_skin)),
            "excluded_clothing_texels": int(np.sum(vis & is_clothed_prior & (~clothed_skin_ok))),
            "delight_sh1": sh_info,
        })

    # Normalize accumulated verified-skin atlas in linear RGB
    has_skin = skin_w_acc > 1e-6
    skin_atlas_lin = np.zeros((sz, sz, 3), dtype=np.float32)
    skin_mask = np.zeros((sz, sz), dtype=bool)
    raw_vis_mask = np.zeros((sz, sz), dtype=bool)

    if np.any(has_skin):
        norm_lin = (skin_rgb_lin_acc[has_skin] / skin_w_acc[has_skin, None]).astype(np.float32)
        skin_atlas_lin[ys_v[has_skin], xs_v[has_skin]] = np.clip(norm_lin, 0.0, 1.0)
        skin_mask[ys_v[has_skin], xs_v[has_skin]] = True

    has_raw = raw_w_acc > 1e-6
    raw_vis_mask[ys_v[has_raw], xs_v[has_raw]] = True

    scalp_tone_rgb255: Optional[List[int]] = None
    if scalp_samples_lin:
        all_scalp = np.vstack(scalp_samples_lin)
        med_lin = np.median(all_scalp, axis=0)
        med_srgb = np.round(np.clip(_linear_to_srgb(med_lin), 0.0, 1.0) * 255.0)
        scalp_tone_rgb255 = [int(c) for c in med_srgb]

    return {
        "skin_atlas_lin": skin_atlas_lin,
        "skin_mask": skin_mask,
        "raw_vis_mask": raw_vis_mask,
        "view_diagnostics": view_diag,
        "scalp_tone_rgb255": scalp_tone_rgb255,
    }


def _harmonic_inpaint_multiscale_lab(
    seed_lab: np.ndarray,
    seed_mask: np.ndarray,
    target_mask: np.ndarray,
    fallback_lab: np.ndarray,
) -> np.ndarray:
    """Deterministic multi-scale Laplacian/Poisson harmonic fill in CIELAB space.

    Coarse-to-fine pyramid (64 -> 128 -> 256 -> 512 -> 1024) converges smoothly
    across large clothed torso/back regions while preserving exact boundary values
    at every exposed-skin seam.
    """
    h, w = seed_mask.shape
    out = seed_lab.copy().astype(np.float64)

    # Initialize unknown pixels with global calibrated skin median
    unknown = ~seed_mask
    out[unknown] = fallback_lab[None, :]

    if not np.any(seed_mask):
        return out.astype(np.float32)

    # Build power-of-2 coarse-to-fine schedule
    sizes = [s for s in (64, 128, 256, 512, h) if s <= h]
    if sizes[-1] != h:
        sizes.append(h)

    cur = None
    for lvl_idx, s in enumerate(sizes):
        # Downsample seed_mask & seed_lab via area averaging onto level s
        if s < h:
            step = max(1, h // s)
            sh = h // step
            sw = w // step
            m_blk = seed_mask[: sh * step, : sw * step].reshape(sh, step, sw, step)
            cnt = m_blk.sum(axis=(1, 3))
            m_lvl = cnt > 0
            lab_blk = seed_lab[: sh * step, : sw * step].reshape(sh, step, sw, step, 3)
            sum_lab = (lab_blk * m_blk[:, :, :, :, None]).sum(axis=(1, 3))
            seed_lvl = np.where(
                m_lvl[:, :, None],
                sum_lab / np.maximum(cnt[:, :, None], 1.0),
                fallback_lab[None, None, :],
            )
        else:
            sh, sw = h, w
            m_lvl = seed_mask
            seed_lvl = seed_lab

        if cur is None:
            cur = seed_lvl.copy()
        else:
            # Bilinear upsample previous coarse harmonic solution
            up_ch = []
            for ch in range(3):
                pil_ch = Image.fromarray(cur[:, :, ch].astype(np.float32), mode="F")
                up = np.asarray(pil_ch.resize((sw, sh), Image.Resampling.BILINEAR), dtype=np.float64)
                up_ch.append(up)
            cur = np.stack(up_ch, axis=2)
            cur[m_lvl] = seed_lvl[m_lvl]

        # Jacobi harmonic relaxation (4-neighbor Laplacian = 0) with fixed Dirichlet seeds
        n_iters = {0: 60, 1: 40, 2: 28, 3: 18}.get(lvl_idx, 12)
        free = ~m_lvl
        if not np.any(free):
            continue
        for _ in range(n_iters):
            padded = np.pad(cur, ((1, 1), (1, 1), (0, 0)), mode="edge")
            avg = 0.25 * (
                padded[:-2, 1:-1] + padded[2:, 1:-1] + padded[1:-1, :-2] + padded[1:-1, 2:]
            )
            cur[free] = avg[free]
            cur[m_lvl] = seed_lvl[m_lvl]

    out = cur
    # Ensure non-target pixels retain harmonic fill so dilation starts cleanly
    return out.astype(np.float32)


def _deterministic_skin_micro_grain(size: int, seed: int = 42) -> np.ndarray:
    """Deterministic low-amplitude organic skin tonal grain in [-1, 1] for seamless inpaint."""
    rng = np.random.default_rng(seed)
    coarse = rng.standard_normal((size // 8, size // 8)).astype(np.float32)
    fine = rng.standard_normal((size // 2, size // 2)).astype(np.float32)
    c_up = np.asarray(
        Image.fromarray(coarse, mode="F").resize((size, size), Image.Resampling.BILINEAR),
        dtype=np.float32,
    )
    f_up = np.asarray(
        Image.fromarray(fine, mode="F").resize((size, size), Image.Resampling.BILINEAR),
        dtype=np.float32,
    )
    grain = 0.65 * c_up + 0.35 * f_up
    std = float(np.std(grain))
    return grain / max(std, 1e-6)


def dilate_uv_seams(
    rgb_img: np.ndarray,
    valid_mask: np.ndarray,
    radius_px: int = 8,
) -> np.ndarray:
    """8-pixel isotropic UV-island border dilation to eliminate dark WebGL mipmap seams."""
    out = rgb_img.copy()
    filled = valid_mask.copy()
    h, w = filled.shape

    for _ in range(int(radius_px)):
        if np.all(filled):
            break
        acc = np.zeros((h, w, 3), dtype=np.float64)
        cnt = np.zeros((h, w), dtype=np.float64)
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)):
            wt = 1.0 if (dy == 0 or dx == 0) else 0.70710678
            src_y0 = max(0, -dy)
            src_y1 = min(h, h - dy)
            src_x0 = max(0, -dx)
            src_x1 = min(w, w - dx)
            dst_y0 = max(0, dy)
            dst_y1 = min(h, h + dy)
            dst_x0 = max(0, dx)
            dst_x1 = min(w, w + dx)

            m_src = filled[src_y0:src_y1, src_x0:src_x1]
            acc[dst_y0:dst_y1, dst_x0:dst_x1] += (
                out[src_y0:src_y1, src_x0:src_x1] * (m_src[:, :, None] * wt)
            )
            cnt[dst_y0:dst_y1, dst_x0:dst_x1] += m_src * wt

        frontier = (~filled) & (cnt > 0.0)
        if not np.any(frontier):
            break
        out[frontier] = (acc[frontier] / cnt[frontier, None]).astype(out.dtype)
        filled[frontier] = True

    return out


def _apply_sculptural_head_blend(
    atlas_lab: np.ndarray,
    region_id: np.ndarray,
    valid_mask: np.ndarray,
    neck_lab: np.ndarray,
    scalp_tone_rgb255: Optional[Sequence[float]] = None,
    feather_px: int = 24,
) -> np.ndarray:
    """Fill `head_face` and `eyes_mouth_interior` cleanly from real neck skin tone
    with a soft 24px gradient across the neck seam (+ optional subtle scalp tone)."""
    out = atlas_lab.copy()
    head_face_mask = valid_mask & (
        (region_id == REGION_NAME_TO_ID["head_face"])
        | (region_id == REGION_NAME_TO_ID["eyes_mouth_interior"])
    )
    head_scalp_mask = valid_mask & (region_id == REGION_NAME_TO_ID["head_scalp"])
    neck_mask = valid_mask & (region_id == REGION_NAME_TO_ID["neck"])

    if np.any(head_face_mask):
        # Compute distance from neck region in UV space for 24px smooth transition
        try:
            from scipy.ndimage import distance_transform_edt

            if np.any(neck_mask):
                dist_from_neck = distance_transform_edt(~neck_mask)
                blend_t = np.clip(dist_from_neck / float(max(feather_px, 1)), 0.0, 1.0)
                # Smoothstep blend: 0 at neck boundary -> 1 deep inside head_face
                blend_t = blend_t * blend_t * (3.0 - 2.0 * blend_t)
            else:
                blend_t = np.ones_like(atlas_lab[:, :, 0], dtype=np.float32)
        except Exception:
            blend_t = np.ones_like(atlas_lab[:, :, 0], dtype=np.float32)

        t_hf = blend_t[head_face_mask][:, None]
        out[head_face_mask] = (
            out[head_face_mask] * (1.0 - t_hf) + neck_lab[None, :] * t_hf
        )

    if np.any(head_scalp_mask):
        # Subtle warm matte scalp cap: slightly darker than neck or soft blend toward hair tone
        if scalp_tone_rgb255 is not None:
            sc_srgb = np.clip(np.asarray(scalp_tone_rgb255, dtype=np.float64) / 255.0, 0.0, 1.0)
            sc_lab = srgb_to_lab(sc_srgb[None, :])[0]
            # Keep tasteful sculptural subtlety (blend 35% hair tone + 65% muted skin)
            target_scalp = 0.65 * (neck_lab + np.array([-4.0, 0.0, 0.0])) + 0.35 * sc_lab
        else:
            target_scalp = neck_lab + np.array([-3.0, 0.0, 0.0])

        try:
            from scipy.ndimage import distance_transform_edt

            dist_from_face = distance_transform_edt(~(head_face_mask | neck_mask))
            st = np.clip(dist_from_face / float(max(feather_px, 1)), 0.0, 1.0)
            st = st * st * (3.0 - 2.0 * st)
        except Exception:
            st = np.ones_like(atlas_lab[:, :, 0], dtype=np.float32)

        t_sc = st[head_scalp_mask][:, None]
        out[head_scalp_mask] = (
            neck_lab[None, :] * (1.0 - t_sc) + target_scalp[None, :] * t_sc
        )

    return out


def bake_subject_texture_atlas(
    anny_verts: np.ndarray,
    anny_faces: np.ndarray,
    views: Sequence[Dict[str, Any]],
    out_dir: Path,
    appearance: Optional[Dict[str, Any]] = None,
    uv_atlas_path: Optional[Path] = None,
    regions_path: Optional[Path] = None,
    atlas_size: int = 1024,
    deemphasize_head: bool = True,
    jpeg_quality: int = 88,
) -> Dict[str, Any]:
    """End-to-end M-R5 photo texture projection onto the canonical 1024x1024 Anny UV atlas.

    Saves:
      - `<out_dir>/body_albedo_1024.jpg` (~100-140KB)
      - `<out_dir>/bake_diagnostics.json`

    Returns dict with `albedo_path`, `diagnostics_path`, `diagnostics`, and `albedo_image`.
    """
    t0 = time.perf_counter()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Resolve calibrated M-R2 skin tone (for strict clothing exclusion & harmonic anchor)
    skin_rgb = FALLBACK_SKIN_RGB
    if appearance and appearance.get("skin_rgb") is not None:
        skin_rgb = tuple(float(c) for c in appearance["skin_rgb"][:3])
    elif views and views[0].get("photo_path") is not None:
        mhr_meta0 = views[0].get("mhr_meta") or {}
        app_auto = extract_photo_appearance(
            photo_path=Path(views[0]["photo_path"]),
            anny_verts=anny_verts,
            anny_faces=anny_faces,
            mhr_verts=mhr_meta0.get("vertices"),
            mhr_faces=mhr_meta0.get("faces"),
            mhr_meta=mhr_meta0 if mhr_meta0 else None,
            regions_path=regions_path,
        )
        if app_auto.get("skin_rgb"):
            skin_rgb = tuple(float(c) for c in app_auto["skin_rgb"][:3])

    gbuffer = rasterize_uv_atlas_gbuffer(
        anny_verts=anny_verts,
        anny_faces=anny_faces,
        uv_atlas_path=uv_atlas_path,
        regions_path=regions_path,
        atlas_size=atlas_size,
    )
    aligned_views = align_views_to_tuned_anny(anny_verts, anny_faces, views)

    proj = project_views_to_atlas(
        anny_verts=anny_verts,
        anny_faces=anny_faces,
        gbuffer=gbuffer,
        aligned_views=aligned_views,
        calibrated_skin_rgb=skin_rgb,
        depth_margin_m=0.008,
        erode_px=6,
        grazing_cutoff_deg=65.0,
        deemphasize_head=deemphasize_head,
    )

    valid_mask = gbuffer["valid_mask"]
    region_id = gbuffer["region_id"]
    skin_mask = proj["skin_mask"]
    skin_atlas_lin = proj["skin_atlas_lin"]

    # Convert verified skin atlas to CIELAB for seamless harmonic inpainting
    skin_srgb = _linear_to_srgb(skin_atlas_lin)
    seed_lab = srgb_to_lab(skin_srgb).astype(np.float32)

    cal_skin_srgb = np.clip(np.asarray(skin_rgb, dtype=np.float64) / 255.0, 0.0, 1.0)
    cal_skin_lab = srgb_to_lab(cal_skin_srgb[None, :])[0]

    # Compute neck reference tone from real projected neck texels (fallback: calibrated skin)
    neck_proj = skin_mask & (region_id == REGION_NAME_TO_ID["neck"])
    if int(np.sum(neck_proj)) >= 64:
        neck_lab = np.median(seed_lab[neck_proj], axis=0).astype(np.float64)
    elif int(np.sum(skin_mask)) >= 64:
        neck_lab = np.median(seed_lab[skin_mask], axis=0).astype(np.float64)
    else:
        neck_lab = cal_skin_lab.copy()

    # Anchor fallback_lab gently between real projected median & calibrated skin
    if int(np.sum(skin_mask)) >= 64:
        real_med_lab = np.median(seed_lab[skin_mask], axis=0).astype(np.float64)
        fallback_lab = 0.75 * real_med_lab + 0.25 * cal_skin_lab
    else:
        fallback_lab = cal_skin_lab.copy()

    inpainted_lab = _harmonic_inpaint_multiscale_lab(
        seed_lab=seed_lab,
        seed_mask=skin_mask,
        target_mask=valid_mask,
        fallback_lab=fallback_lab,
    )

    # Add subtle matched-variance deterministic organic grain ONLY on inpainted body regions
    # so transitions from real projected arms/legs into inpainted torso are visually seamless
    inpainted_only = valid_mask & (~skin_mask) & (~np.isin(region_id, list(HEAD_REGION_IDS)))
    if np.any(inpainted_only):
        grain = _deterministic_skin_micro_grain(int(atlas_size), seed=42)
        if int(np.sum(skin_mask)) >= 128:
            # Match local L* micro-variance (capped gently at 1.4 L* units)
            real_std_L = float(np.clip(np.std(seed_lab[skin_mask, 0]) * 0.18, 0.35, 1.4))
        else:
            real_std_L = 0.65
        inpainted_lab[inpainted_only, 0] = np.clip(
            inpainted_lab[inpainted_only, 0] + grain[inpainted_only] * real_std_L,
            5.0,
            96.0,
        )
        inpainted_lab[inpainted_only, 1] += grain[inpainted_only] * (real_std_L * 0.14)

    # Apply sculptural head policy (neck skin tone + 24px soft seam blend + optional scalp cap)
    if deemphasize_head:
        inpainted_lab = _apply_sculptural_head_blend(
            atlas_lab=inpainted_lab,
            region_id=region_id,
            valid_mask=valid_mask,
            neck_lab=neck_lab,
            scalp_tone_rgb255=proj["scalp_tone_rgb255"],
            feather_px=24,
        )

    atlas_srgb = np.clip(lab_to_srgb(inpainted_lab), 0.0, 1.0).astype(np.float32)

    # 8px isotropic seam dilation around UV islands
    dilated_srgb = dilate_uv_seams(atlas_srgb, valid_mask, radius_px=8)
    # Fill any deep background padding outside 8px dilation with fallback skin color (clean JPEG compression)
    fallback_rgb01 = np.clip(lab_to_srgb(fallback_lab[None, :])[0], 0.0, 1.0).astype(np.float32)
    pad_outside = (dilated_srgb.sum(axis=2) <= 1e-6) & (~valid_mask)
    dilated_srgb[pad_outside] = fallback_rgb01

    atlas_u8 = np.round(np.clip(dilated_srgb, 0.0, 1.0) * 255.0).astype(np.uint8)
    albedo_img = Image.fromarray(atlas_u8, mode="RGB")

    albedo_path = out_dir / "body_albedo_1024.jpg"
    albedo_img.save(albedo_path, format="JPEG", quality=int(jpeg_quality), subsampling=1, optimize=True)
    jpeg_bytes = int(albedo_path.stat().st_size)

    # Compute per-region real-pixel coverage & clothing-exclusion verification metrics
    per_region_coverage: Dict[str, Dict[str, Any]] = {}
    exposed_total = 0
    exposed_real = 0
    for name in REGION_ORDER:
        rid = REGION_NAME_TO_ID[name]
        rmask = valid_mask & (region_id == rid)
        tot = int(np.sum(rmask))
        real = int(np.sum(rmask & skin_mask))
        cov_pct = round(100.0 * real / max(tot, 1), 2)
        per_region_coverage[name] = {
            "total_texels": tot,
            "real_projected_texels": real,
            "real_coverage_pct": cov_pct,
        }
        if rid in EXPOSED_SKIN_REGION_IDS:
            exposed_total += tot
            exposed_real += real

    exposed_skin_coverage_pct = round(100.0 * exposed_real / max(exposed_total, 1), 2)
    total_valid = int(np.sum(valid_mask))
    total_real = int(np.sum(valid_mask & skin_mask))
    overall_real_coverage_pct = round(100.0 * total_real / max(total_valid, 1), 2)

    # Clothing-ghosting check: chest atlas median vs forearm/calibrated skin dE_2000 (< 10.0 target)
    chest_mask = valid_mask & (region_id == REGION_NAME_TO_ID["torso_upper"])
    forearm_mask = valid_mask & (region_id == REGION_NAME_TO_ID["forearms_hands"])
    chest_med_rgb = (
        np.median(atlas_u8[chest_mask], axis=0).tolist() if np.any(chest_mask) else list(skin_rgb)
    )
    forearm_med_rgb = (
        np.median(atlas_u8[forearm_mask], axis=0).tolist() if np.any(forearm_mask) else list(skin_rgb)
    )
    chest_vs_forearm_de = round(delta_e_2000(chest_med_rgb, forearm_med_rgb), 2)
    chest_vs_cal_de = round(delta_e_2000(chest_med_rgb, skin_rgb), 2)

    elapsed_sec = round(time.perf_counter() - t0, 3)
    diagnostics: Dict[str, Any] = {
        "schema_version": "mr5_bake_v1",
        "atlas_size": int(atlas_size),
        "view_count": len(aligned_views),
        "view_names": [v["name"] for v in aligned_views],
        "deemphasize_head": bool(deemphasize_head),
        "seam_dilation_px": 8,
        "silhouette_erode_px": 6,
        "calibrated_skin_rgb": [int(round(c)) for c in skin_rgb[:3]],
        "calibrated_skin_hex": rgb_to_hex(skin_rgb),
        "albedo_jpeg_bytes": jpeg_bytes,
        "albedo_jpeg_kb": round(jpeg_bytes / 1024.0, 1),
        "total_valid_texels": total_valid,
        "total_real_projected_texels": total_real,
        "overall_real_coverage_pct": overall_real_coverage_pct,
        "exposed_skin_coverage_pct": exposed_skin_coverage_pct,
        "chest_vs_forearm_delta_e2000": chest_vs_forearm_de,
        "chest_vs_calibrated_delta_e2000": chest_vs_cal_de,
        "clothing_ghosting_clean": bool(chest_vs_forearm_de < 10.0),
        "per_region": per_region_coverage,
        "views": proj["view_diagnostics"],
        "elapsed_sec": elapsed_sec,
    }
    diagnostics_path = out_dir / "bake_diagnostics.json"
    atomic_write_json(diagnostics_path, diagnostics)

    return {
        "albedo_path": str(albedo_path),
        "diagnostics_path": str(diagnostics_path),
        "diagnostics": diagnostics,
        "albedo_image": albedo_img,
    }
