"""Gate M3a & M3b (HARD GO/NO-GO): Deterministic 2-3 garment layered composition.

Proves the core 3D-first architectural thesis from MVP-PLAN.md:
- M3a: 2-garment stack (tee + pants) with explicit tuck/overlap semantics
- M3b (HARD GO/NO-GO): 3-garment stack (tee + pants + jacket) with strict
  layer ordering, collision push-out, and pixel-identical determinism across
  two independent renders (SHA-256 hash match + solid-black diff frame).

Usage (M3a 2-garment composition):
    python spike/m3_compose.py --body-npz spike/runs/subject_01/anny_tuned.npz \
        --subject-id subject_01 --layers pants,tee --tuck-mode untucked

Usage (M3b 3-garment stack + determinism proof):
    python spike/m3_compose.py --body-npz spike/runs/subject_01/anny_tuned.npz \
        --subject-id subject_01 --layers pants,tee,jacket --tuck-mode untucked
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
    ensure_drive_cache,
    ensure_upright_y_up,
    export_glb,
    hash_inputs,
    render_mesh_panels,
    set_deterministic,
    sha256_bytes,
    sha256_file,
    update_exports_manifest,
)
from render_studio import render_studio_panels
from detail_mesh import build_detail_scenes
from m2_drape import (  # v19 (Neon M3a): body-tailored builders + exact QA
    GARMENT_BUILDER_VERSION,
    GARMENT_SPECS,
    _compute_body_vertex_normals,
    _nearest_body_points,
    _push_garment_outside_body,
    compute_garment_metric_uvs,
    evaluate_drape_sanity,
    load_or_build_garment,
    simulate_drape_pbd,
)

# Canonical base layer priority (higher index sits physically outside lower index)
DEFAULT_LAYER_PRIORITY = {
    "body": 0,
    "pants": 1,
    "tee": 2,
    "jacket": 3,
}


def resolve_layer_order(layers: Sequence[str], tuck_mode: str = "untucked") -> List[str]:
    """Return deterministic inner-to-outer garment order based on tuck semantics."""
    priority = dict(DEFAULT_LAYER_PRIORITY)
    if tuck_mode == "tucked":
        # Tee sits inside pants waistband; jacket stays outermost
        priority["tee"] = 1
        priority["pants"] = 2
    unique = list(dict.fromkeys(layers))
    return sorted(unique, key=lambda name: (priority.get(name, 10), name))


def _push_outer_over_inner(
    outer_verts,
    outer_faces,
    inner_verts,
    inner_faces,
    layer_gap_m=0.008,
    rim_band_m=0.055,
):
    """v20.2: dense inner surface sampling (verts + edge midpoints + face centroids),
    full overlap + rim transition band, and outer face-centroid clearance so neither
    sparse pants rings nor waistband rim chords can z-fight or poke through."""
    ov = np.asarray(outer_verts, dtype=np.float64).copy()
    iv = np.asarray(inner_verts, dtype=np.float64)
    iface = np.asarray(inner_faces, dtype=np.int64)
    oface = np.asarray(outer_faces, dtype=np.int64)
    if len(ov) == 0 or len(iv) == 0 or len(iface) == 0:
        return ov.astype(np.float32)

    iy_min = float(iv[:, 1].min())
    iy_max = float(iv[:, 1].max())
    in_band = (ov[:, 1] >= iy_min - rim_band_m) & (ov[:, 1] <= iy_max + rim_band_m)
    if not np.any(in_band):
        return ov.astype(np.float32)

    inorms = _compute_body_vertex_normals(iv, iface)
    hn = inorms.copy()
    hn[:, 1] = 0.0
    hlen = np.linalg.norm(hn, axis=1, keepdims=True)
    hn = np.where(hlen > 1e-6, hn / np.maximum(hlen, 1e-6), inorms)

    # Dense inner reference cloud: vertices + face centroids + 3 edge midpoints
    # Eliminates the 33-40mm gap between sparse pants pelvis rings!
    f0, f1, f2 = iv[iface[:, 0]], iv[iface[:, 1]], iv[iface[:, 2]]
    n0, n1, n2 = hn[iface[:, 0]], hn[iface[:, 1]], hn[iface[:, 2]]
    dense_pts = np.vstack([
        iv,
        (f0 + f1 + f2) / 3.0,
        0.5 * (f0 + f1),
        0.5 * (f1 + f2),
        0.5 * (f2 + f0),
    ])
    dense_hn = np.vstack([
        hn,
        n0 + n1 + n2,
        n0 + n1,
        n1 + n2,
        n2 + n0,
    ])
    dn_len = np.linalg.norm(dense_hn, axis=1, keepdims=True)
    dense_hn = np.where(dn_len > 1e-6, dense_hn / np.maximum(dn_len, 1e-6), np.array([1.0, 0.0, 0.0]))

    act_indices = np.where(in_band)[0]
    for _ in range(3):
        # 1. Push outer vertices against dense inner surface
        dists, idxs = _nearest_body_points(ov[act_indices], dense_pts)
        near = dense_pts[idxs]
        nn = dense_hn[idxs]
        sd = np.sum((ov[act_indices] - near) * nn, axis=1)
        # In core overlap [iy_min, iy_max], enforce full layer_gap_m;
        # in rim band (outside iy_max/iy_min by up to rim_band_m), still require >= layer_gap_m * 0.75
        # for vertices within 55mm of inner surface so tee quads never dive through waistband rim
        in_core = (ov[act_indices, 1] >= iy_min - 0.005) & (ov[act_indices, 1] <= iy_max + 0.010)
        req_gap = np.where(in_core, layer_gap_m, max(0.006, layer_gap_m * 0.75))
        bad = (dists < 0.058) & (sd < req_gap)
        if np.any(bad):
            push = (req_gap[bad] + 0.001 - sd[bad])[:, None] * nn[bad]
            ov[act_indices[bad]] += push

        # 2. Push outer face centroids in overlap Y-band so curved chords don't clip pants
        if len(oface) > 0:
            oc = ov[oface].mean(axis=1)
            oc_in = (oc[:, 1] >= iy_min - 0.015) & (oc[:, 1] <= iy_max + 0.015)
            if np.any(oc_in):
                oc_idx = np.where(oc_in)[0]
                cdists, cidxs = _nearest_body_points(oc[oc_idx], dense_pts)
                cnear = dense_pts[cidxs]
                cnn = dense_hn[cidxs]
                csd = np.sum((oc[oc_idx] - cnear) * cnn, axis=1)
                cbad = (cdists < 0.055) & (csd < layer_gap_m * 0.85)
                if np.any(cbad):
                    f_bad = oc_idx[cbad]
                    cpush = (layer_gap_m * 0.85 + 0.001 - csd[cbad])[:, None] * cnn[cbad]
                    accum = np.zeros_like(ov)
                    cnt = np.zeros(len(ov), dtype=np.float64)
                    for k in range(3):
                        np.add.at(accum, oface[f_bad, k], cpush)
                        np.add.at(cnt, oface[f_bad, k], 1.0)
                    nz = cnt > 0
                    ov[nz] += accum[nz] / cnt[nz, None]

        # 3. Also ensure exact nearest-inner-vertex 3D normal signed distance >= 0.006 for dists < 0.055
        #    (matches the exact post-condition metric using full 3D inner vertex normals!)
        vdists, vidxs = _nearest_body_points(ov[act_indices], iv)
        vnear = iv[vidxs]
        vn3 = inorms[vidxs]
        vhn = hn[vidxs]
        vsd = np.sum((ov[act_indices] - vnear) * vn3, axis=1)
        vbad = (vdists < 0.055) & (vsd < 0.0065)
        if np.any(vbad):
            # Project push horizontally along vhn, scaled by 1/max(0.5, dot(vhn, vn3)) so 3D sd clears!
            dot_h = np.maximum(0.5, np.sum(vhn[vbad] * vn3[vbad], axis=1))
            push_h = ((0.0070 - vsd[vbad]) / dot_h)[:, None] * vhn[vbad]
            ov[act_indices[vbad]] += push_h

    return ov.astype(np.float32)


def _measure_layer_clearance(outer_v, inner_v, inner_f, near_radius_m=0.050):
    """Additive layering QA metric: min signed distance of outer verts within
    near_radius_m of inner garment surface (against inner outward vertex normals)."""
    ov = np.asarray(outer_v, dtype=np.float64)
    iv = np.asarray(inner_v, dtype=np.float64)
    inorms = _compute_body_vertex_normals(iv, np.asarray(inner_f, dtype=np.int64))
    dists, idxs = _nearest_body_points(ov, iv)
    sd = np.sum((ov - iv[idxs]) * inorms[idxs], axis=1)
    near = dists < near_radius_m
    if not np.any(near):
        return {
            "overlap_vertex_count": 0,
            "min_signed_clearance_mm": None,
            "verts_under_4mm": 0,
            "verts_under_5mm": 0,
            "passed_5mm_postcondition": True,
        }
    sd_near = sd[near]
    min_mm = round(float(sd_near.min()) * 1000.0, 2)
    return {
        "overlap_vertex_count": int(near.sum()),
        "min_signed_clearance_mm": min_mm,
        "verts_under_4mm": int(np.sum(sd_near < 0.004)),
        "verts_under_5mm": int(np.sum(sd_near < 0.005)),
        "passed_5mm_postcondition": bool(float(sd_near.min()) >= 0.005),
    }


def load_or_drape_layer_with_uvs(
    garment_type: str,
    body_verts: np.ndarray,
    body_faces: np.ndarray,
    existing_npz: Optional[Path],
    layer_rank: int,
    inner_layers: Sequence[Tuple[np.ndarray, np.ndarray]] = (),
    body_norms: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
    """Build/load a v19 tailored garment, preserve M-R3 metric UVs (1 UV = 0.25m), and drape it."""
    spec = GARMENT_SPECS[garment_type]
    loaded_from_cache = False
    verts: Optional[np.ndarray] = None
    faces: Optional[np.ndarray] = None
    pinned: Optional[np.ndarray] = None
    uvs: Optional[np.ndarray] = None

    if existing_npz is not None and existing_npz.exists():
        data = np.load(existing_npz)
        bver = str(data["builder_version"].item()) if "builder_version" in data else ""
        cached_body_ok = (
            "body_vertices" not in data
            or np.asarray(data["body_vertices"]).shape == body_verts.shape
        )
        if bver == GARMENT_BUILDER_VERSION and cached_body_ok:
            verts = np.asarray(data["vertices"], dtype=np.float32)
            faces = np.asarray(data["faces"], dtype=np.int32)
            if "pinned_mask" in data:
                pinned = np.asarray(data["pinned_mask"], dtype=bool)
            else:
                y_max = float(verts[:, 1].max())
                y_min = float(verts[:, 1].min())
                pinned = verts[:, 1] >= (y_max - 0.08 * max(0.1, y_max - y_min))
            if "uvs" in data and len(data["uvs"]) == len(verts):
                uvs = np.asarray(data["uvs"], dtype=np.float32)
            loaded_from_cache = True

    if not loaded_from_cache or verts is None or faces is None or pinned is None:
        verts, faces, pinned, g_meta = load_or_build_garment(
            body_verts, garment_type, body_faces=body_faces
        )
        if isinstance(g_meta, dict) and g_meta.get("uvs") is not None and len(g_meta["uvs"]) == len(verts):
            uvs = np.asarray(g_meta["uvs"], dtype=np.float32)

    if uvs is None or len(uvs) != len(verts):
        uvs = compute_garment_metric_uvs(verts, faces, garment_type=garment_type, tile_m=0.25)

    clearance_m = 0.0055
    draped_verts, qa = simulate_drape_pbd(
        verts,
        faces,
        pinned,
        body_verts,
        steps=35,
        collision_offset_m=clearance_m,
        gravity_y=float(spec["gravity"]),
        max_ease_m=float(spec.get("max_ease_m", 0.048)),
        body_faces=body_faces,
    )

    if inner_layers:
        layer_gap_m = 0.008
        if body_norms is None:
            body_norms = _compute_body_vertex_normals(
                np.asarray(body_verts, dtype=np.float64),
                np.asarray(body_faces, dtype=np.int64),
            )
        draped_verts = _push_garment_outside_body(
            draped_verts,
            faces,
            np.asarray(body_verts, dtype=np.float64),
            body_norms,
            min_vert_clear_m=clearance_m,
            min_face_clear_m=0.0035,
            pinned_mask=None,
        ).astype(np.float32)
        for inner_v, inner_f in inner_layers:
            draped_verts = _push_outer_over_inner(
                draped_verts, faces, inner_v, inner_f, layer_gap_m=layer_gap_m
            )
        layer_clr = _measure_layer_clearance(draped_verts, inner_layers[-1][0], inner_layers[-1][1])
    else:
        layer_clr = None

    if body_faces is not None:
        from m2_drape import _fix_garment_winding
        draped_verts, faces = _fix_garment_winding(draped_verts, faces, body_verts, body_faces)

    sanity = evaluate_drape_sanity(draped_verts, body_verts, body_faces=body_faces)
    qa_out = {
        **qa,
        "min_clearance_mm": sanity["min_clearance_mm"],
        "median_clearance_mm": sanity["median_clearance_mm"],
        "p95_clearance_mm": sanity["p95_clearance_mm"],
        "max_clearance_mm": sanity["max_clearance_mm"],
        "clipping_vertex_count": sanity["clipping_vertex_count"],
        "floating_vertex_count": sanity["floating_vertex_count"],
        "sanity_passed": sanity["passed"],
        "sanity": sanity,
        "layer_rank": layer_rank,
        "clearance_mm": round(clearance_m * 1000.0, 2),
        "min_inner_layer_clearance_mm": (
            (layer_clr or {}).get("min_signed_clearance_mm") if layer_clr is not None else None
        ),
        "inner_layer_clearance_qa": layer_clr,
        "uv_tile_m": 0.25,
    }
    return draped_verts, faces, uvs, qa_out


def load_or_drape_layer(
    garment_type: str,
    body_verts: np.ndarray,
    body_faces: np.ndarray,
    existing_npz: Optional[Path],
    layer_rank: int,
    inner_layers: Sequence[Tuple[np.ndarray, np.ndarray]] = (),
    body_norms: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Backward-compatible 3-tuple wrapper around `load_or_drape_layer_with_uvs`."""
    draped_verts, faces, _uvs, qa_out = load_or_drape_layer_with_uvs(
        garment_type=garment_type,
        body_verts=body_verts,
        body_faces=body_faces,
        existing_npz=existing_npz,
        layer_rank=layer_rank,
        inner_layers=inner_layers,
        body_norms=body_norms,
    )
    return draped_verts, faces, qa_out


def _load_optional_appearance(
    drapes_root: Path,
    body_verts: np.ndarray,
    body_faces: np.ndarray,
) -> Dict[str, Any]:
    """Load optional M-R2 `appearance.json` and M-R5 `textures/body_albedo_1024.jpg` if present."""
    subject_dir = drapes_root.parent
    appearance_json = subject_dir / "appearance.json"
    albedo_jpg = subject_dir / "textures" / "body_albedo_1024.jpg"
    out: Dict[str, Any] = {}

    if albedo_jpg.exists():
        try:
            from PIL import Image

            out["body_albedo_image"] = Image.open(albedo_jpg).convert("RGB")
            out["body_albedo_path"] = str(albedo_jpg)
        except Exception:
            pass

    if not appearance_json.exists():
        return out
    try:
        from photo_appearance import (
            compute_anatomical_skin_vertex_colors,
            load_anny_regions,
            load_or_build_appearance,
        )

        app = load_or_build_appearance(
            anny_verts=body_verts,
            anny_faces=body_faces,
            appearance_json=appearance_json,
        )
        regions_obj = load_anny_regions()
        reg_dict = regions_obj.get("regions", regions_obj)
        skin_rgb = app.get("skin_rgb")
        vc = None
        if skin_rgb is not None and len(body_verts) == int(regions_obj.get("vertex_count", len(body_verts))):
            vc = compute_anatomical_skin_vertex_colors(body_verts, body_faces, skin_rgb, reg_dict)
        out.update({
            "appearance": app,
            "body_vertex_colors": vc,
            "body_color_hex": app.get("skin_hex") or "#D6BFA9",
            "body_rgba": tuple([int(round(c)) for c in skin_rgb[:3]] + [255]) if skin_rgb else (206, 178, 156, 255),
        })
        return out
    except Exception:
        return out


def _compose_and_render_once(
    body_verts: np.ndarray,
    body_faces: np.ndarray,
    ordered_layers: Sequence[str],
    drapes_root: Path,
    pose_name: str,
    out_png: Path,
    title: str,
    seed: int = 42,
    use_detail_mesh: bool = True,
    return_hero_specs: bool = False,
) -> Any:
    """Execute one completely independent, deterministic compose + render pass.

    ALL PBD simulation and `evaluate_drape_sanity` (1.5mm/65mm/1%/5%) execute
    STRICTLY on the control mesh BEFORE any render-side subdivision (M-R4).
    When `use_detail_mesh=True` (default), builds `detail_scene_mobile` (for
    compact GLB export) and `detail_scene_hero` (for Colab studio renders and
    M3b determinism verification).
    """
    set_deterministic(seed)
    body_norms = _compute_body_vertex_normals(
        np.asarray(body_verts, dtype=np.float64),
        np.asarray(body_faces, dtype=np.int64),
    )
    app_info = _load_optional_appearance(drapes_root, body_verts, body_faces)
    app_data = app_info.get("appearance") or {}
    body_color_hex = str(app_info.get("body_color_hex", "#D6BFA9"))
    body_rgba = tuple(app_info.get("body_rgba", (206, 178, 156, 255)))
    body_vc = app_info.get("body_vertex_colors")
    body_albedo_img = app_info.get("body_albedo_image")

    inner_layers: List[Tuple[np.ndarray, np.ndarray]] = []
    control_garments: List[Dict[str, Any]] = []
    scene_meshes: List[Any] = [
        ("anny_body", body_verts, body_faces, body_rgba)
    ]
    render_specs: List[Dict[str, Any]] = [
        {"name": "anny_body", "vertices": body_verts, "faces": body_faces, "color": body_color_hex, "alpha": 1.0}
    ]
    layer_qa: Dict[str, Any] = {}

    for rank, garment_type in enumerate(ordered_layers, start=1):
        candidate_npz = drapes_root / garment_type / f"{garment_type}_{pose_name}.npz"
        g_verts, g_faces, g_uvs, qa = load_or_drape_layer_with_uvs(
            garment_type=garment_type,
            body_verts=body_verts,
            body_faces=body_faces,
            existing_npz=candidate_npz if candidate_npz.exists() else None,
            layer_rank=rank,
            inner_layers=inner_layers,
            body_norms=body_norms,
        )
        spec = GARMENT_SPECS[garment_type]
        g_rgba = spec["rgba"]
        g_hex = spec["color_hex"]
        if garment_type == "tee" and app_data.get("tee_rgb"):
            trgb = [int(round(c)) for c in app_data["tee_rgb"][:3]]
            g_rgba = (trgb[0], trgb[1], trgb[2], 255)
            g_hex = app_data.get("tee_hex") or f"#{trgb[0]:02X}{trgb[1]:02X}{trgb[2]:02X}"
        elif garment_type == "pants" and app_data.get("pants_rgb"):
            prgb = [int(round(c)) for c in app_data["pants_rgb"][:3]]
            g_rgba = (prgb[0], prgb[1], prgb[2], 255)
            g_hex = app_data.get("pants_hex") or f"#{prgb[0]:02X}{prgb[1]:02X}{prgb[2]:02X}"

        layer_name = f"layer_{rank}_{garment_type}"
        scene_meshes.append((layer_name, g_verts, g_faces, g_rgba))
        render_specs.append({
            "name": layer_name,
            "vertices": g_verts,
            "faces": g_faces,
            "uv": g_uvs,
            "color": g_hex,
            "alpha": 1.0,
        })
        control_garments.append({
            "name": layer_name,
            "garment_type": garment_type,
            "vertices": g_verts,
            "faces": g_faces,
            "uv": g_uvs,
            "rgba": g_rgba,
            "color_hex": g_hex,
        })
        layer_qa[garment_type] = qa
        inner_layers.append((g_verts, g_faces))

    detail_mesh_qa: Dict[str, Any] = {}
    if use_detail_mesh:
        detail = build_detail_scenes(
            control_body_verts=body_verts,
            control_body_faces=body_faces,
            garment_layers=control_garments,
            body_vertex_colors=body_vc,
            body_color_hex=body_color_hex,
            body_rgba=body_rgba,
            body_albedo_image=body_albedo_img,
        )
        export_scene_meshes: List[Any] = detail["detail_scene_mobile"]
        studio_render_specs: List[Dict[str, Any]] = detail["detail_scene_hero"]
        detail_mesh_qa = detail["detail_mesh_qa"]
        if body_albedo_img is not None:
            detail_mesh_qa["body_albedo_baked"] = True
    else:
        export_scene_meshes = scene_meshes
        studio_render_specs = render_specs

    render_studio_panels(
        [
            {"title": "Front View", "meshes": studio_render_specs, "azim": 90.0, "elev": 8.0},
            {"title": "3/4 View", "meshes": studio_render_specs, "azim": 55.0, "elev": 8.0},
            {"title": "Back View", "meshes": studio_render_specs, "azim": -90.0, "elev": 8.0},
        ],
        out_png,
        suptitle=title,
        backend="auto",
        ssaa=2,
        theme="light",
    )
    if return_hero_specs:
        return export_scene_meshes, layer_qa, detail_mesh_qa, studio_render_specs, app_data
    return export_scene_meshes, layer_qa, detail_mesh_qa


def verify_pixel_determinism(
    render_1_path: Path,
    render_2_path: Path,
    diff_out_path: Path,
) -> Dict[str, Any]:
    """Compare two independent renders pixel-by-pixel and write diff frame."""
    from PIL import Image

    img1 = np.asarray(Image.open(render_1_path).convert("RGB"), dtype=np.uint8)
    img2 = np.asarray(Image.open(render_2_path).convert("RGB"), dtype=np.uint8)
    if img1.shape != img2.shape:
        raise ValueError(f"Render dimensions mismatch: {img1.shape} vs {img2.shape}")

    diff = np.abs(img1.astype(np.int16) - img2.astype(np.int16)).astype(np.uint8)
    diff_out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(diff, mode="RGB").save(diff_out_path)

    file_hash_1 = sha256_file(render_1_path)
    file_hash_2 = sha256_file(render_2_path)
    pixel_hash_1 = sha256_bytes(img1.tobytes())
    pixel_hash_2 = sha256_bytes(img2.tobytes())
    max_diff = int(diff.max())
    nonzero_pixels = int(np.count_nonzero(diff.any(axis=2)))

    return {
        "render_1_file_sha256": file_hash_1,
        "render_2_file_sha256": file_hash_2,
        "render_1_pixel_sha256": pixel_hash_1,
        "render_2_pixel_sha256": pixel_hash_2,
        "file_hashes_identical": file_hash_1 == file_hash_2,
        "pixel_hashes_identical": pixel_hash_1 == pixel_hash_2,
        "max_pixel_diff": max_diff,
        "nonzero_diff_pixels": nonzero_pixels,
        "diff_frame_solid_black": max_diff == 0 and nonzero_pixels == 0,
        "passed_hard_gate": (pixel_hash_1 == pixel_hash_2) and (max_diff == 0),
    }


def run_compose(
    body_npz: Path,
    subject_id: str,
    layers: Sequence[str],
    tuck_mode: str,
    pose_name: str,
    out_dir: Path,
    seed: int = 42,
    force: bool = False,
    input_photo: Optional[Path] = None,
    export_gbuffers: bool = False,
) -> Dict[str, Any]:
    """Checkpoint-safe M3a / M3b multi-garment composition + determinism test."""
    if not body_npz.exists():
        raise FileNotFoundError(f"Tuned Anny mesh not found: {body_npz}. Run m0_measurements.py first.")

    ordered = resolve_layer_order(layers, tuck_mode=tuck_mode)
    gate_id = "M3b" if len(ordered) >= 3 else "M3a"
    compose_dir = out_dir / subject_id / "compose" / gate_id.lower()
    compose_dir.mkdir(parents=True, exist_ok=True)
    ckpt = CheckpointManager(compose_dir / "checkpoints")

    render_1 = DEFAULT_EXPORTS_DIR / f"{gate_id.lower()}_compose_{subject_id}.png"
    render_2 = compose_dir / f"{gate_id.lower()}_compose_{subject_id}_pass2.png"
    diff_png = DEFAULT_EXPORTS_DIR / f"{gate_id.lower()}_diff_{subject_id}.png"
    dressed_glb = DEFAULT_EXPORTS_DIR / f"{gate_id.lower()}_dressed_avatar_{subject_id}.glb"
    det_json = DEFAULT_EXPORTS_DIR / f"{gate_id.lower()}_determinism_{subject_id}.json"

    albedo_path = out_dir / subject_id / "textures" / "body_albedo_1024.jpg"
    app_path = out_dir / subject_id / "appearance.json"

    input_sig = hash_inputs({
        "subject_id": subject_id,
        # Content hash: body mesh is overwritten in place upstream
        "body_npz": sha256_file(body_npz),
        "body_albedo": sha256_file(albedo_path) if albedo_path.exists() else None,
        "appearance": sha256_file(app_path) if app_path.exists() else None,
        "ordered_layers": ordered,
        "tuck_mode": tuck_mode,
        "pose_name": pose_name,
        "seed": seed,
        "export_gbuffers": bool(export_gbuffers),
        "version": "m3_v8",
    })

    if not force and ckpt.is_done(f"compose_{gate_id}", input_sig, [render_1, diff_png, dressed_glb, det_json]):
        print(f"[{gate_id}:{subject_id}] Checkpoint hit — skipping composition.")
        return ckpt.load(f"compose_{gate_id}") or {}

    body_data = np.load(body_npz)
    body_verts = np.asarray(body_data["vertices"], dtype=np.float32)
    # v19 (Neon): legacy cached meshes are upside-down; compose assumes upright.
    body_verts, _ = ensure_upright_y_up(body_verts)
    body_faces = np.asarray(body_data["faces"], dtype=np.int32)
    drapes_root = out_dir / subject_id / "drapes"
    title = f"{gate_id} — Deterministic Outfit ({' + '.join(ordered)} | {tuck_mode})"

    side_by_side_png: Optional[Path] = None
    gbuffer_pack: Optional[Dict[str, Any]] = None

    with StageTimer(f"{gate_id.lower()}_compose:{subject_id}") as timer:
        scene_meshes_1, layer_qa, detail_mesh_qa, hero_specs, _app_data = _compose_and_render_once(
            body_verts,
            body_faces,
            ordered,
            drapes_root,
            pose_name,
            render_1,
            title,
            seed=seed,
            return_hero_specs=True,
        )
        # Independent second pass to prove deterministic one-to-many composition
        _scene_meshes_2, _, _ = _compose_and_render_once(
            body_verts, body_faces, ordered, drapes_root, pose_name, render_2, title, seed=seed
        )
        export_glb(scene_meshes_1, dressed_glb, auto_upright=False)
        glb_bytes = int(dressed_glb.stat().st_size)
        if detail_mesh_qa:
            detail_mesh_qa["glb_bytes"] = glb_bytes
            detail_mesh_qa["mobile_glb_under_budget"] = bool(
                int(detail_mesh_qa.get("mobile_tri_count", 0)) <= 55000
                and glb_bytes <= 3_000_000
            )
        determinism = verify_pixel_determinism(render_1, render_2, diff_png)

        # Optional M-R6 side-by-side visual gate sheet when input photo is supplied
        if input_photo is not None and Path(input_photo).exists():
            from render_studio import render_side_by_side_gate_sheet

            side_by_side_png = compose_dir / f"{gate_id.lower()}_side_by_side_{subject_id}.png"
            total_clips = sum(int((q or {}).get("clipping_vertex_count", 0)) for q in layer_qa.values())
            total_floats = sum(int((q or {}).get("floating_vertex_count", 0)) for q in layer_qa.values())
            render_side_by_side_gate_sheet(
                input_photo=Path(input_photo),
                studio_panels=[
                    {"title": "Studio Front", "meshes": hero_specs, "azim": 90.0, "elev": 8.0},
                    {"title": "Studio 3/4", "meshes": hero_specs, "azim": 55.0, "elev": 8.0},
                    {"title": "Studio Back", "meshes": hero_specs, "azim": -90.0, "elev": 8.0},
                ],
                metrics={
                    "subject_id": subject_id,
                    "clip_verts": total_clips,
                    "float_verts": total_floats,
                    "mobile_tris": detail_mesh_qa.get("mobile_tri_count"),
                    "hero_tris": detail_mesh_qa.get("hero_tri_count"),
                    "max_pixel_diff": determinism["max_pixel_diff"],
                },
                out_path=side_by_side_png,
                suptitle=f"M-R6 Visual Realism Gate — {subject_id} ({' + '.join(ordered)})",
            )

        # Optional M-R7a G-buffer pack export from M-R4 hero LOD mesh
        if export_gbuffers:
            from gbuffer_export import export_gbuffer_pack

            gbuffer_pack = export_gbuffer_pack(
                hero_render_specs=hero_specs,
                out_dir=compose_dir / "gbuffers" / "front",
                control_body_verts=body_verts,
                azim_deg=90.0,
                elev_deg=8.0,
                width=768,
                height=1024,
                view_name="front",
            )

    report = {
        "gate_id": gate_id,
        "subject_id": subject_id,
        "ordered_layers": ordered,
        "tuck_mode": tuck_mode,
        "pose": pose_name,
        "seed": seed,
        "layer_qa": layer_qa,
        "detail_mesh_qa": detail_mesh_qa,
        "determinism": determinism,
        "gbuffer_meta": gbuffer_pack["meta"] if gbuffer_pack else None,
        "timing": timer.to_dict(),
    }
    atomic_write_json(det_json, report)

    outputs = {
        "render_png": str(render_1),
        "diff_png": str(diff_png),
        "dressed_glb": str(dressed_glb),
        "mobile_glb": str(dressed_glb),
        "determinism_json": str(det_json),
        "side_by_side_png": str(side_by_side_png) if side_by_side_png else None,
        "gbuffer_dir": gbuffer_pack["out_dir"] if gbuffer_pack else None,
    }
    ckpt.save(f"compose_{gate_id}", input_sig, outputs, report)

    passed = bool(determinism["passed_hard_gate"])
    update_exports_manifest(
        gate_id=gate_id,
        status="pass" if passed else "fail",
        summary=(
            f"{' + '.join(ordered)} ({tuck_mode}) | pixel SHA-256 "
            f"{determinism['render_1_pixel_sha256'][:12]}... | "
            f"diff={'SOLID BLACK' if determinism['diff_frame_solid_black'] else 'NON-ZERO'}"
        ),
        artifacts={
            "preview_image": str(render_1),
            "diff_image": str(diff_png),
            "dressed_glb": str(dressed_glb),
            "mobile_glb": str(dressed_glb),
            "determinism_report": str(det_json),
        },
        metrics={
            "ordered_layers": ordered,
            "pixel_sha256": determinism["render_1_pixel_sha256"],
            "file_sha256": determinism["render_1_file_sha256"],
            "diff_frame_solid_black": determinism["diff_frame_solid_black"],
            "max_pixel_diff": determinism["max_pixel_diff"],
            "passed_hard_gate": passed,
            "detail_mesh_qa": detail_mesh_qa,
            "subdiv_min_clearance_mm": detail_mesh_qa.get("subdiv_min_clearance_mm"),
            "mobile_tri_count": detail_mesh_qa.get("mobile_tri_count"),
            "hero_tri_count": detail_mesh_qa.get("hero_tri_count"),
            "glb_bytes": detail_mesh_qa.get("glb_bytes", glb_bytes),
            "elapsed_sec": timer.to_dict()["elapsed_sec"],
        },
    )
    return {"outputs": outputs, "report": report}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Gate M3a/M3b: Deterministic multi-garment composition")
    parser.add_argument("--body-npz", type=Path, required=True)
    parser.add_argument("--subject-id", type=str, default="public_test")
    parser.add_argument(
        "--layers",
        type=str,
        default="pants,tee,jacket",
        help="Comma-separated garment types (2 for M3a, 3 for M3b)",
    )
    parser.add_argument("--tuck-mode", type=str, default="untucked", choices=["untucked", "tucked"])
    parser.add_argument("--pose", type=str, default="a_pose")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=Path, default=Path("spike/runs"))
    parser.add_argument("--cache-dir", type=str, default=None)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ensure_drive_cache(args.cache_dir)
    layers = [x.strip() for x in args.layers.split(",") if x.strip()]
    res = run_compose(
        body_npz=args.body_npz,
        subject_id=args.subject_id,
        layers=layers,
        tuck_mode=args.tuck_mode,
        pose_name=args.pose,
        out_dir=args.out_dir,
        seed=args.seed,
        force=args.force,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
