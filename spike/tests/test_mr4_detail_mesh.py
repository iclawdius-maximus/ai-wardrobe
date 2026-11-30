"""Unit & integration tests for M-R4 detail mesh pipeline (`spike/detail_mesh.py`)."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np

SPIKE_DIR = Path(__file__).resolve().parent.parent
if str(SPIKE_DIR) not in sys.path:
    sys.path.insert(0, str(SPIKE_DIR))

from detail_mesh import (  # noqa: E402
    add_hem_thickness_lip,
    apply_micro_drape_wrinkles,
    build_body_render_mesh,
    build_detail_scenes,
    load_canonical_regions,
    load_canonical_uv_atlas,
    loop_subdivide_mesh,
    subdivide_garment_render_mesh,
)
from m2_drape import evaluate_drape_sanity  # noqa: E402


def _make_open_cylinder(
    radius: float = 0.16,
    y0: float = 0.80,
    y1: float = 1.40,
    n_rings: int = 10,
    n_seg: int = 24,
) -> tuple[np.ndarray, np.ndarray]:
    ys = np.linspace(y0, y1, n_rings)
    thetas = np.linspace(0.0, 2.0 * np.pi, n_seg, endpoint=False)
    verts = []
    for y in ys:
        for th in thetas:
            verts.append([radius * np.sin(th), y, radius * np.cos(th)])
    v = np.asarray(verts, dtype=np.float32)
    faces = []
    for r in range(n_rings - 1):
        for s in range(n_seg):
            s_next = (s + 1) % n_seg
            i0 = r * n_seg + s
            i1 = r * n_seg + s_next
            i2 = (r + 1) * n_seg + s
            i3 = (r + 1) * n_seg + s_next
            faces.append([i0, i1, i3])
            faces.append([i0, i3, i2])
    return v, np.asarray(faces, dtype=np.int32)


def test_loop_subdivide_4x_faces_and_modified_boundary_weights() -> None:
    v, f = _make_open_cylinder(radius=0.20, n_rings=6, n_seg=16)
    uv = np.column_stack([
        np.arctan2(v[:, 0], v[:, 2]) / (2.0 * np.pi),
        (v[:, 1] - v[:, 1].min()) / 0.25,
    ]).astype(np.float32)

    sub = loop_subdivide_mesh(v, f, uvs=uv, levels=1, boundary_weight_mode="modified_loop")
    assert len(sub["faces"]) == 4 * len(f)
    assert sub["uv_coords"] is not None
    assert sub["uv_faces"] is not None
    assert len(sub["uv_faces"]) == len(sub["faces"])

    # Verify exact 1/8, 3/4, 1/8 weight on bottom boundary ring (indices 0..15)
    n_seg = 16
    for i in range(n_seg):
        prev_i = (i - 1) % n_seg
        next_i = (i + 1) % n_seg
        expected = 0.75 * v[i] + 0.125 * (v[prev_i] + v[next_i])
        np.testing.assert_allclose(sub["vertices"][i], expected, atol=1e-5)

    # Verify UV seam splitting prevented wrap-around UV stretching
    u_tri = sub["uv_coords"][sub["uv_faces"], 0]
    max_du = float(np.max(u_tri.max(axis=1) - u_tri.min(axis=1)))
    assert max_du < 0.25, f"UV seam stretched after Loop subdiv: max_du={max_du}"


def test_hem_thickness_and_post_subdiv_clearance_guard() -> None:
    # Inner body cylinder (r=0.14m) + outer garment cylinder (r=0.149m -> 9mm ease)
    body_v, body_f = _make_open_cylinder(radius=0.14, y0=0.70, y1=1.50, n_rings=24, n_seg=36)
    garm_v, garm_f = _make_open_cylinder(radius=0.149, y0=0.85, y1=1.35, n_rings=10, n_seg=24)

    res = subdivide_garment_render_mesh(
        verts=garm_v,
        faces=garm_f,
        uvs=None,
        body_verts=body_v,
        body_faces=body_f,
        garment_type="tee",
        levels=1,
        add_hem_thickness=True,
        hem_thickness_m=0.0022,
        enable_micro_wrinkles=True,
    )
    qa = res["qa"]
    assert qa["subdiv_base_tri_count"] == 4 * len(garm_f)
    assert qa["boundary_edges_extruded"] == 2 * (2 * 24)  # top + bottom subdivided boundary rings
    assert qa["lip_tri_count"] == 2 * qa["boundary_edges_extruded"]
    assert qa["subdiv_clipping_vertex_count"] == 0
    assert qa["subdiv_min_clearance_mm"] >= 3.5
    assert qa["main_surface_min_clearance_mm"] >= 4.5
    assert qa["subdiv_sanity_passed"] is True
    assert res["uv"] is not None
    assert len(res["uv"]) == len(res["vertices"])


def test_micro_drape_wrinkles_deterministic_and_strictly_outward() -> None:
    body_v, body_f = _make_open_cylinder(radius=0.14, y0=0.70, y1=1.50, n_rings=24, n_seg=36)
    garm_v, garm_f = _make_open_cylinder(radius=0.155, y0=0.85, y1=1.35, n_rings=20, n_seg=40)

    before_s = evaluate_drape_sanity(garm_v, body_v, body_faces=body_f)
    w1 = apply_micro_drape_wrinkles(garm_v, garm_f, garment_type="tee", amplitude_m=0.0025)
    w2 = apply_micro_drape_wrinkles(garm_v, garm_f, garment_type="tee", amplitude_m=0.0025)

    np.testing.assert_array_equal(w1, w2)
    # Hard-clamped to <= 1.5mm even when caller passes 2.5mm
    max_disp = float(np.linalg.norm(w1 - garm_v, axis=1).max())
    assert max_disp <= 0.0015 + 1e-6
    # Strictly outward-biased: min clearance cannot drop
    after_s = evaluate_drape_sanity(w1, body_v, body_faces=body_f)
    assert after_s["min_clearance_mm"] >= before_s["min_clearance_mm"] - 0.05


def test_body_render_mesh_head_treatment_and_lods() -> None:
    regions = load_canonical_regions()
    atlas = load_canonical_uv_atlas()
    n_verts = int(regions["vertex_count"])
    faces = atlas["orig_vert_idx"][atlas["uv_faces"]].astype(np.int32)

    # Synthetic 13,718-vert control mesh matching canonical Anny topology
    rng = np.random.default_rng(123)
    ctrl_v = rng.normal(0.0, 0.2, size=(n_verts, 3)).astype(np.float32)
    ctrl_v[:, 1] = np.linspace(0.0, 1.75, n_verts, dtype=np.float32)
    ctrl_hash_before = hashlib.sha256(ctrl_v.tobytes()).hexdigest()

    mobile = build_body_render_mesh(ctrl_v, faces, uv_atlas=atlas, regions=regions, lod="mobile")
    hero = build_body_render_mesh(ctrl_v, faces, uv_atlas=atlas, regions=regions, lod="hero")

    # Control mesh must NEVER be mutated
    assert hashlib.sha256(ctrl_v.tobytes()).hexdigest() == ctrl_hash_before
    # Interior parts (370 verts -> 728 faces) masked out
    assert mobile["dropped_interior_faces"] == 728
    assert mobile["tri_count"] == 26692
    assert hero["tri_count"] == 26692 * 4
    assert mobile["smoothed_head_face_verts"] > 0
    assert mobile["uv"] is not None and hero["uv"] is not None
    assert len(mobile["uv"]) == len(mobile["vertices"])
    assert len(hero["uv"]) == len(hero["vertices"])

    # Verify build_detail_scenes exposes expected QA keys
    garm_v, garm_f = _make_open_cylinder(radius=0.45, y0=0.90, y1=1.35, n_rings=6, n_seg=16)
    scenes = build_detail_scenes(
        ctrl_v,
        faces,
        [{
            "name": "layer_1_tee",
            "garment_type": "tee",
            "vertices": garm_v,
            "faces": garm_f,
            "rgba": (59, 130, 246, 255),
            "color_hex": "#3B82F6",
        }],
        load_pbr_textures=False,
    )
    qa = scenes["detail_mesh_qa"]
    assert qa["mobile_tri_count"] == mobile["tri_count"] + qa["garment_subdiv_tri_count"]
    assert qa["hero_tri_count"] == hero["tri_count"] + qa["garment_subdiv_tri_count"]
    assert qa["subdiv_clipping_vertex_count"] == 0
    assert qa["subdiv_min_clearance_mm"] >= 3.5
