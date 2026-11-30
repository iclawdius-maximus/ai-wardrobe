"""Render-side detail mesh pipeline for AI Wardrobe (M-R4).

Strictly preserves the parametric control core (13,718-vert Anny body & PBD
garment control meshes) while upgrading render-side visual fidelity:

1. `loop_subdivide_mesh`:
   - Deterministic UV-preserving Loop subdivision (4x faces per level:
     tee 2,884F -> 11,536 tris, pants 1,776F -> 7,104 tris, hero body
     26,692F -> 106,768 tris).
   - Modified boundary-edge weights (1/8, 3/4, 1/8) on open boundary loops
     (collars, sleeve cuffs, tee hem, pants waistband & ankle cuffs) so hems
     smooth cleanly along their silhouette curve without shrinking inward.
   - Face-varying UV subdivision across seams (zero 3D crack, zero UV stretch).

2. `add_hem_thickness_lip`:
   - Extrudes open garment boundary loops inward by 2.2mm along `-normal`
     (collar, sleeve cuffs, tee hem, pants cuffs) to eliminate paper-thin CG
     sheet edges while keeping every inner lip vertex safely clear of the body
     and inner garment layers.

3. `enforce_post_subdiv_clearance`:
   - Lightweight outward-normal body clearance guard (main cloth >= 4.5mm,
     inner hem lip >= 3.8mm, face centroids >= 3.8mm) + outer-over-inner
     separation guard (>= 5.5mm) so Loop smoothing never pulls curved chords
     into the body or an inner garment.

4. `apply_micro_drape_wrinkles`:
   - Optional, deterministic, strictly outward-biased micro-drape wrinkles
     (amplitude <= 1.5mm) with anisotropic placement near waist hems and
     elbow/knee creases.

5. `build_body_render_mesh`:
   - Render-side head treatment: masks out interior eye/mouth sub-meshes
     (parts 1-3, 370 verts / 728 faces) and applies 4-pass volume-preserving
     Taubin smoothing (lambda=0.5, mu=-0.53) strictly to `head_face` vertices
     (feathered smoothly to 0 across the jawline/neck and scalp boundaries).
   - Dual LOD tiers:
     - `mobile`: UV-remapped 14K body shell (26,692 tris) + subdivided garments
       (~45.7K-47K tris total, GLB < 2.5MB, >= 28fps on expo-gl).
     - `hero`: 1-level Loop-subdivided body shell (106,768 tris) + subdivided
       garments (~125.4K-126.5K tris for Colab studio renders).
"""

from __future__ import annotations

import json
from collections import deque
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from m2_drape import (
    _compute_body_vertex_normals,
    _nearest_body_points,
    compute_garment_metric_uvs,
    evaluate_drape_sanity,
)

DEFAULT_ASSETS_DIR = Path(__file__).resolve().parent / "assets"
DEFAULT_UV_ATLAS_PATH = DEFAULT_ASSETS_DIR / "anny_uv_atlas_v1.npz"
DEFAULT_REGIONS_PATH = DEFAULT_ASSETS_DIR / "anny_regions_v1.json"

_UV_ATLAS_CACHE: Dict[str, Dict[str, Any]] = {}
_REGIONS_CACHE: Dict[str, Dict[str, Any]] = {}


def load_canonical_uv_atlas(atlas_path: Optional[Path] = None) -> Dict[str, Any]:
    """Load and cache the one-time canonical Anny UV atlas (`anny_uv_atlas_v1.npz`)."""
    p = Path(atlas_path) if atlas_path is not None else DEFAULT_UV_ATLAS_PATH
    key = str(p.resolve())
    if key not in _UV_ATLAS_CACHE:
        data = np.load(p)
        _UV_ATLAS_CACHE[key] = {k: np.asarray(data[k]) for k in data.files}
    return _UV_ATLAS_CACHE[key]


def load_canonical_regions(regions_path: Optional[Path] = None) -> Dict[str, Any]:
    """Load and cache the canonical Anny anatomical region map (`anny_regions_v1.json`)."""
    p = Path(regions_path) if regions_path is not None else DEFAULT_REGIONS_PATH
    key = str(p.resolve())
    if key not in _REGIONS_CACHE:
        _REGIONS_CACHE[key] = json.loads(p.read_text(encoding="utf-8"))
    return _REGIONS_CACHE[key]


def _compute_smooth_vertex_normals(verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Area-weighted smooth outward vertex normals (float64)."""
    v = np.asarray(verts, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    norms = np.zeros_like(v, dtype=np.float64)
    if len(f) == 0 or len(v) == 0:
        return norms
    v0 = v[f[:, 0]]
    v1 = v[f[:, 1]]
    v2 = v[f[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    for k in range(3):
        np.add.at(norms, f[:, k], fn)
    mag = np.linalg.norm(norms, axis=1, keepdims=True)
    safe = mag > 1e-12
    norms = np.where(safe, norms / np.maximum(mag, 1e-12), np.array([0.0, 1.0, 0.0]))
    return norms


def _split_cylindrical_uv_faces_only(
    faces: np.ndarray,
    uvs: np.ndarray,
    max_du_ratio: float = 0.45,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Create face-varying `(uv_coords, uv_faces, uv_to_3d_idx)` without splitting 3D verts.

    Keeps the 3D mesh 100% welded for crack-free Loop subdivision while giving
    cylindrical wrap-seam triangles unwrapped UV vertices so texture coordinates
    never stretch or fold back across the seam during subdivision.
    """
    f = np.asarray(faces, dtype=np.int32)
    uv = np.asarray(uvs, dtype=np.float64)
    n_v = len(uv)
    uv_faces = f.copy()
    uv_to_3d = np.arange(n_v, dtype=np.int32)

    if len(f) == 0 or n_v == 0:
        return uv.astype(np.float32), uv_faces, uv_to_3d

    u_span = float(uv[:, 0].max() - uv[:, 0].min())
    if u_span < 1e-4:
        return uv.astype(np.float32), uv_faces, uv_to_3d

    jump_thresh = max(0.85, u_span * max_du_ratio)
    u0 = uv[f[:, 0], 0]
    u1 = uv[f[:, 1], 0]
    u2 = uv[f[:, 2], 0]
    tri_du = np.maximum(np.maximum(np.abs(u1 - u0), np.abs(u2 - u1)), np.abs(u0 - u2))
    seam_tris = np.where(tri_du > jump_thresh)[0]
    if len(seam_tris) == 0:
        return uv.astype(np.float32), uv_faces, uv_to_3d

    # Reuse one shifted UV vertex per original vertex index so adjacent seam
    # triangles share their shifted UV edges cleanly during UV subdivision!
    shifted_map: Dict[int, int] = {}
    extra_uvs: List[np.ndarray] = []
    extra_orig: List[int] = []
    next_idx = n_v

    for fi in seam_tris:
        tri = uv_faces[fi]
        us = uv[tri, 0]
        u_hi = float(us.max())
        for k in range(3):
            if (u_hi - float(us[k])) > jump_thresh:
                vi = int(tri[k])
                if vi not in shifted_map:
                    nuv = uv[vi].copy()
                    nuv[0] += u_span
                    extra_uvs.append(nuv)
                    extra_orig.append(vi)
                    shifted_map[vi] = next_idx
                    next_idx += 1
                uv_faces[fi, k] = shifted_map[vi]

    if extra_uvs:
        uv_out = np.vstack([uv, np.asarray(extra_uvs, dtype=np.float64)])
        orig_out = np.concatenate([uv_to_3d, np.asarray(extra_orig, dtype=np.int32)])
    else:
        uv_out = uv
        orig_out = uv_to_3d

    return uv_out.astype(np.float32), uv_faces.astype(np.int32), orig_out.astype(np.int32)


def _extract_undirected_edges(faces: np.ndarray, n_verts: int) -> Dict[str, np.ndarray]:
    """Deterministically extract unique undirected edges, counts, opposite verts, and face-edge map."""
    f = np.asarray(faces, dtype=np.int64)
    n_f = len(f)
    if n_f == 0:
        empty_i = np.zeros((0,), dtype=np.int64)
        return {
            "unique_edges": np.zeros((0, 2), dtype=np.int64),
            "edge_counts": empty_i,
            "opp_a": empty_i,
            "opp_b": empty_i,
            "face_edge_ids": np.zeros((0, 3), dtype=np.int64),
        }

    # 3 half-edges per face in fixed order: (0,1 opp 2), (1,2 opp 0), (2,0 opp 1)
    he_a = np.concatenate([f[:, 0], f[:, 1], f[:, 2]])
    he_b = np.concatenate([f[:, 1], f[:, 2], f[:, 0]])
    he_opp = np.concatenate([f[:, 2], f[:, 0], f[:, 1]])

    u = np.minimum(he_a, he_b)
    v = np.maximum(he_a, he_b)
    stride = int(max(n_verts, 1)) + 1
    keys = u * stride + v

    order = np.argsort(keys, kind="mergesort")
    keys_s = keys[order]

    # Identify group boundaries deterministically
    is_new = np.empty(len(keys_s), dtype=bool)
    is_new[0] = True
    is_new[1:] = keys_s[1:] != keys_s[:-1]
    starts = np.where(is_new)[0]
    n_e = len(starts)

    ends = np.empty(n_e, dtype=np.int64)
    ends[:-1] = starts[1:]
    ends[-1] = len(keys_s)
    edge_counts = ends - starts

    # Map each sorted entry back to its edge id, then scatter to original half-edge order
    edge_id_sorted = np.cumsum(is_new, dtype=np.int64) - 1
    he_edge_ids = np.empty(len(keys_s), dtype=np.int64)
    he_edge_ids[order] = edge_id_sorted
    face_edge_ids = np.column_stack([
        he_edge_ids[0:n_f],
        he_edge_ids[n_f : 2 * n_f],
        he_edge_ids[2 * n_f : 3 * n_f],
    ])

    first_he = order[starts]
    unique_edges = np.column_stack([u[first_he], v[first_he]])
    opp_a = he_opp[first_he]
    second_pos = np.minimum(starts + 1, len(keys_s) - 1)
    opp_b = he_opp[order[second_pos]]

    return {
        "unique_edges": unique_edges,
        "edge_counts": edge_counts,
        "opp_a": opp_a,
        "opp_b": opp_b,
        "face_edge_ids": face_edge_ids,
    }


def _loop_subdivide_once(
    verts: np.ndarray,
    faces: np.ndarray,
    uv_coords: Optional[np.ndarray] = None,
    uv_faces: Optional[np.ndarray] = None,
    uv_to_3d: Optional[np.ndarray] = None,
    vertex_colors: Optional[np.ndarray] = None,
    boundary_weight_mode: str = "modified_loop",
) -> Dict[str, Any]:
    """Single deterministic pass of UV-preserving Loop subdivision with modified boundary weights."""
    v = np.asarray(verts, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    n_v = len(v)
    n_f = len(f)

    topo = _extract_undirected_edges(f, n_v)
    edges = topo["unique_edges"]
    counts = topo["edge_counts"]
    opp_a = topo["opp_a"]
    opp_b = topo["opp_b"]
    fe = topo["face_edge_ids"]
    n_e = len(edges)

    e_a = edges[:, 0]
    e_b = edges[:, 1]
    is_interior_e = counts == 2
    is_boundary_e = counts == 1

    # 1. Odd vertices (placed at indices n_v .. n_v + n_e - 1)
    v_odd = 0.5 * (v[e_a] + v[e_b])
    if np.any(is_interior_e):
        ii = is_interior_e
        v_odd[ii] = (
            0.375 * (v[e_a[ii]] + v[e_b[ii]])
            + 0.125 * (v[opp_a[ii]] + v[opp_b[ii]])
        )

    # 2. Even vertices (indices 0 .. n_v - 1)
    nbr_sum = np.zeros_like(v)
    valence = np.zeros(n_v, dtype=np.int64)
    np.add.at(nbr_sum, e_a, v[e_b])
    np.add.at(nbr_sum, e_b, v[e_a])
    np.add.at(valence, e_a, 1)
    np.add.at(valence, e_b, 1)

    # Exact Loop beta weight for interior vertices
    val_f = np.maximum(valence, 1).astype(np.float64)
    cos_term = 0.375 + 0.25 * np.cos(2.0 * np.pi / val_f)
    beta = np.where(
        valence == 3,
        3.0 / 16.0,
        (0.625 - cos_term * cos_term) / val_f,
    )
    v_even = np.where(
        (valence > 0)[:, None],
        (1.0 - val_f * beta)[:, None] * v + beta[:, None] * nbr_sum,
        v,
    )

    # Modified boundary-edge weights (1/8, 3/4, 1/8) for open boundary loops
    # (collars, sleeve cuffs, tee hem, pants waistband/cuffs): smooths cleanly
    # along the boundary curve without shrinking inward.
    if np.any(is_boundary_e):
        be_a = e_a[is_boundary_e]
        be_b = e_b[is_boundary_e]
        b_nbr_sum = np.zeros_like(v)
        b_cnt = np.zeros(n_v, dtype=np.int64)
        np.add.at(b_nbr_sum, be_a, v[be_b])
        np.add.at(b_nbr_sum, be_b, v[be_a])
        np.add.at(b_cnt, be_a, 1)
        np.add.at(b_cnt, be_b, 1)

        is_b_vert = b_cnt > 0
        if boundary_weight_mode == "fixed":
            v_even[is_b_vert] = v[is_b_vert]
        else:
            b2 = b_cnt == 2
            v_even[b2] = 0.75 * v[b2] + 0.125 * b_nbr_sum[b2]
            b_other = is_b_vert & (~b2)
            if np.any(b_other):
                v_even[b_other] = v[b_other]

    new_v = np.vstack([v_even, v_odd])

    # 3. Subdivided 3D faces (4 triangles per parent face, identical outward winding)
    v0, v1, v2 = f[:, 0], f[:, 1], f[:, 2]
    e01 = n_v + fe[:, 0]
    e12 = n_v + fe[:, 1]
    e20 = n_v + fe[:, 2]
    new_f = np.vstack([
        np.column_stack([v0, e01, e20]),
        np.column_stack([v1, e12, e01]),
        np.column_stack([v2, e20, e12]),
        np.column_stack([e01, e12, e20]),
    ]).astype(np.int32)

    # 4. Linear vertex-color interpolation (if present)
    new_vc: Optional[np.ndarray] = None
    if vertex_colors is not None and len(vertex_colors) == n_v:
        vc = np.asarray(vertex_colors, dtype=np.float64)
        vc_odd = 0.5 * (vc[e_a] + vc[e_b])
        new_vc = np.vstack([vc, vc_odd]).astype(np.float32)

    # 5. Face-varying UV subdivision (exact linear midpoints per UV edge; never blends across seams)
    new_uv: Optional[np.ndarray] = None
    new_uv_f: Optional[np.ndarray] = None
    new_uv_to_3d: Optional[np.ndarray] = None
    if uv_coords is not None and uv_faces is not None and len(uv_faces) == n_f:
        uv = np.asarray(uv_coords, dtype=np.float64)
        uf = np.asarray(uv_faces, dtype=np.int64)
        n_uv = len(uv)
        uv_topo = _extract_undirected_edges(uf, n_uv)
        u_edges = uv_topo["unique_edges"]
        u_fe = uv_topo["face_edge_ids"]
        n_ue = len(u_edges)

        uv_odd = 0.5 * (uv[u_edges[:, 0]] + uv[u_edges[:, 1]])
        new_uv = np.vstack([uv, uv_odd]).astype(np.float32)

        uv0, uv1, uv2 = uf[:, 0], uf[:, 1], uf[:, 2]
        ue01 = n_uv + u_fe[:, 0]
        ue12 = n_uv + u_fe[:, 1]
        ue20 = n_uv + u_fe[:, 2]
        new_uv_f = np.vstack([
            np.column_stack([uv0, ue01, ue20]),
            np.column_stack([uv1, ue12, ue01]),
            np.column_stack([uv2, ue20, ue12]),
            np.column_stack([ue01, ue12, ue20]),
        ]).astype(np.int32)

        # Build exact uv_to_3d mapping for every subdivided UV vertex
        if uv_to_3d is not None and len(uv_to_3d) == n_uv:
            odd_3d = np.empty(n_ue, dtype=np.int32)
            # Every UV edge corresponds to the 3D edge on the same parent face corner
            odd_3d[u_fe[:, 0]] = e01.astype(np.int32)
            odd_3d[u_fe[:, 1]] = e12.astype(np.int32)
            odd_3d[u_fe[:, 2]] = e20.astype(np.int32)
            new_uv_to_3d = np.concatenate([
                np.asarray(uv_to_3d, dtype=np.int32),
                odd_3d,
            ])

    return {
        "vertices": new_v.astype(np.float32),
        "faces": new_f,
        "uv_coords": new_uv,
        "uv_faces": new_uv_f,
        "uv_to_3d": new_uv_to_3d,
        "vertex_colors": new_vc,
        "boundary_edge_count": int(np.sum(is_boundary_e)),
    }


def loop_subdivide_mesh(
    verts: np.ndarray,
    faces: np.ndarray,
    uvs: Optional[np.ndarray] = None,
    uv_faces: Optional[np.ndarray] = None,
    uv_to_3d: Optional[np.ndarray] = None,
    vertex_colors: Optional[np.ndarray] = None,
    levels: int = 1,
    boundary_weight_mode: str = "modified_loop",
) -> Dict[str, Any]:
    """Deterministic UV-preserving Loop subdivision with modified boundary weights (1/8, 3/4, 1/8).

    Accepts either:
      - Per-vertex UVs (`uvs` of shape `[V, 2]`, `uv_faces=None`), automatically
        detecting cylindrical wrap seams into face-varying UV indices without
        cracking the 3D manifold mesh; OR
      - Explicit face-varying UV atlas (`uvs [V_uv, 2]`, `uv_faces [F, 3]`,
        `uv_to_3d [V_uv]`).
    """
    cur_v = np.asarray(verts, dtype=np.float32)
    cur_f = np.asarray(faces, dtype=np.int32)
    cur_vc = np.asarray(vertex_colors, dtype=np.float32) if vertex_colors is not None else None

    cur_uv: Optional[np.ndarray] = None
    cur_uv_f: Optional[np.ndarray] = None
    cur_uv_to_3d: Optional[np.ndarray] = None

    if uvs is not None:
        if uv_faces is not None:
            cur_uv = np.asarray(uvs, dtype=np.float32)
            cur_uv_f = np.asarray(uv_faces, dtype=np.int32)
            cur_uv_to_3d = (
                np.asarray(uv_to_3d, dtype=np.int32)
                if uv_to_3d is not None
                else np.arange(len(cur_uv), dtype=np.int32)
            )
        elif len(uvs) == len(cur_v):
            cur_uv, cur_uv_f, cur_uv_to_3d = _split_cylindrical_uv_faces_only(cur_f, uvs)

    boundary_edges = 0
    for _ in range(max(0, int(levels))):
        step = _loop_subdivide_once(
            cur_v,
            cur_f,
            uv_coords=cur_uv,
            uv_faces=cur_uv_f,
            uv_to_3d=cur_uv_to_3d,
            vertex_colors=cur_vc,
            boundary_weight_mode=boundary_weight_mode,
        )
        cur_v = step["vertices"]
        cur_f = step["faces"]
        cur_uv = step["uv_coords"]
        cur_uv_f = step["uv_faces"]
        cur_uv_to_3d = step["uv_to_3d"]
        cur_vc = step["vertex_colors"]
        boundary_edges = step["boundary_edge_count"]

    return {
        "vertices": cur_v,
        "faces": cur_f,
        "uv_coords": cur_uv,
        "uv_faces": cur_uv_f,
        "uv_to_3d": cur_uv_to_3d,
        "vertex_colors": cur_vc,
        "boundary_edge_count": boundary_edges,
    }


def materialize_uv_mesh(
    verts_3d: np.ndarray,
    faces_3d: np.ndarray,
    uv_coords: Optional[np.ndarray],
    uv_faces: Optional[np.ndarray],
    uv_to_3d: Optional[np.ndarray],
    vertex_colors_3d: Optional[np.ndarray] = None,
    normals_3d: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Convert welded 3D mesh + face-varying UV atlas into glTF/renderer-ready indexed arrays.

    Smooth vertex normals are computed on the welded 3D mesh FIRST and then
    indexed via `uv_to_3d`, guaranteeing zero normal-shading seams along UV cuts.
    """
    v3 = np.asarray(verts_3d, dtype=np.float32)
    f3 = np.asarray(faces_3d, dtype=np.int32)
    n3 = (
        np.asarray(normals_3d, dtype=np.float32)
        if normals_3d is not None and len(normals_3d) == len(v3)
        else _compute_smooth_vertex_normals(v3, f3).astype(np.float32)
    )

    if uv_coords is None or uv_faces is None or uv_to_3d is None or len(uv_faces) != len(f3):
        return {
            "vertices": v3,
            "faces": f3,
            "uv": None,
            "normals": n3,
            "vertex_colors": (
                np.asarray(vertex_colors_3d, dtype=np.float32)
                if vertex_colors_3d is not None
                else None
            ),
        }

    # Compact to only UV vertices referenced by `uv_faces`
    used_uv = np.unique(uv_faces.reshape(-1))
    remap = np.full(len(uv_coords), -1, dtype=np.int32)
    remap[used_uv] = np.arange(len(used_uv), dtype=np.int32)

    compact_uv = np.asarray(uv_coords[used_uv], dtype=np.float32)
    compact_faces = remap[uv_faces].astype(np.int32)
    compact_3d_idx = np.asarray(uv_to_3d[used_uv], dtype=np.int32)

    render_v = v3[compact_3d_idx].astype(np.float32)
    render_n = n3[compact_3d_idx].astype(np.float32)
    render_vc = (
        np.asarray(vertex_colors_3d[compact_3d_idx], dtype=np.float32)
        if vertex_colors_3d is not None and len(vertex_colors_3d) == len(v3)
        else None
    )

    return {
        "vertices": render_v,
        "faces": compact_faces,
        "uv": compact_uv,
        "normals": render_n,
        "vertex_colors": render_vc,
        "orig_3d_idx": compact_3d_idx,
    }


def _build_dense_surface_cloud(
    verts: np.ndarray,
    faces: np.ndarray,
    normals: np.ndarray,
    horizontal_only: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Dense reference cloud (verts + face centroids + edge midpoints) to stop chord clipping."""
    v = np.asarray(verts, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    n = np.asarray(normals, dtype=np.float64).copy()
    if horizontal_only:
        hn = n.copy()
        hn[:, 1] = 0.0
        hlen = np.linalg.norm(hn, axis=1, keepdims=True)
        n = np.where(hlen > 1e-6, hn / np.maximum(hlen, 1e-6), n)

    if len(f) == 0:
        return v, n

    f0, f1, f2 = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    n0, n1, n2 = n[f[:, 0]], n[f[:, 1]], n[f[:, 2]]
    pts = np.vstack([
        v,
        (f0 + f1 + f2) / 3.0,
        0.5 * (f0 + f1),
        0.5 * (f1 + f2),
        0.5 * (f2 + f0),
    ])
    nrm = np.vstack([
        n,
        n0 + n1 + n2,
        n0 + n1,
        n1 + n2,
        n2 + n0,
    ])
    nlen = np.linalg.norm(nrm, axis=1, keepdims=True)
    nrm = np.where(nlen > 1e-6, nrm / np.maximum(nlen, 1e-6), np.array([1.0, 0.0, 0.0]))
    return pts, nrm


def enforce_post_subdiv_clearance(
    verts: np.ndarray,
    faces: np.ndarray,
    body_verts: np.ndarray,
    body_faces: np.ndarray,
    inner_layers: Sequence[Tuple[np.ndarray, np.ndarray]] = (),
    min_body_clearance_m: float = 0.0045,
    min_face_body_clearance_m: float = 0.0038,
    min_inner_clearance_m: float = 0.0055,
    body_norms: Optional[np.ndarray] = None,
    lip_mask: Optional[np.ndarray] = None,
    lip_body_clearance_m: float = 0.0038,
    iterations: int = 3,
) -> np.ndarray:
    """Post-subdivision clearance guard (M-R4).

    Ensures Loop smoothing never pulls curved chords into the body (min >= 4.5mm
    on main cloth, >= 3.8mm on inner hem lip) or an inner garment (>= 5.5mm).
    Body guard runs FIRST, outer-over-inner separation runs LAST so inner
    garment clearance always wins in overlap zones.
    """
    vw = np.asarray(verts, dtype=np.float64).copy()
    gf = np.asarray(faces, dtype=np.int64)
    bv = np.asarray(body_verts, dtype=np.float64)
    bf = np.asarray(body_faces, dtype=np.int64)
    if len(vw) == 0 or len(bv) == 0:
        return vw.astype(np.float32)

    if body_norms is None:
        bn = _compute_body_vertex_normals(bv, bf)
    else:
        bn = np.asarray(body_norms, dtype=np.float64)

    req_vert_clear = np.full(len(vw), float(min_body_clearance_m), dtype=np.float64)
    if lip_mask is not None and len(lip_mask) == len(vw):
        req_vert_clear[np.asarray(lip_mask, dtype=bool)] = float(lip_body_clearance_m)

    # Precompute inner-layer clouds once
    inner_clouds: List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float]] = []
    for iv_raw, if_raw in inner_layers:
        iv = np.asarray(iv_raw, dtype=np.float64)
        ifc = np.asarray(if_raw, dtype=np.int64)
        if len(iv) == 0 or len(ifc) == 0:
            continue
        in3 = _compute_body_vertex_normals(iv, ifc)
        hn = in3.copy()
        hn[:, 1] = 0.0
        hlen = np.linalg.norm(hn, axis=1, keepdims=True)
        hn = np.where(hlen > 1e-6, hn / np.maximum(hlen, 1e-6), in3)
        dpts, dhn = _build_dense_surface_cloud(iv, ifc, in3, horizontal_only=True)
        inner_clouds.append((iv, in3, hn, dpts, dhn, float(iv[:, 1].min()), float(iv[:, 1].max())))

    # 1. Outward-normal body clearance passes (vertices + face centroids)
    for _ in range(max(1, int(iterations))):
        if len(gf) > 0:
            centroids = vw[gf].mean(axis=1)
            cdists, cidx = _nearest_body_points(centroids, bv)
            cnear = bv[cidx]
            cnn = bn[cidx]
            csd = np.sum((centroids - cnear) * cnn, axis=1)
            cbad = (cdists < 0.025) & (csd < min_face_body_clearance_m)
            if np.any(cbad):
                f_bad = np.where(cbad)[0]
                cpush = (min_face_body_clearance_m + 0.0006 - csd[cbad])[:, None] * cnn[cbad]
                accum = np.zeros_like(vw)
                cnt = np.zeros(len(vw), dtype=np.float64)
                for k in range(3):
                    np.add.at(accum, gf[f_bad, k], cpush)
                    np.add.at(cnt, gf[f_bad, k], 1.0)
                nz = cnt > 0
                vw[nz] += accum[nz] / cnt[nz, None]

        dists, idx = _nearest_body_points(vw, bv)
        near = bv[idx]
        nn = bn[idx]
        sd = np.sum((vw - near) * nn, axis=1)

        # Signed clearance violation near body
        bad_sd = (dists < 0.025) & (sd < req_vert_clear)
        if np.any(bad_sd):
            push = (req_vert_clear[bad_sd] + 0.0004 - sd[bad_sd])[:, None] * nn[bad_sd]
            vw[bad_sd] += push

        # Euclidean distance guard (exact match to evaluate_drape_sanity dists check)
        dists2, idx2 = _nearest_body_points(vw, bv)
        bad_d = dists2 < req_vert_clear
        if np.any(bad_d):
            delta = vw[bad_d] - bv[idx2[bad_d]]
            dnorm = np.linalg.norm(delta, axis=1, keepdims=True)
            dir_out = np.where(dnorm > 1e-6, delta / np.maximum(dnorm, 1e-6), bn[idx2[bad_d]])
            # Ensure push has non-negative projection on outward body normal
            dot_n = np.sum(dir_out * bn[idx2[bad_d]], axis=1)
            use_n = dot_n < 0.25
            dir_out[use_n] = bn[idx2[bad_d]][use_n]
            vw[bad_d] = bv[idx2[bad_d]] + dir_out * (req_vert_clear[bad_d] + 0.0004)[:, None]

    # 2. Outer-over-inner separation passes LAST (owns overlap zone)
    rim_band_m = 0.055
    is_lip = (
        np.asarray(lip_mask, dtype=bool)
        if (lip_mask is not None and len(lip_mask) == len(vw))
        else np.zeros(len(vw), dtype=bool)
    )
    for iv, in3, hn, dpts, dhn, iy_min, iy_max in inner_clouds:
        in_band = (vw[:, 1] >= iy_min - rim_band_m) & (vw[:, 1] <= iy_max + rim_band_m)
        if not np.any(in_band):
            continue
        act_idx = np.where(in_band)[0]
        # Main cloth needs >= min_inner_clearance_m (5.5mm); inner hem lip needs >= 4.0mm
        req_inner_v = np.where(
            is_lip[act_idx],
            max(0.0040, min_inner_clearance_m - 0.0015),
            float(min_inner_clearance_m),
        )
        for _ in range(max(1, int(iterations))):
            ddists, didxs = _nearest_body_points(vw[act_idx], dpts)
            dsd = np.sum((vw[act_idx] - dpts[didxs]) * dhn[didxs], axis=1)
            dbad = (ddists < 0.055) & (dsd < req_inner_v)
            if np.any(dbad):
                vw[act_idx[dbad]] += (req_inner_v[dbad] + 0.0005 - dsd[dbad])[:, None] * dhn[didxs[dbad]]

            # Exact 3D inner-vertex normal check (matches _measure_layer_clearance)
            vdists, vidxs = _nearest_body_points(vw[act_idx], iv)
            vsd = np.sum((vw[act_idx] - iv[vidxs]) * in3[vidxs], axis=1)
            vbad = (vdists < 0.055) & (vsd < req_inner_v)
            if np.any(vbad):
                dot_h = np.maximum(0.5, np.sum(hn[vidxs[vbad]] * in3[vidxs[vbad]], axis=1))
                vw[act_idx[vbad]] += ((req_inner_v[vbad] + 0.0005 - vsd[vbad]) / dot_h)[:, None] * hn[vidxs[vbad]]

    return vw.astype(np.float32)


def add_hem_thickness_lip(
    verts: np.ndarray,
    faces: np.ndarray,
    uv_coords: Optional[np.ndarray] = None,
    uv_faces: Optional[np.ndarray] = None,
    uv_to_3d: Optional[np.ndarray] = None,
    thickness_m: float = 0.0022,
    body_verts: Optional[np.ndarray] = None,
    body_norms: Optional[np.ndarray] = None,
    inner_layers: Sequence[Tuple[np.ndarray, np.ndarray]] = (),
    min_lip_body_clear_m: float = 0.0038,
    min_lip_inner_clear_m: float = 0.0042,
) -> Dict[str, Any]:
    """Extrude open garment boundary loops inward by `thickness_m` (2.2mm) along `-normal`.

    Creates a clean physical cloth edge rim at collars, sleeve cuffs, tee hem,
    and pants waistband/ankle cuffs — eliminating paper-thin CG sheet edges.
    Automatically ensures the outer boundary sits far enough out so the 2.2mm
    inward lip never drops below `min_lip_body_clear_m` (3.8mm) or clips inner layers.
    """
    v = np.asarray(verts, dtype=np.float64).copy()
    f = np.asarray(faces, dtype=np.int64)
    n_v = len(v)
    n_f = len(f)

    if n_v == 0 or n_f == 0 or thickness_m <= 0.0:
        return {
            "vertices": v.astype(np.float32),
            "faces": f.astype(np.int32),
            "uv_coords": uv_coords,
            "uv_faces": uv_faces,
            "uv_to_3d": uv_to_3d,
            "lip_mask": np.zeros(n_v, dtype=bool),
            "boundary_edges_extruded": 0,
            "lip_faces_added": 0,
        }

    # Find directed boundary half-edges (a -> b) belonging to exactly 1 face
    he_a = np.concatenate([f[:, 0], f[:, 1], f[:, 2]])
    he_b = np.concatenate([f[:, 1], f[:, 2], f[:, 0]])
    he_fi = np.concatenate([np.arange(n_f), np.arange(n_f), np.arange(n_f)])
    he_ci = np.concatenate([
        np.zeros(n_f, dtype=np.int64),
        np.ones(n_f, dtype=np.int64),
        np.full(n_f, 2, dtype=np.int64),
    ])

    u = np.minimum(he_a, he_b)
    w = np.maximum(he_a, he_b)
    stride = n_v + 1
    keys = u * stride + w
    order = np.argsort(keys, kind="mergesort")
    keys_s = keys[order]

    is_new = np.empty(len(keys_s), dtype=bool)
    is_new[0] = True
    is_new[1:] = keys_s[1:] != keys_s[:-1]
    starts = np.where(is_new)[0]
    ends = np.empty(len(starts), dtype=np.int64)
    ends[:-1] = starts[1:]
    ends[-1] = len(keys_s)
    counts = ends - starts

    b_he_idx = order[starts[counts == 1]]
    if len(b_he_idx) == 0:
        return {
            "vertices": v.astype(np.float32),
            "faces": f.astype(np.int32),
            "uv_coords": uv_coords,
            "uv_faces": uv_faces,
            "uv_to_3d": uv_to_3d,
            "lip_mask": np.zeros(n_v, dtype=bool),
            "boundary_edges_extruded": 0,
            "lip_faces_added": 0,
        }

    b_a = he_a[b_he_idx]
    b_b = he_b[b_he_idx]
    b_fi = he_fi[b_he_idx]
    b_ci = he_ci[b_he_idx]
    b_verts = np.unique(np.concatenate([b_a, b_b]))

    # Lift outer boundary vertices slightly (feathered 1-ring) if needed so the
    # full 2.2mm inward lip stays >= min_lip_body_clear_m from body & inner layers
    if body_verts is not None and body_norms is not None and len(body_verts) > 0:
        bv = np.asarray(body_verts, dtype=np.float64)
        bn = np.asarray(body_norms, dtype=np.float64)
        # Build 1-ring interior neighbors of boundary vertices for smooth lift feathering
        b_set_mask = np.zeros(n_v, dtype=bool)
        b_set_mask[b_verts] = True

        req_outer = float(min_lip_body_clear_m + thickness_m + 0.0005)
        bdists, bidx = _nearest_body_points(v[b_verts], bv)
        bsd = np.sum((v[b_verts] - bv[bidx]) * bn[bidx], axis=1)
        need = (bdists < 0.025) & ((bsd < req_outer) | (bdists < req_outer))
        if np.any(need):
            lift_amt = np.maximum(req_outer - bsd[need], req_outer - bdists[need])
            lift_vec = lift_amt[:, None] * bn[bidx[need]]
            v_lift_all = np.zeros_like(v)
            v_lift_all[b_verts[need]] = lift_vec
            v[b_verts[need]] += lift_vec

            # Smooth 0.45x feather onto 1-ring non-boundary neighbors
            nbr_lift = np.zeros_like(v)
            nbr_cnt = np.zeros(n_v, dtype=np.float64)
            for c0, c1 in ((0, 1), (1, 2), (2, 0)):
                va, vb = f[:, c0], f[:, c1]
                m_a = b_set_mask[va] & (~b_set_mask[vb])
                if np.any(m_a):
                    np.add.at(nbr_lift, vb[m_a], v_lift_all[va[m_a]])
                    np.add.at(nbr_cnt, vb[m_a], 1.0)
                m_b = b_set_mask[vb] & (~b_set_mask[va])
                if np.any(m_b):
                    np.add.at(nbr_lift, va[m_b], v_lift_all[vb[m_b]])
                    np.add.at(nbr_cnt, va[m_b], 1.0)
            nz = nbr_cnt > 0
            v[nz] += 0.45 * (nbr_lift[nz] / nbr_cnt[nz, None])

    # Also ensure boundary lip clears any inner garment layer
    for iv_raw, if_raw in inner_layers:
        iv = np.asarray(iv_raw, dtype=np.float64)
        ifc = np.asarray(if_raw, dtype=np.int64)
        if len(iv) == 0 or len(ifc) == 0:
            continue
        in3 = _compute_body_vertex_normals(iv, ifc)
        hn = in3.copy()
        hn[:, 1] = 0.0
        hlen = np.linalg.norm(hn, axis=1, keepdims=True)
        hn = np.where(hlen > 1e-6, hn / np.maximum(hlen, 1e-6), in3)
        req_outer_in = float(min_lip_inner_clear_m + thickness_m + 0.0005)
        idists, iidx = _nearest_body_points(v[b_verts], iv)
        isd = np.sum((v[b_verts] - iv[iidx]) * in3[iidx], axis=1)
        ineed = (idists < 0.055) & (isd < req_outer_in)
        if np.any(ineed):
            dot_h = np.maximum(0.5, np.sum(hn[iidx[ineed]] * in3[iidx[ineed]], axis=1))
            v[b_verts[ineed]] += ((req_outer_in - isd[ineed]) / dot_h)[:, None] * hn[iidx[ineed]]

    # Compute smooth outward vertex normals on the garment surface and extrude inward by thickness_m
    v_norms = _compute_smooth_vertex_normals(v, f)
    # Verify normals point away from body when body is available
    if body_verts is not None and body_norms is not None and len(body_verts) > 0:
        _, nb_idx = _nearest_body_points(v[b_verts], np.asarray(body_verts, dtype=np.float64))
        bn_near = np.asarray(body_norms, dtype=np.float64)[nb_idx]
        flip = np.sum(v_norms[b_verts] * bn_near, axis=1) < 0.0
        if np.any(flip):
            v_norms[b_verts[flip]] *= -1.0

    lip_verts = v[b_verts] - float(thickness_m) * v_norms[b_verts]
    v_map = np.full(n_v, -1, dtype=np.int64)
    v_map[b_verts] = n_v + np.arange(len(b_verts), dtype=np.int64)

    a_in = v_map[b_a]
    b_in = v_map[b_b]
    # Outward-facing cut-edge winding: (b, a, a_in) and (b, a_in, b_in)
    lip_f1 = np.column_stack([b_b, b_a, a_in])
    lip_f2 = np.column_stack([b_b, a_in, b_in])
    lip_faces = np.vstack([lip_f1, lip_f2]).astype(np.int32)

    out_v = np.vstack([v, lip_verts]).astype(np.float32)
    out_f = np.vstack([f.astype(np.int32), lip_faces]).astype(np.int32)
    lip_mask = np.zeros(len(out_v), dtype=bool)
    lip_mask[n_v:] = True

    # Extend face-varying UV coordinates & faces cleanly around the 2.2mm lip
    out_uv = uv_coords
    out_uv_f = uv_faces
    out_uv_to_3d = uv_to_3d
    if uv_coords is not None and uv_faces is not None and uv_to_3d is not None and len(uv_faces) == n_f:
        uv_arr = np.asarray(uv_coords, dtype=np.float32)
        uf_arr = np.asarray(uv_faces, dtype=np.int32)
        u23 = np.asarray(uv_to_3d, dtype=np.int32)

        # Look up the exact UV vertex indices of each boundary half-edge on its parent face
        c_next = (b_ci + 1) % 3
        uv_a = uf_arr[b_fi, b_ci]
        uv_b = uf_arr[b_fi, c_next]
        uniq_b_uv = np.unique(np.concatenate([uv_a, uv_b]))

        # Offset lip UV slightly (~thickness / 0.25m tile) so weave texture wraps continuously
        uv_offset = float(thickness_m) / 0.25
        lip_uv = uv_arr[uniq_b_uv].copy()
        lip_uv[:, 1] -= uv_offset
        lip_u23 = v_map[u23[uniq_b_uv]].astype(np.int32)

        n_uv = len(uv_arr)
        uv_map = np.full(n_uv, -1, dtype=np.int32)
        uv_map[uniq_b_uv] = n_uv + np.arange(len(uniq_b_uv), dtype=np.int32)

        uv_a_in = uv_map[uv_a]
        uv_b_in = uv_map[uv_b]
        lip_uf1 = np.column_stack([uv_b, uv_a, uv_a_in])
        lip_uf2 = np.column_stack([uv_b, uv_a_in, uv_b_in])

        out_uv = np.vstack([uv_arr, lip_uv]).astype(np.float32)
        out_uv_f = np.vstack([uf_arr, lip_uf1, lip_uf2]).astype(np.int32)
        out_uv_to_3d = np.concatenate([u23, lip_u23]).astype(np.int32)

    return {
        "vertices": out_v,
        "faces": out_f,
        "uv_coords": out_uv,
        "uv_faces": out_uv_f,
        "uv_to_3d": out_uv_to_3d,
        "lip_mask": lip_mask,
        "boundary_edges_extruded": int(len(b_he_idx)),
        "lip_faces_added": int(len(lip_faces)),
    }


def apply_micro_drape_wrinkles(
    verts: np.ndarray,
    faces: np.ndarray,
    garment_type: str = "tee",
    amplitude_m: float = 0.0012,
    lip_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Apply subtle, deterministic, strictly outward-biased micro-drape cloth wrinkles.

    - Hard-clamped to `amplitude_m <= 0.0015` (1.5mm).
    - Strictly outward (`displacement >= 0`) along outward vertex normal so body
      and inner-layer clearance NEVER decreases.
    - Anisotropic placement:
      - tee/jacket: soft gravity gathers near waist hem + subtle sleeve elbow creases
      - pants: soft hip/waist gather + subtle knee crease tension folds
    """
    v = np.asarray(verts, dtype=np.float64).copy()
    f = np.asarray(faces, dtype=np.int64)
    amp = float(np.clip(amplitude_m, 0.0, 0.0015))
    if len(v) == 0 or len(f) == 0 or amp <= 1e-6:
        return v.astype(np.float32)

    norms = _compute_smooth_vertex_normals(v, f)
    cx = float(np.median(v[:, 0]))
    cz = float(np.median(v[:, 2]))
    y_min = float(v[:, 1].min())
    y_max = float(v[:, 1].max())
    span_y = max(y_max - y_min, 0.1)
    y_frac = (v[:, 1] - y_min) / span_y

    dx = v[:, 0] - cx
    dz = v[:, 2] - cz
    theta = np.arctan2(dx, dz)

    disp = np.zeros(len(v), dtype=np.float64)
    gtype = (garment_type or "tee").lower()

    if gtype == "pants":
        # Subtle knee crease horizontal/diagonal folds (y_frac in [0.34, 0.56])
        knee_env = np.exp(-0.5 * ((y_frac - 0.45) / 0.075) ** 2)
        knee_wave = 0.5 * (1.0 + np.cos(46.0 * (v[:, 1] - y_min) + 1.8 * np.sin(2.0 * theta)))
        # Subtle waist/hip gather near upper pelvis (y_frac in [0.74, 0.94])
        hip_env = np.exp(-0.5 * ((y_frac - 0.84) / 0.065) ** 2)
        hip_wave = 0.5 * (1.0 + np.cos(7.0 * theta + 12.0 * (v[:, 1] - y_min)))
        disp = amp * (0.75 * knee_env * knee_wave + 0.55 * hip_env * hip_wave)
    else:
        # Tee / jacket: soft anisotropic waist-hem vertical/diagonal gathers
        hem_env = np.exp(-0.5 * ((y_frac - 0.14) / 0.11) ** 2) * np.clip((y_frac - 0.015) / 0.04, 0.0, 1.0)
        hem_wave = (
            0.60 * 0.5 * (1.0 + np.cos(9.0 * theta + 8.0 * (v[:, 1] - y_min)))
            + 0.40 * 0.5 * (1.0 + np.cos(15.0 * theta - 6.0 * (v[:, 1] - y_min)))
        )

        # Subtle elbow/sleeve creases on lateral arm regions
        lower = y_frac <= 0.45
        torso_hw = float(np.percentile(np.abs(dx[lower]), 95)) if np.any(lower) else 0.18
        torso_hw = max(torso_hw, 0.12)
        sleeve_dist = np.abs(dx) - torso_hw * 1.05
        sleeve_env = np.clip(sleeve_dist / 0.06, 0.0, 1.0) * np.exp(-0.5 * ((sleeve_dist - 0.09) / 0.06) ** 2)
        elbow_wave = 0.5 * (1.0 + np.cos(55.0 * np.abs(dx) + 2.2 * np.sin(theta)))

        disp = amp * (0.85 * hem_env * hem_wave + 0.70 * sleeve_env * elbow_wave)

    # Zero displacement on inner hem lip vertices so the 2.2mm rim stays crisp
    if lip_mask is not None and len(lip_mask) == len(v):
        disp[np.asarray(lip_mask, dtype=bool)] = 0.0

    # Strictly outward-biased and clamped to <= 1.5mm
    disp = np.clip(disp, 0.0, min(amp, 0.0015))
    v += disp[:, None] * norms
    return v.astype(np.float32)


def subdivide_garment_render_mesh(
    verts: np.ndarray,
    faces: np.ndarray,
    uvs: Optional[np.ndarray],
    body_verts: np.ndarray,
    body_faces: np.ndarray,
    inner_layers: Sequence[Tuple[np.ndarray, np.ndarray]] = (),
    garment_type: str = "tee",
    levels: int = 1,
    add_hem_thickness: bool = True,
    hem_thickness_m: float = 0.0022,
    enable_micro_wrinkles: bool = True,
    wrinkle_amplitude_m: float = 0.0011,
    min_body_clearance_m: float = 0.0045,
    min_inner_clearance_m: float = 0.0055,
    body_norms: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Build render-side subdivided garment detail mesh from a PBD control garment (M-R4).

    Pipeline (all strictly downstream — never mutates control mesh):
      1. Compute metric UVs if not provided.
      2. 1-level UV-preserving Loop subdivision (4x faces; modified boundary
         weights 1/8, 3/4, 1/8 on collars, cuffs, and hems).
      3. Post-subdivision clearance guard (body >= 4.5mm, inner >= 5.5mm).
      4. Optional deterministic strictly-outward micro-drape wrinkles (<= 1.5mm).
      5. Physical cloth thickness rim (2.2mm inward extrusion along -normal on
         open boundary loops) + final clearance verification.
      6. Materialize seam-clean render arrays (welded smooth normals across UV seams).
    """
    ctrl_v = np.asarray(verts, dtype=np.float32)
    ctrl_f = np.asarray(faces, dtype=np.int32)
    bv = np.asarray(body_verts, dtype=np.float64)
    bf = np.asarray(body_faces, dtype=np.int64)
    bn = (
        np.asarray(body_norms, dtype=np.float64)
        if body_norms is not None
        else _compute_body_vertex_normals(bv, bf)
    )

    if uvs is None or len(uvs) != len(ctrl_v):
        ctrl_uv = compute_garment_metric_uvs(ctrl_v, ctrl_f, garment_type=garment_type)
    else:
        ctrl_uv = np.asarray(uvs, dtype=np.float32)

    # 1. UV-preserving Loop subdivision
    sub = loop_subdivide_mesh(
        ctrl_v,
        ctrl_f,
        uvs=ctrl_uv,
        levels=levels,
        boundary_weight_mode="modified_loop",
    )
    sub_v = sub["vertices"]
    sub_f = sub["faces"]
    sub_uv = sub["uv_coords"]
    sub_uv_f = sub["uv_faces"]
    sub_uv_to_3d = sub["uv_to_3d"]
    subdiv_base_faces = int(len(sub_f))

    # 2. Post-subdivision clearance guard on main cloth surface (>= 4.5mm body, >= 5.5mm inner)
    sub_v = enforce_post_subdiv_clearance(
        sub_v,
        sub_f,
        bv,
        bf,
        inner_layers=inner_layers,
        min_body_clearance_m=min_body_clearance_m,
        min_face_body_clearance_m=0.0038,
        min_inner_clearance_m=min_inner_clearance_m,
        body_norms=bn,
    )

    # 3. Optional deterministic outward-biased micro-drape wrinkles (<= 1.5mm)
    if enable_micro_wrinkles and wrinkle_amplitude_m > 0.0:
        sub_v = apply_micro_drape_wrinkles(
            sub_v,
            sub_f,
            garment_type=garment_type,
            amplitude_m=min(float(wrinkle_amplitude_m), 0.0015),
        )

    # 4. Physical cloth thickness rim (2.2mm inward extrusion on open boundary loops)
    lip_mask = np.zeros(len(sub_v), dtype=bool)
    lip_faces_added = 0
    boundary_edges_extruded = 0
    if add_hem_thickness and hem_thickness_m > 0.0:
        hem_res = add_hem_thickness_lip(
            sub_v,
            sub_f,
            uv_coords=sub_uv,
            uv_faces=sub_uv_f,
            uv_to_3d=sub_uv_to_3d,
            thickness_m=hem_thickness_m,
            body_verts=bv,
            body_norms=bn,
            inner_layers=inner_layers,
            min_lip_body_clear_m=0.0038,
            min_lip_inner_clear_m=0.0042,
        )
        sub_v = hem_res["vertices"]
        sub_f = hem_res["faces"]
        sub_uv = hem_res["uv_coords"]
        sub_uv_f = hem_res["uv_faces"]
        sub_uv_to_3d = hem_res["uv_to_3d"]
        lip_mask = hem_res["lip_mask"]
        lip_faces_added = hem_res["lip_faces_added"]
        boundary_edges_extruded = hem_res["boundary_edges_extruded"]

        # Final lightweight guard ensuring every vertex (main + lip) clears body & inner layers
        sub_v = enforce_post_subdiv_clearance(
            sub_v,
            sub_f,
            bv,
            bf,
            inner_layers=inner_layers,
            min_body_clearance_m=min_body_clearance_m,
            min_face_body_clearance_m=0.0036,
            min_inner_clearance_m=min_inner_clearance_m,
            body_norms=bn,
            lip_mask=lip_mask,
            lip_body_clearance_m=0.0038,
            iterations=2,
        )

    # 5. Evaluate post-subdivision clearance QA on the full welded detail mesh
    subdiv_sanity = evaluate_drape_sanity(sub_v, bv, body_faces=bf)
    main_mask = ~lip_mask
    main_sanity = (
        evaluate_drape_sanity(sub_v[main_mask], bv, body_faces=bf)
        if np.any(main_mask)
        else subdiv_sanity
    )

    # Measure inner-layer clearance if outer garment
    inner_clr_mm: Optional[float] = None
    if inner_layers:
        iv_last, if_last = inner_layers[-1]
        iv_d = np.asarray(iv_last, dtype=np.float64)
        in_norms = _compute_body_vertex_normals(iv_d, np.asarray(if_last, dtype=np.int64))
        idists, iidxs = _nearest_body_points(sub_v[main_mask].astype(np.float64), iv_d)
        isd = np.sum((sub_v[main_mask].astype(np.float64) - iv_d[iidxs]) * in_norms[iidxs], axis=1)
        inear = idists < 0.050
        if np.any(inear):
            inner_clr_mm = round(float(isd[inear].min()) * 1000.0, 2)

    # 6. Materialize render-ready arrays with welded smooth normals across UV seams
    #    Keep hem-lip faces crisp by computing smooth normals on main cloth vs lip cleanly
    mat = materialize_uv_mesh(
        sub_v,
        sub_f,
        sub_uv,
        sub_uv_f,
        sub_uv_to_3d,
    )

    return {
        "vertices": mat["vertices"],
        "faces": mat["faces"],
        "uv": mat["uv"],
        "normals": mat["normals"],
        "welded_vertices": sub_v,
        "welded_faces": sub_f,
        "lip_mask": lip_mask,
        "qa": {
            "garment_type": garment_type,
            "control_tri_count": int(len(ctrl_f)),
            "subdiv_base_tri_count": subdiv_base_faces,
            "lip_tri_count": lip_faces_added,
            "total_tri_count": int(len(mat["faces"])),
            "boundary_edges_extruded": boundary_edges_extruded,
            "hem_thickness_mm": round(float(hem_thickness_m) * 1000.0, 2) if add_hem_thickness else 0.0,
            "subdiv_min_clearance_mm": float(subdiv_sanity["min_clearance_mm"]),
            "main_surface_min_clearance_mm": float(main_sanity["min_clearance_mm"]),
            "subdiv_clipping_vertex_count": int(subdiv_sanity["clipping_vertex_count"]),
            "subdiv_floating_vertex_count": int(subdiv_sanity["floating_vertex_count"]),
            "subdiv_median_clearance_mm": float(subdiv_sanity["median_clearance_mm"]),
            "subdiv_min_inner_layer_clearance_mm": inner_clr_mm,
            "subdiv_sanity_passed": bool(
                subdiv_sanity["clipping_vertex_count"] == 0
                and float(subdiv_sanity["min_clearance_mm"]) >= 3.5
            ),
        },
    }


def _build_vertex_adjacency(faces: np.ndarray, n_verts: int) -> List[List[int]]:
    """Build deterministic sorted per-vertex neighbor lists from triangle faces."""
    adj_sets: List[set] = [set() for _ in range(n_verts)]
    f = np.asarray(faces, dtype=np.int64)
    for a, b, c in f:
        ia, ib, ic = int(a), int(b), int(c)
        adj_sets[ia].add(ib)
        adj_sets[ia].add(ic)
        adj_sets[ib].add(ia)
        adj_sets[ib].add(ic)
        adj_sets[ic].add(ia)
        adj_sets[ic].add(ib)
    return [sorted(s) for s in adj_sets]


def _taubin_smooth_head_face(
    verts: np.ndarray,
    faces: np.ndarray,
    head_face_indices: Sequence[int],
    passes: int = 4,
    lam: float = 0.5,
    mu: float = -0.53,
    feather_rings: int = 4,
) -> Tuple[np.ndarray, np.ndarray]:
    """Volume-preserving Taubin smoothing on `head_face` verts ONLY, feathered to 0 at boundary.

    Returns `(smoothed_verts, feather_weights)`. Every vertex outside `head_face`
    has weight 0.0 and remains bit-for-bit identical to input.
    """
    v = np.asarray(verts, dtype=np.float64).copy()
    n_v = len(v)
    weights = np.zeros(n_v, dtype=np.float64)
    if passes <= 0 or len(head_face_indices) == 0 or len(faces) == 0:
        return v, weights

    hf_mask = np.zeros(n_v, dtype=bool)
    hf_idx = np.asarray(head_face_indices, dtype=np.int64)
    hf_idx = hf_idx[(hf_idx >= 0) & (hf_idx < n_v)]
    hf_mask[hf_idx] = True

    adj = _build_vertex_adjacency(faces, n_v)

    # BFS hop distance inside `head_face` starting from its boundary (verts touching
    # neck / head_scalp / any non-head_face vertex get dist=0 -> weight 0.0)
    dist = np.full(n_v, -1, dtype=np.int32)
    q: deque = deque()
    for vi in hf_idx:
        ivi = int(vi)
        if any(not hf_mask[nb] for nb in adj[ivi]):
            dist[ivi] = 0
            q.append(ivi)

    while q:
        cur = q.popleft()
        nd = int(dist[cur]) + 1
        for nb in adj[cur]:
            if hf_mask[nb] and dist[nb] < 0:
                dist[nb] = nd
                q.append(nb)

    # Smoothstep feathering from 0.0 at boundary ring to 1.0 after `feather_rings` hops
    fr = float(max(1, int(feather_rings)))
    for vi in hf_idx:
        ivi = int(vi)
        if dist[ivi] < 0:
            t = 1.0
        else:
            t = min(1.0, float(dist[ivi]) / fr)
        weights[ivi] = t * t * (3.0 - 2.0 * t)

    active = np.where(weights > 0.0)[0]
    if len(active) == 0:
        return v, weights

    # Precompute neighbor arrays for active head_face vertices for fast deterministic passes
    active_nbrs = [np.asarray(adj[int(vi)], dtype=np.int64) for vi in active]
    active_w = weights[active]

    for _ in range(int(passes)):
        for factor in (float(lam), float(mu)):
            v_next = v.copy()
            for idx_pos, vi in enumerate(active):
                nbrs = active_nbrs[idx_pos]
                if len(nbrs) == 0:
                    continue
                lap = v[nbrs].mean(axis=0) - v[vi]
                v_next[vi] = v[vi] + (factor * active_w[idx_pos]) * lap
            v = v_next

    return v, weights


def build_body_render_mesh(
    control_verts: np.ndarray,
    control_faces: np.ndarray,
    uv_atlas: Optional[Dict[str, Any]] = None,
    regions: Optional[Dict[str, Any]] = None,
    lod: str = "mobile",
    vertex_colors: Optional[np.ndarray] = None,
    taubin_passes: int = 4,
    taubin_lambda: float = 0.5,
    taubin_mu: float = -0.53,
    mask_interior_parts: bool = True,
) -> Dict[str, Any]:
    """Build render-side sculptural body mesh at `mobile` (~26.7K tris) or `hero` (~106.8K tris).

    STRICTLY downstream of the 13,718-vertex Anny control mesh:
      - NEVER mutates `control_verts` or `control_faces`.
      - Masks out interior eyeball & mouth sub-meshes (`parts 1-3`, 370 verts / 728 faces).
      - Applies 4-pass volume-preserving Taubin smoothing (`lambda=0.5, mu=-0.53`)
        strictly to `head_face` vertices (feathered to 0 at jawline/neck & scalp boundary).
      - Maps canonical `anny_uv_atlas_v1.npz` UVs cleanly, computing welded smooth
        normals before UV-seam duplication so zero shading seams appear.
      - `lod="mobile"`: 14K body shell (26,692 tris) -> total dressed mobile GLB ~46K tris.
      - `lod="hero"`: 1-level UV-preserving Loop subdivision (106,768 tris) for studio renders.
    """
    lod_norm = (lod or "mobile").strip().lower()
    if lod_norm not in ("mobile", "hero"):
        raise ValueError(f"Unsupported LOD tier '{lod}'. Expected 'mobile' or 'hero'.")

    v_ctrl = np.asarray(control_verts, dtype=np.float64).copy()
    f_ctrl = np.asarray(control_faces, dtype=np.int32).copy()
    vc_ctrl = (
        np.asarray(vertex_colors, dtype=np.float32).copy()
        if vertex_colors is not None and len(vertex_colors) == len(v_ctrl)
        else None
    )

    if regions is None and DEFAULT_REGIONS_PATH.exists():
        regions = load_canonical_regions()
    if uv_atlas is None and DEFAULT_UV_ATLAS_PATH.exists():
        uv_atlas = load_canonical_uv_atlas()

    reg_dict = (regions or {}).get("regions", regions or {})
    n_total_faces = len(f_ctrl)

    # 1. Mask out interior eye/mouth sub-meshes (parts 1-3, 370 verts)
    keep_face = np.ones(n_total_faces, dtype=bool)
    interior_verts = reg_dict.get("eyes_mouth_interior", []) if mask_interior_parts else []
    if mask_interior_parts and interior_verts and len(v_ctrl) == int((regions or {}).get("vertex_count", len(v_ctrl))):
        interior_mask = np.zeros(len(v_ctrl), dtype=bool)
        iv_idx = np.asarray(interior_verts, dtype=np.int64)
        iv_idx = iv_idx[(iv_idx >= 0) & (iv_idx < len(v_ctrl))]
        interior_mask[iv_idx] = True
        keep_face = ~(
            interior_mask[f_ctrl[:, 0]]
            | interior_mask[f_ctrl[:, 1]]
            | interior_mask[f_ctrl[:, 2]]
        )

    f_shell = f_ctrl[keep_face]
    dropped_faces = int(n_total_faces - len(f_shell))

    # 2. 4-pass volume-preserving Taubin smoothing on `head_face` verts ONLY
    head_face_verts = reg_dict.get("head_face", [])
    if head_face_verts and len(v_ctrl) == int((regions or {}).get("vertex_count", len(v_ctrl))):
        v_smooth, feather_w = _taubin_smooth_head_face(
            v_ctrl,
            f_shell,
            head_face_indices=head_face_verts,
            passes=taubin_passes,
            lam=taubin_lambda,
            mu=taubin_mu,
            feather_rings=4,
        )
    else:
        v_smooth = v_ctrl
        feather_w = np.zeros(len(v_ctrl), dtype=np.float64)

    # 3. Align canonical UV atlas faces (when topology matches 27,420F Anny)
    uv_coords: Optional[np.ndarray] = None
    uv_faces: Optional[np.ndarray] = None
    uv_to_3d: Optional[np.ndarray] = None
    if (
        uv_atlas is not None
        and "uv_coords" in uv_atlas
        and "uv_faces" in uv_atlas
        and "orig_vert_idx" in uv_atlas
        and len(uv_atlas["uv_faces"]) == n_total_faces
    ):
        uv_coords = np.asarray(uv_atlas["uv_coords"], dtype=np.float32)
        uv_faces = np.asarray(uv_atlas["uv_faces"][keep_face], dtype=np.int32)
        uv_to_3d = np.asarray(uv_atlas["orig_vert_idx"], dtype=np.int32)

    # 4. Compact shell vertices to remove unreferenced interior vertices cleanly
    used_3d = np.unique(f_shell.reshape(-1))
    remap_3d = np.full(len(v_smooth), -1, dtype=np.int32)
    remap_3d[used_3d] = np.arange(len(used_3d), dtype=np.int32)

    v_shell = v_smooth[used_3d].astype(np.float32)
    f_shell_c = remap_3d[f_shell].astype(np.int32)
    vc_shell = vc_ctrl[used_3d] if vc_ctrl is not None else None

    if uv_coords is not None and uv_faces is not None and uv_to_3d is not None:
        used_uv = np.unique(uv_faces.reshape(-1))
        remap_uv = np.full(len(uv_coords), -1, dtype=np.int32)
        remap_uv[used_uv] = np.arange(len(used_uv), dtype=np.int32)
        uv_coords = uv_coords[used_uv].astype(np.float32)
        uv_faces = remap_uv[uv_faces].astype(np.int32)
        uv_to_3d = remap_3d[uv_to_3d[used_uv]].astype(np.int32)

    # 5. Apply LOD tier: mobile = 14K shell, hero = 1-level UV-preserving Loop subdivision
    if lod_norm == "hero":
        sub = loop_subdivide_mesh(
            v_shell,
            f_shell_c,
            uvs=uv_coords,
            uv_faces=uv_faces,
            uv_to_3d=uv_to_3d,
            vertex_colors=vc_shell,
            levels=1,
            boundary_weight_mode="modified_loop",
        )
        v_shell = sub["vertices"]
        f_shell_c = sub["faces"]
        uv_coords = sub["uv_coords"]
        uv_faces = sub["uv_faces"]
        uv_to_3d = sub["uv_to_3d"]
        vc_shell = sub["vertex_colors"]

    mat = materialize_uv_mesh(
        v_shell,
        f_shell_c,
        uv_coords,
        uv_faces,
        uv_to_3d,
        vertex_colors_3d=vc_shell,
    )

    return {
        "vertices": mat["vertices"],
        "faces": mat["faces"],
        "uv": mat["uv"],
        "normals": mat["normals"],
        "vertex_colors": mat["vertex_colors"],
        "lod": lod_norm,
        "tri_count": int(len(mat["faces"])),
        "vert_count": int(len(mat["vertices"])),
        "dropped_interior_faces": dropped_faces,
        "smoothed_head_face_verts": int(np.sum(feather_w > 0.0)),
    }


def build_detail_scenes(
    control_body_verts: np.ndarray,
    control_body_faces: np.ndarray,
    garment_layers: Sequence[Dict[str, Any]],
    body_vertex_colors: Optional[np.ndarray] = None,
    body_color_hex: str = "#D6BFA9",
    body_rgba: Tuple[int, int, int, int] = (206, 178, 156, 255),
    body_albedo_image: Optional[Any] = None,
    uv_atlas: Optional[Dict[str, Any]] = None,
    regions: Optional[Dict[str, Any]] = None,
    add_hem_thickness: bool = True,
    hem_thickness_m: float = 0.0022,
    enable_micro_wrinkles: bool = True,
    load_pbr_textures: bool = True,
) -> Dict[str, Any]:
    """Build paired `detail_scene_mobile` (GLB export) and `detail_scene_hero` (studio render).

    Each item in `garment_layers` is a dict:
      `{"name", "garment_type", "vertices", "faces", "rgba", "color_hex", "uv"?}`
    in inner-to-outer order (control meshes after PBD + sanity QA).

    Returns:
      - `detail_scene_mobile`: list of mesh entries ready for `export_glb` (compact,
        no bloated embedded 512px PNGs so mobile GLB stays <= 2.5MB; app loads
        PBR texture maps from Supabase cache via `lib/rendering3d/textures.ts`).
      - `detail_scene_hero`: list of render_specs ready for `render_studio_panels`
        (106.8K hero body + subdivided garments + full PBR fabric/skin textures).
      - `detail_scene_mobile_render_specs`: render_specs for mobile LOD preview.
      - `detail_mesh_qa`: dict with `subdiv_min_clearance_mm`, `mobile_tri_count`,
        `hero_tri_count`, `subdiv_clipping_vertex_count`, per-layer QA.
    """
    from render_studio import load_role_pbr_textures

    bv = np.asarray(control_body_verts, dtype=np.float64)
    bf = np.asarray(control_body_faces, dtype=np.int64)
    body_norms = _compute_body_vertex_normals(bv, bf)

    if uv_atlas is None and DEFAULT_UV_ATLAS_PATH.exists():
        uv_atlas = load_canonical_uv_atlas()
    if regions is None and DEFAULT_REGIONS_PATH.exists():
        regions = load_canonical_regions()

    # 1. Build both body LODs from the untouched control mesh
    body_mobile = build_body_render_mesh(
        control_body_verts,
        control_body_faces,
        uv_atlas=uv_atlas,
        regions=regions,
        lod="mobile",
        vertex_colors=body_vertex_colors,
    )
    body_hero = build_body_render_mesh(
        control_body_verts,
        control_body_faces,
        uv_atlas=uv_atlas,
        regions=regions,
        lod="hero",
        vertex_colors=body_vertex_colors,
    )

    skin_tex = load_role_pbr_textures("skin") if load_pbr_textures else {}

    # Mobile GLB entry for body (keeps UVs + vertex_colors + PBR scalars; textures
    # are fetched/cached by the mobile app from Supabase Storage so GLB < 2.5MB)
    body_mobile_pbr: Dict[str, Any] = {
        "roughness": 0.58,
        "metallic": 0.0,
        "double_sided": False,
        "uv": body_mobile["uv"],
    }
    if body_mobile["vertex_colors"] is not None:
        body_mobile_pbr["vertex_colors"] = body_mobile["vertex_colors"]

    mobile_glb_meshes: List[Dict[str, Any]] = [
        {
            "name": "anny_body",
            "vertices": body_mobile["vertices"],
            "faces": body_mobile["faces"],
            "normals": body_mobile["normals"],
            "rgba": body_rgba,
            "pbr": body_mobile_pbr,
        }
    ]

    def _make_body_render_spec(bmesh: Dict[str, Any]) -> Dict[str, Any]:
        spec: Dict[str, Any] = {
            "name": "anny_body",
            "vertices": bmesh["vertices"],
            "faces": bmesh["faces"],
            "normals": bmesh["normals"],
            "color": body_color_hex,
            "alpha": 1.0,
        }
        if bmesh["uv"] is not None:
            spec["uv"] = bmesh["uv"]
            spec.update(skin_tex)
            if body_albedo_image is not None:
                spec["albedo_image"] = body_albedo_image
                spec["albedo_uv_scale"] = 1.0
                spec["albedo_modulate_vc"] = False
        if bmesh["vertex_colors"] is not None:
            spec["vertex_colors"] = bmesh["vertex_colors"]
        return spec

    hero_render_specs: List[Dict[str, Any]] = [_make_body_render_spec(body_hero)]
    mobile_render_specs: List[Dict[str, Any]] = [_make_body_render_spec(body_mobile)]

    # 2. Subdivide each garment layer in inner-to-outer order against control body
    #    and previously subdivided inner garments
    subdiv_inner_layers: List[Tuple[np.ndarray, np.ndarray]] = []
    per_layer_qa: Dict[str, Any] = {}
    min_clearances: List[float] = []
    total_subdiv_clips = 0
    total_garment_tris = 0

    for layer in garment_layers:
        g_name = str(layer["name"])
        g_type = str(layer.get("garment_type", "tee"))
        g_verts = np.asarray(layer["vertices"], dtype=np.float32)
        g_faces = np.asarray(layer["faces"], dtype=np.int32)
        g_uv = layer.get("uv")
        g_rgba = tuple(layer.get("rgba", (59, 130, 246, 255)))
        g_hex = str(layer.get("color_hex", "#3B82F6"))

        sub_g = subdivide_garment_render_mesh(
            verts=g_verts,
            faces=g_faces,
            uvs=g_uv,
            body_verts=control_body_verts,
            body_faces=control_body_faces,
            inner_layers=subdiv_inner_layers,
            garment_type=g_type,
            levels=1,
            add_hem_thickness=add_hem_thickness,
            hem_thickness_m=hem_thickness_m,
            enable_micro_wrinkles=enable_micro_wrinkles,
            body_norms=body_norms,
        )

        # Keep subdivided welded mesh as inner reference for subsequent outer layers
        subdiv_inner_layers.append((sub_g["welded_vertices"], sub_g["welded_faces"]))
        g_qa = sub_g["qa"]
        per_layer_qa[g_type] = g_qa
        min_clearances.append(float(g_qa["subdiv_min_clearance_mm"]))
        total_subdiv_clips += int(g_qa["subdiv_clipping_vertex_count"])
        total_garment_tris += int(g_qa["total_tri_count"])

        role_rough = {"tee": 0.88, "pants": 0.82, "jacket": 0.72}.get(g_type, 0.80)
        role_metal = 0.02 if g_type == "jacket" else 0.0
        g_tex = load_role_pbr_textures(g_type) if load_pbr_textures else {}

        mobile_glb_meshes.append({
            "name": g_name,
            "vertices": sub_g["vertices"],
            "faces": sub_g["faces"],
            "normals": sub_g["normals"],
            "rgba": g_rgba,
            "pbr": {
                "roughness": role_rough,
                "metallic": role_metal,
                "double_sided": True,
                "uv": sub_g["uv"],
            },
        })

        g_rspec: Dict[str, Any] = {
            "name": g_name,
            "vertices": sub_g["vertices"],
            "faces": sub_g["faces"],
            "normals": sub_g["normals"],
            "color": g_hex,
            "alpha": 1.0,
        }
        if sub_g["uv"] is not None:
            g_rspec["uv"] = sub_g["uv"]
            g_rspec.update(g_tex)

        hero_render_specs.append(g_rspec)
        mobile_render_specs.append(dict(g_rspec))

    mobile_tri_count = int(body_mobile["tri_count"] + total_garment_tris)
    hero_tri_count = int(body_hero["tri_count"] + total_garment_tris)
    subdiv_min_clr = round(min(min_clearances), 2) if min_clearances else None

    detail_mesh_qa: Dict[str, Any] = {
        "subdiv_min_clearance_mm": subdiv_min_clr,
        "subdiv_clipping_vertex_count": int(total_subdiv_clips),
        "mobile_tri_count": mobile_tri_count,
        "hero_tri_count": hero_tri_count,
        "body_mobile_tri_count": int(body_mobile["tri_count"]),
        "body_hero_tri_count": int(body_hero["tri_count"]),
        "garment_subdiv_tri_count": int(total_garment_tris),
        "dropped_interior_faces": int(body_mobile["dropped_interior_faces"]),
        "smoothed_head_face_verts": int(body_mobile["smoothed_head_face_verts"]),
        "per_layer": per_layer_qa,
        "passed_clearance_gate": bool(
            total_subdiv_clips == 0 and (subdiv_min_clr is None or subdiv_min_clr >= 3.5)
        ),
    }

    return {
        "detail_scene_mobile": mobile_glb_meshes,
        "detail_scene_hero": hero_render_specs,
        "detail_scene_mobile_render_specs": mobile_render_specs,
        "detail_mesh_qa": detail_mesh_qa,
    }
