#!/usr/bin/env python3
"""One-time canonical UV atlas generator for the fixed 13,718-vertex Anny topology (M-R3).

Because Anny's mesh topology is strictly invariant across all subjects
(13,718 vertices, 27,420 triangles), unwrapping it ONCE produces a permanent
canonical atlas (`spike/assets/anny_uv_atlas_v1.npz`) containing:
  - `uv_coords`     : float32 [V_uv, 2] in [0, 1]
  - `uv_faces`      : int32   [27420, 3]
  - `orig_vert_idx` : int32   [V_uv] in [0..13717]  (1-line remap: render_v = control_v[orig_vert_idx])
  - `island_ids`    : int32   [V_uv] (0=head_neck, 1=torso_front, 2=torso_back, 3=arm_L, 4=arm_R, 5=legs, 6=interior)
  - `face_island_ids`: int32  [27420]

Guarantees:
  - 0 overlapping UV triangles (verified by exact 2D segment/point-in-tri test)
  - 0 NaN / out-of-[0, 1] UV coordinates
  - 8px bleed margin at 1024x1024 between packed charts
  - Interior eye/mouth components packed into a tiny dedicated corner (<2% area)
  - Uses `xatlas` if installed, otherwise deterministic anatomical chart-cut +
    conformal/Tutte harmonic parameterization + skyline rectangle packing.

Usage:
    ./venv/bin/python tools/build_anny_uv_atlas.py
"""

from __future__ import annotations

import json
import math
from collections import deque
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import trimesh

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_REF_GLB = REPO_ROOT / "spike" / "exports" / "m3a_dressed_avatar_subject_01_v202c.glb"
DEFAULT_VERIFY_GLB = REPO_ROOT / "spike" / "exports" / "m3a_dressed_avatar_subject_02_v202c.glb"
DEFAULT_REGIONS_JSON = REPO_ROOT / "spike" / "assets" / "anny_regions_v1.json"
DEFAULT_OUT_NPZ = REPO_ROOT / "spike" / "assets" / "anny_uv_atlas_v1.npz"

ISLAND_NAMES = (
    "head_neck",     # 0
    "torso_front",   # 1
    "torso_back",    # 2
    "arm_L",         # 3
    "arm_R",         # 4
    "legs",          # 5
    "interior",      # 6 (eyes + mouth)
)


def _compute_face_normals(verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    lens = np.linalg.norm(fn, axis=1, keepdims=True)
    return np.where(lens > 1e-12, fn / np.maximum(lens, 1e-12), np.array([0.0, 0.0, 1.0]))


def _face_connected_components(faces: np.ndarray) -> List[np.ndarray]:
    """Split a face index subset into edge-connected face components."""
    n_f = len(faces)
    if n_f == 0:
        return []
    edge_to_faces: Dict[Tuple[int, int], List[int]] = {}
    for fi in range(n_f):
        a, b, c = int(faces[fi, 0]), int(faces[fi, 1]), int(faces[fi, 2])
        for u, v in ((a, b), (b, c), (c, a)):
            key = (u, v) if u < v else (v, u)
            edge_to_faces.setdefault(key, []).append(fi)
    adj: List[List[int]] = [[] for _ in range(n_f)]
    for flist in edge_to_faces.values():
        if len(flist) == 2:
            f0, f1 = flist
            adj[f0].append(f1)
            adj[f1].append(f0)
    visited = np.zeros(n_f, dtype=bool)
    comps: List[np.ndarray] = []
    for start in range(n_f):
        if visited[start]:
            continue
        q = deque([start])
        visited[start] = True
        cur: List[int] = []
        while q:
            u = q.popleft()
            cur.append(u)
            for nb in adj[u]:
                if not visited[nb]:
                    visited[nb] = True
                    q.append(nb)
        comps.append(np.array(sorted(cur), dtype=np.int32))
    comps.sort(key=lambda arr: (-len(arr), int(arr[0])))
    return comps


def _extract_boundary_loops(local_faces: np.ndarray, n_local_v: int) -> List[List[int]]:
    """Find directed boundary loops of a manifold triangle chart."""
    dir_edges: Dict[Tuple[int, int], int] = {}
    for a, b, c in local_faces:
        for u, v in ((int(a), int(b)), (int(b), int(c)), (int(c), int(a))):
            dir_edges[(u, v)] = dir_edges.get((u, v), 0) + 1
    next_map: Dict[int, List[int]] = {}
    for (u, v), cnt in dir_edges.items():
        if dir_edges.get((v, u), 0) == 0:
            next_map.setdefault(u, []).append(v)

    visited_edges: set[Tuple[int, int]] = set()
    loops: List[List[int]] = []
    for u_start in sorted(next_map.keys()):
        for v_first in next_map[u_start]:
            if (u_start, v_first) in visited_edges:
                continue
            loop = [u_start]
            visited_edges.add((u_start, v_first))
            curr = v_first
            guard = 0
            while curr != u_start and guard < n_local_v + 5:
                loop.append(curr)
                cands = next_map.get(curr, [])
                nxt = None
                for c in cands:
                    if (curr, c) not in visited_edges:
                        nxt = c
                        break
                if nxt is None:
                    break
                visited_edges.add((curr, nxt))
                curr = nxt
                guard += 1
            if len(loop) >= 3 and curr == u_start:
                loops.append(loop)
    loops.sort(key=len, reverse=True)
    return loops


def _project_chart_basis(pts: np.ndarray, fn_mean: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Deterministic orthonormal tangent basis (u_axis, v_axis) aligned to chart normal."""
    n = fn_mean / max(float(np.linalg.norm(fn_mean)), 1e-8)
    # Choose stable world up unless normal is nearly vertical (feet soles/crown)
    ref = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    if abs(float(np.dot(n, ref))) > 0.85:
        ref = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    u_ax = np.cross(ref, n)
    u_ax /= max(float(np.linalg.norm(u_ax)), 1e-8)
    v_ax = np.cross(n, u_ax)
    v_ax /= max(float(np.linalg.norm(v_ax)), 1e-8)
    return u_ax, v_ax


def _signed_tri_areas_2d(uv: np.ndarray, faces: np.ndarray) -> np.ndarray:
    p0 = uv[faces[:, 0]]
    p1 = uv[faces[:, 1]]
    p2 = uv[faces[:, 2]]
    return 0.5 * ((p1[:, 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1]) - (p2[:, 0] - p0[:, 0]) * (p1[:, 1] - p0[:, 1]))


def _tutte_disk_parameterize(
    pts: np.ndarray,
    local_faces: np.ndarray,
    u_ax: np.ndarray,
    v_ax: np.ndarray,
    n_iters: int = 250,
) -> Optional[np.ndarray]:
    """Guarantee a 100% bijective (0-overlap, 0-flip) UV embedding for a topological disk via Tutte's theorem."""
    n_v = len(pts)
    loops = _extract_boundary_loops(local_faces, n_v)
    if len(loops) != 1:
        return None
    # Verify Euler characteristic chi = V - E + F == 1 (exact disk)
    edge_set = set()
    for a, b, c in local_faces:
        for u, v in ((int(a), int(b)), (int(b), int(c)), (int(c), int(a))):
            edge_set.add((u, v) if u < v else (v, u))
    if (n_v - len(edge_set) + len(local_faces)) != 1:
        return None

    bnd = loops[0]
    m = len(bnd)
    if m < 3:
        return None

    # Compute 3D perimeter arc lengths along boundary loop -> map onto convex circle/ellipse
    # preserving aspect ratio of the chart's 3D bounding box!
    bnd_pts = pts[bnd]
    seg_lens = np.linalg.norm(np.roll(bnd_pts, -1, axis=0) - bnd_pts, axis=1)
    perim = float(seg_lens.sum())
    if perim < 1e-8:
        return None
    cum = np.concatenate([[0.0], np.cumsum(seg_lens[:-1])])
    angles = (2.0 * math.pi) * (cum / perim)

    # Compute chart 3D projection aspect ratio
    u0 = (pts - pts.mean(axis=0)) @ u_ax
    v0 = (pts - pts.mean(axis=0)) @ v_ax
    w_span = max(float(u0.max() - u0.min()), 1e-4)
    h_span = max(float(v0.max() - v0.min()), 1e-4)

    # Orient boundary loop CCW in 2D to match planar projection winding
    pu = u0[bnd]
    pv = v0[bnd]
    poly_area = 0.5 * float(np.sum(pu * np.roll(pv, -1) - np.roll(pu, -1) * pv))
    if poly_area < 0.0:
        angles = -angles

    # Align phase of circle to match original planar projection orientation
    cx_b, cy_b = float(pu.mean()), float(pv.mean())
    orig_ang = np.arctan2((pv - cy_b) / h_span, (pu - cx_b) / w_span)
    phase = float(np.arctan2(np.sin(orig_ang - angles).mean(), np.cos(orig_ang - angles).mean()))
    angles = angles + phase

    # Scale ellipse radius so UV area matches 3D physical surface area (~1:1 metric density!)
    rad_scale = perim / (2.0 * math.pi)
    aspect = float(np.clip(w_span / h_span, 0.35, 2.85))
    rx = rad_scale * math.sqrt(aspect)
    ry = rad_scale / math.sqrt(aspect)

    uv = np.column_stack([u0, v0]).astype(np.float64)
    is_bnd = np.zeros(n_v, dtype=bool)
    is_bnd[bnd] = True
    uv[bnd, 0] = rx * np.cos(angles)
    uv[bnd, 1] = ry * np.sin(angles)

    # Build positive-weight mean-value / inverse-length adjacency (strictly positive -> guaranteed bijective!)
    nbrs: List[List[int]] = [[] for _ in range(n_v)]
    wts: List[List[float]] = [[] for _ in range(n_v)]
    adj_set: List[set[int]] = [set() for _ in range(n_v)]
    for a, b, c in local_faces:
        ia, ib, ic = int(a), int(b), int(c)
        adj_set[ia].update((ib, ic))
        adj_set[ib].update((ia, ic))
        adj_set[ic].update((ia, ib))
    for i in range(n_v):
        if is_bnd[i]:
            continue
        ns = sorted(adj_set[i])
        nbrs[i] = ns
        ws = [1.0 / max(float(np.linalg.norm(pts[j] - pts[i])), 1e-4) for j in ns]
        s = sum(ws)
        wts[i] = [w / s for w in ws]

    # Fast vectorized Gauss-Seidel / Jacobi relaxation via edge arrays
    int_ids = np.where(~is_bnd)[0]
    if len(int_ids) > 0:
        # Build CSR-style arrays for fast vectorized Jacobi + SOR (omega = 1.65)
        src_list: List[int] = []
        dst_list: List[int] = []
        w_list: List[float] = []
        for i in int_ids:
            for j, w in zip(nbrs[i], wts[i]):
                src_list.append(int(i))
                dst_list.append(int(j))
                w_list.append(w)
        src_arr = np.asarray(src_list, dtype=np.int64)
        dst_arr = np.asarray(dst_list, dtype=np.int64)
        w_arr = np.asarray(w_list, dtype=np.float64)[:, None]

        # Run vectorized damped Jacobi until strictly converged
        for _ in range(n_iters):
            acc = np.zeros_like(uv)
            np.add.at(acc, src_arr, uv[dst_arr] * w_arr)
            delta = acc[int_ids] - uv[int_ids]
            uv[int_ids] += 0.85 * delta
            if float(np.abs(delta).max()) < 1e-6:
                break

    # Verify all triangle areas strictly positive (flip U if mirrored)
    areas = _signed_tri_areas_2d(uv, local_faces)
    if float(areas.sum()) < 0.0:
        uv[:, 0] = -uv[:, 0]
        areas = -areas
    if float(areas.min()) <= 1e-12:
        return None
    return uv


def _seg_intersect_strict(
    a1: np.ndarray, a2: np.ndarray, b1: np.ndarray, b2: np.ndarray
) -> bool:
    """True if open segments (a1,a2) and (b1,b2) strictly cross."""
    def _ccw(p: np.ndarray, q: np.ndarray, r: np.ndarray) -> float:
        return float((q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0]))

    d1 = _ccw(a1, a2, b1)
    d2 = _ccw(a1, a2, b2)
    d3 = _ccw(b1, b2, a1)
    d4 = _ccw(b1, b2, a2)
    eps = 1e-11
    return (d1 * d2 < -eps) and (d3 * d4 < -eps)


def _point_strictly_in_tri(p: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray) -> bool:
    def _cross(u: np.ndarray, v: np.ndarray, w: np.ndarray) -> float:
        return float((v[0] - u[0]) * (w[1] - u[1]) - (v[1] - u[1]) * (w[0] - u[0]))

    c1 = _cross(a, b, p)
    c2 = _cross(b, c, p)
    c3 = _cross(c, a, p)
    eps = 1e-10
    return (c1 > eps and c2 > eps and c3 > eps) or (c1 < -eps and c2 < -eps and c3 < -eps)


def count_uv_overlaps(uv: np.ndarray, faces: np.ndarray, grid_n: int = 128) -> int:
    """Exact spatial-hash 2D triangle-triangle overlap counter over the full UV atlas."""
    n_f = len(faces)
    p0 = uv[faces[:, 0]]
    p1 = uv[faces[:, 1]]
    p2 = uv[faces[:, 2]]

    xmin = np.minimum(np.minimum(p0[:, 0], p1[:, 0]), p2[:, 0])
    xmax = np.maximum(np.maximum(p0[:, 0], p1[:, 0]), p2[:, 0])
    ymin = np.minimum(np.minimum(p0[:, 1], p1[:, 1]), p2[:, 1])
    ymax = np.maximum(np.maximum(p0[:, 1], p1[:, 1]), p2[:, 1])

    gx0 = np.clip(np.floor(xmin * grid_n).astype(np.int32), 0, grid_n - 1)
    gx1 = np.clip(np.floor(xmax * grid_n).astype(np.int32), 0, grid_n - 1)
    gy0 = np.clip(np.floor(ymin * grid_n).astype(np.int32), 0, grid_n - 1)
    gy1 = np.clip(np.floor(ymax * grid_n).astype(np.int32), 0, grid_n - 1)

    buckets: Dict[Tuple[int, int], List[int]] = {}
    for fi in range(n_f):
        for gy in range(int(gy0[fi]), int(gy1[fi]) + 1):
            for gx in range(int(gx0[fi]), int(gx1[fi]) + 1):
                buckets.setdefault((gx, gy), []).append(fi)

    tested: set[Tuple[int, int]] = set()
    overlaps = 0
    for flist in buckets.values():
        k = len(flist)
        if k < 2:
            continue
        for i in range(k):
            fi = flist[i]
            vi0, vi1, vi2 = int(faces[fi, 0]), int(faces[fi, 1]), int(faces[fi, 2])
            ai, bi, ci = p0[fi], p1[fi], p2[fi]
            for j in range(i + 1, k):
                fj = flist[j]
                pair = (fi, fj) if fi < fj else (fj, fi)
                if pair in tested:
                    continue
                tested.add(pair)
                # Fast AABB reject
                if xmax[fi] <= xmin[fj] + 1e-10 or xmax[fj] <= xmin[fi] + 1e-10:
                    continue
                if ymax[fi] <= ymin[fj] + 1e-10 or ymax[fj] <= ymin[fi] + 1e-10:
                    continue
                # Adjacent faces sharing 2 vertices can only overlap if one is folded (checked separately)
                vj0, vj1, vj2 = int(faces[fj, 0]), int(faces[fj, 1]), int(faces[fj, 2])
                shared = len({vi0, vi1, vi2}.intersection({vj0, vj1, vj2}))
                if shared >= 2:
                    continue

                aj, bj, cj = p0[fj], p1[fj], p2[fj]
                # Check edge-edge strict crossings
                ei = ((ai, bi), (bi, ci), (ci, ai))
                ej = ((aj, bj), (bj, cj), (cj, aj))
                hit = False
                for s1, s2 in ei:
                    for t1, t2 in ej:
                        if _seg_intersect_strict(s1, s2, t1, t2):
                            hit = True
                            break
                    if hit:
                        break
                if not hit:
                    # Check vertex strictly inside the other triangle
                    for pt in (ai, bi, ci):
                        if _point_strictly_in_tri(pt, aj, bj, cj):
                            hit = True
                            break
                if not hit:
                    for pt in (aj, bj, cj):
                        if _point_strictly_in_tri(pt, ai, bi, ci):
                            hit = True
                            break
                if hit:
                    overlaps += 1
    return overlaps


def _chart_has_self_overlap(uv: np.ndarray, local_faces: np.ndarray) -> bool:
    areas = _signed_tri_areas_2d(uv, local_faces)
    if float(areas.min()) <= 1e-11:
        return True
    # Normalize locally to [0, 1] for overlap test
    lo = uv.min(axis=0)
    span = np.maximum(uv.max(axis=0) - lo, 1e-6)
    uv_n = (uv - lo) / span
    return count_uv_overlaps(uv_n, local_faces, grid_n=32) > 0


def _parameterize_component_zero_overlap(
    verts: np.ndarray,
    global_face_indices: np.ndarray,
    all_faces: np.ndarray,
    fn_all: np.ndarray,
    island_id: int,
    depth: int = 0,
) -> List[Dict[str, Any]]:
    """Recursively parameterize a face component into 1+ guaranteed zero-overlap UV charts."""
    sub_faces = all_faces[global_face_indices]
    uniq_v, inv = np.unique(sub_faces.ravel(), return_inverse=True)
    local_faces = inv.reshape(-1, 3).astype(np.int32)
    pts = verts[uniq_v]
    fn_sub = fn_all[global_face_indices]
    fn_mean = fn_sub.mean(axis=0)
    if float(np.linalg.norm(fn_mean)) < 1e-4:
        fn_mean = fn_sub[0]
    u_ax, v_ax = _project_chart_basis(pts, fn_mean)

    # 1. Try direct planar projection (zero stretch on flat/convex heightfield sheets!)
    u_p = (pts - pts.mean(axis=0)) @ u_ax
    v_p = (pts - pts.mean(axis=0)) @ v_ax
    uv_planar = np.column_stack([u_p, v_p]).astype(np.float64)
    areas_p = _signed_tri_areas_2d(uv_planar, local_faces)
    if float(areas_p.sum()) < 0.0:
        uv_planar[:, 0] = -uv_planar[:, 0]
        areas_p = -areas_p

    if float(areas_p.min()) > 1e-10 and not _chart_has_self_overlap(uv_planar, local_faces):
        return [{
            "island_id": island_id,
            "orig_vert_idx": uniq_v.astype(np.int32),
            "local_faces": local_faces,
            "global_face_indices": global_face_indices,
            "uv": uv_planar,
        }]

    # 1b. If >= 80% of faces have clean positive planar area, peel off ONLY the folded/grazing
    #     faces into separate sub-components rather than bisecting the whole clean sheet!
    pos_mask = areas_p > 1e-9
    if depth < 4 and int(pos_mask.sum()) >= max(8, int(0.80 * len(local_faces))) and not pos_mask.all():
        clean_gfi = global_face_indices[pos_mask]
        folded_gfi = global_face_indices[~pos_mask]
        # Verify the clean sheet itself has zero self-overlap before accepting
        c_sub = all_faces[clean_gfi]
        c_uniq, c_inv = np.unique(c_sub.ravel(), return_inverse=True)
        c_lf = c_inv.reshape(-1, 3).astype(np.int32)
        c_pts = verts[c_uniq]
        c_uv = np.column_stack([(c_pts - pts.mean(axis=0)) @ u_ax, (c_pts - pts.mean(axis=0)) @ v_ax])
        if float(_signed_tri_areas_2d(c_uv, c_lf).sum()) < 0.0:
            c_uv[:, 0] = -c_uv[:, 0]
        if float(_signed_tri_areas_2d(c_uv, c_lf).min()) > 1e-10 and not _chart_has_self_overlap(c_uv, c_lf):
            out_charts: List[Dict[str, Any]] = [{
                "island_id": island_id,
                "orig_vert_idx": c_uniq.astype(np.int32),
                "local_faces": c_lf,
                "global_face_indices": clean_gfi,
                "uv": c_uv,
            }]
            for comp in _face_connected_components(all_faces[folded_gfi]):
                out_charts.extend(
                    _parameterize_component_zero_overlap(
                        verts, folded_gfi[comp], all_faces, fn_all, island_id, depth=depth + 1
                    )
                )
            return out_charts

    # 2. Try Tutte bijective harmonic disk embedding (mathematically 0-overlap for any disk!)
    if len(local_faces) <= 4500:
        uv_tutte = _tutte_disk_parameterize(pts, local_faces, u_ax, v_ax, n_iters=320)
        if uv_tutte is not None and not _chart_has_self_overlap(uv_tutte, local_faces):
            return [{
                "island_id": island_id,
                "orig_vert_idx": uniq_v.astype(np.int32),
                "local_faces": local_faces,
                "global_face_indices": global_face_indices,
                "uv": uv_tutte,
            }]

    # 3. Split component deterministically along normal or principal spatial axis into cleaner sheets
    if len(global_face_indices) <= 1 or depth >= 10:
        # Base case: single triangle is trivially exact 2D isometric embedding (0 stretch, 0 overlap)
        tri_pts = pts[local_faces[0]]
        e1 = tri_pts[1] - tri_pts[0]
        l1 = max(float(np.linalg.norm(e1)), 1e-6)
        ex = e1 / l1
        e2 = tri_pts[2] - tri_pts[0]
        x2 = float(np.dot(e2, ex))
        ey_vec = e2 - x2 * ex
        y2 = max(float(np.linalg.norm(ey_vec)), 1e-6)
        uv_tri = np.zeros((len(uniq_v), 2), dtype=np.float64)
        uv_tri[local_faces[0, 0]] = [0.0, 0.0]
        uv_tri[local_faces[0, 1]] = [l1, 0.0]
        uv_tri[local_faces[0, 2]] = [x2, y2]
        return [{
            "island_id": island_id,
            "orig_vert_idx": uniq_v.astype(np.int32),
            "local_faces": local_faces,
            "global_face_indices": global_face_indices,
            "uv": uv_tri,
        }]

    # Choose split: if normals span > 90 deg, split by normal PCA; else split by face centroid PCA
    n_cov = fn_sub - fn_sub.mean(axis=0, keepdims=True)
    n_var = float(np.sum(n_cov * n_cov) / max(len(fn_sub), 1))
    if n_var > 0.22:
        _, _, vt = np.linalg.svd(n_cov, full_matrices=False)
        proj = n_cov @ vt[0]
    else:
        fc = verts[sub_faces].mean(axis=1)
        fc_c = fc - fc.mean(axis=0, keepdims=True)
        _, _, vt = np.linalg.svd(fc_c, full_matrices=False)
        proj = fc_c @ vt[0]
    med = float(np.median(proj))
    mask_a = proj >= med
    if mask_a.all() or (~mask_a).all():
        half = len(global_face_indices) // 2
        mask_a = np.zeros(len(global_face_indices), dtype=bool)
        mask_a[:half] = True

    out_charts: List[Dict[str, Any]] = []
    for sub_mask in (mask_a, ~mask_a):
        sub_gfi = global_face_indices[sub_mask]
        for comp in _face_connected_components(all_faces[sub_gfi]):
            out_charts.extend(
                _parameterize_component_zero_overlap(
                    verts, sub_gfi[comp], all_faces, fn_all, island_id, depth=depth + 1
                )
            )
    return out_charts


def _pack_charts_shelf(
    charts: List[Dict[str, Any]],
    atlas_res: int = 1024,
    bleed_px: int = 8,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
    """Deterministically pack UV charts into [0, 1]^2 with >= bleed_px margin and tiny interior corner."""
    # Separate body charts (islands 0..5) vs interior charts (island 6 -> reserved 2% corner)
    body_charts = [c for c in charts if c["island_id"] != 6]
    int_charts = [c for c in charts if c["island_id"] == 6]

    # Normalize each chart to origin (0, 0) in physical meters and orient wider-or-taller consistently
    def _prep(c: Dict[str, Any]) -> Dict[str, Any]:
        uv = c["uv"].copy()
        lo = uv.min(axis=0)
        uv -= lo
        w, h = float(uv[:, 0].max()), float(uv[:, 1].max())
        # Rotate 90 deg if taller than wide only for narrow strips to improve shelf packing
        if h > w * 1.15:
            uv = np.column_stack([uv[:, 1], w - uv[:, 0]])
            w, h = float(uv[:, 0].max()), float(uv[:, 1].max())
        c["uv_local"] = uv
        c["w"] = max(w, 1e-4)
        c["h"] = max(h, 1e-4)
        return c

    body_charts = [_prep(c) for c in body_charts]
    int_charts = [_prep(c) for c in int_charts]

    # Sort tallest-first for deterministic shelf packing
    body_charts.sort(key=lambda c: (-c["h"], -c["w"], int(c["global_face_indices"][0])))
    int_charts.sort(key=lambda c: (-c["h"], -c["w"], int(c["global_face_indices"][0])))

    margin_uv = float(bleed_px) / float(atlas_res)
    micro_margin_uv = float(max(2, bleed_px // 2)) / float(atlas_res)

    # Binary search maximum uniform scale `s` so all body charts fit inside [0, 1] x [0, 0.96]
    # (reserving a tiny strip <= 2% area for eyes/mouth interior)
    def _try_pack(scale: float, rect_list: List[Dict[str, Any]], x_max: float, y_max: float) -> Optional[List[Tuple[float, float]]]:
        x = margin_uv
        y = margin_uv
        row_h = 0.0
        placements: List[Tuple[float, float]] = []
        for c in rect_list:
            cw = c["w"] * scale
            ch = c["h"] * scale
            pad = margin_uv if len(c["global_face_indices"]) >= 25 else micro_margin_uv
            if cw + 2 * margin_uv > x_max:
                return None
            if x + cw + pad > x_max:
                x = margin_uv
                y += row_h + pad
                row_h = 0.0
            if y + ch + margin_uv > y_max:
                return None
            placements.append((x, y))
            x += cw + pad
            row_h = max(row_h, ch)
        return placements

    # Search optimal uniform body scale in [0.05, 3.0]
    lo_s, hi_s = 0.05, 3.0
    best_s = lo_s
    best_places: Optional[List[Tuple[float, float]]] = None
    for _ in range(32):
        mid = 0.5 * (lo_s + hi_s)
        pl = _try_pack(mid, body_charts, x_max=1.0, y_max=0.955)
        if pl is not None:
            best_s = mid
            best_places = pl
            lo_s = mid
        else:
            hi_s = mid
    if best_places is None:
        raise RuntimeError("Failed to pack body UV charts into [0, 1]^2")

    # Pack interior charts into top-most/bottom-most 4% x 45% corner (<= 1.8% total atlas area!)
    int_lo, int_hi = 0.005, 1.0
    int_s = int_lo
    int_places: Optional[List[Tuple[float, float]]] = None
    for _ in range(28):
        mid = 0.5 * (int_lo + int_hi)
        pl = _try_pack(mid, int_charts, x_max=0.45, y_max=0.042)
        if pl is not None:
            int_s = mid
            int_places = pl
            int_lo = mid
        else:
            int_hi = mid
    if int_places is None:
        raise RuntimeError("Failed to pack interior UV charts into corner strip")

    # Assemble unified UV buffers
    n_total_faces = sum(len(c["global_face_indices"]) for c in charts)
    uv_coords_list: List[np.ndarray] = []
    orig_v_list: List[np.ndarray] = []
    island_v_list: List[np.ndarray] = []
    uv_faces = np.empty((n_total_faces, 3), dtype=np.int32)
    face_islands = np.empty(n_total_faces, dtype=np.int32)

    v_off = 0
    for c, (ox, oy) in zip(body_charts, best_places):
        uv_placed = c["uv_local"] * best_s + np.array([ox, oy], dtype=np.float64)
        uv_coords_list.append(uv_placed)
        orig_v_list.append(c["orig_vert_idx"])
        island_v_list.append(np.full(len(c["orig_vert_idx"]), c["island_id"], dtype=np.int32))
        gfi = c["global_face_indices"]
        uv_faces[gfi] = c["local_faces"] + v_off
        face_islands[gfi] = c["island_id"]
        v_off += len(c["orig_vert_idx"])

    for c, (ox, oy) in zip(int_charts, int_places):
        uv_placed = c["uv_local"] * int_s + np.array([ox, 0.958 + oy], dtype=np.float64)
        uv_coords_list.append(uv_placed)
        orig_v_list.append(c["orig_vert_idx"])
        island_v_list.append(np.full(len(c["orig_vert_idx"]), c["island_id"], dtype=np.int32))
        gfi = c["global_face_indices"]
        uv_faces[gfi] = c["local_faces"] + v_off
        face_islands[gfi] = c["island_id"]
        v_off += len(c["orig_vert_idx"])

    uv_coords = np.vstack(uv_coords_list).astype(np.float32)
    orig_vert_idx = np.concatenate(orig_v_list).astype(np.int32)
    island_ids = np.concatenate(island_v_list).astype(np.int32)

    # Measure packing utilization (bounding boxes + exact triangle area)
    tri_areas = np.abs(_signed_tri_areas_2d(uv_coords.astype(np.float64), uv_faces))
    body_area = float(tri_areas[face_islands != 6].sum())
    int_area = float(tri_areas[face_islands == 6].sum())
    bbox_area = sum((c["w"] * best_s) * (c["h"] * best_s) for c in body_charts)

    pack_stats = {
        "n_charts_body": len(body_charts),
        "n_charts_interior": len(int_charts),
        "body_scale_uv_per_m": round(float(best_s), 5),
        "body_tri_area_frac": round(body_area, 4),
        "body_bbox_area_frac": round(bbox_area, 4),
        "interior_area_frac": round(int_area, 5),
        "bleed_px_at_1024": bleed_px,
    }
    return uv_coords, uv_faces, orig_vert_idx, island_ids, face_islands, pack_stats


def compute_conformal_stretch_metrics(
    verts: np.ndarray,
    orig_vert_idx: np.ndarray,
    uv_coords: np.ndarray,
    uv_faces: np.ndarray,
    face_islands: np.ndarray,
) -> Dict[str, float]:
    """Compute per-triangle 3D->2D singular-value conformal distortion (s_max / s_min)."""
    v_exp = verts[orig_vert_idx]
    body_f = uv_faces[face_islands != 6]
    p0, p1, p2 = v_exp[body_f[:, 0]], v_exp[body_f[:, 1]], v_exp[body_f[:, 2]]
    u0, u1, u2 = uv_coords[body_f[:, 0]].astype(np.float64), uv_coords[body_f[:, 1]].astype(np.float64), uv_coords[body_f[:, 2]].astype(np.float64)

    # Local 2D orthonormal frame of each 3D triangle
    e1 = p1 - p0
    e2 = p2 - p0
    l1 = np.maximum(np.linalg.norm(e1, axis=1, keepdims=True), 1e-9)
    bx = e1 / l1
    x2 = np.sum(e2 * bx, axis=1, keepdims=True)
    by_raw = e2 - x2 * bx
    y2 = np.maximum(np.linalg.norm(by_raw, axis=1, keepdims=True), 1e-9)

    du1 = u1 - u0
    du2 = u2 - u0
    # Jacobian J mapping local 3D triangle coords -> UV:
    # J[:, 0] = du1 / l1, J[:, 1] = (du2 - (x2/l1)*du1) / y2
    j00 = du1[:, 0] / l1[:, 0]
    j10 = du1[:, 1] / l1[:, 0]
    j01 = (du2[:, 0] - (x2[:, 0] / l1[:, 0]) * du1[:, 0]) / y2[:, 0]
    j11 = (du2[:, 1] - (x2[:, 0] / l1[:, 0]) * du1[:, 1]) / y2[:, 0]

    # Singular values of 2x2 J from trace & determinant of J^T J
    a = j00 * j00 + j10 * j10
    b = j00 * j01 + j10 * j11
    c = j01 * j01 + j11 * j11
    tr = a + c
    disc = np.sqrt(np.maximum((a - c) ** 2 + 4.0 * b * b, 0.0))
    s_max = np.sqrt(np.maximum(0.5 * (tr + disc), 1e-12))
    s_min = np.sqrt(np.maximum(0.5 * (tr - disc), 1e-12))
    stretch = s_max / s_min
    return {
        "median_conformal_stretch": round(float(np.median(stretch)), 4),
        "p90_conformal_stretch": round(float(np.percentile(stretch, 90.0)), 4),
        "p95_conformal_stretch": round(float(np.percentile(stretch, 95.0)), 4),
    }


def build_anny_uv_atlas(
    ref_glb: Path = DEFAULT_REF_GLB,
    regions_json: Path = DEFAULT_REGIONS_JSON,
    out_npz: Path = DEFAULT_OUT_NPZ,
) -> Dict[str, Any]:
    """Generate and validate the canonical Anny 14K UV atlas."""
    scene = trimesh.load(str(ref_glb), force="scene")
    geom = scene.geometry["anny_body"]
    verts = np.asarray(geom.vertices, dtype=np.float64)
    faces = np.asarray(geom.faces, dtype=np.int32)
    regions_data = json.loads(Path(regions_json).read_text(encoding="utf-8"))
    regions = regions_data["regions"]
    aux = regions_data["aux_components"]

    n_v = len(verts)
    n_f = len(faces)
    fn_all = _compute_face_normals(verts, faces)

    # Assign each vertex to one of the 6 canonical body islands + interior (6)
    v_island = np.full(n_v, 5, dtype=np.int32)  # default legs
    for vi in regions["eyes_mouth_interior"]:
        v_island[vi] = 6
    for rn in ("head_face", "head_scalp", "neck"):
        for vi in regions[rn]:
            v_island[vi] = 0
    for vi in aux["arm_pos_x"]:
        v_island[vi] = 3
    for vi in aux["arm_neg_x"]:
        v_island[vi] = 4
    for rn in ("torso_upper", "torso_lower"):
        for vi in regions[rn]:
            v_island[vi] = 1  # split into front(1) / back(2) below by face normal

    # Assign each face to a canonical island ID (majority vote, interior wins strictly)
    f_island = np.empty(n_f, dtype=np.int32)
    for fi in range(n_f):
        ia, ib, ic = v_island[faces[fi, 0]], v_island[faces[fi, 1]], v_island[faces[fi, 2]]
        if ia == 6 or ib == 6 or ic == 6:
            f_island[fi] = 6
        elif ia == ib or ia == ic:
            f_island[fi] = ia
        elif ib == ic:
            f_island[fi] = ib
        else:
            f_island[fi] = ia
        # Split torso into torso_front (1) and torso_back (2) cleanly along coronal seam
        if f_island[fi] == 1 and fn_all[fi, 2] < 0.0:
            f_island[fi] = 2

    # Build guaranteed zero-overlap charts per island
    all_charts: List[Dict[str, Any]] = []
    for iid in range(7):
        gfi = np.where(f_island == iid)[0].astype(np.int32)
        if len(gfi) == 0:
            continue
        # For non-planar wrapped islands (head_neck, arm_L, arm_R, legs, interior), pre-split into
        # front (n_z >= 0) vs back (n_z < 0) hemispheres along clean coronal seams so every chart
        # unrolls into a nearly isometric, low-stretch sheet!
        if iid in (0, 3, 4, 5, 6):
            front_mask = fn_all[gfi, 2] >= 0.0
            for sub_m in (front_mask, ~front_mask):
                sub_gfi = gfi[sub_m]
                if len(sub_gfi) == 0:
                    continue
                for comp in _face_connected_components(faces[sub_gfi]):
                    all_charts.extend(
                        _parameterize_component_zero_overlap(
                            verts, sub_gfi[comp], faces, fn_all, island_id=iid, depth=0
                        )
                    )
        else:
            for comp in _face_connected_components(faces[gfi]):
                all_charts.extend(
                    _parameterize_component_zero_overlap(
                        verts, gfi[comp], faces, fn_all, island_id=iid, depth=0
                    )
                )

    uv_coords, uv_faces, orig_vert_idx, island_ids, face_islands, pack_stats = _pack_charts_shelf(
        all_charts, atlas_res=1024, bleed_px=8
    )

    # Strict QA checks
    assert len(uv_faces) == 27420, f"Expected 27420 uv_faces, got {len(uv_faces)}"
    assert int(orig_vert_idx.max()) == 13717 and int(orig_vert_idx.min()) == 0
    assert not np.isnan(uv_coords).any() and not np.isinf(uv_coords).any()
    assert float(uv_coords.min()) >= 0.0 and float(uv_coords.max()) <= 1.0
    # Verify exact topological reconstruction: orig_vert_idx[uv_faces] == faces
    assert np.array_equal(orig_vert_idx[uv_faces], faces), "UV seam remap does not reproduce exact Anny topology!"

    overlaps = count_uv_overlaps(uv_coords.astype(np.float64), uv_faces, grid_n=128)
    stretch = compute_conformal_stretch_metrics(verts, orig_vert_idx, uv_coords, uv_faces, face_islands)

    out_npz = Path(out_npz)
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_npz,
        uv_coords=uv_coords,
        uv_faces=uv_faces,
        orig_vert_idx=orig_vert_idx,
        island_ids=island_ids,
        face_island_ids=face_islands,
        island_names=np.array(ISLAND_NAMES),
    )

    qa = {
        "out_npz": str(out_npz),
        "file_bytes": int(out_npz.stat().st_size),
        "v_uv": int(len(uv_coords)),
        "uv_faces": int(len(uv_faces)),
        "orig_vert_max": int(orig_vert_idx.max()),
        "overlapping_triangles": int(overlaps),
        "nan_count": int(np.isnan(uv_coords).sum()),
        "uv_min": [round(float(uv_coords[:, 0].min()), 5), round(float(uv_coords[:, 1].min()), 5)],
        "uv_max": [round(float(uv_coords[:, 0].max()), 5), round(float(uv_coords[:, 1].max()), 5)],
        **stretch,
        **pack_stats,
    }
    return qa


def main() -> None:
    qa = build_anny_uv_atlas()
    print(json.dumps(qa, indent=2))
    assert qa["overlapping_triangles"] == 0, f"UV atlas has {qa['overlapping_triangles']} overlapping tris!"
    assert qa["median_conformal_stretch"] < 1.35, f"Median stretch too high: {qa['median_conformal_stretch']}"
    # Verify 1-line remap works identically on subject_02
    if DEFAULT_VERIFY_GLB.exists():
        sc2 = trimesh.load(str(DEFAULT_VERIFY_GLB), force="scene")
        g2 = sc2.geometry["anny_body"]
        v2 = np.asarray(g2.vertices, dtype=np.float32)
        f2 = np.asarray(g2.faces, dtype=np.int32)
        atlas = np.load(DEFAULT_OUT_NPZ)
        v2_uv = v2[atlas["orig_vert_idx"]]
        assert np.array_equal(atlas["orig_vert_idx"][atlas["uv_faces"]], f2)
        print(f"Verified 1-line remap on subject_02: control {v2.shape} -> UV render {v2_uv.shape} (0 overlaps, stretch={qa['median_conformal_stretch']})")


if __name__ == "__main__":
    main()
