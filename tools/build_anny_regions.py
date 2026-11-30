#!/usr/bin/env python3
"""One-time canonical anatomical region partition for the fixed 13,718-vertex Anny topology (M-R2).

Because Anny's mesh topology is strictly invariant across all subjects
(13,718 vertices, 27,420 triangles, 4 watertight components), partitioning the
fixed topology ONCE produces a permanent semantic index map (`spike/assets/anny_regions_v1.json`)
used by:
  - M-R2 photo appearance sampling (skin tone, garment regions, AO, sculptural head)
  - M-R3 canonical UV atlas island assignment & skin roughness atlas
  - M-R4 sculptural head smoothing & eye/mouth interior suppression

Usage:
    ./venv/bin/python tools/build_anny_regions.py
"""

from __future__ import annotations

import json
from collections import deque
from pathlib import Path
from typing import Dict, List, Set, Tuple

import numpy as np
import trimesh

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_REF_GLB = REPO_ROOT / "spike" / "exports" / "m3a_dressed_avatar_subject_01_v202c.glb"
DEFAULT_VERIFY_GLB = REPO_ROOT / "spike" / "exports" / "m3a_dressed_avatar_subject_02_v202c.glb"
DEFAULT_OUT_JSON = REPO_ROOT / "spike" / "assets" / "anny_regions_v1.json"


def load_anny_body_from_glb(glb_path: Path) -> Tuple[np.ndarray, np.ndarray]:
    scene = trimesh.load(str(glb_path), force="scene")
    if "anny_body" not in scene.geometry:
        raise KeyError(f"'anny_body' not found in {glb_path}; keys={list(scene.geometry.keys())}")
    geom = scene.geometry["anny_body"]
    return np.asarray(geom.vertices, dtype=np.float64), np.asarray(geom.faces, dtype=np.int32)


def _build_adjacency(n_verts: int, faces: np.ndarray) -> List[List[int]]:
    adj: List[Set[int]] = [set() for _ in range(n_verts)]
    for a, b, c in faces:
        ia, ib, ic = int(a), int(b), int(c)
        adj[ia].add(ib)
        adj[ia].add(ic)
        adj[ib].add(ia)
        adj[ib].add(ic)
        adj[ic].add(ia)
        adj[ic].add(ib)
    return [sorted(s) for s in adj]


def _connected_components_from_faces(n_verts: int, faces: np.ndarray) -> List[np.ndarray]:
    adj = _build_adjacency(n_verts, faces)
    visited = np.zeros(n_verts, dtype=bool)
    comps: List[np.ndarray] = []
    for start in range(n_verts):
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


def _flood_select(
    seeds: np.ndarray,
    allowed_mask: np.ndarray,
    adj: List[List[int]],
) -> np.ndarray:
    """BFS restricted to `allowed_mask` starting from `seeds`."""
    visited = np.zeros(len(adj), dtype=bool)
    q: deque[int] = deque()
    for s in seeds:
        si = int(s)
        if allowed_mask[si] and not visited[si]:
            visited[si] = True
            q.append(si)
    while q:
        u = q.popleft()
        for nb in adj[u]:
            if allowed_mask[nb] and not visited[nb]:
                visited[nb] = True
                q.append(nb)
    return visited


def partition_anny_regions(verts: np.ndarray, faces: np.ndarray) -> Dict[str, object]:
    """Deterministically partition the fixed 13,718-vert Anny mesh into 10 semantic regions."""
    n_verts = len(verts)
    comps = _connected_components_from_faces(n_verts, faces)
    if len(comps) < 4:
        raise ValueError(f"Expected 4 watertight components on Anny body, got {len(comps)}")

    body_shell = comps[0]
    interior_mouth = comps[1]
    eye_a = comps[2]
    eye_b = comps[3]
    eyes_mouth = np.sort(np.concatenate([interior_mouth, eye_a, eye_b])).astype(np.int32)

    adj = _build_adjacency(n_verts, faces)

    # Compute normalized anatomical frame on body shell (part 0)
    bv = verts[body_shell]
    y_min = float(bv[:, 1].min())
    y_max = float(bv[:, 1].max())
    h = max(y_max - y_min, 1e-6)
    yf = (verts[:, 1] - y_min) / h

    # Center X from torso band [0.55H, 0.78H]
    torso_band = body_shell[(yf[body_shell] >= 0.55) & (yf[body_shell] <= 0.78)]
    # Strip extreme lateral arm vertices via middle 60% X
    tx = verts[torso_band, 0]
    cx = float(np.median(tx))
    cz = float(np.median(verts[torso_band, 2]))

    # Eye center landmark for accurate head/face/neck/scalp separation
    eye_pts = verts[np.concatenate([eye_a, eye_b])]
    eye_y_f = float((eye_pts[:, 1].mean() - y_min) / h)
    eye_z = float(eye_pts[:, 2].mean())
    mouth_pts = verts[interior_mouth]
    mouth_y_f = float((mouth_pts[:, 1].mean() - y_min) / h)
    chin_y_f = mouth_y_f - 0.022  # ~3.8 cm below mouth center
    neck_bot_y_f = chin_y_f - 0.042  # collar ring (~0.815H)

    # Head center in (x, y, z)
    shell_mask = np.zeros(n_verts, dtype=bool)
    shell_mask[body_shell] = True

    # 1. Head + Neck via BFS from crown above neck_bot_y_f
    crown_idx = int(body_shell[np.argmax(verts[body_shell, 1])])
    head_neck_allowed = shell_mask & (yf >= neck_bot_y_f) & (np.abs(verts[:, 0] - cx) < 0.145 * h)
    head_neck_mask = _flood_select(np.array([crown_idx]), head_neck_allowed, adj)

    # Refine neck vs head using chin plane (tilted slightly upward toward back of skull)
    # Front of neck sits below chin_y_f; back of head/nape transitions near mouth_y_f
    head_pts = verts[head_neck_mask]
    head_cx = float(np.median(head_pts[:, 0]))
    head_cz = float(np.median(head_pts[:, 2]))
    front_sign = 1.0 if (eye_z - head_cz) >= 0.0 else -1.0
    dz_head = (verts[:, 2] - head_cz) * front_sign

    # Chin/jaw transition height rises slightly toward the nape
    jaw_cut_y_f = chin_y_f + np.where(dz_head < 0.0, np.clip(-dz_head / (0.12 * h), 0.0, 1.0) * 0.018, 0.0)
    is_head = head_neck_mask & (yf >= jaw_cut_y_f)
    is_neck = head_neck_mask & (~is_head)

    # Split head into head_scalp (top/back crown & hair zone) vs head_face (forehead/eyes/cheeks/jaw/ears)
    # Scalp starts above brow (eye_y_f + 0.024) in front, and sweeps down over the back of the skull (dz < -0.015)
    scalp_plane_y_f = np.where(
        dz_head >= 0.0,
        eye_y_f + 0.024 - 0.015 * np.clip((0.06 - dz_head) / 0.06, 0.0, 1.0),
        eye_y_f - 0.020,
    )
    is_head_scalp = is_head & ((yf >= scalp_plane_y_f) | ((dz_head < -0.018) & (yf >= mouth_y_f)))
    is_head_face = is_head & (~is_head_scalp)

    # 2. Arms separation via topological BFS from left/right fingertips!
    # In A-pose, fingertips are the leftmost & rightmost vertices in [0.35H, 0.85H].
    arm_candidates = body_shell[(yf[body_shell] >= 0.32) & (yf[body_shell] <= 0.88)]
    left_tip = int(arm_candidates[np.argmax(verts[arm_candidates, 0])])
    right_tip = int(arm_candidates[np.argmin(verts[arm_candidates, 0])])

    # Measure torso half-width in mid-chest [0.64H, 0.72H] by finding the central contiguous cluster
    chest_sl = body_shell[(yf[body_shell] >= 0.64) & (yf[body_shell] <= 0.72)]
    cx_abs = np.sort(np.abs(verts[chest_sl, 0] - cx))
    # Arm-torso gap shows up as a jump in sorted |x - cx| between ~0.10H and ~0.18H
    diffs = np.diff(cx_abs)
    gap_cand = np.where((cx_abs[:-1] >= 0.08 * h) & (cx_abs[:-1] <= 0.19 * h) & (diffs > 0.008))[0]
    if len(gap_cand) > 0:
        shoulder_cut_x = float(cx_abs[gap_cand[0]]) + 0.012
    else:
        shoulder_cut_x = 0.118 * h
    # Keep shoulder cut anatomically bounded so deltoid cap stays with arm/sleeve
    shoulder_cut_x = float(np.clip(shoulder_cut_x, 0.098 * h, 0.145 * h))

    # Allow arm BFS strictly outside shoulder_cut_x (with slight taper inward near shoulder top y > 0.76H)
    arm_cut_per_v = np.where(
        yf > 0.76,
        shoulder_cut_x + (yf - 0.76) * 0.18 * h,
        shoulder_cut_x,
    )
    arm_allowed_pos = shell_mask & (~head_neck_mask) & ((verts[:, 0] - cx) >= arm_cut_per_v) & (yf >= 0.30)
    arm_allowed_neg = shell_mask & (~head_neck_mask) & ((cx - verts[:, 0]) >= arm_cut_per_v) & (yf >= 0.30)
    arm_pos_mask = _flood_select(np.array([left_tip]), arm_allowed_pos, adj)
    arm_neg_mask = _flood_select(np.array([right_tip]), arm_allowed_neg, adj)
    is_arms = arm_pos_mask | arm_neg_mask

    # Split each arm at the elbow (~52% of Euclidean distance from shoulder cut to fingertip)
    is_arms_upper = np.zeros(n_verts, dtype=bool)
    is_forearms_hands = np.zeros(n_verts, dtype=bool)
    for amask, tip_idx in ((arm_pos_mask, left_tip), (arm_neg_mask, right_tip)):
        idxs = np.where(amask)[0]
        if len(idxs) == 0:
            continue
        tip_p = verts[tip_idx]
        # Shoulder root = vertex in arm with smallest |x - cx|
        root_idx = idxs[int(np.argmin(np.abs(verts[idxs, 0] - cx)))]
        root_p = verts[root_idx]
        axis = tip_p - root_p
        alen = max(float(np.linalg.norm(axis)), 1e-6)
        proj = ((verts[idxs] - root_p[None, :]) @ (axis / alen)) / alen
        # Upper arm (deltoid to elbow): proj < 0.44; forearm + hand: proj >= 0.44
        for vi, t in zip(idxs, proj):
            if t < 0.44:
                is_arms_upper[vi] = True
            else:
                is_forearms_hands[vi] = True

    # 3. Remaining body shell: Torso + Legs
    rem_mask = shell_mask & (~head_neck_mask) & (~is_arms)

    # Detect crotch height (where central X-gap disappears going upward)
    crotch_y_f = 0.44
    for r in np.linspace(0.34, 0.50, 33):
        sl = np.where(rem_mask & (np.abs(yf - r) <= 0.012))[0]
        if len(sl) < 10:
            continue
        xs = np.sort(verts[sl, 0])
        mid_lo, mid_hi = len(xs) // 5, max(len(xs) // 5 + 1, (4 * len(xs)) // 5)
        max_gap = float(np.diff(xs[mid_lo:mid_hi]).max()) if (mid_hi - mid_lo) >= 2 else 0.0
        if max_gap > 0.018 * h:
            crotch_y_f = float(r)
    crotch_y_f = float(np.clip(crotch_y_f + 0.015, 0.41, 0.48))

    waist_y_f = 0.60  # natural waist splitting torso_upper (tee/chest) vs torso_lower (pelvis/hips)
    knee_y_f = 0.275  # anatomical knee line splitting thighs vs calves_feet

    is_torso_upper = rem_mask & (yf >= waist_y_f)
    is_torso_lower = rem_mask & (yf >= crotch_y_f) & (yf < waist_y_f)
    is_thighs = rem_mask & (yf >= knee_y_f) & (yf < crotch_y_f)
    is_calves_feet = rem_mask & (yf < knee_y_f)

    # Assemble region dictionary and assert 100% disjoint full coverage
    regions_bool: Dict[str, np.ndarray] = {
        "eyes_mouth_interior": np.zeros(n_verts, dtype=bool),
        "head_face": is_head_face,
        "head_scalp": is_head_scalp,
        "neck": is_neck,
        "torso_upper": is_torso_upper,
        "torso_lower": is_torso_lower,
        "arms_upper": is_arms_upper,
        "forearms_hands": is_forearms_hands,
        "thighs": is_thighs,
        "calves_feet": is_calves_feet,
    }
    regions_bool["eyes_mouth_interior"][eyes_mouth] = True

    counts = np.zeros(n_verts, dtype=np.int32)
    for mask in regions_bool.values():
        counts += mask.astype(np.int32)
    if not np.all(counts == 1):
        missing = int(np.sum(counts == 0))
        overlap = int(np.sum(counts > 1))
        raise RuntimeError(f"Region partition invalid: missing={missing}, overlap={overlap}")

    regions_idx = {k: np.where(m)[0].astype(int).tolist() for k, m in regions_bool.items()}
    # Also store explicit arm L/R and leg L/R helpers for M-R3 UV atlas
    aux_sides = {
        "body_shell": body_shell.astype(int).tolist(),
        "mouth_interior": interior_mouth.astype(int).tolist(),
        "eyeball_left": eye_a.astype(int).tolist(),
        "eyeball_right": eye_b.astype(int).tolist(),
        "arm_pos_x": np.where(arm_pos_mask)[0].astype(int).tolist(),
        "arm_neg_x": np.where(arm_neg_mask)[0].astype(int).tolist(),
    }

    return {
        "schema_version": "anny_regions_v1",
        "vertex_count": int(n_verts),
        "face_count": int(len(faces)),
        "landmarks": {
            "eye_y_frac": round(eye_y_f, 4),
            "mouth_y_frac": round(mouth_y_f, 4),
            "chin_y_frac": round(chin_y_f, 4),
            "neck_bottom_y_frac": round(neck_bot_y_f, 4),
            "waist_y_frac": round(waist_y_f, 4),
            "crotch_y_frac": round(crotch_y_f, 4),
            "knee_y_frac": round(knee_y_f, 4),
            "shoulder_cut_x_frac": round(shoulder_cut_x / h, 4),
        },
        "region_counts": {k: len(v) for k, v in regions_idx.items()},
        "regions": regions_idx,
        "aux_components": aux_sides,
    }


def main() -> None:
    v1, f1 = load_anny_body_from_glb(DEFAULT_REF_GLB)
    payload = partition_anny_regions(v1, f1)

    # Verify strict topological invariance on subject_02
    if DEFAULT_VERIFY_GLB.exists():
        v2, f2 = load_anny_body_from_glb(DEFAULT_VERIFY_GLB)
        assert len(v1) == len(v2) == 13718, f"Unexpected vertex count: {len(v1)} vs {len(v2)}"
        assert np.array_equal(f1, f2), "Anny face topology mismatch between subject_01 and subject_02!"
        # Sanity check region Y ranges on subject_02
        y2_min, y2_max = float(v2[:, 1].min()), float(v2[:, 1].max())
        h2 = y2_max - y2_min
        print(f"Verified topology invariance on {DEFAULT_VERIFY_GLB.name}: V={len(v2)}, F={len(f2)}, H={h2:.3f}m")
        for rname, ridx in payload["regions"].items():
            pts = v2[np.asarray(ridx, dtype=np.int32)]
            yf_lo = (pts[:, 1].min() - y2_min) / h2
            yf_hi = (pts[:, 1].max() - y2_min) / h2
            print(f"  {rname:22s}: {len(ridx):5d}v | s02 y_frac=[{yf_lo:.3f}, {yf_hi:.3f}]")

    DEFAULT_OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(DEFAULT_OUT_JSON, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    print(f"Wrote {DEFAULT_OUT_JSON} ({DEFAULT_OUT_JSON.stat().st_size:,} bytes)")
    print("Region counts:", payload["region_counts"])


if __name__ == "__main__":
    main()
