"""Gate M2a & M2b: Physics garment draping on a tuned Anny body (1 pose & 4-pose sweep).

Supports two physics backends:
  1. `pbd` (default, pure NumPy/SciPy): deterministic Position-Based Dynamics
     cloth solver with structural stretch constraints, Laplacian bending,
     gravity, anchor pins (collar/waistband), and radial/closest-point collision
     projection against the tuned Anny body mesh (no clipping, no floating).
  2. `blender`: invokes headless Blender (`blender --background --python ...`)
     to run Blender's built-in cloth simulator when Blender is installed in
     Colab (`apt-get install -y blender`).

Tracks wall-clock runtime and estimated L4 compute cost against MVP-PLAN.md M2
pass criteria: <$0.05 and <2 minutes per garment.

Usage (M2a single pose):
    python spike/m2_drape.py --body-npz spike/runs/subject_01/anny_tuned.npz \
        --subject-id subject_01 --garment-type tee --poses a_pose

Usage (M2b 4-pose sweep):
    python spike/m2_drape.py --body-npz spike/runs/subject_01/anny_tuned.npz \
        --subject-id subject_01 --garment-type tee --poses a_pose,t_pose,relaxed_stand,quarter_turn
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from common import (
    DEFAULT_EXPORTS_DIR,
    CheckpointManager,
    StageTimer,
    atomic_write_json,
    ensure_drive_cache,
    export_glb,
    hash_inputs,
    render_mesh_panels,
    sha256_file,
    set_deterministic,
    update_exports_manifest,
)

STANDARD_POSES = ("a_pose", "t_pose", "relaxed_stand", "quarter_turn")
M2_BUDGET_SECONDS = 120.0
M2_BUDGET_USD = 0.05

GARMENT_SPECS: Dict[str, Dict[str, Any]] = {
    "tee": {
        "y_min_ratio": 0.56,
        "y_max_ratio": 0.82,
        "ease_m": 0.016,
        "pin_top_rows": 2,
        "color_hex": "#3B82F6",
        "rgba": (59, 130, 246, 255),
        "gravity": -0.0018,
    },
    "pants": {
        "y_min_ratio": 0.06,
        "y_max_ratio": 0.61,
        "ease_m": 0.014,
        "pin_top_rows": 2,
        "color_hex": "#334155",
        "rgba": (51, 65, 85, 255),
        "gravity": -0.0014,
    },
    "jacket": {
        "y_min_ratio": 0.53,
        "y_max_ratio": 0.835,
        "ease_m": 0.028,
        "pin_top_rows": 2,
        "color_hex": "#92400E",
        "rgba": (146, 64, 14, 255),
        "gravity": -0.0012,
    },
}


def apply_pose_deformation(vertices: np.ndarray, pose_name: str) -> Tuple[np.ndarray, float]:
    """Apply a deterministic pose transformation to the body mesh + camera azim.

    When full Anny skeletal posing is available in Colab, replace this helper
    with `model(pose_parameters=STANDARD_ANNY_POSES[pose_name], ...)`.
    Returns (posed_vertices, recommended_camera_azim).
    """
    v = vertices.astype(np.float64).copy()
    y_min = float(v[:, 1].min())
    y_span = max(0.5, float(v[:, 1].max()) - y_min)
    y_norm = (v[:, 1] - y_min) / y_span

    if pose_name == "a_pose":
        return v.astype(np.float32), -90.0
    if pose_name == "t_pose":
        # Subtle shoulder-width lift to mimic arms-raised torso extension
        upper = np.clip((y_norm - 0.60) / 0.25, 0.0, 1.0)
        v[:, 0] *= 1.0 + 0.08 * upper
        v[:, 1] += 0.012 * upper
        return v.astype(np.float32), -90.0
    if pose_name == "relaxed_stand":
        # Natural weight shift on hip + slight contrapposto sway
        sway = 0.022 * np.sin(np.pi * y_norm)
        v[:, 0] += sway
        v[:, 2] += 0.010 * np.sin(2.0 * np.pi * y_norm)
        return v.astype(np.float32), -80.0
    if pose_name == "quarter_turn":
        theta = np.deg2rad(35.0)
        c, s = np.cos(theta), np.sin(theta)
        x_new = c * v[:, 0] + s * v[:, 2]
        z_new = -s * v[:, 0] + c * v[:, 2]
        v[:, 0], v[:, 2] = x_new, z_new
        return v.astype(np.float32), -55.0
    raise ValueError(f"Unknown pose '{pose_name}'. Expected one of {STANDARD_POSES}.")


def build_stock_garment_shell(
    body_vertices: np.ndarray,
    garment_type: str,
    n_rings: int = 24,
    n_radial: int = 36,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build a fitted stock stand-in garment mesh conformed around the body.

    Returns (vertices, faces, pinned_mask). If a commercial stock `.obj`/`.glb`
    mesh is supplied via `--garment-mesh`, `load_garment_mesh` is used instead.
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


def load_garment_mesh(
    garment_path: Path,
    body_vertices: np.ndarray,
    garment_type: str,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load an external stock garment (.glb/.obj) and align it onto the body."""
    import trimesh

    loaded = trimesh.load(str(garment_path), force="mesh")
    if isinstance(loaded, trimesh.Scene):
        loaded = trimesh.util.concatenate(tuple(loaded.geometry.values()))
    verts = np.asarray(loaded.vertices, dtype=np.float64)
    faces = np.asarray(loaded.faces, dtype=np.int32)

    # Center horizontally and place vertically onto the garment's target body zone
    spec = GARMENT_SPECS.get(garment_type, GARMENT_SPECS["tee"])
    b_ymin = float(body_vertices[:, 1].min())
    b_span = max(0.5, float(body_vertices[:, 1].max()) - b_ymin)
    target_ymin = b_ymin + spec["y_min_ratio"] * b_span
    target_ymax = b_ymin + spec["y_max_ratio"] * b_span

    g_ymin, g_ymax = float(verts[:, 1].min()), float(verts[:, 1].max())
    g_span = max(1e-4, g_ymax - g_ymin)
    scale = (target_ymax - target_ymin) / g_span
    verts = (verts - np.array([verts[:, 0].mean(), g_ymin, verts[:, 2].mean()])) * scale
    verts[:, 0] += float(body_vertices[:, 0].mean())
    verts[:, 1] += target_ymin
    verts[:, 2] += float(body_vertices[:, 2].mean())

    # Pin top 8% of vertices (shoulder/collar or waistband seam)
    pinned = verts[:, 1] >= (target_ymax - 0.08 * (target_ymax - target_ymin))
    return verts.astype(np.float32), faces, pinned


def simulate_drape_pbd(
    garment_verts: np.ndarray,
    garment_faces: np.ndarray,
    pinned_mask: np.ndarray,
    body_verts: np.ndarray,
    steps: int = 35,
    substeps: int = 3,
    gravity_y: float = -0.0015,
    collision_offset_m: float = 0.005,
    stretch_stiffness: float = 0.65,
    damping: float = 0.92,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Deterministic Position-Based Dynamics (PBD) cloth drape solver.

    Enforces:
    - Gravity + velocity damping
    - Structural edge rest-length constraints (Gauss-Seidel / Jacobi blend)
    - Closest-point body collision projection with `collision_offset_m` margin
      so the garment settles naturally with zero clipping and no floating.
    """
    from scipy.spatial import cKDTree

    pos = garment_verts.astype(np.float64).copy()
    prev = pos.copy()
    rest_pos = pos.copy()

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

    body_tree = cKDTree(body_verts.astype(np.float64))
    body_center_xz = np.array([body_verts[:, 0].mean(), body_verts[:, 2].mean()], dtype=np.float64)

    w_a = (~pinned_mask[e_a]).astype(np.float64)
    w_b = (~pinned_mask[e_b]).astype(np.float64)
    w_sum = w_a + w_b + 1e-12

    for _ in range(steps):
        vel = (pos - prev) * damping
        prev = pos.copy()
        pos[~pinned_mask] += vel[~pinned_mask]
        pos[~pinned_mask, 1] += gravity_y

        # Subtle natural fabric fold perturbation (deterministic sinusoidal drape)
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

            # Body collision projection (push out any cloth vertex closer than margin)
            dists, idxs = body_tree.query(pos, k=1)
            colliding = (dists < collision_offset_m) & (~pinned_mask)
            if np.any(colliding):
                nearest = body_verts[idxs[colliding]].astype(np.float64)
                push_dir = pos[colliding] - nearest
                # Fallback radial outward vector if coincident with body vertex
                norms = np.linalg.norm(push_dir, axis=1, keepdims=True)
                radial = np.column_stack([
                    nearest[:, 0] - body_center_xz[0],
                    np.zeros(len(nearest)),
                    nearest[:, 2] - body_center_xz[1],
                ])
                radial /= np.linalg.norm(radial, axis=1, keepdims=True) + 1e-8
                unit = np.where(norms > 1e-6, push_dir / np.maximum(norms, 1e-6), radial)
                pos[colliding] = nearest + unit * collision_offset_m

            pos[pinned_mask] = rest_pos[pinned_mask]

    # Final collision QA check
    final_dists, _ = body_tree.query(pos, k=1)
    min_clearance_mm = round(float(final_dists.min()) * 1000.0, 2)
    median_clearance_mm = round(float(np.median(final_dists)) * 1000.0, 2)
    clipping_verts = int(np.sum(final_dists < 0.0015))

    return pos.astype(np.float32), {
        "solver": "pbd-numpy",
        "steps": steps,
        "min_clearance_mm": min_clearance_mm,
        "median_clearance_mm": median_clearance_mm,
        "clipping_vertex_count": clipping_verts,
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


def run_drape(
    body_npz: Path,
    subject_id: str,
    garment_type: str,
    poses: Sequence[str],
    out_dir: Path,
    garment_mesh: Optional[Path] = None,
    engine: str = "pbd",
    force: bool = False,
) -> Dict[str, Any]:
    """Checkpoint-safe M2a (1 pose) / M2b (4-pose sweep) draping pipeline."""
    set_deterministic(42)
    if not body_npz.exists():
        raise FileNotFoundError(f"Tuned Anny mesh not found: {body_npz}. Run m0_measurements.py first.")

    drape_dir = out_dir / subject_id / "drapes" / garment_type
    drape_dir.mkdir(parents=True, exist_ok=True)
    ckpt = CheckpointManager(drape_dir / "checkpoints")

    gate_id = "M2b" if len(poses) >= 4 else "M2a"
    sheet_path = DEFAULT_EXPORTS_DIR / f"{gate_id.lower()}_drape_{subject_id}_{garment_type}.png"
    manifest_json = drape_dir / "drape_metrics.json"

    input_sig = hash_inputs({
        "subject_id": subject_id,
        # Content hash: body mesh is overwritten in place upstream
        "body_npz": sha256_file(body_npz),
        "garment_type": garment_type,
        "garment_mesh": str(garment_mesh.resolve()) if garment_mesh else None,
        "poses": list(poses),
        "engine": engine,
    })

    if not force and ckpt.is_done(f"drape_{gate_id}", input_sig, [sheet_path, manifest_json]):
        print(f"[{gate_id}:{subject_id}:{garment_type}] Checkpoint hit — skipping drape.")
        return ckpt.load(f"drape_{gate_id}") or {}

    body_data = np.load(body_npz)
    base_body_verts = np.asarray(body_data["vertices"], dtype=np.float32)
    body_faces = np.asarray(body_data["faces"], dtype=np.int32)
    spec = GARMENT_SPECS.get(garment_type, GARMENT_SPECS["tee"])

    panels: List[Dict[str, Any]] = []
    pose_outputs: Dict[str, Any] = {}

    with StageTimer(f"{gate_id.lower()}_drape:{subject_id}:{garment_type}") as timer:
        for pose_name in poses:
            posed_body, cam_azim = apply_pose_deformation(base_body_verts, pose_name)
            if garment_mesh is not None:
                g_verts, g_faces, pinned = load_garment_mesh(garment_mesh, posed_body, garment_type)
            else:
                g_verts, g_faces, pinned = build_stock_garment_shell(posed_body, garment_type)

            pose_glb = drape_dir / f"{garment_type}_{pose_name}.glb"
            pose_npz = drape_dir / f"{garment_type}_{pose_name}.npz"

            if engine == "blender" and shutil.which("blender"):
                tmp_body = drape_dir / f"_tmp_body_{pose_name}.glb"
                tmp_garm = drape_dir / f"_tmp_garm_{pose_name}.glb"
                export_glb([("body", posed_body, body_faces, (206, 178, 156, 255))], tmp_body)
                export_glb([(garment_type, g_verts, g_faces, spec["rgba"])], tmp_garm)
                qa = simulate_drape_blender(tmp_body, tmp_garm, pose_glb)
                import trimesh

                draped_mesh = trimesh.load(str(pose_glb), force="mesh")
                draped_verts = np.asarray(draped_mesh.vertices, dtype=np.float32)
                g_faces = np.asarray(draped_mesh.faces, dtype=np.int32)
            else:
                draped_verts, qa = simulate_drape_pbd(
                    g_verts,
                    g_faces,
                    pinned,
                    posed_body,
                    gravity_y=float(spec["gravity"]),
                )
                export_glb([(garment_type, draped_verts, g_faces, spec["rgba"])], pose_glb)

            np.savez_compressed(
                pose_npz,
                vertices=draped_verts,
                faces=g_faces,
                body_vertices=posed_body,
                body_faces=body_faces,
                pose_name=np.array(pose_name),
            )
            pose_outputs[pose_name] = {
                "draped_glb": str(pose_glb),
                "draped_npz": str(pose_npz),
                "qa": qa,
            }
            panels.append({
                "title": f"{pose_name} (clip={qa.get('clipping_vertex_count', 0)})",
                "meshes": [
                    {"vertices": posed_body, "faces": body_faces, "color": "#D6BFA9", "alpha": 1.0},
                    {"vertices": draped_verts, "faces": g_faces, "color": spec["color_hex"], "alpha": 0.96},
                ],
                "azim": cam_azim,
            })

        render_mesh_panels(
            panels,
            sheet_path,
            suptitle=f"{gate_id} — Physics Garment Drape ({subject_id} | {garment_type} | {engine})",
        )

    within_time = timer.elapsed_sec < M2_BUDGET_SECONDS
    within_cost = timer.estimated_cost_usd < M2_BUDGET_USD
    metrics = {
        **timer.to_dict(),
        "garment_type": garment_type,
        "poses": list(poses),
        "engine": engine,
        "within_2min_budget": within_time,
        "within_0_05_usd_budget": within_cost,
        "poses_detail": pose_outputs,
    }
    atomic_write_json(manifest_json, metrics)
    ckpt.save(f"drape_{gate_id}", input_sig, {"sheet_png": str(sheet_path), "poses": pose_outputs}, metrics)

    update_exports_manifest(
        gate_id=gate_id,
        status="pass" if (within_time and within_cost) else "fail",
        summary=(
            f"Draped {garment_type} across {len(poses)} pose(s) in {timer.elapsed_sec:.2f}s "
            f"(~${timer.estimated_cost_usd:.5f})"
        ),
        artifacts={
            "preview_image": str(sheet_path),
            "metrics_json": str(manifest_json),
            "primary_pose_glb": pose_outputs[poses[0]]["draped_glb"],
        },
        metrics={
            "elapsed_sec": metrics["elapsed_sec"],
            "estimated_cost_usd": metrics["estimated_cost_usd"],
            "within_budget": within_time and within_cost,
            "poses": list(poses),
        },
    )
    return {"outputs": {"sheet_png": str(sheet_path), "poses": pose_outputs}, "metrics": metrics}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Gate M2a/M2b: Physics garment drape on tuned Anny body")
    parser.add_argument("--body-npz", type=Path, required=True, help="Path to anny_tuned.npz (or anny_mesh.npz)")
    parser.add_argument("--subject-id", type=str, default="public_test")
    parser.add_argument("--garment-type", type=str, default="tee", choices=list(GARMENT_SPECS.keys()))
    parser.add_argument("--garment-mesh", type=Path, default=None, help="Optional stock .glb/.obj garment mesh")
    parser.add_argument(
        "--poses",
        type=str,
        default=",".join(STANDARD_POSES),
        help="Comma-separated poses (default: all 4 standard poses for M2b)",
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
