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
from m2_drape import (  # v19 (Neon M3a): body-tailored builders + exact QA
    GARMENT_BUILDER_VERSION,
    GARMENT_SPECS,
    _compute_body_vertex_normals,
    _nearest_body_points,
    _push_garment_outside_body,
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
    outer_verts: np.ndarray,
    inner_verts: np.ndarray,
    inner_faces: np.ndarray,
    layer_gap_m: float = 0.003,
) -> np.ndarray:
    """Push outer garment vertices horizontally outside an inner garment in their overlap Y-band.

    v19 (Neon M3a): deterministic horizontal separation using the inner
    garment's horizontal-projected outward normals — no vertical rim kick,
    zero extra floating. Untucked tee hem clears the pants waistband; tucked
    mode separates the waistband over the tee hem the same way.
    """
    ov = np.asarray(outer_verts, dtype=np.float64).copy()
    iv = np.asarray(inner_verts, dtype=np.float64)
    if len(ov) == 0 or len(iv) == 0 or len(inner_faces) == 0:
        return ov.astype(np.float32)

    iy_min = float(iv[:, 1].min())
    iy_max = float(iv[:, 1].max())
    in_band = (ov[:, 1] >= iy_min - 0.015) & (ov[:, 1] <= iy_max + 0.015)
    if not np.any(in_band):
        return ov.astype(np.float32)

    inorms = _compute_body_vertex_normals(iv, np.asarray(inner_faces, dtype=np.int64))
    hn = inorms.copy()
    hn[:, 1] = 0.0
    hlen = np.linalg.norm(hn, axis=1, keepdims=True)
    hn = np.where(hlen > 1e-6, hn / np.maximum(hlen, 1e-6), inorms)

    act_indices = np.where(in_band)[0]
    for _ in range(2):
        dists, idxs = _nearest_body_points(ov[act_indices], iv)
        near = iv[idxs]
        nn = hn[idxs]
        sd = np.sum((ov[act_indices] - near) * nn, axis=1)
        bad = (dists < 0.025) & (sd < layer_gap_m)
        if np.any(bad):
            push = (layer_gap_m + 0.0005 - sd[bad])[:, None] * nn[bad]
            ov[act_indices[bad]] += push
    return ov.astype(np.float32)


def load_or_drape_layer(
    garment_type: str,
    body_verts: np.ndarray,
    body_faces: np.ndarray,
    existing_npz: Optional[Path],
    layer_rank: int,
    inner_layers: Sequence[Tuple[np.ndarray, np.ndarray]] = (),
    body_norms: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Build/load a v19 tailored garment and drape it deterministically (Neon M3a).

    Every garment is constructed against the BODY via load_or_build_garment
    (body-tailored tee/pants with pre-drape clearance passes). PBD runs with
    exact outward-normal collision (body_faces). Rank>1 layers additionally
    get horizontal separation outside inner garments in the overlap band.
    Per-layer sanity QA is evaluated STRICTLY against the body (thresholds
    unchanged: 1.5mm / 65mm / 1% / 5%).
    """
    spec = GARMENT_SPECS[garment_type]
    loaded_from_cache = False
    verts: Optional[np.ndarray] = None
    faces: Optional[np.ndarray] = None
    pinned: Optional[np.ndarray] = None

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
            loaded_from_cache = True

    if not loaded_from_cache or verts is None or faces is None or pinned is None:
        verts, faces, pinned, _ = load_or_build_garment(
            body_verts, garment_type, body_faces=body_faces
        )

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

    # Outer layers: horizontal separation outside inner garments, then body guard
    if inner_layers:
        layer_gap_m = 0.008  # v20.1: 3mm z-fought in the 3D viewer; 8mm reads as clean layering
        for inner_v, inner_f in inner_layers:
            draped_verts = _push_outer_over_inner(
                draped_verts, inner_v, inner_f, layer_gap_m=layer_gap_m
            )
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

    # v19.1: re-enforce outward winding AFTER draping — PBD/clearance vertex
    # movement can tilt faces so their normals disagree with the body again
    # (3D viewers cull back-faces: torso showed through the tee, J 2026-11-30).
    if body_faces is not None:
        from m2_drape import _fix_garment_winding
        draped_verts, faces = _fix_garment_winding(draped_verts, faces, body_verts, body_faces)

    # Per-layer sanity QA strictly against BODY (thresholds unchanged)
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
    }
    return draped_verts, faces, qa_out


def _compose_and_render_once(
    body_verts: np.ndarray,
    body_faces: np.ndarray,
    ordered_layers: Sequence[str],
    drapes_root: Path,
    pose_name: str,
    out_png: Path,
    title: str,
    seed: int = 42,
) -> Tuple[List[Tuple[str, np.ndarray, np.ndarray, Tuple[int, int, int, int]]], Dict[str, Any]]:
    """Execute one completely independent, deterministic compose + render pass."""
    set_deterministic(seed)
    body_norms = _compute_body_vertex_normals(
        np.asarray(body_verts, dtype=np.float64),
        np.asarray(body_faces, dtype=np.int64),
    )
    inner_layers: List[Tuple[np.ndarray, np.ndarray]] = []
    scene_meshes: List[Tuple[str, np.ndarray, np.ndarray, Tuple[int, int, int, int]]] = [
        ("anny_body", body_verts, body_faces, (206, 178, 156, 255))
    ]
    render_specs: List[Dict[str, Any]] = [
        {"vertices": body_verts, "faces": body_faces, "color": "#D6BFA9", "alpha": 1.0}
    ]
    layer_qa: Dict[str, Any] = {}

    for rank, garment_type in enumerate(ordered_layers, start=1):
        candidate_npz = drapes_root / garment_type / f"{garment_type}_{pose_name}.npz"
        g_verts, g_faces, qa = load_or_drape_layer(
            garment_type=garment_type,
            body_verts=body_verts,
            body_faces=body_faces,
            existing_npz=candidate_npz if candidate_npz.exists() else None,
            layer_rank=rank,
            inner_layers=inner_layers,
            body_norms=body_norms,
        )
        spec = GARMENT_SPECS[garment_type]
        scene_meshes.append((f"layer_{rank}_{garment_type}", g_verts, g_faces, spec["rgba"]))
        render_specs.append({
            "vertices": g_verts,
            "faces": g_faces,
            "color": spec["color_hex"],
            "alpha": 1.0,
        })
        layer_qa[garment_type] = qa
        inner_layers.append((g_verts, g_faces))

    render_mesh_panels(
        [
            {"title": "Front View", "meshes": render_specs, "azim": 90.0},
            {"title": "3/4 View", "meshes": render_specs, "azim": 55.0},
            {"title": "Back View", "meshes": render_specs, "azim": -90.0},
        ],
        out_png,
        suptitle=title,
    )
    return scene_meshes, layer_qa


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

    input_sig = hash_inputs({
        "subject_id": subject_id,
        # Content hash: body mesh is overwritten in place upstream
        "body_npz": sha256_file(body_npz),
        "ordered_layers": ordered,
        "tuck_mode": tuck_mode,
        "pose_name": pose_name,
        "seed": seed,
        "version": "m3_v5",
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

    with StageTimer(f"{gate_id.lower()}_compose:{subject_id}") as timer:
        scene_meshes_1, layer_qa = _compose_and_render_once(
            body_verts, body_faces, ordered, drapes_root, pose_name, render_1, title, seed=seed
        )
        # Independent second pass to prove deterministic one-to-many composition
        _scene_meshes_2, _ = _compose_and_render_once(
            body_verts, body_faces, ordered, drapes_root, pose_name, render_2, title, seed=seed
        )
        export_glb(scene_meshes_1, dressed_glb, auto_upright=False)
        determinism = verify_pixel_determinism(render_1, render_2, diff_png)

    report = {
        "gate_id": gate_id,
        "subject_id": subject_id,
        "ordered_layers": ordered,
        "tuck_mode": tuck_mode,
        "pose": pose_name,
        "seed": seed,
        "layer_qa": layer_qa,
        "determinism": determinism,
        "timing": timer.to_dict(),
    }
    atomic_write_json(det_json, report)

    outputs = {
        "render_png": str(render_1),
        "diff_png": str(diff_png),
        "dressed_glb": str(dressed_glb),
        "determinism_json": str(det_json),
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
            "determinism_report": str(det_json),
        },
        metrics={
            "ordered_layers": ordered,
            "pixel_sha256": determinism["render_1_pixel_sha256"],
            "file_sha256": determinism["render_1_file_sha256"],
            "diff_frame_solid_black": determinism["diff_frame_solid_black"],
            "max_pixel_diff": determinism["max_pixel_diff"],
            "passed_hard_gate": passed,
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
