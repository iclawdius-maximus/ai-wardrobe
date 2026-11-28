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
    export_glb,
    hash_inputs,
    render_mesh_panels,
    set_deterministic,
    sha256_bytes,
    sha256_file,
    update_exports_manifest,
)
from m2_drape import GARMENT_SPECS, build_stock_garment_shell, simulate_drape_pbd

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


def load_or_drape_layer(
    garment_type: str,
    collider_verts: np.ndarray,
    existing_npz: Optional[Path],
    layer_rank: int,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Load a pre-draped garment or drape it deterministically over inner layers.

    Uses cumulative collision projection against `collider_verts` (body + all
    inner garment layers) with explicit per-layer clearance so inner layers
    cannot bleed through outer layers (e.g., tee cannot poke through jacket).
    """
    spec = GARMENT_SPECS[garment_type]
    if existing_npz is not None and existing_npz.exists():
        data = np.load(existing_npz)
        verts = np.asarray(data["vertices"], dtype=np.float32)
        faces = np.asarray(data["faces"], dtype=np.int32)
        y_max = float(verts[:, 1].max())
        y_min = float(verts[:, 1].min())
        pinned = verts[:, 1] >= (y_max - 0.08 * max(0.1, y_max - y_min))
    else:
        verts, faces, pinned = build_stock_garment_shell(collider_verts, garment_type)

    # Outer layers maintain strictly larger radial clearance from inner colliders
    clearance_m = 0.004 + 0.0025 * layer_rank
    draped_verts, qa = simulate_drape_pbd(
        verts,
        faces,
        pinned,
        collider_verts,
        steps=30,
        collision_offset_m=clearance_m,
        gravity_y=float(spec["gravity"]),
    )
    return draped_verts, faces, {**qa, "layer_rank": layer_rank, "clearance_mm": round(clearance_m * 1000.0, 2)}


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
    collider = body_verts.copy()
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
            collider_verts=collider,
            existing_npz=candidate_npz if candidate_npz.exists() else None,
            layer_rank=rank,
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
        # Stack outer garment over the union of body + inner garments
        collider = np.vstack([collider, g_verts])

    render_mesh_panels(
        [
            {"title": "Front View", "meshes": render_specs, "azim": -90.0},
            {"title": "3/4 View", "meshes": render_specs, "azim": -45.0},
            {"title": "Back View", "meshes": render_specs, "azim": 90.0},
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
    })

    if not force and ckpt.is_done(f"compose_{gate_id}", input_sig, [render_1, diff_png, dressed_glb, det_json]):
        print(f"[{gate_id}:{subject_id}] Checkpoint hit — skipping composition.")
        return ckpt.load(f"compose_{gate_id}") or {}

    body_data = np.load(body_npz)
    body_verts = np.asarray(body_data["vertices"], dtype=np.float32)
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
        export_glb(scene_meshes_1, dressed_glb)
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
