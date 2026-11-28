"""Gate M0a & M1a: SAM 3D Body inference -> Meta MHR body parameters & mesh.

Runs Meta's SAM 3D Body (facebookresearch/sam-3d-body) on a single clothed
photo (M0a) or a directory of 3-subject photos (M1a), with Google Drive weight
caching and idempotent checkpoints for ephemeral Colab sessions.

Usage (Colab GPU):
    python spike/m0_reconstruct.py --image path/to/photo.jpg --subject-id public_test

Usage (local smoke test without GPU weights):
    python spike/m0_reconstruct.py --subject-id smoke_test --synthetic
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from common import (
    DEFAULT_EXPORTS_DIR,
    CheckpointManager,
    StageTimer,
    create_synthetic_body_mesh,
    ensure_drive_cache,
    export_glb,
    hash_inputs,
    patch_torch_load_compat,
    render_mesh_panels,
    sha256_file,
    set_deterministic,
    update_exports_manifest,
)

DEFAULT_HF_REPO = "facebook/sam-3d-body-dinov3"


def load_sam_3d_body_estimator(hf_repo_id: str, cache_dir: Path) -> Any:
    """Load Meta SAM 3D Body estimator directly (Drive-cached HF weights).

    Builds the estimator from sam_3d_body's own modules instead of importing
    its demo helper via `from notebook.utils import setup_sam_3d_body` — that
    import collides with the SYSTEM Jupyter `notebook` package (a regular
    package beats the repo's namespace dir), producing a misleading
    "SAM 3D Body is not installed" error (2026-11-28 12:37 job). We add
    /content/sam-3d-body to sys.path explicitly and check the repo exists so
    a recycled Colab runtime (which wipes /content) fails with actionable
    guidance instead of an import collision.
    """
    ensure_drive_cache(str(cache_dir))
    import sys

    sam_dir = Path("/content/sam-3d-body")
    if not sam_dir.exists():
        raise RuntimeError(
            "SAM 3D Body repo not found at /content/sam-3d-body — the Colab "
            "runtime was recycled (wipes /content). Re-run Cell 1 (Setup; "
            "restores repo + weights from the Drive cache in a few minutes), "
            "then re-run Cell 2 (Start Worker). No re-downloads needed."
        )
    if str(sam_dir) not in sys.path:
        sys.path.insert(0, str(sam_dir))

    try:
        from sam_3d_body import SAM3DBodyEstimator, load_sam_3d_body_hf  # type: ignore
        from tools.build_detector import HumanDetector  # type: ignore
        from tools.build_fov_estimator import FOVEstimator  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "SAM 3D Body is not importable from /content/sam-3d-body.\n"
            "In Colab, re-run Cell 1 (Setup) — the runtime was likely recycled.\n"
            "Or pass --synthetic for a local dry-run smoke test."
        ) from exc

    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, model_cfg = load_sam_3d_body_hf(hf_repo_id, device=device)
    human_detector = HumanDetector(name="vitdet", device=device)
    fov_estimator = FOVEstimator(name="moge2", device=device)
    estimator = SAM3DBodyEstimator(
        sam_3d_body_model=model,
        model_cfg=model_cfg,
        human_detector=human_detector,
        human_segmentor=None,
        fov_estimator=fov_estimator,
    )
    return estimator


def run_sam_3d_body_on_image(
    image_path: Path,
    estimator: Any,
) -> Dict[str, Any]:
    """Run SAM 3D Body on a single RGB image and extract MHR parameters."""
    from PIL import Image, ImageOps

    # EXIF normalization: apply (then strip) the orientation tag so mirrored /
    # rotated phone photos are upright pixels before inference. Fixes the
    # upside-down meshes seen with ground-level + front-camera captures.
    img = Image.open(image_path)
    img = ImageOps.exif_transpose(img)
    img_rgb = np.asarray(img.convert("RGB"))
    outputs = estimator.process_one_image(img_rgb)
    if not outputs:
        raise RuntimeError(f"SAM 3D Body detected no human subject in {image_path}")

    # Pick the primary (largest / first) detected person
    person = outputs[0] if isinstance(outputs, (list, tuple)) else outputs
    vertices = np.asarray(person["pred_vertices"], dtype=np.float32)
    faces = np.asarray(estimator.faces, dtype=np.int32)

    # Normalize mesh so feet sit at y=0 (Y-up convention for downstream scripts)
    if vertices.ndim == 3:
        vertices = vertices[0]
    vertices = vertices.copy()
    vertices[:, 1] -= float(vertices[:, 1].min())

    return {
        "vertices": vertices,
        "faces": faces,
        "shape_params": np.asarray(person.get("shape_params", np.zeros(45)), dtype=np.float32),
        "body_pose_params": np.asarray(person.get("body_pose_params", np.zeros(127 * 3)), dtype=np.float32),
        "keypoints_3d": np.asarray(person.get("pred_keypoints_3d", np.zeros((127, 3))), dtype=np.float32),
        "camera_params": np.asarray(person.get("pred_cam_t", np.zeros(3)), dtype=np.float32),
        "backend": "sam-3d-body",
    }


def run_synthetic_reconstruction(subject_id: str) -> Dict[str, Any]:
    """Generate deterministic placeholder MHR-like outputs for local smoke tests."""
    verts, faces = create_synthetic_body_mesh(
        height_m=1.75, chest_cm=99.0, waist_cm=84.5, hips_cm=100.5
    )
    return {
        "vertices": verts,
        "faces": faces,
        "shape_params": np.zeros(45, dtype=np.float32),
        "body_pose_params": np.zeros(127 * 3, dtype=np.float32),
        "keypoints_3d": np.zeros((127, 3), dtype=np.float32),
        "camera_params": np.array([0.0, 0.0, 2.5], dtype=np.float32),
        "backend": f"synthetic-placeholder ({subject_id})",
    }


def reconstruct_subject(
    subject_id: str,
    image_path: Optional[Path],
    out_dir: Path,
    cache_dir: Path,
    hf_repo_id: str = DEFAULT_HF_REPO,
    synthetic: bool = False,
    force: bool = False,
    estimator: Optional[Any] = None,
) -> Dict[str, Any]:
    """Checkpoint-safe M0a reconstruction for a single subject."""
    set_deterministic(42)
    subject_dir = out_dir / subject_id
    subject_dir.mkdir(parents=True, exist_ok=True)
    ckpt = CheckpointManager(subject_dir / "checkpoints")

    npz_path = subject_dir / "mhr_params.npz"
    glb_path = subject_dir / "mhr_mesh.glb"
    preview_path = DEFAULT_EXPORTS_DIR / f"m0a_reconstruct_{subject_id}.png"

    input_sig = hash_inputs({
        "subject_id": subject_id,
        # Hash the image CONTENTS, not its path: same path + new photo must
        # re-run inference (path-only hashing served stale checkpoints when
        # photos were re-downloaded to the same job/subject path).
        "image": sha256_file(image_path) if (image_path and image_path.exists()) else None,
        "hf_repo_id": hf_repo_id,
        "synthetic": synthetic,
    })

    if not force and ckpt.is_done("m0a_reconstruct", input_sig, [npz_path, glb_path, preview_path]):
        print(f"[m0a:{subject_id}] Checkpoint hit — skipping inference (use --force to rerun).")
        return ckpt.load("m0a_reconstruct") or {}

    with StageTimer(f"m0a_reconstruct:{subject_id}") as timer:
        if synthetic:
            result = run_synthetic_reconstruction(subject_id)
        else:
            if image_path is None or not image_path.exists():
                raise FileNotFoundError(
                    f"Input photo not found: {image_path}. Provide --image <photo.jpg> or use --synthetic."
                )
            est = estimator or load_sam_3d_body_estimator(hf_repo_id, cache_dir)
            result = run_sam_3d_body_on_image(image_path, est)

        np.savez_compressed(
            npz_path,
            vertices=result["vertices"],
            faces=result["faces"],
            shape_params=result["shape_params"],
            body_pose_params=result["body_pose_params"],
            keypoints_3d=result["keypoints_3d"],
            camera_params=result["camera_params"],
            backend=np.array(result["backend"]),
        )
        export_glb(
            [("mhr_body", result["vertices"], result["faces"], (210, 185, 165, 255))],
            glb_path,
        )
        render_mesh_panels(
            [
                {
                    "title": f"MHR Front ({result['backend']})",
                    "meshes": [{"vertices": result["vertices"], "faces": result["faces"], "color": "#D6BFA9"}],
                    "azim": -90.0,
                },
                {
                    "title": "MHR 3/4 View",
                    "meshes": [{"vertices": result["vertices"], "faces": result["faces"], "color": "#D6BFA9"}],
                    "azim": -45.0,
                },
            ],
            preview_path,
            suptitle=f"M0a — SAM 3D Body MHR Output ({subject_id})",
        )

    outputs = {
        "mhr_params_npz": str(npz_path),
        "mhr_mesh_glb": str(glb_path),
        "preview_png": str(preview_path),
    }
    metrics = {
        **timer.to_dict(),
        "vertex_count": int(len(result["vertices"])),
        "face_count": int(len(result["faces"])),
        "backend": str(result["backend"]),
        "synthetic": synthetic,
    }
    ckpt.save("m0a_reconstruct", input_sig, outputs, metrics)

    update_exports_manifest(
        gate_id="M0a",
        status="synthetic_ok" if synthetic else "pass",
        summary=(
            f"Reconstructed {subject_id} ({metrics['vertex_count']} verts) via {metrics['backend']}"
        ),
        artifacts={"preview_image": str(preview_path), "mhr_glb": str(glb_path)},
        metrics=metrics,
    )
    return {"outputs": outputs, "metrics": metrics}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Gate M0a/M1a: SAM 3D Body -> Meta MHR params")
    parser.add_argument("--image", type=Path, default=None, help="Path to clothed input photo")
    parser.add_argument("--subject-id", type=str, default="public_test", help="Subject identifier")
    parser.add_argument("--out-dir", type=Path, default=Path("spike/runs"), help="Working/checkpoint output dir")
    parser.add_argument("--cache-dir", type=str, default=None, help="Google Drive weight cache dir")
    parser.add_argument("--hf-repo", type=str, default=DEFAULT_HF_REPO, help="Hugging Face repo for SAM 3D Body")
    parser.add_argument("--synthetic", action="store_true", help="Dry-run without Colab GPU weights")
    parser.add_argument("--force", action="store_true", help="Ignore existing checkpoint and re-run")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    patch_torch_load_compat()  # torch>=2.6 weights_only compat (see common.py)
    cache_dir = ensure_drive_cache(args.cache_dir)
    res = reconstruct_subject(
        subject_id=args.subject_id,
        image_path=args.image,
        out_dir=args.out_dir,
        cache_dir=cache_dir,
        hf_repo_id=args.hf_repo,
        synthetic=args.synthetic,
        force=args.force,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
