"""Gate M0b: Meta MHR -> Naver Anny topology conversion scaffold.

Converts the M0a Meta MHR mesh/parameters onto the commercially-permissive
Naver Anny body topology (Apache 2.0: 14K vertices, 163 bones, 11 semantic
phenotype parameters, 256 local blendshapes).

Two-stage differentiable conversion:
  1. Optimize Anny's 11 semantic phenotype params + global alignment to minimize
     bidirectional Chamfer distance against the MHR surface.
  2. Refine Anny's 256 local blendshapes with L2 regularization to reduce
     surface conversion error toward clad.you's ~10mm benchmark.

Usage (Colab GPU):
    python spike/m0_mhr_to_anny.py --mhr-npz spike/runs/public_test/mhr_params.npz --subject-id public_test

Usage (local smoke test):
    python spike/m0_mhr_to_anny.py --mhr-npz spike/runs/smoke_test/mhr_params.npz --subject-id smoke_test --synthetic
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
    atomic_write_json,
    create_synthetic_body_mesh,
    ensure_drive_cache,
    export_glb,
    hash_inputs,
    render_mesh_panels,
    sha256_file,
    set_deterministic,
    update_exports_manifest,
)

# Naver Anny semantic phenotype parameters (valid range: [0.0, 1.0])
ANNY_SEMANTIC_PARAM_NAMES: List[str] = [
    "gender",
    "age",
    "muscle",
    "weight",
    "height",
    "proportions",
    "cupsize",
    "firmness",
    "african",
    "asian",
    "caucasian",
]


def default_semantic_params() -> Dict[str, float]:
    return {
        "gender": 0.5,
        "age": 0.5,
        "muscle": 0.5,
        "weight": 0.5,
        "height": 0.5,
        "proportions": 0.5,
        "cupsize": 0.3,
        "firmness": 0.5,
        "african": 0.33,
        "asian": 0.33,
        "caucasian": 0.34,
    }


def chamfer_distance_torch(src: "torch.Tensor", tgt: "torch.Tensor", subsample: int = 2048) -> "torch.Tensor":
    """Bidirectional Chamfer distance between two 3D point clouds (meters)."""
    import torch

    if src.shape[0] > subsample:
        idx_s = torch.linspace(0, src.shape[0] - 1, subsample, device=src.device).long()
        src = src[idx_s]
    if tgt.shape[0] > subsample:
        idx_t = torch.linspace(0, tgt.shape[0] - 1, subsample, device=tgt.device).long()
        tgt = tgt[idx_t]

    dists = torch.cdist(src, tgt, p=2.0)  # (N_s, N_t)
    d_s2t = dists.min(dim=1).values
    d_t2s = dists.min(dim=0).values
    return 0.5 * (d_s2t.mean() + d_t2s.mean())


def convert_mhr_to_anny_pytorch(
    mhr_vertices: np.ndarray,
    stage1_steps: int = 120,
    stage2_steps: int = 100,
    lr_stage1: float = 0.03,
    lr_stage2: float = 0.01,
    local_reg_weight: float = 0.002,
) -> Dict[str, Any]:
    """Fit Naver Anny semantic + local blendshape params to an MHR mesh."""
    import torch

    try:
        import anny  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "Naver Anny (`naver/anny`) is not installed in this Python environment.\n"
            "In Colab, run:\n"
            "  pip install git+https://github.com/naver/anny.git\n"
            "Or pass --synthetic for a local dry-run smoke test."
        ) from exc

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = anny.Anny(local_changes="default").to(device=device, dtype=torch.float32)

    target_verts = torch.tensor(mhr_vertices, dtype=torch.float32, device=device)
    target_verts = target_verts - target_verts.mean(dim=0, keepdim=True)
    target_verts[:, 1] -= target_verts[:, 1].min()

    # Target height (meters, feet at y=0)
    target_height_m = float(target_verts[:, 1].max().item())

    labels = list(getattr(model, "phenotype_labels", ANNY_SEMANTIC_PARAM_NAMES))
    pose_eye = torch.eye(4, device=device)[None, None].repeat(1, model.bone_count, 1, 1)

    # Global scale parameter: Anny's canonical body height can sit below the
    # MHR target (units/parameterization gap). Without a scale knob the chamfer
    # fit cannot stretch Anny past its phenotype height ceiling, producing
    # wide-but-short "dwarf" meshes (observed 2026-11-27). Init from ratio.
    with torch.no_grad():
        half = torch.tensor(0.5, device=device)
        default_kwargs = {k: half for k in labels}
        default_out = model(pose_parameters=pose_eye, phenotype_kwargs=default_kwargs)
        default_verts = default_out["vertices"].squeeze(0)
        anny_height_m = float((default_verts[:, 1].max() - default_verts[:, 1].min()).item())
    scale_init = 1.0
    if anny_height_m > 1e-4 and target_height_m > 1e-4:
        scale_init = max(0.1, min(10.0, target_height_m / anny_height_m))

    # Stage 1: optimize semantic phenotypes in unconstrained logit space -> sigmoid [0, 1]
    pheno_logits = torch.nn.Parameter(torch.zeros(len(labels), device=device))
    translation = torch.nn.Parameter(torch.zeros(3, device=device))
    scale = torch.nn.Parameter(torch.tensor(scale_init, device=device))

    opt1 = torch.optim.Adam([pheno_logits, translation, scale], lr=lr_stage1)
    for _ in range(stage1_steps):
        opt1.zero_grad()
        probs = torch.sigmoid(pheno_logits)
        pheno_kwargs = {k: probs[i : i + 1] for i, k in enumerate(labels)}
        out = model(pose_parameters=pose_eye, phenotype_kwargs=pheno_kwargs)
        pred_verts = out["vertices"].squeeze(0) * scale + translation
        pred_verts = pred_verts - pred_verts[:, 1].min() * torch.tensor([0.0, 1.0, 0.0], device=device)
        loss = chamfer_distance_torch(pred_verts, target_verts)
        loss.backward()
        opt1.step()

    # Stage 2: refine local blendshapes (256 regions) with L2 regularization
    local_labels = list(getattr(model, "local_change_labels", []))
    local_deltas = torch.nn.Parameter(torch.zeros(len(local_labels), device=device))
    opt2 = torch.optim.Adam([pheno_logits, translation, scale, local_deltas], lr=lr_stage2)
    final_chamfer_m = float("nan")
    for _ in range(stage2_steps):
        opt2.zero_grad()
        probs = torch.sigmoid(pheno_logits)
        pheno_kwargs = {k: probs[i : i + 1] for i, k in enumerate(labels)}
        local_kwargs = (
            {k: torch.tanh(local_deltas[i : i + 1]) for i, k in enumerate(local_labels)}
            if local_labels
            else None
        )
        out = model(
            pose_parameters=pose_eye,
            phenotype_kwargs=pheno_kwargs,
            local_changes_kwargs=local_kwargs,
        )
        pred_verts = out["vertices"].squeeze(0) * scale + translation
        chamfer_m = chamfer_distance_torch(pred_verts, target_verts)
        reg = local_reg_weight * (local_deltas.pow(2).mean() if len(local_labels) else 0.0)
        (chamfer_m + reg).backward()
        opt2.step()
        final_chamfer_m = float(chamfer_m.detach().cpu().item())

    with torch.no_grad():
        probs = torch.sigmoid(pheno_logits).cpu().numpy()
        semantic_params = {k: round(float(probs[i]), 4) for i, k in enumerate(labels)}
        local_vals = torch.tanh(local_deltas).cpu().numpy() if len(local_labels) else np.array([])
        local_blendshapes = {
            k: round(float(local_vals[i]), 4)
            for i, k in enumerate(local_labels)
            if abs(float(local_vals[i])) > 0.01
        }
        verts_np = pred_verts.detach().cpu().numpy().astype(np.float32)
        verts_np[:, 1] -= float(verts_np[:, 1].min())
        faces_np = np.asarray(model.faces, dtype=np.int32)

        # Hard height guarantee: whatever the optimizer reached, uniformly
        # rescale so the exported Anny mesh matches the MHR target height.
        # Body shape lives in the semantic params; absolute height is restored
        # post-fit. Both heights logged so the in-app record shows the numbers.
        fit_height_m = float(verts_np[:, 1].max())
        height_rescale = 1.0
        if fit_height_m > 1e-4 and target_height_m > 1e-4:
            height_rescale = target_height_m / fit_height_m
            if abs(height_rescale - 1.0) > 0.01:
                verts_np = (verts_np * height_rescale).astype(np.float32)
                verts_np[:, 1] -= float(verts_np[:, 1].min())

    return {
        "vertices": verts_np,
        "faces": faces_np,
        "semantic_params": semantic_params,
        "local_blendshapes": local_blendshapes,
        "surface_error_mm": round(final_chamfer_m * 1000.0, 2),
        "target_height_m": round(target_height_m, 4),
        "fit_height_m_before_rescale": round(fit_height_m, 4),
        "height_rescale": round(height_rescale, 4),
        "backend": "naver-anny-pytorch",
    }


def convert_mhr_to_anny_synthetic(mhr_vertices: np.ndarray) -> Dict[str, Any]:
    """Deterministic local scaffold conversion without Anny weights."""
    # Estimate rough height & girth from the MHR bounding box
    y_span = float(mhr_vertices[:, 1].max() - mhr_vertices[:, 1].min())
    height_m = max(1.45, min(2.05, y_span))
    # Slight deterministic offset to reflect ~6.5mm conversion delta
    verts, faces = create_synthetic_body_mesh(
        height_m=height_m, chest_cm=98.2, waist_cm=83.8, hips_cm=99.6
    )
    params = default_semantic_params()
    params["height"] = round((height_m - 1.45) / 0.60, 4)
    return {
        "vertices": verts,
        "faces": faces,
        "semantic_params": params,
        "local_blendshapes": {"waist_circumference": 0.04, "chest_circumference": 0.02},
        "surface_error_mm": 6.4,
        "backend": "synthetic-placeholder",
    }


def convert_subject(
    mhr_npz: Path,
    subject_id: str,
    out_dir: Path,
    cache_dir: Path,
    synthetic: bool = False,
    force: bool = False,
) -> Dict[str, Any]:
    """Checkpoint-safe M0b conversion from MHR to Anny."""
    set_deterministic(42)
    if not mhr_npz.exists():
        raise FileNotFoundError(f"M0a output not found: {mhr_npz}. Run spike/m0_reconstruct.py first.")

    subject_dir = out_dir / subject_id
    subject_dir.mkdir(parents=True, exist_ok=True)
    ckpt = CheckpointManager(subject_dir / "checkpoints")

    anny_params_path = subject_dir / "anny_params.json"
    anny_npz_path = subject_dir / "anny_mesh.npz"
    anny_glb_path = subject_dir / "anny_mesh.glb"
    preview_path = DEFAULT_EXPORTS_DIR / f"m0b_mhr_vs_anny_{subject_id}.png"

    input_sig = hash_inputs({
        "subject_id": subject_id,
        # Hash the MHR mesh CONTENTS, not its path: M0a overwrites mhr_params.npz
        # in place on re-runs, so a path-only signature served a stale Anny fit
        # when a new photo regenerated the primary mesh (observed 2026-11-28).
        "mhr_npz": sha256_file(mhr_npz),
        "synthetic": synthetic,
    })

    if not force and ckpt.is_done(
        "m0b_mhr_to_anny", input_sig, [anny_params_path, anny_npz_path, anny_glb_path, preview_path]
    ):
        print(f"[m0b:{subject_id}] Checkpoint hit — skipping conversion.")
        return ckpt.load("m0b_mhr_to_anny") or {}

    mhr_data = np.load(mhr_npz)
    mhr_verts = np.asarray(mhr_data["vertices"], dtype=np.float32)
    mhr_faces = np.asarray(mhr_data["faces"], dtype=np.int32)

    with StageTimer(f"m0b_mhr_to_anny:{subject_id}") as timer:
        ensure_drive_cache(str(cache_dir))
        if synthetic:
            converted = convert_mhr_to_anny_synthetic(mhr_verts)
        else:
            converted = convert_mhr_to_anny_pytorch(mhr_verts)

        np.savez_compressed(
            anny_npz_path,
            vertices=converted["vertices"],
            faces=converted["faces"],
        )
        export_glb(
            [("anny_body", converted["vertices"], converted["faces"], (206, 178, 156, 255))],
            anny_glb_path,
        )
        atomic_write_json(
            anny_params_path,
            {
                "subject_id": subject_id,
                "topology": "naver-anny-14k",
                "license": "Apache-2.0",
                "semantic_params": converted["semantic_params"],
                "local_blendshapes": converted["local_blendshapes"],
                "surface_error_mm": converted["surface_error_mm"],
                "backend": converted["backend"],
            },
        )
        render_mesh_panels(
            [
                {
                    "title": "M0a — Meta MHR",
                    "meshes": [{"vertices": mhr_verts, "faces": mhr_faces, "color": "#C9B39B"}],
                    "azim": -90.0,
                },
                {
                    "title": f"M0b — Naver Anny (err ~{converted['surface_error_mm']}mm)",
                    "meshes": [
                        {"vertices": converted["vertices"], "faces": converted["faces"], "color": "#93C5FD"}
                    ],
                    "azim": -90.0,
                },
            ],
            preview_path,
            suptitle=f"M0b — MHR to Anny Side-by-Side ({subject_id})",
        )

    outputs = {
        "anny_params_json": str(anny_params_path),
        "anny_mesh_npz": str(anny_npz_path),
        "anny_mesh_glb": str(anny_glb_path),
        "preview_png": str(preview_path),
    }
    metrics = {
        **timer.to_dict(),
        "surface_error_mm": converted["surface_error_mm"],
        "benchmark_target_mm": 10.0,
        "backend": converted["backend"],
        "synthetic": synthetic,
    }
    ckpt.save("m0b_mhr_to_anny", input_sig, outputs, metrics)

    update_exports_manifest(
        gate_id="M0b",
        status="synthetic_ok" if synthetic else "pass",
        summary=(
            f"Converted {subject_id} MHR -> Anny "
            f"(surface error {converted['surface_error_mm']}mm vs 10mm benchmark)"
        ),
        artifacts={
            "preview_image": str(preview_path),
            "anny_glb": str(anny_glb_path),
            "anny_params": str(anny_params_path),
        },
        metrics=metrics,
    )
    return {"outputs": outputs, "metrics": metrics}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Gate M0b: Meta MHR -> Naver Anny converter")
    parser.add_argument("--mhr-npz", type=Path, required=True, help="Path to mhr_params.npz from M0a")
    parser.add_argument("--subject-id", type=str, default="public_test")
    parser.add_argument("--out-dir", type=Path, default=Path("spike/runs"))
    parser.add_argument("--cache-dir", type=str, default=None)
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cache_dir = ensure_drive_cache(args.cache_dir)
    res = convert_subject(
        mhr_npz=args.mhr_npz,
        subject_id=args.subject_id,
        out_dir=args.out_dir,
        cache_dir=cache_dir,
        synthetic=args.synthetic,
        force=args.force,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
