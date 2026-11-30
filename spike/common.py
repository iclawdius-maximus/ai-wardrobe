"""Shared utilities for the AI Wardrobe feasibility spike (M0-M5).

Provides:
- Google Drive mount & persistent weight-cache setup for Colab
- Idempotent, atomic checkpointing across ephemeral Colab sessions
- Wall-clock & L4-class GPU cost instrumentation for SPIKE-REPORT.md
- Deterministic seeding & SHA-256 hashing (M3b hard gate)
- Headless matplotlib-based 3D mesh & overlay rendering (no EGL crashes)
- Exports manifest updater consumed by the dev-only SpikeGateScreen
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

DEFAULT_DRIVE_CACHE = "/content/drive/MyDrive/ai-wardrobe-spike-cache"
DEFAULT_EXPORTS_DIR = Path(__file__).resolve().parent / "exports"
L4_HOURLY_USD = 0.80  # Reference Colab/RunPod L4-class rate (~$0.01 per 45s)


def is_colab() -> bool:
    """Return True when running inside a Google Colab runtime."""
    try:
        import google.colab  # type: ignore # noqa: F401
        return True
    except ImportError:
        return False


def patch_torch_load_compat() -> None:
    """Restore torch<=2.5 loading semantics for trusted spike checkpoints.

    torch>=2.6 flipped torch.load's default to weights_only=True, and newer
    torch versions also made the restricted unpickler stricter. MoGe2's FOV
    estimator checkpoint (loaded internally by SAM 3D Body via
    MoGeModel.from_pretrained in moge/model/v2.py) passes weights_only=True
    EXPLICITALLY (upstream line: torch.load(path, map_location='cpu',
    weights_only=True)), which dies with IndexError: pop from empty list inside
    torch's weights_only unpickler on torch 2.14 (observed 2026-11-28, job
    f462a564, fresh Colab runtime). The old runtime (torch<=2.5) loaded the
    same checkpoint fine.

    Therefore this patch FORCES weights_only=False on every torch.load call
    in the worker process — not just as a default. All checkpoints in this
    spike are our own or from the SAM 3D Body / MoGe / Anny upstream repos
    (trusted), and the worker runs in an isolated single-tenant Colab runtime,
    so full unpickling is safe here and exactly matches torch<=2.5 behavior
    that the model ecosystem was built against. Idempotent.
    """
    import functools

    try:
        import torch
    except ImportError:
        return

    if getattr(torch.load, "_aiw_patched", False):
        return

    orig_load = torch.load

    @functools.wraps(orig_load)
    def _load_compat(*args, **kwargs):
        kwargs["weights_only"] = False  # FORCE, not setdefault: MoGe passes True
        return orig_load(*args, **kwargs)

    _load_compat._aiw_patched = True
    torch.load = _load_compat


def ensure_drive_cache(
    cache_dir: Optional[str] = None,
    mount_if_colab: bool = True,
) -> Path:
    """Mount Google Drive (when in Colab) and point ML cache env vars at it.

    Caching SAM 3D Body and Anny weights on Drive avoids ~66s cold downloads
    per ephemeral Colab session (see MVP-PLAN.md Colab Operating Rules).
    """
    if is_colab() and mount_if_colab:
        drive_root = Path("/content/drive")
        if not (drive_root / "MyDrive").exists():
            from google.colab import drive  # type: ignore

            drive.mount(str(drive_root), force_remount=False)
        target = Path(cache_dir or DEFAULT_DRIVE_CACHE)
    else:
        target = Path(
            cache_dir
            or os.environ.get("SPIKE_CACHE_DIR")
            or (Path(__file__).resolve().parent / ".cache")
        )

    hf_dir = target / "huggingface"
    torch_dir = target / "torch"
    weights_dir = target / "weights"
    for d in (target, hf_dir, torch_dir, weights_dir):
        d.mkdir(parents=True, exist_ok=True)

    os.environ.setdefault("HF_HOME", str(hf_dir))
    os.environ.setdefault("HUGGINGFACE_HUB_CACHE", str(hf_dir / "hub"))
    os.environ.setdefault("TORCH_HOME", str(torch_dir))
    os.environ.setdefault("SPIKE_WEIGHTS_DIR", str(weights_dir))
    return target


def set_deterministic(seed: int = 42) -> None:
    """Lock down RNG seeds and PyTorch determinism flags (critical for M3b)."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)
    except ImportError:
        pass


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def hash_inputs(payload: Dict[str, Any]) -> str:
    canonical = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    return sha256_bytes(canonical)[:16]


def atomic_write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, sort_keys=True)
        f.write("\n")
    os.replace(tmp, path)


class CheckpointManager:
    """Idempotent, atomic JSON checkpoint store for ephemeral Colab sessions."""

    def __init__(self, checkpoint_dir: Path):
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    def _ckpt_path(self, stage_id: str) -> Path:
        safe = stage_id.replace("/", "_").replace(" ", "_")
        return self.checkpoint_dir / f"{safe}.ckpt.json"

    def is_done(
        self,
        stage_id: str,
        input_hash: str,
        required_files: Sequence[Path] = (),
    ) -> bool:
        ckpt_file = self._ckpt_path(stage_id)
        if not ckpt_file.exists():
            return False
        try:
            with open(ckpt_file, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception:
            return False
        if data.get("status") != "complete" or data.get("input_hash") != input_hash:
            return False
        return all(Path(p).exists() for p in required_files)

    def load(self, stage_id: str) -> Optional[Dict[str, Any]]:
        ckpt_file = self._ckpt_path(stage_id)
        if not ckpt_file.exists():
            return None
        with open(ckpt_file, "r", encoding="utf-8") as f:
            return json.load(f)

    def save(
        self,
        stage_id: str,
        input_hash: str,
        outputs: Dict[str, Any],
        metrics: Optional[Dict[str, Any]] = None,
    ) -> Path:
        ckpt_file = self._ckpt_path(stage_id)
        payload = {
            "stage_id": stage_id,
            "status": "complete",
            "input_hash": input_hash,
            "completed_at": datetime.now(timezone.utc).isoformat(),
            "outputs": outputs,
            "metrics": metrics or {},
        }
        atomic_write_json(ckpt_file, payload)
        return ckpt_file


@dataclass
class StageTimer:
    """Context manager measuring wall-clock duration and estimated GPU cost."""

    stage_name: str
    gpu_hourly_usd: float = L4_HOURLY_USD
    elapsed_sec: float = 0.0
    estimated_cost_usd: float = 0.0
    _start: float = field(default=0.0, init=False, repr=False)

    def __enter__(self) -> "StageTimer":
        self._start = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.elapsed_sec = time.perf_counter() - self._start
        self.estimated_cost_usd = (self.elapsed_sec / 3600.0) * self.gpu_hourly_usd
        print(
            f"[{self.stage_name}] elapsed={self.elapsed_sec:.2f}s "
            f"est_cost=${self.estimated_cost_usd:.5f} (@ ${self.gpu_hourly_usd:.2f}/hr)"
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "stage": self.stage_name,
            "elapsed_sec": round(self.elapsed_sec, 3),
            "estimated_cost_usd": round(self.estimated_cost_usd, 6),
        }


def update_exports_manifest(
    gate_id: str,
    status: str,
    summary: str,
    artifacts: Optional[Dict[str, str]] = None,
    metrics: Optional[Dict[str, Any]] = None,
    exports_dir: Path = DEFAULT_EXPORTS_DIR,
) -> Path:
    """Update spike/exports/manifest.json with the latest gate run result."""
    exports_dir = Path(exports_dir)
    exports_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = exports_dir / "manifest.json"
    if manifest_path.exists():
        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)
    else:
        manifest = {"schema_version": 1, "updated_at": None, "gates": {}}

    rel_artifacts: Dict[str, str] = {}
    for key, raw_path in (artifacts or {}).items():
        p = Path(raw_path)
        try:
            rel_artifacts[key] = str(p.resolve().relative_to(exports_dir.resolve()))
        except ValueError:
            rel_artifacts[key] = str(raw_path)

    manifest["updated_at"] = datetime.now(timezone.utc).isoformat()
    manifest.setdefault("gates", {})[gate_id] = {
        "gate_id": gate_id,
        "status": status,
        "summary": summary,
        "updated_at": manifest["updated_at"],
        "artifacts": rel_artifacts,
        "metrics": metrics or {},
    }
    atomic_write_json(manifest_path, manifest)
    return manifest_path


def create_synthetic_body_mesh(
    height_m: float = 1.74,
    chest_cm: float = 96.0,
    waist_cm: float = 80.0,
    hips_cm: float = 98.0,
    n_rings: int = 48,
    n_radial: int = 36,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate a clean parametric human torso+head+legs mannequin mesh.

    Used ONLY when explicitly requested via --synthetic for local smoke testing
    without Colab GPU model weights. Units: meters, Y-up, feet at y=0.
    """
    # Convert target circumferences (cm) to elliptical semi-axes (m)
    # Ramanujan approx for ellipse with aspect ratio a/b = 1.32 (wider in X than Z)
    def circ_to_radii(circ_cm: float, aspect: float = 1.32) -> Tuple[float, float]:
        circ_m = circ_cm / 100.0
        # C ≈ pi * (3(a+b) - sqrt((3a+b)(a+3b))) with a = aspect * b
        k = np.pi * (3.0 * (aspect + 1.0) - np.sqrt((3.0 * aspect + 1.0) * (aspect + 3.0)))
        rz = circ_m / k
        rx = rz * aspect
        return float(rx), float(rz)

    chest_rx, chest_rz = circ_to_radii(chest_cm, 1.34)
    waist_rx, waist_rz = circ_to_radii(waist_cm, 1.28)
    hips_rx, hips_rz = circ_to_radii(hips_cm, 1.30)

    # Normalized height profile (0 = ankle/floor, 1 = top of head)
    profile_y = np.array([0.00, 0.05, 0.25, 0.45, 0.52, 0.62, 0.74, 0.82, 0.86, 0.93, 1.00])
    profile_rx = np.array([
        0.06, 0.08, 0.11, hips_rx * 0.88, hips_rx, waist_rx, chest_rx, chest_rx * 1.06, 0.06, 0.085, 0.015
    ])
    profile_rz = np.array([
        0.05, 0.07, 0.09, hips_rz * 0.85, hips_rz, waist_rz, chest_rz, chest_rz * 0.82, 0.055, 0.095, 0.015
    ])

    ys = np.linspace(0.0, height_m, n_rings)
    y_norm = ys / height_m
    rxs = np.interp(y_norm, profile_y, profile_rx)
    rzs = np.interp(y_norm, profile_y, profile_rz)
    thetas = np.linspace(0.0, 2.0 * np.pi, n_radial, endpoint=False)

    verts: List[List[float]] = []
    for y, rx, rz in zip(ys, rxs, rzs):
        for th in thetas:
            verts.append([float(rx * np.cos(th)), float(y), float(rz * np.sin(th))])

    faces: List[List[int]] = []
    for r in range(n_rings - 1):
        for c in range(n_radial):
            c_next = (c + 1) % n_radial
            i0 = r * n_radial + c
            i1 = r * n_radial + c_next
            i2 = (r + 1) * n_radial + c
            i3 = (r + 1) * n_radial + c_next
            faces.append([i0, i1, i3])
            faces.append([i0, i3, i2])

    return np.asarray(verts, dtype=np.float32), np.asarray(faces, dtype=np.int32)


def is_mesh_head_up(vertices: np.ndarray) -> bool:
    """Return True if a standing Y-up human mesh has its head at +Y and feet near y_min.

    v16 (Neon plan 2026-11-29): three anatomical height-band signals, immune
    to vertex-density bias and abducted arms:
      1. Upper torso/shoulders [0.70H, 0.85H] wider in X than calves [0.15H, 0.30H] (+-2)
      2. Head crown [0.92H, 0.98H] narrower in X than feet stance [0.02H, 0.08H] (+-1)
      3. Calves [0.15H, 0.30H] have a larger central leg gap than solid chest [0.70H, 0.85H] (+-2)
    """
    v = np.asarray(vertices, dtype=np.float64)
    if v.ndim != 2 or len(v) < 30:
        return True
    ymin, ymax = float(v[:, 1].min()), float(v[:, 1].max())
    h = ymax - ymin
    if h < 0.5:
        return True

    def _band_stats(f0: float, f1: float):
        sel = (v[:, 1] >= ymin + f0 * h) & (v[:, 1] <= ymin + f1 * h)
        pts = v[sel]
        if len(pts) < 6:
            return 0.0, 0.0
        xs = np.sort(pts[:, 0])
        n = len(xs)
        mid = xs[n // 5 : max(n // 5 + 1, (4 * n) // 5)]
        max_gap = float(np.diff(mid).max()) if len(mid) >= 2 else 0.0
        return float(xs[-1] - xs[0]), max_gap

    lo_tip_w, _ = _band_stats(0.02, 0.08)
    hi_tip_w, _ = _band_stats(0.92, 0.98)
    lo_mid_w, lo_mid_gap = _band_stats(0.15, 0.30)
    hi_mid_w, hi_mid_gap = _band_stats(0.70, 0.85)

    score = 0
    if hi_mid_w > lo_mid_w:
        score += 2
    elif lo_mid_w > hi_mid_w:
        score -= 2
    if hi_tip_w < lo_tip_w:
        score += 1
    elif lo_tip_w < hi_tip_w:
        score -= 1
    if lo_mid_gap > hi_mid_gap + 0.02:
        score += 2
    elif hi_mid_gap > lo_mid_gap + 0.02:
        score -= 2
    return score >= 0


def ensure_upright_y_up(vertices: np.ndarray) -> "Tuple[np.ndarray, bool]":
    """Ensure a standing Y-up body mesh is head-up (+Y) and floor-pinned (y_min=0).

    v16: when inverted (e.g. SAM 3D Body's OpenCV +Y-down frame), applies a
    proper 180-deg rotation about X: (x, y, z) -> (x, -y, -z) (det=+1,
    preserves outward triangle winding). Idempotent. Returns (verts, flipped).
    """
    v = np.asarray(vertices, dtype=np.float32)
    if v.ndim == 3:
        v = v[0]
    v = v.copy()
    flipped = False
    if len(v) >= 30 and not is_mesh_head_up(v):
        v[:, 1] = -v[:, 1]
        v[:, 2] = -v[:, 2]
        flipped = True
    if len(v) > 0:
        v[:, 1] -= float(v[:, 1].min())
    return v, flipped


def auto_upright_vertices(vertices: np.ndarray) -> np.ndarray:
    """Orient a full-body mesh upright (head at +Y, feet at y=0).

    v16: fixes the inverted sign bug in v<=15 (which left upside-down SAM 3D
    Body meshes upside-down and would invert upright ones), upgrades
    head-vs-feet detection to height-band anatomical checks
    (`ensure_upright_y_up`), and leaves small non-body meshes (garments
    < 0.8m tall, e.g. M2/M3 drape outputs) untouched.
    """
    verts = np.asarray(vertices, dtype=np.float64)
    if verts.ndim == 3:
        verts = verts[0]
    if verts.shape[0] < 30:
        return np.asarray(vertices, dtype=np.float32)

    extents = verts.max(axis=0) - verts.min(axis=0)
    long_axis = int(np.argmax(extents))
    if float(extents[long_axis]) < 0.8:
        return verts.astype(np.float32)

    # First align the longest axis to +Y with a proper (det=+1) rotation if needed.
    if long_axis != 1:
        axis_vec = np.zeros(3, dtype=np.float64)
        axis_vec[long_axis] = 1.0
        target = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        cross = np.cross(axis_vec, target)
        cross = cross / np.linalg.norm(cross)
        angle = np.arccos(float(np.clip(np.dot(axis_vec, target), -1.0, 1.0)))
        K = np.array(
            [[0.0, -cross[2], cross[1]], [cross[2], 0.0, -cross[0]], [-cross[1], cross[0], 0.0]]
        )
        rot = np.eye(3) + np.sin(angle) * K + (1.0 - np.cos(angle)) * (K @ K)
        center = verts.mean(axis=0)
        verts = (verts - center) @ rot.T + center

    upright, _ = ensure_upright_y_up(verts)
    return upright


def _coerce_pil_image(img_like: Any, mode: str = "RGB") -> Any:
    """Convert a PIL Image or ndarray into a PIL Image in the requested mode."""
    from PIL import Image

    if isinstance(img_like, Image.Image):
        return img_like.convert(mode)
    arr = np.asarray(img_like)
    if arr.dtype != np.uint8:
        if float(arr.max()) <= 1.0:
            arr = np.round(np.clip(arr, 0.0, 1.0) * 255.0).astype(np.uint8)
        else:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
    return Image.fromarray(arr).convert(mode)


def _pack_metallic_roughness_image(roughness_img: Any, metallic_factor: float = 0.0) -> Any:
    """Pack grayscale roughness map into glTF 2.0 metallicRoughnessTexture (G=rough, B=metal)."""
    from PIL import Image

    if isinstance(roughness_img, Image.Image) and roughness_img.mode in ("RGB", "RGBA"):
        return roughness_img.convert("RGB")
    arr = np.asarray(roughness_img)
    if arr.ndim == 3 and arr.shape[2] >= 3:
        return _coerce_pil_image(arr[:, :, :3], mode="RGB")
    gray = np.asarray(_coerce_pil_image(roughness_img, mode="L"), dtype=np.uint8)
    metal_u8 = int(round(float(np.clip(metallic_factor, 0.0, 1.0)) * 255.0))
    rgb = np.zeros((gray.shape[0], gray.shape[1], 3), dtype=np.uint8)
    rgb[:, :, 0] = 255
    rgb[:, :, 1] = gray
    rgb[:, :, 2] = metal_u8
    return Image.fromarray(rgb, mode="RGB")


def export_glb(
    meshes: Sequence[Any],
    out_path: Path,
    auto_upright: bool = True,
) -> Path:
    """Export one or more named meshes to a single binary glTF 2.0 (.glb).

    Backward-compatible item formats:
      - 4-tuple: `(name, verts, faces, rgba)`
      - 5-tuple: `(name, verts, faces, rgba, pbr_dict)`
      - dict:    `{"name", "vertices", "faces", "rgba", "pbr"?}`

    Optional `pbr_dict` keys (M-R1 / M-R3):
      `roughness`, `metallic`, `double_sided`, `uv`, `albedo_image`,
      `normal_image`, `roughness_image`, `vertex_colors`.

    v19 (Neon M3a): auto_upright=False preserves exact co-registered vertical
    coordinates for pre-aligned multi-mesh scenes (body + garments).
    """
    import trimesh

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    scene = trimesh.Scene()
    for item in meshes:
        pbr: Optional[Dict[str, Any]] = None
        normals: Optional[np.ndarray] = None
        if isinstance(item, dict):
            name = str(item["name"])
            verts = item["vertices"]
            faces = item["faces"]
            rgba = item.get("rgba", (206, 178, 156, 255))
            pbr = item.get("pbr")
            normals = item.get("normals")
        elif len(item) >= 5:
            name, verts, faces, rgba, pbr = item[0], item[1], item[2], item[3], item[4]
        else:
            name, verts, faces, rgba = item[0], item[1], item[2], item[3]

        verts_arr = np.asarray(verts, dtype=np.float32)
        if auto_upright:
            verts_arr = auto_upright_vertices(verts_arr)
        trimesh_kwargs: Dict[str, Any] = {"vertices": verts_arr, "faces": np.asarray(faces), "process": False}
        if not auto_upright and normals is not None and len(normals) == len(verts_arr):
            trimesh_kwargs["vertex_normals"] = np.asarray(normals, dtype=np.float32)
        mesh = trimesh.Trimesh(**trimesh_kwargs)
        color = np.asarray(rgba, dtype=np.uint8)

        if pbr and isinstance(pbr, dict):
            roughness = float(pbr.get("roughness", 0.75))
            metallic = float(pbr.get("metallic", 0.0))
            double_sided = bool(pbr.get("double_sided", False))
            uv = pbr.get("uv")
            albedo_img = pbr.get("albedo_image")
            normal_img = pbr.get("normal_image")
            roughness_img = pbr.get("roughness_image")
            vertex_colors = pbr.get("vertex_colors")

            mat_kwargs: Dict[str, Any] = {
                "name": f"{name}_pbr",
                "roughnessFactor": roughness,
                "metallicFactor": metallic,
                "doubleSided": double_sided,
            }
            if albedo_img is not None:
                mat_kwargs["baseColorTexture"] = _coerce_pil_image(albedo_img, mode="RGB")
                mat_kwargs["baseColorFactor"] = [255, 255, 255, 255]
            elif vertex_colors is not None:
                mat_kwargs["baseColorFactor"] = [255, 255, 255, 255]
            else:
                mat_kwargs["baseColorFactor"] = [int(c) for c in color[:4]]

            if normal_img is not None:
                mat_kwargs["normalTexture"] = _coerce_pil_image(normal_img, mode="RGB")
            if roughness_img is not None:
                mat_kwargs["metallicRoughnessTexture"] = _pack_metallic_roughness_image(
                    roughness_img, metallic_factor=metallic
                )

            pbr_mat = trimesh.visual.material.PBRMaterial(**mat_kwargs)
            has_tex = any(x is not None for x in (albedo_img, normal_img, roughness_img))
            if vertex_colors is not None and not has_tex:
                vc = np.asarray(vertex_colors, dtype=np.float32)
                if vc.max() <= 1.0:
                    vc = np.round(np.clip(vc, 0.0, 1.0) * 255.0)
                if vc.shape[1] == 3:
                    vc = np.hstack([vc, np.full((len(vc), 1), 255.0, dtype=np.float32)])
                mesh.visual = trimesh.visual.ColorVisuals(
                    mesh=mesh, vertex_colors=np.clip(vc, 0, 255).astype(np.uint8)
                )
            else:
                uv_arr = np.asarray(uv, dtype=np.float32) if uv is not None else None
                mesh.visual = trimesh.visual.TextureVisuals(uv=uv_arr, material=pbr_mat)
        else:
            mesh.visual.vertex_colors = np.tile(color, (len(mesh.vertices), 1))

        scene.add_geometry(mesh, node_name=name, geom_name=name)
    # v20.1 (J grid-pattern report): default trimesh GLB export omits NORMAL
    # attributes -> viewers flat-shade every quad -> the ring mesh reads as a
    # visible grid. include_normals=True writes smooth vertex normals.
    try:
        data = scene.export(file_type="glb", include_normals=True)
    except Exception:
        data = scene.export(file_type="glb")
    with open(out_path, "wb") as f:
        f.write(data)
    return out_path


def render_mesh_panels(
    panels: Sequence[Dict[str, Any]],
    out_path: Path,
    suptitle: str = "",
    figsize: Optional[Tuple[float, float]] = None,
    dpi: int = 120,
    renderer: str = "studio",
    backend: str = "auto",
    ssaa: int = 2,
    theme: str = "light",
) -> Path:
    """Deterministically render 1..N panels of 3D meshes (+ optional ring overlays).

    M-R1: When `renderer="studio"` (default) and no panel requests matplotlib 3D
    ring overlays (M0c), routes through `render_studio.render_studio_panels` for
    true Z-buffered smooth PBR studio rendering. Falls back to matplotlib Agg
    strictly for M0c measurement ring overlays or explicit `renderer="matplotlib"`.
    """
    has_rings = any(bool(p.get("rings")) for p in panels)
    if renderer == "studio" and not has_rings:
        import sys

        spike_dir = str(Path(__file__).resolve().parent)
        if spike_dir not in sys.path:
            sys.path.insert(0, spike_dir)
        from render_studio import render_studio_panels

        return render_studio_panels(
            panels=panels,
            out_path=out_path,
            suptitle=suptitle,
            backend=backend,
            ssaa=ssaa,
            theme=theme,
        )

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    n = len(panels)
    if figsize is None:
        figsize = (4.5 * n, 5.5)

    fig = plt.figure(figsize=figsize, dpi=dpi, facecolor="#111318")
    if suptitle:
        fig.suptitle(suptitle, color="#F3F4F6", fontsize=12, fontweight="bold", y=0.98)

    for idx, panel in enumerate(panels):
        ax = fig.add_subplot(1, n, idx + 1, projection="3d", facecolor="#111318")
        ax.set_title(panel.get("title", ""), color="#E5E7EB", fontsize=10, pad=8)

        all_pts = []
        for mesh_spec in panel.get("meshes", []):
            verts = np.asarray(mesh_spec["vertices"], dtype=np.float64)
            faces = np.asarray(mesh_spec["faces"], dtype=np.int64)
            color = mesh_spec.get("color", "#D6C5B3")
            alpha = float(mesh_spec.get("alpha", 1.0))

            # Downsample faces deterministically if mesh is very dense (>8k faces)
            max_faces = int(mesh_spec.get("max_faces", 4000))
            if len(faces) > max_faces:
                step = max(1, len(faces) // max_faces)
                faces = faces[::step]

            # Map Y-up (x, y, z) to matplotlib Z-up (x, z, y) for upright display
            tris = verts[faces]
            tris_mpl = tris[:, :, [0, 2, 1]]

            # Deterministic Lambert shading from fixed directional key light
            v0, v1, v2 = tris_mpl[:, 0], tris_mpl[:, 1], tris_mpl[:, 2]
            normals = np.cross(v1 - v0, v2 - v0)
            norms = np.linalg.norm(normals, axis=1, keepdims=True) + 1e-8
            normals = normals / norms
            light_dir = np.array([0.35, -0.75, 0.55], dtype=np.float64)
            light_dir /= np.linalg.norm(light_dir)
            shade = np.clip(0.35 + 0.65 * np.abs(normals @ light_dir), 0.2, 1.0)

            base_rgb = np.array(matplotlib.colors.to_rgb(color), dtype=np.float64)
            face_colors = np.zeros((len(faces), 4), dtype=np.float64)
            face_colors[:, :3] = np.clip(base_rgb[None, :] * shade[:, None], 0.0, 1.0)
            face_colors[:, 3] = alpha

            poly = Poly3DCollection(
                tris_mpl,
                facecolors=face_colors,
                edgecolors="none",
                linewidths=0.0,
            )
            ax.add_collection3d(poly)
            all_pts.append(verts[:, [0, 2, 1]])

        for ring in panel.get("rings", []):
            pts = np.asarray(ring["points"], dtype=np.float64)
            if len(pts) >= 2:
                pts_mpl = pts[:, [0, 2, 1]]
                ax.plot(
                    pts_mpl[:, 0],
                    pts_mpl[:, 1],
                    pts_mpl[:, 2],
                    color=ring.get("color", "#22D3EE"),
                    linewidth=2.4,
                    label=ring.get("label"),
                )

        if all_pts:
            stacked = np.vstack(all_pts)
            mins = stacked.min(axis=0)
            maxs = stacked.max(axis=0)
            center = 0.5 * (mins + maxs)
            span = float(max(maxs - mins)) * 0.55
            ax.set_xlim(center[0] - span, center[0] + span)
            ax.set_ylim(center[1] - span, center[1] + span)
            ax.set_zlim(center[2] - span, center[2] + span)

        elev = float(panel.get("elev", 10.0))
        azim = float(panel.get("azim", -90.0))
        ax.view_init(elev=elev, azim=azim)
        ax.set_axis_off()
        if panel.get("rings"):
            ax.legend(
                loc="lower center",
                fontsize=7.5,
                facecolor="#1F2430",
                edgecolor="#374151",
                labelcolor="#F9FAFB",
            )

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.90, bottom=0.02, wspace=0.05)
    # Fix PNG metadata timestamp so repeated renders are byte-identical
    fig.savefig(
        out_path,
        dpi=dpi,
        facecolor=fig.get_facecolor(),
        metadata={"Software": "ai-wardrobe-spike-deterministic"},
    )
    plt.close(fig)
    return out_path
