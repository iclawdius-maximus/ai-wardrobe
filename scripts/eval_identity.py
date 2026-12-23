#!/usr/bin/env python3
"""eval_identity.py — CPU-only identity cosine + body-drift evaluation CLI.

Reuses `identity_cosine`, `body_drift_metrics`, `body_drift_fail`, and
`calibrate_identity` directly from `approach2_worker.photo_polish` without
reimplementing any metric logic.

Usage:
    python3 scripts/eval_identity.py <ref_image> <cand_image> [--face-model buffalo_l]
    python3 scripts/eval_identity.py ref.png cand.png --ref-mask ref_m.png --cand-mask cand_m.png --calibrate
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Tuple


def _ensure_repo_on_path() -> None:
    repo_root = str(Path(__file__).resolve().parent.parent)
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)


def _load_image_and_alpha(path: Path) -> Tuple[Any, Optional[Any]]:
    import numpy as np
    from PIL import Image, ImageOps

    img = ImageOps.exif_transpose(Image.open(path))
    if img.mode == "RGBA":
        arr = np.array(img, dtype=np.uint8)
        return arr[:, :, :3], arr[:, :, 3] >= 128
    return np.array(img.convert("RGB"), dtype=np.uint8), None


def _load_binary_mask(path: Path, target_hw: Tuple[int, int]) -> Any:
    import numpy as np
    from PIL import Image

    im = Image.open(path).convert("L")
    th, tw = target_hw
    if im.size != (tw, th):
        im = im.resize((tw, th), Image.NEAREST)
    return np.array(im, dtype=np.uint8) >= 128


def _cpu_grabcut_fg_mask(rgb: Any) -> Any:
    """Lightweight CPU-only foreground silhouette mask via OpenCV GrabCut."""
    import cv2  # type: ignore
    import numpy as np

    h, w = rgb.shape[:2]
    # Downscale for fast CPU GrabCut, then resize mask back
    scale = min(1.0, 512.0 / float(max(h, w)))
    sw, sh = max(32, int(round(w * scale))), max(32, int(round(h * scale)))
    small = cv2.resize(rgb, (sw, sh), interpolation=cv2.INTER_AREA) if scale < 1.0 else rgb

    mask = np.zeros((sh, sw), dtype=np.uint8)
    rect = (
        max(1, int(sw * 0.08)),
        max(1, int(sh * 0.03)),
        max(2, int(sw * 0.84)),
        max(2, int(sh * 0.94)),
    )
    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)
    cv2.grabCut(small[:, :, ::-1], mask, rect, bgd_model, fgd_model, 3, cv2.GC_INIT_WITH_RECT)
    fg_small = ((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD)).astype(np.uint8)
    if scale < 1.0:
        fg = cv2.resize(fg_small, (w, h), interpolation=cv2.INTER_NEAREST) > 0
    else:
        fg = fg_small > 0
    return fg


def _resolve_fg_mask(
    rgb: Any,
    rgba_fg: Optional[Any],
    explicit_mask_path: Optional[Path],
) -> Tuple[Any, str]:
    if explicit_mask_path is not None:
        return _load_binary_mask(explicit_mask_path, rgb.shape[:2]), "explicit_mask"
    if rgba_fg is not None:
        return rgba_fg, "rgba_alpha"
    return _cpu_grabcut_fg_mask(rgb), "cpu_grabcut"


def evaluate_pair(
    ref_path: Path,
    cand_path: Path,
    *,
    face_model: str = "buffalo_l",
    ref_mask_path: Optional[Path] = None,
    cand_mask_path: Optional[Path] = None,
    run_calibration: bool = False,
) -> Dict[str, Any]:
    _ensure_repo_on_path()
    import numpy as np
    from PIL import Image
    from insightface.app import FaceAnalysis  # type: ignore

    from approach2_worker.photo_polish import (
        body_drift_fail,
        body_drift_metrics,
        calibrate_identity,
        identity_cosine,
    )

    ref_rgb, ref_alpha = _load_image_and_alpha(ref_path)
    cand_rgb, cand_alpha = _load_image_and_alpha(cand_path)

    app = FaceAnalysis(name=face_model, providers=["CPUExecutionProvider"])
    app.prepare(ctx_id=0, det_size=(640, 640))

    cos = identity_cosine(app, ref_rgb, cand_rgb)

    ref_fg, ref_mask_src = _resolve_fg_mask(ref_rgb, ref_alpha, ref_mask_path)
    cand_fg, cand_mask_src = _resolve_fg_mask(cand_rgb, cand_alpha, cand_mask_path)
    if cand_fg.shape != ref_fg.shape:
        th, tw = ref_fg.shape
        cand_fg = (
            np.array(
                Image.fromarray(cand_fg.astype(np.uint8) * 255).resize((tw, th), Image.NEAREST),
                dtype=np.uint8,
            )
            >= 128
        )

    bd = body_drift_metrics(ref_fg, cand_fg)
    bd_failed = body_drift_fail(bd)

    report: Dict[str, Any] = {
        "ref_image": str(ref_path),
        "cand_image": str(cand_path),
        "ref_resolution": [int(ref_rgb.shape[1]), int(ref_rgb.shape[0])],
        "cand_resolution": [int(cand_rgb.shape[1]), int(cand_rgb.shape[0])],
        "face_model": face_model,
        "identity_cosine": round(float(cos), 4) if cos is not None else None,
        "face_detected_both": cos is not None,
        "body_drift": bd,
        "body_drift_fail": bool(bd_failed),
        "mask_sources": {"ref": ref_mask_src, "cand": cand_mask_src},
    }
    if run_calibration:
        report["calibration"] = calibrate_identity(app, ref_rgb)
    return report


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="CPU-only ArcFace identity cosine + silhouette body-drift evaluator."
    )
    p.add_argument("ref_image", type=Path, help="Reference (original) image path")
    p.add_argument("cand_image", type=Path, help="Candidate (generated) image path")
    p.add_argument(
        "--face-model",
        default="buffalo_l",
        help="InsightFace model pack (default: buffalo_l; alternative: antelopev2)",
    )
    p.add_argument("--ref-mask", type=Path, default=None, help="Optional binary foreground mask for ref_image")
    p.add_argument("--cand-mask", type=Path, default=None, help="Optional binary foreground mask for cand_image")
    p.add_argument(
        "--calibrate",
        action="store_true",
        help="Also run photo_polish.calibrate_identity on ref_image",
    )
    return p


def main(argv: Optional[list[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if not args.ref_image.exists():
        print(f"ERROR: ref_image not found: {args.ref_image}", file=sys.stderr)
        return 2
    if not args.cand_image.exists():
        print(f"ERROR: cand_image not found: {args.cand_image}", file=sys.stderr)
        return 2
    result = evaluate_pair(
        args.ref_image,
        args.cand_image,
        face_model=args.face_model,
        ref_mask_path=args.ref_mask,
        cand_mask_path=args.cand_mask,
        run_calibration=args.calibrate,
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
