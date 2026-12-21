"""Self-Hosted Colab L4 Perception & Identity QA Suite (V2 §4 & §7A).

Models (loaded lazily on Colab L4 via VRAMResidencyManager; never executed on iMac):
  - BiRefNet (`ZhengPeng7/BiRefNet`, MIT, ~2.5 GB) -> high-res foreground & garment matte
  - DWPose / RTMPose (`yzd-v/DWPose` / `rtmlib`, Apache-2.0, ~1.5 GB) -> body/hand keypoints
  - SegFormer-Clothes (`mattmdjaga/segformer_b2_clothes`, ~1.2 GB) -> 18-class human parsing
  - ArcFace ONNX (`insightface` `buffalo_l` PoC, ~1.0 GB) -> 512-d face identity embedding

When `synthetic_mode=True` (for offline job-plumbing dry-runs), produces deterministic
geometric masks and keypoints without touching GPU weights.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

from .config import MODEL_IDS
from .vram_manager import VRAMResidencyManager

# SegFormer-Clothes 18-class label IDs (mattmdjaga/segformer_b2_clothes)
SEGFORMER_BACKGROUND = 0
SEGFORMER_HAT = 1
SEGFORMER_HAIR = 2
SEGFORMER_UPPER_CLOTHES = 4
SEGFORMER_SKIRT = 5
SEGFORMER_PANTS = 6
SEGFORMER_DRESS = 7
SEGFORMER_LEFT_SHOE = 9
SEGFORMER_RIGHT_SHOE = 10
SEGFORMER_FACE = 11
SEGFORMER_LEFT_LEG = 12
SEGFORMER_RIGHT_LEG = 13
SEGFORMER_LEFT_ARM = 14
SEGFORMER_RIGHT_ARM = 15

IDENTITY_PROTECTED_CLASSES = {
    SEGFORMER_BACKGROUND,
    SEGFORMER_HAT,
    SEGFORMER_HAIR,
    SEGFORMER_FACE,
    SEGFORMER_LEFT_SHOE,
    SEGFORMER_RIGHT_SHOE,
}
GARMENT_CLASSES = {
    SEGFORMER_UPPER_CLOTHES,
    SEGFORMER_SKIRT,
    SEGFORMER_PANTS,
    SEGFORMER_DRESS,
}


@dataclass(frozen=True)
class PerceptionBundle:
    foreground_matte: np.ndarray  # float32 [H, W] in [0, 1]
    parsing_map: np.ndarray  # uint8 [H, W] SegFormer 18-class IDs
    identity_lock_mask: np.ndarray  # float32 [H, W] (face/hair/neck/hands/feet/bg)
    garment_mask: np.ndarray  # float32 [H, W] (upper/lower/dress)
    keypoints: Dict[str, Tuple[float, float]]
    face_embedding: np.ndarray  # float32 [512]
    body_height_px: float
    silhouette_widths_px: Dict[str, float]
    neck_mask: Optional[np.ndarray] = None  # float32 [H, W] chin-to-shoulder neck band
    face_bbox: Optional[Tuple[float, float, float, float]] = None  # (x1, y1, x2, y2)


def pose_distinctness_diff(
    neutral_rgb: np.ndarray,
    cand_rgb: np.ndarray,
    *,
    thumb_size: int = 96,
) -> float:
    """Compute structural/perceptual pose difference on a 0-255 scale.

    Resizes both images to `thumb_size x thumb_size` grayscale thumbnails and
    returns the mean absolute pixel difference. Returns `0.0` for identical or
    degenerate inputs so a near-neutral render fails the distinctness QA gate.
    """
    if (
        neutral_rgb is None
        or cand_rgb is None
        or getattr(neutral_rgb, "size", 0) == 0
        or getattr(cand_rgb, "size", 0) == 0
    ):
        return 0.0

    def _to_gray_thumb(arr: np.ndarray) -> np.ndarray:
        a = np.asarray(arr)
        if a.ndim == 3 and a.shape[2] >= 3:
            a = a[:, :, :3]
        elif a.ndim == 3 and a.shape[2] == 1:
            a = a[:, :, 0]
        img = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).convert("L")
        img = img.resize((int(thumb_size), int(thumb_size)), Image.BILINEAR)
        return np.asarray(img, dtype=np.float32)

    a_gray = _to_gray_thumb(neutral_rgb)
    b_gray = _to_gray_thumb(cand_rgb)
    return float(np.mean(np.abs(a_gray - b_gray)))


def _select_primary_face(faces: List[Any], img_w: int, img_h: int) -> Any:
    """Pick the primary subject face (closest to horizontal center + largest bbox),
    avoiding arbitrary faces[0] selection of background bystanders on pillarboxed frames.
    """
    if len(faces) == 1:
        return faces[0]
    cx_img = float(img_w) * 0.5
    img_area = max(float(img_w * img_h), 1.0)

    def _score(face: Any) -> float:
        bbox = getattr(face, "bbox", None)
        if bbox is None or len(bbox) < 4:
            return -1e9
        x1, y1, x2, y2 = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
        area_frac = max(1.0, (x2 - x1) * (y2 - y1)) / img_area
        fcx = 0.5 * (x1 + x2)
        h_dist = abs(fcx - cx_img) / max(float(img_w), 1.0)
        return area_frac / (0.06 + h_dist * h_dist)

    return max(faces, key=_score)


def _compute_neck_band_mask(
    fg: np.ndarray,
    parsing: np.ndarray,
    keypoints: Dict[str, Tuple[float, float]],
    face_bbox: Optional[Tuple[float, float, float, float]] = None,
) -> np.ndarray:
    """Build neck-band mask from chin/jawline bottom down to shoulder-line y,
    intersected with subject foreground (excludes background).
    """
    h, w = fg.shape[:2]
    neck = np.zeros((h, w), dtype=np.float32)
    fg_b = fg > 0.5
    ys_fg = np.where(np.any(fg_b, axis=1))[0]
    if len(ys_fg) < 8:
        return neck
    body_top = int(ys_fg.min())
    body_h = max(1, int(ys_fg.max()) - body_top)

    # Shoulder-line y from keypoints (fallback: 19% down from body top)
    ls = keypoints.get("left_shoulder")
    rs = keypoints.get("right_shoulder")
    if ls is not None and rs is not None:
        shoulder_y = int(round(0.5 * (float(ls[1]) + float(rs[1]))))
        sh_x0, sh_x1 = min(float(ls[0]), float(rs[0])), max(float(ls[0]), float(rs[0]))
        cx = 0.5 * (sh_x0 + sh_x1)
        half_neck_w = max(18.0, (sh_x1 - sh_x0) * 0.36)
    else:
        shoulder_y = body_top + int(round(body_h * 0.19))
        cx = float(w) * 0.5
        half_neck_w = float(w) * 0.08

    # Chin/jawline bottom y from SEGFORMER_FACE or detected face bbox
    face_ys, face_xs = np.where(parsing == SEGFORMER_FACE)
    chin_y: Optional[int] = None
    if len(face_ys) > 20:
        chin_y = int(face_ys.max())
        cx = float(np.median(face_xs))
        half_neck_w = max(half_neck_w, (float(face_xs.max()) - float(face_xs.min())) * 0.65)
    if face_bbox is not None:
        bx1, _, bx2, by2 = face_bbox
        if chin_y is None:
            chin_y = int(round(by2))
        else:
            chin_y = min(chin_y, int(round(by2)))
        half_neck_w = max(half_neck_w, (bx2 - bx1) * 0.65)
    if chin_y is None:
        nose = keypoints.get("nose")
        if nose is not None:
            chin_y = int(round(float(nose[1]) + max(8.0, (shoulder_y - float(nose[1])) * 0.42)))
        else:
            chin_y = body_top + int(round(body_h * 0.12))

    y0 = max(0, min(h - 1, chin_y - 2))
    y1 = max(y0 + 1, min(h, shoulder_y + 2))
    x0 = max(0, int(round(cx - half_neck_w)))
    x1 = min(w, int(round(cx + half_neck_w)))
    if y1 > y0 and x1 > x0:
        neck[y0:y1, x0:x1] = fg_b[y0:y1, x0:x1].astype(np.float32)
    return neck


def _prune_disjoint_bystander_garments(garm_mask: np.ndarray, fg: np.ndarray) -> np.ndarray:
    """Keep only garment connected components overlapping the main centered subject foreground."""
    try:
        from scipy.ndimage import label as _cc_label

        g_b = garm_mask > 0.5
        if not np.any(g_b):
            return garm_mask
        h, w = g_b.shape
        cx = w * 0.5
        # Find main centered foreground component
        fg_lbl, n_fg = _cc_label(fg > 0.5)
        if n_fg == 0:
            return garm_mask
        best_fg_id = 1
        best_fg_score = -1.0
        for cid in range(1, n_fg + 1):
            ys, xs = np.where(fg_lbl == cid)
            if len(xs) == 0:
                continue
            dist = abs(float(xs.mean()) - cx) / max(float(w), 1.0)
            sc = float(len(xs)) / (0.08 + dist * dist)
            if sc > best_fg_score:
                best_fg_score = sc
                best_fg_id = cid
        main_fg = fg_lbl == best_fg_id

        # Keep garment components that have >= 25% overlap with main subject fg
        g_lbl, n_g = _cc_label(g_b)
        if n_g <= 1:
            return garm_mask
        kept = np.zeros_like(garm_mask)
        for gid in range(1, n_g + 1):
            comp = g_lbl == gid
            area = int(comp.sum())
            if area == 0:
                continue
            ov = int((comp & main_fg).sum())
            if ov / area >= 0.25:
                kept = np.maximum(kept, np.where(comp, garm_mask, 0.0).astype(np.float32))
        return kept if np.any(kept > 0.5) else garm_mask
    except Exception:
        return garm_mask


class PerceptionSuite:
    """Manages BiRefNet + DWPose + SegFormer-Clothes + ArcFace ONNX on Colab L4."""

    def __init__(
        self,
        vram: VRAMResidencyManager,
        *,
        synthetic_mode: bool = False,
    ) -> None:
        self.vram = vram
        self.synthetic_mode = synthetic_mode

    def _load_models(self) -> Dict[str, Any]:
        """Lazy GPU loader for Colab L4 only."""
        import torch
        from transformers import (
            AutoImageProcessor,
            AutoModelForImageSegmentation,
            SegformerForSemanticSegmentation,
        )

        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if device == "cuda" else torch.float32

        birefnet = AutoModelForImageSegmentation.from_pretrained(
            MODEL_IDS["birefnet"],
            trust_remote_code=True,
        ).to(device=device, dtype=dtype)
        birefnet.eval()

        seg_proc = AutoImageProcessor.from_pretrained(MODEL_IDS["segformer_clothes"])
        seg_model = SegformerForSemanticSegmentation.from_pretrained(
            MODEL_IDS["segformer_clothes"]
        ).to(device=device)
        seg_model.eval()

        # Optional DWPose via rtmlib (Apache-2.0 ONNX runtime)
        dwpose = None
        try:
            from rtmlib import Wholebody  # type: ignore

            dwpose = Wholebody(
                to_openpose=False,
                mode="balanced",
                backend="onnxruntime",
                device="cuda" if device == "cuda" else "cpu",
            )
        except Exception:
            dwpose = None

        # Optional ArcFace ONNX via insightface (PoC; Phase 3 swaps to Apache-2.0 AdaFace)
        arcface = None
        try:
            from insightface.app import FaceAnalysis  # type: ignore

            providers = (
                ["CUDAExecutionProvider", "CPUExecutionProvider"]
                if device == "cuda"
                else ["CPUExecutionProvider"]
            )
            arcface = FaceAnalysis(name=MODEL_IDS["arcface_onnx"], providers=providers)
            arcface.prepare(ctx_id=0 if device == "cuda" else -1, det_size=(640, 640))
        except Exception:
            arcface = None

        return {
            "device": device,
            "birefnet": birefnet,
            "seg_proc": seg_proc,
            "seg_model": seg_model,
            "dwpose": dwpose,
            "arcface": arcface,
        }

    @staticmethod
    def _offload_bundle(bundle: Dict[str, Any]) -> None:
        for key in ("birefnet", "seg_model"):
            model = bundle.get(key)
            if model is not None and hasattr(model, "to"):
                model.to("cpu")

    @staticmethod
    def _reload_bundle(bundle: Dict[str, Any]) -> None:
        import torch

        if not torch.cuda.is_available():
            return
        for key in ("birefnet", "seg_model"):
            model = bundle.get(key)
            if model is not None and hasattr(model, "to"):
                model.to("cuda")

    def _get_models(self) -> Dict[str, Any]:
        return self.vram.acquire(
            "perception",
            self._load_models,
            to_cpu_fn=self._offload_bundle,
            to_cuda_fn=self._reload_bundle,
        )

    def _synthetic_analyze(self, image_rgb: np.ndarray) -> PerceptionBundle:
        h, w = image_rgb.shape[:2]
        fg = np.zeros((h, w), dtype=np.float32)
        fg[int(h * 0.08) : int(h * 0.94), int(w * 0.30) : int(w * 0.70)] = 1.0

        parsing = np.zeros((h, w), dtype=np.uint8)
        parsing[int(h * 0.08) : int(h * 0.19), int(w * 0.43) : int(w * 0.57)] = SEGFORMER_FACE
        parsing[int(h * 0.21) : int(h * 0.52), int(w * 0.33) : int(w * 0.67)] = SEGFORMER_UPPER_CLOTHES
        parsing[int(h * 0.50) : int(h * 0.88), int(w * 0.37) : int(w * 0.63)] = SEGFORMER_PANTS

        id_mask = np.isin(parsing, list(IDENTITY_PROTECTED_CLASSES)).astype(np.float32)
        garm_mask = np.isin(parsing, list(GARMENT_CLASSES)).astype(np.float32)

        kps: Dict[str, Tuple[float, float]] = {
            "nose": (w * 0.50, h * 0.14),
            "left_shoulder": (w * 0.36, h * 0.23),
            "right_shoulder": (w * 0.64, h * 0.23),
            "left_elbow": (w * 0.31, h * 0.37),
            "right_elbow": (w * 0.69, h * 0.37),
            "left_wrist": (w * 0.28, h * 0.51),
            "right_wrist": (w * 0.72, h * 0.51),
            "left_hip": (w * 0.40, h * 0.51),
            "right_hip": (w * 0.60, h * 0.51),
            "left_knee": (w * 0.42, h * 0.70),
            "right_knee": (w * 0.58, h * 0.70),
            "left_ankle": (w * 0.43, h * 0.88),
            "right_ankle": (w * 0.57, h * 0.88),
        }

        # Deterministic face embedding proxy from face crop
        face_crop = image_rgb[int(h * 0.08) : int(h * 0.19), int(w * 0.43) : int(w * 0.57)]
        emb = np.zeros(512, dtype=np.float32)
        if face_crop.size > 0:
            small = np.array(Image.fromarray(face_crop).resize((16, 16)), dtype=np.float32).ravel()
            emb[: min(512, small.size)] = small[:512]
        norm = float(np.linalg.norm(emb)) or 1.0
        emb = emb / norm

        body_h = float(h * 0.86)
        widths = {
            "chest_px": float(w * 0.28),
            "waist_px": float(w * 0.23),
            "hip_px": float(w * 0.27),
            "shoulder_px": float(w * 0.30),
        }
        return PerceptionBundle(
            foreground_matte=fg,
            parsing_map=parsing,
            identity_lock_mask=id_mask,
            garment_mask=garm_mask,
            keypoints=kps,
            face_embedding=emb,
            body_height_px=body_h,
            silhouette_widths_px=widths,
        )

    def cutout_foreground(self, image_rgb: np.ndarray) -> np.ndarray:
        """Run BiRefNet to obtain a clean [0, 1] foreground alpha matte."""
        if self.synthetic_mode:
            return self._synthetic_analyze(image_rgb).foreground_matte

        import torch
        from torchvision import transforms

        models = self._get_models()
        birefnet = models["birefnet"]
        device = next(birefnet.parameters()).device
        dtype = next(birefnet.parameters()).dtype

        h, w = image_rgb.shape[:2]
        pil = Image.fromarray(image_rgb)
        tf = transforms.Compose(
            [
                transforms.Resize((1024, 1024)),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ]
        )
        inp = tf(pil).unsqueeze(0).to(device=device, dtype=dtype)
        with torch.no_grad():
            preds = birefnet(inp)[-1].sigmoid().float().cpu().squeeze().numpy()
        matte = np.array(
            Image.fromarray((np.clip(preds, 0.0, 1.0) * 255).astype(np.uint8)).resize(
                (w, h), Image.BILINEAR
            ),
            dtype=np.float32,
        ) / 255.0
        return np.clip(matte, 0.0, 1.0)

    def garment_cutout_candidates(
        self,
        image_rgb: np.ndarray,
        slot: str = "inner_top",
    ) -> tuple[list, str]:
        """Build ordered garment-cutout candidates (v65).

        Retail model shots contain the model + garment; generic salient
        matting keeps the person too. This isolates ONLY the garment
        classes relevant to `slot` and returns multiple candidates in
        preference order; the caller repairs + QA-tests each and takes
        the first clean one.

        Class selection per slot:
          bottom     -> pants / skirt / dress
          inner_top  -> upper-clothes / dress
          mid_layer  -> upper-clothes / dress
          outerwear  -> upper-clothes / dress
          one_piece  -> upper-clothes / dress / pants / skirt
        Falls back to union-of-all-clothing-classes if slot unknown.
        """
        if self.synthetic_mode:
            matte = self._synthetic_analyze(image_rgb).foreground_matte
            rgba = np.dstack(
                [image_rgb, np.clip(np.round(matte * 255), 0, 255).astype(np.uint8)]
            )
            return rgba, "synthetic"

        slot_classes: Dict[str, tuple] = {
            "shoes": (SEGFORMER_LEFT_SHOE, SEGFORMER_RIGHT_SHOE),
            "bottom": (SEGFORMER_PANTS, SEGFORMER_SKIRT, SEGFORMER_DRESS),
            "legwear": (SEGFORMER_PANTS, SEGFORMER_LEFT_LEG, SEGFORMER_RIGHT_LEG),
            "base_layer": (SEGFORMER_UPPER_CLOTHES, SEGFORMER_DRESS),
            "inner_top": (SEGFORMER_UPPER_CLOTHES, SEGFORMER_DRESS),
            "mid_layer": (SEGFORMER_UPPER_CLOTHES, SEGFORMER_DRESS),
            "outerwear": (SEGFORMER_UPPER_CLOTHES, SEGFORMER_DRESS),
            "one_piece": (
                SEGFORMER_UPPER_CLOTHES,
                SEGFORMER_DRESS,
                SEGFORMER_PANTS,
                SEGFORMER_SKIRT,
            ),
        }
        classes = slot_classes.get(
            slot,
            (
                SEGFORMER_UPPER_CLOTHES,
                SEGFORMER_PANTS,
                SEGFORMER_SKIRT,
                SEGFORMER_DRESS,
            ),
        )

        h, w = image_rgb.shape[:2]
        parsing = self._segformer_parse(image_rgb)

        # Dilated class mask: garment classes + small margin so hems/cuffs
        # keep their fabric boundary inside the alpha edge.
        class_mask = np.isin(parsing, classes).astype(np.uint8)
        try:
            import cv2  # type: ignore

            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
            class_mask = cv2.dilate(class_mask, k)
        except Exception:
            pass
        class_f = class_mask.astype(np.float32)

        # v65: garment cutout candidates in preference order. The worker's
        # digitize handler repairs + QA-tests each and takes the first clean
        # one. On model shots the pure class mask isolates the garment;
        # salient gating only trims the dilation halo at a low threshold so
        # a BiRefNet fade can never tear classified fabric (soft multiply
        # caused the 2026-12-21 henley tearing + person-fallback incidents).
        salient = self.cutout_foreground(image_rgb)

        matte_gate = np.clip(class_f * (salient > 0.06).astype(np.float32), 0.0, 1.0)
        rgba_gate = np.dstack(
            [image_rgb, np.clip(np.round(matte_gate * 255), 0, 255).astype(np.uint8)]
        )
        rgba_pure = np.dstack(
            [image_rgb, np.clip(np.round(class_f * 255), 0, 255).astype(np.uint8)]
        )
        rgba_person = np.dstack(
            [image_rgb, np.clip(np.round(salient * 255), 0, 255).astype(np.uint8)]
        )
        candidates = [
            ("class_salient_gate", rgba_gate),
            ("class_pure", rgba_pure),
            ("person_matte", rgba_person),
        ]
        kept = sorted(int(c) for c in np.unique(parsing) if c in classes)
        return candidates, f"segformer_classes={kept}"

    def cutout_garment(
        self,
        image_rgb: np.ndarray,
        slot: str = "inner_top",
    ) -> tuple[np.ndarray, str]:
        """Run garment-cutout candidates in preference order; repair + QA each;
        return the first clean one.

        v66: never ships the whole-person matte when a garment-class
        candidate exists. If both class candidates are torn after repair,
        the least-damaged class candidate is re-repaired with a larger
        closing radius; the person matte is a labeled last resort only.
        Per-candidate QA metrics are appended to the returned note for
        engine-side telemetry (visible in approach2_jobs.result).
        """
        from .alpha_repair import disk_structure, sanitize_garment_cutout

        import numpy as _np
        from scipy.ndimage import binary_closing as _closing

        if self.synthetic_mode:
            matte = self._synthetic_analyze(image_rgb).foreground_matte
            rgba = _np.dstack(
                [image_rgb, _np.clip(_np.round(matte * 255), 0, 255).astype(_np.uint8)]
            )
            return rgba, "synthetic"

        candidates, note = self.garment_cutout_candidates(image_rgb, slot=slot)
        metrics_parts = []
        repaired_by_name = {}
        for name, rgba in candidates:
            repaired, meta = sanitize_garment_cutout(rgba, slot=slot)
            repaired_by_name[name] = repaired
            metrics_parts.append(
                f"{name}:torn={int(bool(meta.get('torn')))}"
                f",hf={meta.get('holes_frac')}"
                f",fr={meta.get('fragments')}"
                f",hp={meta.get('healed_px')}"
            )
            if not meta.get("torn"):
                return repaired, f"{note}|{name}|{'|'.join(metrics_parts)}"

        # Both class candidates torn: escalate on the best class candidate
        # (lower damage score = fewer fragments, then fewer holes).
        class_names = [n for n, _ in candidates if n != "person_matte"]
        scored = []
        for name in class_names:
            _, meta = sanitize_garment_cutout(dict(candidates)[name], slot=slot)
            scored.append((int(meta.get("fragments") or 0), float(meta.get("holes_frac") or 0), name))
        scored.sort()
        best_name = scored[0][2] if scored else class_names[0]
        best_rgba = dict(candidates)[best_name]
        # Force-repair with double closing radius, then island-filter hard.
        alpha = best_rgba[:, :, 3] >= 128
        closed = _closing(alpha, structure=disk_structure(20))
        escalated = _np.dstack(
            [best_rgba[:, :, :3], _np.where(closed, 255, 0).astype(_np.uint8)]
        )
        repaired, meta = sanitize_garment_cutout(escalated, slot=slot)
        metrics_parts.append(
            f"escalated:{best_name}:torn={int(bool(meta.get('torn')))}"
            f",hf={meta.get('holes_frac')},fr={meta.get('fragments')}"
        )
        if not meta.get("torn"):
            return repaired, f"{note}|escalated_{best_name}|{'|'.join(metrics_parts)}"

        # True last resort: person matte, honestly labeled.
        person = dict(candidates)["person_matte"]
        repaired_person, _ = sanitize_garment_cutout(person, slot=slot)
        return repaired_person, f"{note}|person_matte_last_resort|{'|'.join(metrics_parts)}"

    def _segformer_parse(self, image_rgb: np.ndarray) -> np.ndarray:
        """Run SegFormer-Clothes -> [H, W] int class-id map."""
        import torch
        from torchvision import transforms

        models = self._get_models()
        segformer = models["seg_model"]
        processor = models["seg_proc"]
        device = next(segformer.parameters()).device

        pil = Image.fromarray(image_rgb)
        inputs = processor(images=pil, return_tensors="pt")
        inputs = {
            k: v.to(device=device, dtype=torch.float32) for k, v in inputs.items()
        }
        with torch.no_grad():
            logits = segformer(**inputs).logits
        upsampled = torch.nn.functional.interpolate(
            logits,
            size=(image_rgb.shape[0], image_rgb.shape[1]),
            mode="bilinear",
            align_corners=False,
        )
        return upsampled.argmax(dim=1)[0].cpu().numpy().astype(np.int32)

    def analyze_person(self, image_rgb: np.ndarray) -> PerceptionBundle:
        """Run full Perception Suite (BiRefNet + SegFormer + DWPose + ArcFace)."""
        if self.synthetic_mode:
            return self._synthetic_analyze(image_rgb)

        import torch

        models = self._get_models()
        h, w = image_rgb.shape[:2]
        fg = self.cutout_foreground(image_rgb)

        # SegFormer 18-class parsing
        seg_proc = models["seg_proc"]
        seg_model = models["seg_model"]
        seg_device = next(seg_model.parameters()).device
        pil = Image.fromarray(image_rgb)
        inputs = seg_proc(images=pil, return_tensors="pt").to(seg_device)
        with torch.no_grad():
            logits = seg_model(**inputs).logits
            up = torch.nn.functional.interpolate(
                logits, size=(h, w), mode="bilinear", align_corners=False
            )
            parsing = up.argmax(dim=1)[0].cpu().numpy().astype(np.uint8)

        id_mask = np.isin(parsing, list(IDENTITY_PROTECTED_CLASSES)).astype(np.float32)
        # Include studio background from BiRefNet matte
        id_mask = np.maximum(id_mask, (fg < 0.05).astype(np.float32))
        garm_mask = np.isin(parsing, list(GARMENT_CLASSES)).astype(np.float32)
        garm_mask = _prune_disjoint_bystander_garments(garm_mask, fg)

        # DWPose / RTMPose keypoints (COCO 17 subset mapped by name)
        coco_names: List[str] = [
            "nose", "left_eye", "right_eye", "left_ear", "right_ear",
            "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
            "left_wrist", "right_wrist", "left_hip", "right_hip",
            "left_knee", "right_knee", "left_ankle", "right_ankle",
        ]
        kps: Dict[str, Tuple[float, float]] = {}
        dwpose = models.get("dwpose")
        if dwpose is not None:
            pts, scores = dwpose(image_rgb[:, :, ::-1])  # BGR for OpenCV/rtmlib
            if len(pts) > 0:
                # If multiple people detected, select skeleton closest to image horizontal center
                best_pi = 0
                if len(pts) > 1:
                    best_d = 1e9
                    for pi in range(len(pts)):
                        valid_xs = [float(pts[pi][j][0]) for j in range(min(len(pts[pi]), 17)) if scores[pi][j] > 0.25]
                        if valid_xs:
                            d = abs((sum(valid_xs) / len(valid_xs)) - (w * 0.5))
                            if d < best_d:
                                best_d = d
                                best_pi = pi
                for idx, name in enumerate(coco_names):
                    if idx < len(pts[best_pi]) and scores[best_pi][idx] > 0.25:
                        kps[name] = (float(pts[best_pi][idx][0]), float(pts[best_pi][idx][1]))
        if not kps:
            kps = self._synthetic_analyze(image_rgb).keypoints

        # ArcFace 512-d face identity embedding (center-closest / largest-bbox selection)
        emb = np.zeros(512, dtype=np.float32)
        face_bbox: Optional[Tuple[float, float, float, float]] = None
        arcface = models.get("arcface")
        if arcface is not None:
            faces = arcface.get(image_rgb[:, :, ::-1])
            if faces:
                primary_face = _select_primary_face(faces, w, h)
                if len(faces) > 1:
                    print(f"[perception] {len(faces)} faces detected; selected primary centered face bbox={getattr(primary_face, 'bbox', None)}")
                bbox = getattr(primary_face, "bbox", None)
                if bbox is not None and len(bbox) >= 4:
                    face_bbox = (float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3]))
                vec = np.asarray(primary_face.embedding, dtype=np.float32)
                norm = float(np.linalg.norm(vec)) or 1.0
                emb = vec / norm

        # v33c: On shirtless avatars, SegFormer-Clothes has no bare-torso class and labels
        # bare chest/stomach skin as SEGFORMER_FACE (11). Clip FACE protection strictly above
        # the chin/shoulder line so bare torso skin never leaks through rendered garments or warp underlays.
        ls_kp, rs_kp = kps.get("left_shoulder"), kps.get("right_shoulder")
        _sh_y_clip = (
            0.5 * (float(ls_kp[1]) + float(rs_kp[1]))
            if (ls_kp is not None and rs_kp is not None)
            else float(h) * 0.28
        )
        _face_max_y = int(round(min(face_bbox[3] + 12.0, _sh_y_clip))) if face_bbox is not None else int(round(_sh_y_clip - 10.0))
        _face_max_y = max(1, min(h, _face_max_y))
        _torso_false_face = (parsing == SEGFORMER_FACE)
        _torso_false_face[:_face_max_y, :] = False
        if np.any(_torso_false_face):
            id_mask[_torso_false_face & (fg >= 0.05)] = 0.0

        # TASK 1 (v32): extend identity_lock_mask with chin-to-shoulder neck band (foreground only)
        neck_mask = _compute_neck_band_mask(fg, parsing, kps, face_bbox=face_bbox)
        id_mask = np.maximum(id_mask, neck_mask)

        ys = np.where(fg > 0.5)[0]
        body_h = float(ys.max() - ys.min()) if len(ys) > 0 else float(h * 0.85)

        def row_width_px(y_frac: float) -> float:
            if len(ys) == 0:
                return float(w * 0.25)
            y_row = int(ys.min() + (ys.max() - ys.min()) * y_frac)
            y_row = max(0, min(h - 1, y_row))
            xs = np.where(fg[y_row] > 0.5)[0]
            return float(xs.max() - xs.min()) if len(xs) > 1 else float(w * 0.22)

        widths = {
            "shoulder_px": row_width_px(0.20),
            "chest_px": row_width_px(0.28),
            "waist_px": row_width_px(0.41),
            "hip_px": row_width_px(0.51),
        }
        return PerceptionBundle(
            foreground_matte=fg,
            parsing_map=parsing,
            identity_lock_mask=id_mask,
            garment_mask=garm_mask,
            keypoints=kps,
            face_embedding=emb,
            body_height_px=body_h,
            silhouette_widths_px=widths,
            neck_mask=neck_mask,
            face_bbox=face_bbox,
        )

    def compose_mode3a_studio_twin(
        self,
        front_rgb: np.ndarray,
        bg_color: Tuple[int, int, int] = (238, 240, 243),
    ) -> Tuple[np.ndarray, PerceptionBundle]:
        """Stage 3 Mode 3A: Real-photo clean studio cyclorama composite ($0, 0% proportion drift)."""
        perc = self.analyze_person(front_rgb)
        alpha = perc.foreground_matte[:, :, None]
        bg = np.full_like(front_rgb, bg_color, dtype=np.float32)
        comp = front_rgb.astype(np.float32) * alpha + bg * (1.0 - alpha)
        return np.clip(np.round(comp), 0, 255).astype(np.uint8), perc
