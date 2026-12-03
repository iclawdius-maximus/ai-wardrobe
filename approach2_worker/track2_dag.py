"""Track 2 Backup — Deterministic Occlusion-Aware Multi-Pass VTON DAG (V2 §1, §2, §3B + v34).

Compiles any 1–4 garment OutfitSpec via `zindex_compiler.py`, builds deterministic
metric & occlusion masks via `metric_fit_guide.py` (including tuck-aware pass-order
inversion with waistband-override pixel-lock AND split-lapel hollow-center open-jacket
masks), runs selectable single-pass open-weight VTON models (`fashn-AI/fashn-vton-1.5`,
`zhengchong/CatVTON`, or `BoyuanJiang/FitDiT`), applies TASK 1 45px mask clamp +
neck-aware pixel-lock, and enforces ALL current Inter-Pass QA gates (IP-1, IP-2, IP-3,
IP-4 vertical proportions, and IP-5 geometric garment fit) so Track 1 and Track 2 are
measured by the exact same standard.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

import numpy as np
from PIL import Image

from .config import DEFAULT_RENDER_HEIGHT, DEFAULT_RENDER_WIDTH, MODEL_IDS
from .inter_pass_qa import (
    IP4Result,
    IP5Result,
    InterPassQAReport,
    cosine_similarity,
    evaluate_inter_pass_gates,
    evaluate_ip1_identity_anatomy,
    evaluate_ip2_occlusion_preservation,
    evaluate_ip3_boundary_coherence,
    evaluate_ip4_vertical_proportions,
    evaluate_ip5_garment_fit,
)
from .metric_fit_guide import (
    GeneratedPassMask,
    build_mask_for_pass,
    derive_keyed_fit_deltas,
    landmarks_from_keypoints,
)
from .perception import PerceptionBundle, PerceptionSuite
from .pixel_lock import apply_pixel_lock
from .track1_synth import (
    Track1QwenEngine,
    _clamp_garment_mask_to_avatar,
    _pillarbox_avatar,
    _unpad_keypoints_to_source,
)
from .vram_manager import VRAMResidencyManager
from .zindex_compiler import CompiledOutfitPlan, CompiledPass, compile_outfit_plan

Track2BackendName = str  # 'fitdit' | 'catvton' | 'fashn15'

_MODEL_PHOTO_ALIASES = frozenset({"model", "worn", "on-model", "on_model", "person"})
_FLATLAY_PHOTO_ALIASES = frozenset({"flat-lay", "flat_lay", "flatlay", "flat"})


def normalize_garment_photo_type(raw: Any) -> str:
    """Sanitize garment photo type to FASHN v1.5's Literal['model', 'flat-lay'].

    Accepts 'model'/'worn' aliases -> 'model'; defaults missing/unknown to 'flat-lay'
    so flat-lay renders stay bit-identical to pre-v36 behavior.
    """
    val = str(raw or "").strip().lower()
    if val in _MODEL_PHOTO_ALIASES:
        return "model"
    if val in _FLATLAY_PHOTO_ALIASES:
        return "flat-lay"
    return "flat-lay"


def resolve_layer_garment_photo_type(layer: Optional[Dict[str, Any]]) -> str:
    """Resolve per-layer garment_photo_type from top-level or nested garment dict."""
    if not isinstance(layer, dict):
        return "flat-lay"
    garment = layer.get("garment")
    garment_dict = garment if isinstance(garment, dict) else {}
    for candidate in (
        layer.get("garment_photo_type"),
        layer.get("source"),
        garment_dict.get("garment_photo_type"),
        garment_dict.get("source"),
    ):
        if candidate is not None and str(candidate).strip():
            return normalize_garment_photo_type(candidate)
    return "flat-lay"


def resolve_layer_source_image_uri(layer: Optional[Dict[str, Any]]) -> Optional[str]:
    """Resolve original pre-cutout garment photo URI from layer or nested garment dict."""
    if not isinstance(layer, dict):
        return None
    garment = layer.get("garment")
    garment_dict = garment if isinstance(garment, dict) else {}
    for candidate in (
        layer.get("garment_source_image_uri"),
        layer.get("original_image_uri"),
        garment_dict.get("garment_source_image_uri"),
        garment_dict.get("original_image_uri"),
        garment_dict.get("originalImageUri"),
    ):
        if isinstance(candidate, str) and candidate.strip():
            return candidate.strip()
    return None


@dataclass
class Track2DAGResult:
    render_rgb: np.ndarray
    engine_used: str
    backend: str
    compiled_plan: Dict[str, Any]
    pass_telemetry: List[Dict[str, Any]] = field(default_factory=list)
    inter_pass_qa: Dict[str, Any] = field(default_factory=dict)
    retried: bool = False
    escalated_to_track1: bool = False
    latency_sec: float = 0.0
    debug_frames: Dict[str, np.ndarray] = field(default_factory=dict)


def _has_nonempty_file(path: str) -> bool:
    """Return True only when `path` exists as a regular file with size > 0."""
    try:
        return os.path.isfile(path) and os.path.getsize(path) > 0
    except OSError:
        return False


def _ensure_fashn15_weights(weights_dir: str) -> str:
    """Download FASHN VTON v1.5 weights (model.safetensors + DWPose ONNX) if missing or empty.

    Skips all downloads (and avoids importing huggingface_hub) when bootstrap pre-fetch
    has already populated non-empty files at the expected layout.
    """
    os.makedirs(weights_dir, exist_ok=True)
    dwpose_dir = os.path.join(weights_dir, "dwpose")
    os.makedirs(dwpose_dir, exist_ok=True)

    model_path = os.path.join(weights_dir, "model.safetensors")
    dwpose_files = ("yolox_l.onnx", "dw-ll_ucoco_384.onnx")
    missing_model = not _has_nonempty_file(model_path)
    missing_dwpose = [
        fname for fname in dwpose_files if not _has_nonempty_file(os.path.join(dwpose_dir, fname))
    ]

    if not missing_model and not missing_dwpose:
        model_mb = os.path.getsize(model_path) / (1024 * 1024)
        print(
            f"[track2] FASHN v1.5 weights already present in {weights_dir} "
            f"(model.safetensors={model_mb:.1f}MB) — skipping download"
        )
        return weights_dir

    # Defense in depth: never let hf-xet chunk reconstruction trip RunPod mfs quota
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "0")
    from huggingface_hub import hf_hub_download  # type: ignore

    if missing_model:
        print(f"[track2] downloading fashn-ai/fashn-vton-1.5 model.safetensors -> {weights_dir}")
        hf_hub_download(
            repo_id="fashn-ai/fashn-vton-1.5",
            filename="model.safetensors",
            local_dir=weights_dir,
        )

    for fname in missing_dwpose:
        print(f"[track2] downloading fashn-ai/DWPose {fname} -> {dwpose_dir}")
        hf_hub_download(
            repo_id="fashn-ai/DWPose",
            filename=fname,
            local_dir=dwpose_dir,
        )
    return weights_dir


class SinglePassVTONAdapter:
    """Uniform single-garment masked inpainting interface over FASHN v1.5 / CatVTON / FitDiT."""

    BACKEND_TO_GROUP: Dict[str, str] = {
        "fitdit": "track2_fitdit",
        "catvton": "track2_catvton",
        "fashn15": "track2_fashn15",
    }
    BACKEND_TO_MODEL: Dict[str, str] = {
        "fitdit": MODEL_IDS["track2_fitdit"],
        "catvton": MODEL_IDS["track2_catvton"],
        "fashn15": MODEL_IDS["track2_fashn15"],
    }

    def __init__(
        self,
        backend: Track2BackendName,
        vram: VRAMResidencyManager,
        *,
        synthetic_mode: bool = False,
    ) -> None:
        if backend not in self.BACKEND_TO_GROUP:
            raise ValueError(f"Unsupported Track 2 backend: {backend}")
        self.backend = backend
        self.group_name = self.BACKEND_TO_GROUP[backend]
        self.model_id = self.BACKEND_TO_MODEL[backend]
        self.vram = vram
        self.synthetic_mode = synthetic_mode

    def _load_backend(self) -> Any:
        import torch

        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.bfloat16 if device == "cuda" else torch.float32

        if self.backend == "fashn15":
            # Apache-2.0 open-weight FASHN VTON v1.5 (972M pixel-space MMDiT)
            from fashn_vton import TryOnPipeline  # type: ignore

            cache_root = os.environ.get("APPROACH2_CACHE_DIR", "/workspace/a2-cache")
            weights_dir = _ensure_fashn15_weights(os.path.join(cache_root, "fashn_vton_15"))
            print(f"[track2] loading FASHN VTON v1.5 TryOnPipeline from {weights_dir} (device={device})")
            return TryOnPipeline(weights_dir=weights_dir, device=device)

        if self.backend == "fitdit":
            # BoyuanJiang/FitDiT (SD3/DiT VTON w/ dilated-relaxed masks)
            from diffusers import DiffusionPipeline  # type: ignore

            pipe = DiffusionPipeline.from_pretrained(
                self.model_id, torch_dtype=dtype, trust_remote_code=True
            )
            if device == "cuda":
                pipe.to("cuda")
            return pipe

        # zhengchong/CatVTON (lightweight UNet spatial concat)
        from diffusers import DiffusionPipeline  # type: ignore

        pipe = DiffusionPipeline.from_pretrained(
            self.model_id, torch_dtype=dtype, trust_remote_code=True
        )
        if device == "cuda":
            pipe.to("cuda")
        return pipe

    def infer_single_pass(
        self,
        person_rgb: np.ndarray,
        garment_rgb: np.ndarray,
        mask_f: np.ndarray,
        slot: str,
        *,
        seed: int = 42,
        apply_box_mask: bool = False,
        garment_photo_type: str = "flat-lay",
        garment_image_kind: str = "cutout",
    ) -> np.ndarray:
        """Synthesize one garment onto `person_rgb` via selected Track 2 VTON backend."""
        h, w = person_rgb.shape[:2]
        if self.synthetic_mode:
            g_resized = np.array(
                Image.fromarray(garment_rgb).convert("RGB").resize((w, h), Image.LANCZOS),
                dtype=np.float32,
            )
            alpha = np.clip(mask_f, 0.0, 1.0)[:, :, None]
            blended = person_rgb.astype(np.float32) * (1.0 - alpha) + g_resized * alpha
            return np.clip(np.round(blended), 0, 255).astype(np.uint8)

        import torch

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        pipe = self.vram.acquire(self.group_name, self._load_backend)
        person_pil = Image.fromarray(person_rgb).convert("RGB")
        garm_pil = Image.fromarray(garment_rgb).convert("RGB")
        mask_pil = Image.fromarray(np.clip(np.round(mask_f * 255), 0, 255).astype(np.uint8))
        gen = torch.Generator(device="cuda" if torch.cuda.is_available() else "cpu").manual_seed(seed)

        if self.backend == "fashn15":
            resolved_photo_type = normalize_garment_photo_type(garment_photo_type)
            cat = "bottoms" if slot == "bottom" else ("one-pieces" if slot == "one_piece" else "tops")
            print(
                f"[track2] FASHN15 CALL: category={cat} garment_photo_type={resolved_photo_type} "
                f"source_image={garment_image_kind} steps=30 cfg=1.5 seed={seed} res={w}x{h}"
            )
            raw_out = pipe(
                person_image=person_pil,
                garment_image=garm_pil,
                category=cat,
                garment_photo_type=resolved_photo_type,
                num_timesteps=30,
                guidance_scale=1.5,
                seed=seed,
                segmentation_free=True,
            ).images[0]
            cand = np.array(raw_out.convert("RGB").resize((w, h), Image.LANCZOS), dtype=np.float32)
            peak_alloc_gb = torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0
            peak_res_gb = torch.cuda.max_memory_reserved() / 1e9 if torch.cuda.is_available() else 0.0
            print(
                f"[track2] FASHN15 OUT: shape={cand.shape} "
                f"cuda_peak_alloc={peak_alloc_gb:.2f}GB cuda_peak_reserved={peak_res_gb:.2f}GB"
            )
            if apply_box_mask:
                alpha = np.clip(mask_f, 0.0, 1.0)[:, :, None]
                return np.clip(
                    np.round(person_rgb.astype(np.float32) * (1.0 - alpha) + cand * alpha), 0, 255
                ).astype(np.uint8)
            return np.clip(np.round(cand), 0, 255).astype(np.uint8)

        out = pipe(
            image=person_pil,
            garment_image=garm_pil,
            mask_image=mask_pil,
            num_inference_steps=25,
            generator=gen,
        ).images[0]
        cand = np.array(out.convert("RGB").resize((w, h), Image.LANCZOS), dtype=np.float32)
        alpha = np.clip(mask_f, 0.0, 1.0)[:, :, None]
        return np.clip(
            np.round(person_rgb.astype(np.float32) * (1.0 - alpha) + cand * alpha), 0, 255
        ).astype(np.uint8)


class Track2OcclusionDAG:
    """Executes compiled multi-pass VTON DAG with IP-1/IP-2/IP-3/IP-4/IP-5 gates & 45px mask clamp."""

    def __init__(
        self,
        vram: VRAMResidencyManager,
        perception: PerceptionSuite,
        *,
        backend: Track2BackendName = "fashn15",
        track1_fallback: Optional[Track1QwenEngine] = None,
        synthetic_mode: bool = False,
    ) -> None:
        self.vram = vram
        self.perception = perception
        self.backend = backend
        self.adapter = SinglePassVTONAdapter(backend, vram, synthetic_mode=synthetic_mode)
        self.track1_fallback = track1_fallback or Track1QwenEngine(
            vram, perception, synthetic_mode=synthetic_mode
        )
        self.synthetic_mode = synthetic_mode

    def render_outfit(
        self,
        avatar_rgb: np.ndarray,
        garment_images_by_id: Dict[str, np.ndarray],
        raw_layers: List[Dict[str, Any]],
        raw_styling: Dict[str, Any],
        *,
        garment_source_images_by_id: Optional[Dict[str, np.ndarray]] = None,
        px_per_cm: float = 4.8,
        fit_deltas: Optional[List[Dict[str, Any]]] = None,
        seed: int = 42,
        width: int = DEFAULT_RENDER_WIDTH,
        height: int = DEFAULT_RENDER_HEIGHT,
        aspect_fix: bool = True,
        allow_track1_escalation: bool = False,
        upload_debug_images: bool = False,
        progress_cb: Optional[Callable[[str, Dict[str, Any]], None]] = None,
    ) -> Track2DAGResult:
        t0 = time.time()
        avatar_meta: Optional[Dict[str, Any]] = None
        if aspect_fix:
            av_pil, avatar_meta = _pillarbox_avatar(avatar_rgb, width, height)
            avatar_resized = np.array(av_pil, dtype=np.uint8)
            print(
                f"[track2] ASPECT_FIX=True src={avatar_meta['src_w']}x{avatar_meta['src_h']} "
                f"-> canvas={width}x{height} scale={avatar_meta['scale']:.4f} "
                f"pad=({avatar_meta['pad_x']},{avatar_meta['pad_y']}) bg={avatar_meta['bg_rgb']}"
            )
        else:
            avatar_resized = np.array(
                Image.fromarray(avatar_rgb).convert("RGB").resize((width, height), Image.LANCZOS),
                dtype=np.uint8,
            )

        ref_perc: PerceptionBundle = self.perception.analyze_person(avatar_resized)
        landmarks = landmarks_from_keypoints(ref_perc.keypoints, width, height, px_per_cm)

        # Derive keyed fit deltas identically to Track 1 so IP-5 targets are 1:1 comparable
        effective_fit_deltas = list(fit_deltas) if fit_deltas else []
        if not effective_fit_deltas and raw_layers:
            ref_fg_ys = (
                np.where(ref_perc.foreground_matte > 0.5)[0]
                if ref_perc.foreground_matte is not None and np.any(ref_perc.foreground_matte > 0.5)
                else np.array([], dtype=np.int64)
            )
            c_top = float(ref_fg_ys.min()) if len(ref_fg_ys) > 0 else None
            c_h = float(ref_fg_ys.max() - ref_fg_ys.min()) if len(ref_fg_ys) > 10 else float(ref_perc.body_height_px)
            if avatar_meta is not None:
                src_kps = _unpad_keypoints_to_source(ref_perc.keypoints, avatar_meta)
                av_s = max(float(avatar_meta["scale"]), 1e-6)
                effective_fit_deltas = derive_keyed_fit_deltas(
                    raw_layers,
                    src_kps,
                    int(avatar_meta["src_w"]),
                    int(avatar_meta["src_h"]),
                    float(px_per_cm) / av_s,
                    None,
                    body_top_y=((c_top - float(avatar_meta["pad_y"])) / av_s if c_top is not None else None),
                    body_height_px=(c_h / av_s if c_h > 10.0 else None),
                )
            else:
                effective_fit_deltas = derive_keyed_fit_deltas(
                    raw_layers,
                    ref_perc.keypoints,
                    width,
                    height,
                    px_per_cm,
                    ref_perc.silhouette_widths_px,
                    body_top_y=c_top,
                    body_height_px=c_h,
                )

        debug_frames: Dict[str, np.ndarray] = {"debug_avatar.png": avatar_resized}
        for gid, rgb in garment_images_by_id.items():
            debug_frames[f"debug_input_{gid}.png"] = rgb

        plan: CompiledOutfitPlan = compile_outfit_plan("track2_outfit", raw_layers, raw_styling)
        current_rgb = avatar_resized.copy()
        pass_telemetry: List[Dict[str, Any]] = []
        any_retried = False
        last_qa: Optional[InterPassQAReport] = None
        total_passes = len(plan.passes)

        def _score_attempt(ip1_r, ip4_r: IP4Result, ip5_r: IP5Result) -> float:
            ip5_fails = sum(1 for ok in (ip5_r.hem_ok, ip5_r.sleeve_ok, ip5_r.width_ok, ip5_r.pant_hem_ok) if not ok)
            ip5_excess = (
                ip5_r.hem_err_px
                + ip5_r.sleeve_err_px
                + ip5_r.pant_hem_err_px
                + max(0.0, ip5_r.chest_w_px - ip5_r.max_chest_w_px)
                + max(0.0, ip5_r.waist_w_px - ip5_r.max_waist_w_px)
            )
            return (
                (0.0 if ip4_r.passed else 100.0)
                + ip4_r.max_drift_pct
                + ip1_r.keypoint_drift_pct
                + ip5_fails * 25.0
                + ip5_excess * 0.20
            )

        raw_layers_by_id: Dict[str, Dict[str, Any]] = {}
        for idx, rl in enumerate(raw_layers or []):
            if isinstance(rl, dict):
                gid = str(rl.get("garment_id") or f"g_{idx}")
                raw_layers_by_id[gid] = rl

        for cpass in plan.passes:
            g_cutout_rgb = garment_images_by_id.get(cpass.garment_id)
            if g_cutout_rgb is None:
                continue

            layer_dict = raw_layers_by_id.get(cpass.garment_id)
            photo_type = resolve_layer_garment_photo_type(layer_dict)
            g_rgb = g_cutout_rgb
            g_img_kind = "cutout"
            if photo_type == "model":
                src_rgb = (garment_source_images_by_id or {}).get(cpass.garment_id)
                if src_rgb is None:
                    src_uri = resolve_layer_source_image_uri(layer_dict)
                    if src_uri and os.path.exists(src_uri):
                        try:
                            src_rgb = np.array(Image.open(src_uri).convert("RGB"), dtype=np.uint8)
                        except Exception:
                            src_rgb = None
                if src_rgb is not None:
                    g_rgb = src_rgb
                    g_img_kind = "original"
                    debug_frames[f"debug_input_source_{cpass.garment_id}.png"] = src_rgb
                else:
                    g_img_kind = "cutout_fallback"

            pass_ok = False
            best_attempt: Optional[tuple] = None  # (score, locked_rgb, cand_rgb, qa)

            for attempt in (1, 2):
                feather = cpass.feather_px if attempt == 1 else max(4, cpass.feather_px + 4)
                pass_mask: GeneratedPassMask = build_mask_for_pass(
                    cpass, landmarks, feather_override_px=feather
                )
                cand_rgb = self.adapter.infer_single_pass(
                    current_rgb,
                    g_rgb,
                    pass_mask.edit_mask,
                    cpass.slot,
                    seed=seed + cpass.pass_index * 10 + (attempt - 1) * 101,
                    apply_box_mask=(self.backend != "fashn15"),
                    garment_photo_type=photo_type,
                    garment_image_kind=g_img_kind,
                )
                cand_perc = self.perception.analyze_person(cand_rgb)

                # TASK 1 (v33/v34): mandatory 45px dilated avatar-foreground garment mask clamp
                clamped_garm, dropped_offbody_px = _clamp_garment_mask_to_avatar(
                    cand_perc.garment_mask, ref_perc.foreground_matte, radius_px=45
                )
                print(
                    f"[track2] TASK 1 GARMENT_MASK_CLAMP (pass {cpass.pass_index} attempt {attempt}, r=45px): "
                    f"dropped_offbody_px={dropped_offbody_px}"
                )

                # For single-pass FASHN v1.5, lock using clamped parsed garment mask + neck-aware identity lock;
                # for box-masked backends (catvton/fitdit), preserve edit_mask union within 45px avatar fg.
                if self.backend == "fashn15":
                    lock_garm = clamped_garm
                else:
                    clamped_edit, _ = _clamp_garment_mask_to_avatar(
                        pass_mask.edit_mask, ref_perc.foreground_matte, radius_px=45
                    )
                    lock_garm = np.maximum(clamped_garm, clamped_edit)

                locked = apply_pixel_lock(
                    original_rgb=avatar_resized,
                    rendered_rgb=cand_rgb,
                    original_identity_mask=ref_perc.identity_lock_mask,
                    rendered_garment_mask=lock_garm,
                    feather_px=8,
                    neck_band_mask=ref_perc.neck_mask,
                )
                lck_perc = self.perception.analyze_person(locked.composited)
                lck_garm_clamped, _ = _clamp_garment_mask_to_avatar(
                    lck_perc.garment_mask, ref_perc.foreground_matte, radius_px=45
                )

                raw_arc = cosine_similarity(ref_perc.face_embedding, cand_perc.face_embedding)
                ip1 = evaluate_ip1_identity_anatomy(
                    ref_perc.face_embedding,
                    lck_perc.face_embedding,
                    ref_perc.keypoints,
                    cand_perc.keypoints,
                    ref_perc.body_height_px,
                )
                ip2 = evaluate_ip2_occlusion_preservation(
                    current_rgb,
                    locked.composited,
                    locked.lock_alpha > 0.9,
                )
                garm_eval_mask = (
                    (pass_mask.edit_mask > 0.5).astype(np.float32)
                    if self.synthetic_mode
                    else lck_garm_clamped
                )
                seam = (locked.lock_alpha > 0.08) & (locked.lock_alpha < 0.92)
                ip3 = evaluate_ip3_boundary_coherence(
                    locked.composited,
                    garm_eval_mask,
                    pass_mask.target_bounds,
                    seam,
                    ref_perc.body_height_px,
                )
                ip4 = evaluate_ip4_vertical_proportions(ref_perc, lck_perc, height)
                ip5 = evaluate_ip5_garment_fit(
                    ref_perc,
                    lck_perc,
                    height,
                    fit_deltas=effective_fit_deltas,
                    clamped_garment_mask=lck_garm_clamped,
                )
                print(
                    f"[track2] IP-4 VERTICAL QA (pass {cpass.pass_index} attempt {attempt}): "
                    f"head_ratio={ip4.cand.head_height_ratio_pct:.2f}%(ref={ip4.ref.head_height_ratio_pct:.2f}%,drift={ip4.head_drift_pct:.2f}%) "
                    f"neck_visible={ip4.cand.neck_visible_px:.1f}px(ref={ip4.ref.neck_visible_px:.1f}px,drift={ip4.neck_drift_pct:.2f}%) "
                    f"shoulder_line={ip4.cand.shoulder_line_pct:.2f}%(ref={ip4.ref.shoulder_line_pct:.2f}%,drift={ip4.shoulder_drift_pct:.2f}%) "
                    f"hip_split={ip4.cand.leg_vs_torso_split_pct:.2f}%(ref={ip4.ref.leg_vs_torso_split_pct:.2f}%,drift={ip4.hip_split_drift_pct:.2f}%) "
                    f"max_drift={ip4.max_drift_pct:.2f}% passed={ip4.passed} | "
                    f"locked_arcface={ip1.arcface_cosine:.4f} raw_arcface={raw_arc:.4f} kp_drift={ip1.keypoint_drift_pct:.3f}%"
                )
                print(
                    f"[track2] IP-5 GARMENT FIT QA (pass {cpass.pass_index} attempt {attempt}): "
                    f"jacket_hem_y={ip5.jacket_hem_y:.1f}(target={ip5.target_hem_y:.1f},err={ip5.hem_err_px:.1f}px,ok={ip5.hem_ok}) "
                    f"sleeve_end_y={ip5.sleeve_end_y:.1f}(wrist={ip5.wrist_y:.1f},err={ip5.sleeve_err_px:.1f}px,ok={ip5.sleeve_ok}) "
                    f"chest_w={ip5.chest_w_px:.1f}/{ip5.max_chest_w_px:.1f}px "
                    f"waist_w={ip5.waist_w_px:.1f}/{ip5.max_waist_w_px:.1f}px(ok={ip5.width_ok}) "
                    f"pant_hem_y={ip5.pant_hem_y:.1f}(ankle={ip5.ankle_y:.1f},err={ip5.pant_hem_err_px:.1f}px,ok={ip5.pant_hem_ok}) "
                    f"passed={ip5.passed}"
                )

                qa = evaluate_inter_pass_gates(
                    ip1=ip1,
                    ip2=ip2,
                    ip3=ip3,
                    ip4=ip4,
                    ip5=ip5,
                    ip1_arcface_raw=raw_arc,
                    attempt=attempt,
                )
                sc = _score_attempt(ip1, ip4, ip5)
                if best_attempt is None or sc <= best_attempt[0]:
                    best_attempt = (sc, locked.composited, cand_rgb, qa)

                telem = {
                    "pass_index": cpass.pass_index,
                    "total_passes": total_passes,
                    "garment_id": cpass.garment_id,
                    "slot": cpass.slot,
                    "garment_photo_type": photo_type,
                    "garment_image_kind": g_img_kind,
                    "mask_strategy": cpass.mask_strategy,
                    "attempt": attempt,
                    "score": round(sc, 2),
                    "qa": qa.to_metrics_dict(retried=(attempt > 1), pass_count=cpass.pass_index),
                }
                pass_telemetry.append(telem)
                if progress_cb is not None:
                    progress_cb(f"pass_{cpass.pass_index}_of_{total_passes}", telem["qa"])

                if qa.recommended_action == "advance" or (ip4.passed and ip5.passed):
                    current_rgb = locked.composited
                    debug_frames["debug_track2_raw.png"] = cand_rgb
                    last_qa = qa
                    pass_ok = True
                    break
                if attempt == 1:
                    any_retried = True
                    debug_frames["debug_attempt1_raw.png"] = cand_rgb
                    debug_frames["debug_attempt1_locked.png"] = locked.composited
                    continue
                break

            if not pass_ok:
                if best_attempt is not None and not allow_track1_escalation:
                    _, best_locked, best_raw, best_qa = best_attempt
                    current_rgb = best_locked
                    debug_frames["debug_track2_raw.png"] = best_raw
                    last_qa = best_qa
                    continue

                # Legacy Track 2 DAG escalation to Track 1 (when allow_track1_escalation=True)
                t1 = self.track1_fallback.render_outfit(
                    avatar_rgb=avatar_resized,
                    garment_images_by_id=garment_images_by_id,
                    raw_layers=raw_layers,
                    raw_styling=raw_styling,
                    px_per_cm=px_per_cm,
                    fit_deltas=effective_fit_deltas,
                    seed=seed + 100,
                    width=width,
                    height=height,
                )
                esc_qa = dict(t1.inter_pass_qa)
                esc_qa["retried"] = True
                esc_qa["escalated_to_track1"] = True
                esc_qa.setdefault("warnings", []).append(
                    f"Track 2 pass {cpass.pass_index} ({cpass.slot}) failed QA after retry; escalated to track1_qwen."
                )
                return Track2DAGResult(
                    render_rgb=t1.render_rgb,
                    engine_used="track1_qwen",
                    backend=self.backend,
                    compiled_plan=plan.to_summary_dict(),
                    pass_telemetry=pass_telemetry,
                    inter_pass_qa=esc_qa,
                    retried=True,
                    escalated_to_track1=True,
                    latency_sec=round(time.time() - t0, 2),
                    debug_frames=debug_frames if upload_debug_images else {},
                )

        final_qa = (
            last_qa.to_metrics_dict(
                retried=any_retried,
                escalated_to_track1=False,
                pass_count=total_passes,
            )
            if last_qa is not None
            else {"passed": True, "pass_count": 0}
        )
        return Track2DAGResult(
            render_rgb=current_rgb,
            engine_used=f"track2_vton_{self.backend}",
            backend=self.backend,
            compiled_plan=plan.to_summary_dict(),
            pass_telemetry=pass_telemetry,
            inter_pass_qa=final_qa,
            retried=any_retried,
            escalated_to_track1=False,
            latency_sec=round(time.time() - t0, 2),
            debug_frames=debug_frames if upload_debug_images else {},
        )
