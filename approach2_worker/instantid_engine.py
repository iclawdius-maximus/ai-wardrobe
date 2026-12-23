"""instantid_engine.py — SDXL + InstantID identity-conditioned reconstruction.

Implements directives/2026-12-23-rebuild-directive.md (sections 4-8, 12-13):
  - Base generative model: stabilityai/stable-diffusion-xl-base-1.0
  - IdentityNet ControlNet: InstantX/InstantID (subfolder="ControlNetModel")
  - Identity IP-Adapter: InstantX/InstantID (file="ip-adapter.bin")
  - Face encoder: insightface FaceAnalysis (antelopev2 / glintr100, CPUExecutionProvider)
  - Facial landmark guidance: draw_kps mapped to the full-body source composition

Interface-compatible with the other polish backends:
  polish_subject_light(
      front_rgb, *, seed=42, extra_refs=None, ref_roles="", prompt_override=None,
      polish_strength=None, polish_ip_scale=None, polish_cn_scale=None,
      polish_steps=None, polish_guidance=None, polish_ablation=None,
  ) -> Optional[np.ndarray]

Research-license note: InstantID adapter checkpoints (InstantX/InstantID) and
InsightFace antelopev2 (plus buffalo_l QA) weights are restricted to research use.
Commercial deployment requires licensing or replacing restricted components
(directive section 2).
"""
from __future__ import annotations

import os
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

RESEARCH_LICENSE_NOTE = (
    "InstantID adapter weights (InstantX/InstantID) and InsightFace antelopev2 "
    "(plus buffalo_l QA) face-recognition weights are restricted to research use. "
    "Commercial deployment requires a commercial license or replacing restricted components."
)

MODEL_IDS_INSTANTID: Dict[str, str] = {
    "sdxl_base": "stabilityai/stable-diffusion-xl-base-1.0",
    "instantid_adapter": "InstantX/InstantID",
    # v92 (bug #11): ControlNetModel is a SUBFOLDER of InstantX/InstantID,
    # NOT a repo id — HF /api/models/InstantX/InstantID/ControlNetModel 404s.
    "instantid_controlnet_subfolder": "ControlNetModel",
    "instantid_ip_adapter_file": "ip-adapter.bin",
    # v99 (bug #16): InstantID ip-adapter.bin Resampler(512) was trained on
    # antelopev2/glintr100 embeddings (prefetched flat by runpod/bootstrap.sh).
    "face_analysis": "antelopev2",
}

# Directive section 5 starting configuration (overridable via job payload keys)
DEFAULT_PARAMS: Dict[str, Any] = {
    "ip_adapter_scale": 0.8,
    "controlnet_conditioning_scale": 0.8,
    "strength": 0.85,
    "num_inference_steps": 30,
    "guidance_scale": 5.0,
}

VALID_ABLATIONS = ("none", "no_identity")

# Directive section 12 reconstruction prompt (used when prompt_override is unset)
PROMPT_INSTANTID_DIRECTIVE = (
    "Create a completely reconstructed, photorealistic, high-end editorial photograph "
    "of the person represented by the supplied reference image and identity embedding. "
    "Regenerate the scene with professional photographic lighting, natural skin detail, "
    "accurate material textures, a refined industrial environment, and physically consistent shadows. "
    "Preserve the person's recognizable facial identity using the supplied identity conditioning. "
    "Maintain the original body proportions, face geometry, pose, and clothing. "
    "The subject should look like the same person professionally photographed in a carefully "
    "staged version of the original setting. "
    "Do not preserve poor original lighting or distracting environmental clutter merely to "
    "maintain pixel similarity. Do not transform the subject into a different person or an "
    "idealized generic model. Regenerate photographic details naturally while preserving "
    "identity and structural coherence. Produce a realistic professional photograph, not a "
    "filtered original, pasted cutout, illustration, or CGI rendering."
)

NEGATIVE_PROMPT_INSTANTID = (
    "Different person, identity drift, distorted face, exaggerated muscles, anatomical distortion, "
    "enlarged torso, unnatural waist, plastic skin, CGI, oversharpening, artificial face, "
    "inconsistent lighting, compositing artifacts, duplicated limbs, malformed hands, "
    "unnatural proportions, fake background."
)


def _compute_aspect_preserving_canvas(
    width: int,
    height: int,
    *,
    min_side: int = 1024,
    max_side: int = 1344,
    base_pixel_number: int = 64,
) -> Tuple[int, int]:
    """Compute an SDXL-friendly aspect-preserving (out_w, out_h) rounded to `base_pixel_number`.

    Mirrors official InstantID `resize_img` semantics without padding or aspect stretching.
    """
    w = max(int(width), 1)
    h = max(int(height), 1)
    ratio = float(min_side) / float(min(w, h))
    rw = w * ratio
    rh = h * ratio
    if max(rw, rh) > max_side:
        cap = float(max_side) / float(max(rw, rh))
        rw *= cap
        rh *= cap
    out_w = max(512, int(round(rw / base_pixel_number)) * base_pixel_number)
    out_h = max(512, int(round(rh / base_pixel_number)) * base_pixel_number)
    return out_w, out_h


def _select_largest_face(faces: List[Any]) -> Any:
    """Return the face with the largest bounding-box area (matches official infer_img2img.py)."""
    return max(
        faces,
        key=lambda f: float(f.bbox[2] - f.bbox[0]) * float(f.bbox[3] - f.bbox[1]),
    )


def _l2_normalize(vec: np.ndarray) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(arr))
    if norm <= 1e-12:
        raise RuntimeError("identity embedding has near-zero norm")
    return (arr / norm).astype(np.float32)


class InstantIDEngine:
    """Identity-conditioned SDXL img2img reconstruction backend."""

    group_name = "instantid_sdxl"

    def __init__(self, vram_manager: Any = None, synthetic_mode: bool = False):
        self.vram = vram_manager
        self.synthetic_mode = synthetic_mode
        self._pipe: Any = None
        self._face_app: Any = None
        self._draw_kps: Any = None
        self._current_embed: Optional[np.ndarray] = None
        self._current_kps: Any = None
        self._last_alignment_meta: Dict[str, Any] = {}
        self.last_run_meta: Dict[str, Any] = {}
        self.last_lora_note = "instantid"

    # -- loading (lazy, VRAM-managed like the other engines) ----------------
    def _load_pipeline(self) -> Any:
        import pathlib as _pl
        import sys as _sys
        import torch  # type: ignore
        from diffusers.models import ControlNetModel  # type: ignore
        from huggingface_hub import hf_hub_download  # type: ignore
        from insightface.app import FaceAnalysis  # type: ignore

        inst_dir = os.path.join(os.path.dirname(__file__), "instantid")
        # v84: sys.path PRECEDENCE fix. The worker cwd (/app) may contain a
        # stale baked-in copy of the instantid pipeline (docker image layer);
        # insert bundle path first and scrub any shadowing entry.
        inst_real = str(_pl.Path(inst_dir).resolve())
        _sys.path = [
            _p
            for _p in _sys.path
            if not (_p.endswith("/instantid") and _pl.Path(_p).resolve() != _pl.Path(inst_real))
        ]
        if inst_real in _sys.path:
            _sys.path.remove(inst_real)
        _sys.path.insert(0, inst_dir)
        print(f"[instantid] pipeline import path pinned: {inst_dir}", flush=True)

        # OFFICIAL InstantID img2img pipeline class (vendored + reconciled with infer_img2img.py)
        from pipeline_stable_diffusion_xl_instantid_img2img import (  # type: ignore
            StableDiffusionXLInstantIDImg2ImgPipeline,
            draw_kps,
        )

        base = MODEL_IDS_INSTANTID["sdxl_base"]
        controlnet = ControlNetModel.from_pretrained(
            MODEL_IDS_INSTANTID["instantid_adapter"],
            subfolder=MODEL_IDS_INSTANTID["instantid_controlnet_subfolder"],
            torch_dtype=torch.float16,
        )
        pipe = StableDiffusionXLInstantIDImg2ImgPipeline.from_pretrained(
            base,
            controlnet=controlnet,
            torch_dtype=torch.float16,
        )
        # Reconciled with official infer_img2img.py order: move pipeline to CUDA
        # before loading InstantID IP-Adapter so image_proj_model + IPAttnProcessors
        # initialize directly on CUDA float16.
        pipe.cuda(dtype=torch.float16)

        ip_bin = hf_hub_download(
            MODEL_IDS_INSTANTID["instantid_adapter"],
            MODEL_IDS_INSTANTID["instantid_ip_adapter_file"],
        )
        pipe.load_ip_adapter_instantid(ip_bin)
        pipe.set_ip_adapter_scale(DEFAULT_PARAMS["ip_adapter_scale"])
        # v96 (bug #14): the vendored InstantID img2img pipeline does not expose
        # enable_vae_slicing on this diffusers version (pod log 2026-12-23
        # 22:06 UTC) — call it only if the method exists.
        if hasattr(pipe, "enable_vae_slicing"):
            pipe.enable_vae_slicing()

        # v93 (bug #12) + v99 (bug #16): explicit CPUExecutionProvider and the
        # official antelopev2 pack (glintr100.onnx + scrfd_10g_bnkps.onnx)
        # prefetched flat into /root/.insightface/models/antelopev2/ by bootstrap.sh.
        face_pack = MODEL_IDS_INSTANTID["face_analysis"]
        try:
            app = FaceAnalysis(
                name=face_pack,
                providers=["CPUExecutionProvider"],
            )
            app.prepare(ctx_id=0, det_size=(640, 640))
            loaded_models = getattr(app, "models", None) or {}
            missing_models = [k for k in ("detection", "recognition") if k not in loaded_models]
            if missing_models:
                raise RuntimeError(
                    f"FaceAnalysis({face_pack!r}) missing required models {missing_models}; "
                    f"loaded={sorted(loaded_models.keys())}"
                )
            self._face_app = app
            # v98/v99 defensive self-test: execute detector on a tiny synthetic frame
            # so any broken ONNX/pack layout fails loudly with full detail.
            self._face_app.get(np.zeros((640, 640, 3), np.uint8))
        except Exception as exc:
            self._face_app = None
            exc_type = type(exc).__name__
            exc_msg = str(exc) or "(empty message)"
            raise RuntimeError(
                f"InstantID face-app init/self-test failed for pack={face_pack!r}: "
                f"{exc_type}: {exc_msg}"
            ) from exc
        print(
            "[instantid] face-app self-test OK: antelopev2 loaded"
            if face_pack == "antelopev2"
            else f"[instantid] face-app self-test OK: {face_pack} loaded",
            flush=True,
        )
        self._draw_kps = draw_kps
        return pipe

    def _acquire(self) -> Any:
        if self._pipe is not None:
            return self._pipe
        if self.vram is not None:
            pipe = self.vram.acquire(self.group_name, self._load_pipeline)
        else:
            pipe = self._load_pipeline()
        self._pipe = pipe
        return pipe

    # -- identity embedding extraction (Directive section 4) ----------------
    def _extract_single_face_embedding(
        self,
        rgb: np.ndarray,
        *,
        min_encode_side: int = 512,
        target_upscale_side: int = 640,
        pad_x: float = 0.6,
        pad_y: float = 0.8,
    ) -> Tuple[np.ndarray, Any, Dict[str, Any]]:
        """Detect face, expand context crop, upscale only if < min_encode_side,
        align via FaceAnalysis, and return (normed_embed, full_face_obj, meta)."""
        import cv2  # type: ignore

        bgr = np.ascontiguousarray(rgb[:, :, ::-1])
        faces = self._face_app.get(bgr)
        if not faces:
            raise RuntimeError("face detection failed — identity conditioning unavailable")

        f_full = _select_largest_face(faces)
        h, w = rgb.shape[:2]
        bx1, by1, bx2, by2 = [float(v) for v in f_full.bbox]
        fw, fh = max(bx2 - bx1, 8.0), max(by2 - by1, 8.0)

        # Expanded context crop preserving natural aspect ratio around the face
        x0 = int(max(0, round(bx1 - fw * pad_x)))
        y0 = int(max(0, round(by1 - fh * pad_y)))
        x1 = int(min(w, round(bx2 + fw * pad_x)))
        y1 = int(min(h, round(by2 + fh * pad_y)))
        crop = rgb[y0:y1, x0:x1]
        ch, cw = crop.shape[:2]
        if ch < 8 or cw < 8:
            raise RuntimeError(f"face context crop degenerate: {cw}x{ch}")

        # Upscale ONLY when necessary for model input compatibility (>=512 min side)
        if min(ch, cw) < min_encode_side:
            scale = float(max(min_encode_side, target_upscale_side)) / float(min(ch, cw))
            up_w = max(min_encode_side, int(round(cw * scale)))
            up_h = max(min_encode_side, int(round(ch * scale)))
            encode_rgb = cv2.resize(crop, (up_w, up_h), interpolation=cv2.INTER_LANCZOS4)
        else:
            scale = 1.0
            encode_rgb = crop

        # Re-detect & align on the context-expanded crop for high-resolution embedding
        faces_crop = self._face_app.get(np.ascontiguousarray(encode_rgb[:, :, ::-1]))
        if faces_crop:
            f_enc = _select_largest_face(faces_crop)
            embed_source = "context_crop_aligned"
        else:
            # Keep full-frame aligned face embedding if tight crop re-detect drops face
            f_enc = f_full
            embed_source = "full_frame_fallback_after_crop_miss"

        raw_vec = getattr(f_enc, "embedding", None)
        raw_norm = float(np.linalg.norm(raw_vec)) if raw_vec is not None else None
        normed = _l2_normalize(f_enc.normed_embedding)

        meta: Dict[str, Any] = {
            "det_score": round(float(f_full.det_score), 4),
            "crop_det_score": round(float(f_enc.det_score), 4),
            "bbox_full": [round(bx1, 1), round(by1, 1), round(bx2, 1), round(by2, 1)],
            "face_size_px": [round(fw, 1), round(fh, 1)],
            "crop_box": [x0, y0, x1, y1],
            "crop_size": [cw, ch],
            "upscale_factor": round(float(scale), 3),
            "encoder_input_size": [int(encode_rgb.shape[1]), int(encode_rgb.shape[0])],
            "kps_full": [[round(float(p[0]), 1), round(float(p[1]), 1)] for p in f_full.kps],
            "embedding_dim": int(normed.shape[0]),
            "embedding_norm": round(float(np.linalg.norm(normed)), 4),
            "raw_embedding_norm": round(raw_norm, 4) if raw_norm is not None else None,
            "embed_source": embed_source,
        }
        return normed, f_full, meta

    def extract_identity_embedding(
        self,
        rgb: np.ndarray,
        *,
        extra_refs: Optional[List[np.ndarray]] = None,
    ) -> Tuple[np.ndarray, Any, Dict[str, Any]]:
        """Extract normalized identity embedding + full-composition landmarks + alignment metadata.

        Implements Directive section 4:
          - Detects primary face on the full source image (verifies detection before generation)
          - Draws IdentityNet facial landmarks mapped to the FULL source composition
          - Encodes identity from a context-expanded, aspect-preserving crop (>=512 min side)
          - Incorporates any additional portraits in `extra_refs` via L2-renormalized averaging
          - Stores both the normalized embedding and alignment metadata for inference
        """
        from PIL import Image  # type: ignore

        self._acquire()
        primary_embed, f_full, align_meta = self._extract_single_face_embedding(rgb)

        raw_norm = align_meta.get("raw_embedding_norm")
        if raw_norm is not None:
            print(
                f"[instantid] raw_embedding_norm={raw_norm:.4f} "
                f"(conditioning uses unit-normalized f.normed_embedding, "
                f"norm={align_meta['embedding_norm']:.4f}, "
                f"pack={MODEL_IDS_INSTANTID['face_analysis']})",
                flush=True,
            )
            if raw_norm > 4.0:
                print(
                    f"[instantid] WARNING encoder raw output norm={raw_norm:.4f} > 4.0 "
                    "(encoder output is off-distribution vs unit scale; healthy ArcFace "
                    "raw norms are ~10-30 for standard inputs — conditioning path keeps "
                    "using unit-normalized f.normed_embedding)",
                    flush=True,
                )

        embeds: List[np.ndarray] = [primary_embed]
        extra_used = 0
        if extra_refs:
            for ref in extra_refs:
                if ref is None or not isinstance(ref, np.ndarray) or ref.ndim != 3:
                    continue
                try:
                    ref_emb, _, _ = self._extract_single_face_embedding(ref[:, :, :3])
                    embeds.append(ref_emb)
                    extra_used += 1
                except Exception as exc:
                    print(f"[instantid] WARN extra_ref face encode skipped: {exc}", flush=True)

        if len(embeds) > 1:
            combined_embed = _l2_normalize(np.mean(np.stack(embeds, axis=0), axis=0))
        else:
            combined_embed = primary_embed

        # Landmarks MUST be mapped to the full-body source composition (not the tight face crop)
        src_pil = Image.fromarray(rgb[:, :, :3])
        full_kps_img = self._draw_kps(src_pil, f_full.kps)

        align_meta["extra_refs_used"] = extra_used
        align_meta["embedding_norm"] = round(float(np.linalg.norm(combined_embed)), 4)

        self._current_embed = combined_embed
        self._current_kps = full_kps_img
        self._last_alignment_meta = dict(align_meta)
        return combined_embed, full_kps_img, align_meta

    # -- structural-conditioning hook (Directive section 7) -----------------
    def prepare_structural_conditioning(
        self,
        front_rgb: np.ndarray,
        *,
        mode: str = "none",
        pose_map: Optional[np.ndarray] = None,
        depth_map: Optional[np.ndarray] = None,
    ) -> Optional[Dict[str, Any]]:
        """Hook for SDXL MultiControlNet body-structure guidance (Directive section 7).

        No unverified secondary ControlNet weights are downloaded here.
        Supported modes:
          - "none": IdentityNet facial landmarks only (Experiment B).
          - "pose" / "depth": Reserved for Experiment C once a verified SDXL
            OpenPose/Depth ControlNet checkpoint is pinned and wrapped alongside
            IdentityNet in `MultiControlNetModel([identitynet, struct_cn])`.
        """
        norm_mode = (mode or "none").strip().lower()
        if norm_mode == "none":
            return None
        if norm_mode in ("pose", "depth"):
            raise NotImplementedError(
                f"Structural conditioning mode={norm_mode!r} requires a verified SDXL "
                "ControlNet checkpoint wrapped in MultiControlNetModel alongside IdentityNet "
                "(Experiment C); no unverified checkpoint downloads are permitted in this build."
            )
        raise ValueError(f"Unsupported structural conditioning mode: {mode!r}")

    # -- optional two-stage local facial refinement (Directive section 8) ---
    def refine_face_local(
        self,
        generated_rgb: np.ndarray,
        source_rgb: np.ndarray,
        *,
        identity_embedding: Optional[np.ndarray] = None,
        seed: int = 42,
        strength: float = 0.45,
        ip_adapter_scale: float = 0.85,
        controlnet_conditioning_scale: float = 0.8,
    ) -> np.ndarray:
        """Deferred Pass-2 local facial refinement (Directive section 8).

        The vendored `StableDiffusionXLInstantIDImg2ImgPipeline` does NOT expose a
        mask/inpainting API; per directive section 8 we do NOT invent unsupported
        diffusers parameters and do NOT silently paste raw source pixels onto the
        generated scene. Implement via a separately validated SDXL InstantID
        inpainting pipeline when Pass-1 identity metrics show face drift.
        """
        raise NotImplementedError(
            "Two-stage local facial refinement (Directive section 8) is deferred: "
            "StableDiffusionXLInstantIDImg2ImgPipeline does not support masked inpainting. "
            "Wire a separately verified SDXL Inpaint + InstantID pipeline before enabling Pass 2."
        )

    # -- the polish interface ----------------------------------------------
    def polish_subject_light(
        self,
        front_rgb: np.ndarray,
        *,
        seed: int = 42,
        extra_refs: Optional[List[np.ndarray]] = None,
        ref_roles: str = "",
        prompt_override: Optional[str] = None,
        polish_strength: Optional[float] = None,
        polish_ip_scale: Optional[float] = None,
        polish_cn_scale: Optional[float] = None,
        polish_steps: Optional[int] = None,
        polish_guidance: Optional[float] = None,
        polish_ablation: Optional[str] = None,
        structural_cond: Optional[Dict[str, Any]] = None,
    ) -> Optional[np.ndarray]:
        """Run full-image SDXL+InstantID img2img reconstruction.

        Fails loud (raises RuntimeError/ValueError) on detection, parameter, or
        inference failure; never silently falls back to non-generative output.
        """
        if self.synthetic_mode:
            return None

        import cv2  # type: ignore
        import torch  # type: ignore
        from PIL import Image  # type: ignore

        ablation = str(polish_ablation or "none").strip().lower()
        if ablation not in VALID_ABLATIONS:
            raise ValueError(
                f"Invalid polish_ablation={polish_ablation!r}; expected one of {VALID_ABLATIONS}"
            )

        strength = float(polish_strength) if polish_strength is not None else float(DEFAULT_PARAMS["strength"])
        ip_scale = float(polish_ip_scale) if polish_ip_scale is not None else float(DEFAULT_PARAMS["ip_adapter_scale"])
        cn_scale = float(polish_cn_scale) if polish_cn_scale is not None else float(DEFAULT_PARAMS["controlnet_conditioning_scale"])
        steps = int(polish_steps) if polish_steps is not None else int(DEFAULT_PARAMS["num_inference_steps"])
        guidance = float(polish_guidance) if polish_guidance is not None else float(DEFAULT_PARAMS["guidance_scale"])

        # Directive section 13 Experiment A ablation: disable identity conditioning
        if ablation == "no_identity":
            ip_scale = 0.0
            cn_scale = 0.0

        t0 = time.monotonic()
        pipe = self._acquire()

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        rgb = front_rgb[:, :, :3]
        ih, iw = rgb.shape[:2]
        out_w, out_h = _compute_aspect_preserving_canvas(iw, ih)

        # Directive section 4: verify face detection & extract identity embedding
        # BEFORE generation (fails loud if no face is detected).
        embed, full_kps_img, align_meta = self.extract_identity_embedding(
            rgb, extra_refs=extra_refs
        )

        # Directive section 7 hook (no-op when structural_cond is None / mode="none")
        struct_mode = (structural_cond or {}).get("mode", "none") if isinstance(structural_cond, dict) else "none"
        self.prepare_structural_conditioning(rgb, mode=str(struct_mode))

        prompt = str(prompt_override) if prompt_override else PROMPT_INSTANTID_DIRECTIVE
        if ref_roles:
            prompt = ref_roles + " " + prompt

        src_rs = Image.fromarray(cv2.resize(rgb, (out_w, out_h), interpolation=cv2.INTER_LANCZOS4))
        kps_rs = full_kps_img.resize((out_w, out_h), Image.LANCZOS)

        print(
            f"[instantid] run ablation={ablation} det_score={align_meta['det_score']:.3f} "
            f"embed_dim={align_meta['embedding_dim']} embed_norm={align_meta['embedding_norm']:.3f} "
            f"input={iw}x{ih} canvas={out_w}x{out_h} "
            f"strength={strength} ip_scale={ip_scale} cn_scale={cn_scale} "
            f"steps={steps} guidance={guidance} seed={seed}",
            flush=True,
        )

        # Apply IP-Adapter scale both directly and via pipe(...) kwarg
        pipe.set_ip_adapter_scale(ip_scale)

        gen = torch.Generator(device="cuda").manual_seed(int(seed))
        result = pipe(
            prompt=prompt,
            negative_prompt=NEGATIVE_PROMPT_INSTANTID,
            image=src_rs,
            control_image=kps_rs,
            image_embeds=embed,
            ip_adapter_scale=ip_scale,
            controlnet_conditioning_scale=cn_scale,
            strength=strength,
            num_inference_steps=steps,
            guidance_scale=guidance,
            width=out_w,
            height=out_h,
            generator=gen,
        )

        out = np.array(result.images[0].convert("RGB"), dtype=np.uint8)
        back = (
            cv2.resize(out, (iw, ih), interpolation=cv2.INTER_AREA)
            if (out.shape[1], out.shape[0]) != (iw, ih)
            else out
        )

        elapsed_sec = round(time.monotonic() - t0, 2)
        peak_vram_mb = (
            round(float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0), 1)
            if torch.cuda.is_available()
            else None
        )
        self.last_run_meta = {
            "models": dict(MODEL_IDS_INSTANTID),
            "ablation": ablation,
            "seed": int(seed),
            "input_resolution": [int(iw), int(ih)],
            "input_aspect": round(float(iw) / max(float(ih), 1.0), 4),
            "canvas_resolution": [int(out_w), int(out_h)],
            "canvas_aspect": round(float(out_w) / max(float(out_h), 1.0), 4),
            "params": {
                "strength": strength,
                "ip_adapter_scale": ip_scale,
                "controlnet_conditioning_scale": cn_scale,
                "num_inference_steps": steps,
                "guidance_scale": guidance,
            },
            "alignment": align_meta,
            "structural_conditioning": str(struct_mode),
            "runtime_sec": elapsed_sec,
            "peak_vram_mb": peak_vram_mb,
            "licensing_note": RESEARCH_LICENSE_NOTE,
        }
        print(
            f"[instantid] done ablation={ablation} runtime={elapsed_sec}s peak_vram_mb={peak_vram_mb}",
            flush=True,
        )
        return back
