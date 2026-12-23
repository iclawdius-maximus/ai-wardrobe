"""instantid_engine.py — SDXL + InstantID identity-conditioned reconstruction.

J engineering directive (experiment C): the face embedding must participate IN
generation. Uses the official InstantID img2img pipeline (fetched verbatim from
instantX-research/InstantID, Apache-2.0 header verified) with:
  - SDXL base 1.0 (stabilityai)
  - InstantID ControlNet (IdentityNet) + IP-Adapter weights
  - insightface FaceAnalysis (antelopev2, per reference impl)
  - facial landmark guidance via draw_kps

Interface-compatible with the other polish backends:
  polish_subject_light(front_rgb, seed, extra_refs, ref_roles, prompt_override)

Research-license note: InstantID adapter checkpoints are research-restricted;
commercial deployment requires replacing the adapter or licensing it (J-part 2
licensing requirement, documented here in code).
"""
from __future__ import annotations

import os
from typing import Any, List, Optional

import numpy as np

RESEARCH_LICENSE_NOTE = (
    "InstantID adapter weights (InstantX/InstantID) are restricted to research use. "
    "Commercial redistribution/deployment requires a licensed replacement."
)

MODEL_IDS_INSTANTID = {
    "sdxl_base": "stabilityai/stable-diffusion-xl-base-1.0",
    "instantid_adapter": "InstantX/InstantID",
    # v92 (bug #9): ControlNetModel is a SUBFOLDER of the InstantX/InstantID
    # repo, NOT a repo id — diffusers 404s 'InstantX/InstantID/ControlNetModel'
    # (verified via HF API). Load the parent repo + subfolder= instead.
    "face_analysis": "antelopev2",
}

# J-specified starting config (from the directive; experiments sweep these)
DEFAULT_PARAMS = {
    "ip_adapter_scale": 0.8,
    "controlnet_conditioning_scale": 0.8,
    "strength": 0.85,
    "num_inference_steps": 30,
    "guidance_scale": 5.0,
}

NEGATIVE_PROMPT_INSTANTID = (
    "Different person, identity drift, distorted face, exaggerated muscles, anatomical distortion, "
    "enlarged torso, unnatural waist, plastic skin, CGI, oversharpening, artificial face, "
    "inconsistent lighting, compositing artifacts, duplicated limbs, malformed hands, "
    "unnatural proportions, fake background."
)


class InstantIDEngine:
    """Identity-conditioned SDXL img2img reconstruction backend."""

    group_name = "instantid_sdxl"

    def __init__(self, vram_manager: Any = None, synthetic_mode: bool = False):
        self.vram = vram_manager
        self.synthetic_mode = synthetic_mode
        self._pipe: Any = None
        self.last_lora_note = "instantid"

    # -- loading (lazy, VRAM-managed like the other engines) ----------------
    def _load_pipeline(self) -> Any:
        import torch  # type: ignore
        import sys as _sys
        import cv2  # type: ignore
        import numpy as _np
        from diffusers import ControlNetModel  # type: ignore
        from diffusers.utils import load_image  # type: ignore
        from insightface.app import FaceAnalysis  # type: ignore

        inst_dir = os.path.join(os.path.dirname(__file__), "instantid")
        # v84: sys.path PRECEDENCE fix. The worker cwd (/app) may contain a
        # stale baked-in copy of the instantid pipeline (docker image layer);
        # appending meant the stale copy won. Insert bundle path first and
        # scrub any shadowing entry that resolves elsewhere.
        import pathlib as _pl
        inst_real = str(_pl.Path(inst_dir).resolve())
        _sys.path = [_p for _p in _sys.path
                     if not (_p.endswith("/instantid") and _pl.Path(_p).resolve() != _pl.Path(inst_real))]
        if inst_real in _sys.path:
            _sys.path.remove(inst_real)
        _sys.path.insert(0, inst_dir)
        print(f"[instantid] pipeline import path pinned: {inst_dir}", flush=True)
        # OFFICIAL InstantID pipeline class — v89: correct class name from the
        # vendored img2img module (the txt2img-named import was bug #7:
        # "cannot import name 'PipelineStableDiffusionXLInstantID'").
        from pipeline_stable_diffusion_xl_instantid_img2img import (  # type: ignore
            StableDiffusionXLInstantIDImg2ImgPipeline,
            draw_kps,
        )

        base = MODEL_IDS_INSTANTID["sdxl_base"]
        controlnet = ControlNetModel.from_pretrained(
            MODEL_IDS_INSTANTID["instantid_adapter"],  # repo id: InstantX/InstantID
            subfolder="ControlNetModel",               # v92: subfolder, not a repo id
            torch_dtype=torch.float16,
        )
        pipe = StableDiffusionXLInstantIDImg2ImgPipeline.from_pretrained(
            base, controlnet=controlnet, torch_dtype=torch.float16
        )
        # v89: vendored pipeline exposes load_ip_adapter_instantid (not the
        # diffusers-native load_ip_adapter) — fetch ip-adapter.bin from the hub.
        from huggingface_hub import hf_hub_download  # type: ignore
        ip_bin = hf_hub_download(
            MODEL_IDS_INSTANTID["instantid_adapter"], "ip-adapter.bin"
        )
        pipe.load_ip_adapter_instantid(ip_bin)
        pipe.set_ip_adapter_scale(DEFAULT_PARAMS["ip_adapter_scale"])
        pipe.cuda(dtype=torch.float16)  # moves UNet + image_proj_model
        # Face analysis (antelopev2 per reference impl providers list)
        # v93: insightface's default provider list asks for CUDA first; on
        # onnxruntime builds without CUDA EP (our pod image) prepare() dies
        # with a bare exception whose str() is empty (bug #12 — swallowed as
        # "WARN polish L2 failed: " with no message). Pin visible providers.
        app = FaceAnalysis(
            name=MODEL_IDS_INSTANTID["face_analysis"],
            providers=["CPUExecutionProvider"],
        )
        app.prepare(ctx_id=0, det_size=(640, 640))
        self._face_app = app
        self._draw_kps = draw_kps
        pipe.enable_vae_slicing()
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

    def _face_kps_pil(self, rgb: np.ndarray):
        import cv2  # type: ignore
        from PIL import Image  # type: ignore
        import numpy as _np
        bgr = np.ascontiguousarray(rgb[:, :, ::-1])
        faces = self._face_app.get(bgr)
        if not faces:
            raise RuntimeError("face detection failed — identity conditioning unavailable")
        img = Image.fromarray(rgb)
        kps_img = self._draw_kps(img, faces[0].kps)
        return img, kps_img, float(faces[0].det_score)

    # -- the polish interface ----------------------------------------------
    def polish_subject_light(
        self,
        front_rgb: np.ndarray,
        *,
        seed: int = 42,
        extra_refs: Optional[List[np.ndarray]] = None,
        ref_roles: str = "",
        prompt_override: Optional[str] = None,
    ) -> Optional[np.ndarray]:
        if self.synthetic_mode:
            return None
        import torch  # type: ignore
        import cv2  # type: ignore
        from PIL import Image  # type: ignore

        pipe = self._acquire()
        p = DEFAULT_PARAMS.copy()

        ih, iw = front_rgb.shape[:2]
        aspect = ih / max(iw, 1)
        # 3:5-class portrait canvas the spec requests; SDXL-native class multiples of 8
        if aspect >= 1.15:
            W, H = 1024, 1536
        elif aspect <= 0.87:
            W, H = 1536, 1024
        else:
            W, H = 1328, 1328
        out_w, out_h = (896, 1344) if W == 1024 else (1344, 896)

        try:
            src_img, kps_img, det_score = self._face_kps_pil(front_rgb)
            # J directive step 4: extract the identity embedding + aligned
            # landmark image BEFORE generation, so the embedding participates
            # in the denoising call.
            embed, kps_img = self.extract_identity_embedding(front_rgb)
        except Exception as e:
            print(f"[instantid] FAIL face detect/embed: {e}", flush=True)
            return None
        print(f"[instantid] face det_score={det_score:.3f} embed_dim={len(embed)} canvas={out_w}x{out_h}", flush=True)

        from approach2_worker.track1_synth import PROMPT_POLISH_RECONSTRUCTION  # type: ignore
        prompt = str(prompt_override) if prompt_override else PROMPT_POLISH_RECONSTRUCTION
        if ref_roles:
            prompt = ref_roles + " " + prompt

        face_crop = front_rgb.copy()  # full source is the identity ref in img2img mode
        face_pil = Image.fromarray(face_crop)
        src_pil = Image.fromarray(front_rgb)
        # conditioning images at SDXL-friendly dims
        def _rs(im, tw, th):
            return cv2.resize(im, (tw, th), interpolation=cv2.INTER_LANCZOS4)
        src_rs = Image.fromarray(_rs(front_rgb, out_w, out_h))
        kps_rs = kps_img.resize((out_w, out_h), Image.LANCZOS)

        gen = torch.Generator(device="cuda").manual_seed(seed)
        result = pipe(
            prompt=prompt,
            negative_prompt=NEGATIVE_PROMPT_INSTANTID,
            image=src_rs,  # v89: img2img SOURCE (the L1-polished photo)
            control_image=kps_rs,  # IdentityNet control condition (facial landmarks)
            image_embeds=self._current_embed,  # identity embedding
            controlnet_conditioning_scale=p["controlnet_conditioning_scale"],
            strength=p["strength"],
            num_inference_steps=p["num_inference_steps"],
            guidance_scale=p["guidance_scale"],
            width=out_w,
            height=out_h,
            generator=gen,
        )
        out = _np.array(result.images[0].convert("RGB"), dtype=np.uint8)
        back = cv2.resize(out, (iw, ih), interpolation=cv2.INTER_AREA) if (out.shape[1], out.shape[0]) != (iw, ih) else out
        return back

    # -- identity embedding extraction (J directive step 4) ------------------
    def extract_identity_embedding(self, rgb: np.ndarray):
        """Detect, crop-with-context, align, and extract the identity embedding
        + landmark image; returns (embed, kps_image) or raises."""
        import cv2  # type: ignore
        from PIL import Image  # type: ignore
        import numpy as _np

        pipe = self._acquire()
        bgr = np.ascontiguousarray(rgb[:, :, ::-1])
        faces = self._face_app.get(bgr)
        if not faces:
            raise RuntimeError("no face detected for identity embedding")
        f = faces[0]
        h, w = rgb.shape[:2]
        bx1, by1, bx2, by2 = [float(v) for v in f.bbox]
        fw, fh = max(bx2 - bx1, 8), max(by2 - by1, 8)
        # expanded context crop (retains some surrounding context)
        x0, y0 = int(max(0, bx1 - fw * 0.6)), int(max(0, by1 - fh * 0.8))
        x1, y1 = int(min(w, bx2 + fw * 0.6)), int(min(h, by2 + fh * 0.8))
        crop = rgb[y0:y1, x0:x1]
        # upscale crop so the face is well above 100px for the encoder
        ch, cw = crop.shape[:2]
        target_min = 640
        scale = max(1.0, target_min / min(ch, cw))
        up = cv2.resize(crop, (int(cw * scale), int(ch * scale)), interpolation=cv2.INTER_LANCZOS4)
        # re-detect on the upscaled crop for aligned landmarks + embedding
        faces2 = self._face_app.get(np.ascontiguousarray(up[:, :, ::-1]))
        if not faces2:
            raise RuntimeError("face lost after context upscale")
        f2 = faces2[0]
        img_up = Image.fromarray(up)
        kps_img = self._draw_kps(img_up, f2.kps)
        self._current_embed = _np.asarray(f2.normed_embedding, dtype=_np.float32)
        self._current_kps = kps_img
        return self._current_embed, kps_img
