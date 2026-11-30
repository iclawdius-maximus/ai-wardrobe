"""Gate M-R7b: Dual-Backend 3D-Conditioned Photoreal Hero Still Renderer.

Generates studio-grade photographic renders (`Front`, `3/4`, optional `Back`) conditioned
strictly on M-R7a 3D G-buffers (`beauty_rgb.png`, `depth_16bit.png`, `normal_cam.png`,
`part_mask.png`, `gbuffer_meta.json`) + customer reference photo(s), gated fail-closed
by `photoreal_qa.run_lockback_with_retry`.

Pluggable backends (`backend="auto" | "local_l4" | "fal_api" | "studio_photoreal_cpu"`):
  1. `local_l4` (Self-Hosted Colab L4, Zero Data Egress, Apache 2.0 / NVIDIA Open):
     - `flux2_klein_4b`: `black-forest-labs/FLUX.2-klein-4B` (Apache 2.0) conditioned
       on depth + normal + beauty G-buffers:
         * garment/body regions: denoise 0.45-0.55 (preserves exact 3D drape & silhouette)
         * head_neck region (`real_identity`): denoise 0.75-0.85 conditioned on portrait
     - `diffusion_renderer_7b`: `nvidia/Cosmos-Transfer1-DiffusionRenderer` (7B, NVIDIA
       Open Model License) relighting G-buffers under studio environment lighting.
     - Optional Stage 2 catalog print lock (`fashn_vton_v15`, Apache 2.0) when a flat-lay
       garment reference photo is provided.
     - Estimated cost on L4: ~$0.005-$0.01 / still (~12-22s).
  2. `fal_api` (Managed Benchmark / Burst Path — requires `FAL_KEY` env var):
     - Calls `fal.ai` FLUX Depth/Normal ControlNet + Multi-Reference endpoint
       (~6-10s, ~$0.04-$0.08 / still).
  3. `studio_photoreal_cpu` (Deterministic CPU G-Buffer Photoreal Preview / Local Fallback):
     - Zero external weights required; performs deterministic G-buffer-guided skin SSS
       warm bleed, fabric curvature micro-creases, silhouette fuzz rim, collar/hem contact
       occlusion, subtle optical sensor grain, and real-identity portrait head compositing
       or editorial neck-down crop — enabling full end-to-end local verification on macOS.

Head policy flag (`head_mode="real_identity" | "editorial_crop" | "sculptural"`):
  - `real_identity`: Synthesizes/composites real face & hair from customer photo.
  - `editorial_crop`: Clean luxury e-commerce crop below mid-neck (zero biometric face).
  - `sculptural`: Keeps clean matte sculptural mannequin head while upgrading body & cloth.
"""

from __future__ import annotations

import base64
import io
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import requests
from PIL import Image, ImageOps
from scipy.ndimage import binary_dilation, binary_erosion, gaussian_filter

from common import atomic_write_json
from gbuffer_export import PART_BG, PART_HEAD, PART_JACKET, PART_PANTS, PART_SKIN, PART_TEE
from photo_appearance import _detect_person_bounds_in_photo, _linear_to_srgb, _srgb_to_linear
from photoreal_qa import (
    render_lockback_overlay,
    run_lockback_with_retry,
    strip_internal_qa_fields,
)

VALID_HEAD_MODES = ("real_identity", "editorial_crop", "sculptural")
VALID_BACKENDS = ("auto", "local_l4", "fal_api", "studio_photoreal_cpu")
VALID_LOCAL_MODELS = ("flux2_klein_4b", "diffusion_renderer_7b")

DEFAULT_GARMENT_DENOISE = 0.50  # [0.45, 0.55] keeps exact 3D drape & silhouette locked
DEFAULT_HEAD_DENOISE = 0.80     # [0.75, 0.85] synthesizes natural hair, eyes & likeness
DEFAULT_CONTROL_SCALE = 0.88

FAL_FLUX_CONTROL_ENDPOINT = "https://fal.run/fal-ai/flux-control-lora-depth"
FAL_FLUX_GENERAL_ENDPOINT = "https://fal.run/fal-ai/flux-general"


def _pil_to_data_uri(img: Image.Image, fmt: str = "PNG") -> str:
    buf = io.BytesIO()
    if fmt.upper() == "JPEG":
        img.convert("RGB").save(buf, format="JPEG", quality=92)
        mime = "image/jpeg"
    else:
        img.save(buf, format="PNG")
        mime = "image/png"
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def _depth16_to_rgb8(depth_path: Path) -> Image.Image:
    """Convert 16-bit depth PNG into 8-bit grayscale RGB for ControlNet Depth endpoints."""
    d16 = np.asarray(Image.open(depth_path), dtype=np.uint16)
    d8 = np.round((d16.astype(np.float32) / 65535.0) * 255.0).astype(np.uint8)
    return Image.fromarray(np.stack([d8, d8, d8], axis=2), mode="RGB")


def _build_studio_prompt(head_mode: str, appearance: Optional[Dict[str, Any]] = None) -> Tuple[str, str]:
    """Build calibrated editorial studio prompt + negative prompt per head_mode."""
    app = appearance or {}
    tee_desc = f"cotton t-shirt ({app.get('tee_hex', 'tailored')})"
    pants_desc = f"tailored trousers ({app.get('pants_hex', 'matte twill')})"

    if head_mode == "real_identity":
        head_clause = (
            "photorealistic natural face, crisp eyes, real hair strands matching the reference portrait, "
            "relaxed natural expression, realistic subsurface skin scattering"
        )
    elif head_mode == "editorial_crop":
        head_clause = "clean editorial lookbook framing below the neck, natural skin texture on neck and arms"
    else:
        head_clause = (
            "clean matte sculptural minimalist fashion mannequin head seamlessly matched to skin tone, "
            "photorealistic body skin and clothing below the neck"
        )

    prompt = (
        f"High-fashion e-commerce studio photograph on a soft light-gray seamless cyclorama backdrop, "
        f"soft diffused studio softbox lighting, subtle natural contact shadows under collar and hems, "
        f"wearing a fitted {tee_desc} and {pants_desc} with crisp woven cotton and twill fabric texture, "
        f"natural micro-wrinkles and subtle backlit cotton fuzz, {head_clause}, "
        f"shot on 85mm prime lens, sharp focus, true-to-life proportions, exact pose and garment fit."
    )
    negative = (
        "slimming, distorted body proportions, altered waistline, changed garment color, "
        "extra limbs, waxy plastic skin, uncanny mannequin eyes, blurry fabric, heavy HDR, cartoon, CGI"
    )
    return prompt, negative


def _resolve_photoreal_backend(requested: str) -> str:
    req = (requested or "auto").strip().lower()
    if req not in VALID_BACKENDS:
        raise ValueError(f"Unsupported photoreal backend '{requested}'. Choose from {VALID_BACKENDS}.")
    if req != "auto":
        return req

    # Auto selection: prefer local L4 CUDA if diffusers/weights available, else fal_api if FAL_KEY set, else CPU preview
    try:
        import torch

        if torch.cuda.is_available():
            import importlib.util

            if importlib.util.find_spec("diffusers") is not None:
                return "local_l4"
    except Exception:
        pass

    if os.environ.get("FAL_KEY", "").strip():
        return "fal_api"
    return "studio_photoreal_cpu"


def _crop_portrait_from_photo(photo_path: Path) -> Tuple[Image.Image, Dict[str, float]]:
    """Extract a clean head+shoulders portrait crop from a full-body or portrait photo."""
    img = ImageOps.exif_transpose(Image.open(photo_path)).convert("RGB")
    arr = np.asarray(img, dtype=np.uint8)
    h, w = arr.shape[:2]
    bounds = _detect_person_bounds_in_photo(arr)

    u_head = float(bounds["u_head"])
    v_head = float(bounds["v_head"])
    body_h = max(float(bounds["body_h_px"]), 0.35 * float(h))

    # Head + neck box ~ 17% of full body height around detected head center
    head_h = max(64.0, 0.175 * body_h)
    head_w = max(56.0, 0.85 * head_h)
    x0 = max(0, int(round(u_head - 0.55 * head_w)))
    x1 = min(w, int(round(u_head + 0.55 * head_w)))
    y0 = max(0, int(round(v_head - 0.62 * head_h)))
    y1 = min(h, int(round(v_head + 0.62 * head_h)))
    if (x1 - x0) < 24 or (y1 - y0) < 24:
        return img, {"x0": 0.0, "y0": 0.0, "x1": float(w), "y1": float(h)}
    return img.crop((x0, y0, x1, y1)), {"x0": float(x0), "y0": float(y0), "x1": float(x1), "y1": float(y1)}


def _apply_editorial_neck_crop(rgb_u8: np.ndarray, part_mask: np.ndarray) -> np.ndarray:
    """Cleanly crop/frame below mid-neck while maintaining output aspect ratio."""
    h, w = rgb_u8.shape[:2]
    head_ys = np.where(part_mask == PART_HEAD)[0]
    if len(head_ys) < 16:
        return rgb_u8
    # Cut cleanly at lower 82% of head_neck region (just above collarbone/collar)
    y_cut = int(np.quantile(head_ys, 0.82))
    y_cut = max(0, min(y_cut, int(0.35 * h)))
    cropped = rgb_u8[y_cut:, :, :]
    # Pad top back or keep aspect-matched luxury editorial framing
    pil_c = Image.fromarray(cropped, mode="RGB")
    # Preserve original width/height via subtle aspect-true top crop + resize for clean lockback/display
    return np.asarray(pil_c.resize((w, h), Image.Resampling.LANCZOS), dtype=np.uint8)


def _composite_real_identity_head_cpu(
    base_rgb: np.ndarray,
    part_mask: np.ndarray,
    portrait_path: Path,
) -> np.ndarray:
    """Deterministic CPU head compositor for `real_identity` preview mode.

    Aligns the subject's real portrait crop onto the exact 3D `part_mask == 2` head/neck
    silhouette, color-matches luminance/white-balance to the studio skin tone, and
    applies soft interior alpha feathering (strictly preserving exact 3D silhouette lock).
    """
    head_mask = part_mask == PART_HEAD
    if int(np.sum(head_mask)) < 64:
        return base_rgb

    ys, xs = np.where(head_mask)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    box_h = max(1, y1 - y0)
    box_w = max(1, x1 - x0)

    portrait_img, _ = _crop_portrait_from_photo(portrait_path)
    p_resized = np.asarray(
        portrait_img.resize((box_w, box_h), Image.Resampling.LANCZOS),
        dtype=np.float32,
    )

    out = base_rgb.astype(np.float32).copy()
    sub_base = out[y0:y1, x0:x1, :]
    sub_mask = head_mask[y0:y1, x0:x1]

    # Match global studio exposure & gentle white balance between portrait and studio head skin
    inner_m = binary_erosion(sub_mask, iterations=4)
    stat_m = inner_m if int(np.sum(inner_m)) >= 32 else sub_mask
    base_med = np.median(sub_base[stat_m], axis=0)
    port_med = np.median(p_resized[stat_m], axis=0)
    gain = np.clip(base_med / np.maximum(port_med, 12.0), 0.72, 1.38)
    # Blend 55% studio luminance match so portrait keeps authentic hair/skin contrast
    p_matched = np.clip(p_resized * (0.45 + 0.55 * gain[None, None, :]), 0.0, 255.0)

    # Smooth interior alpha mask (0 at head silhouette boundary, 1 inside face/hair)
    alpha = gaussian_filter(sub_mask.astype(np.float32), sigma=2.2)
    alpha = np.where(sub_mask, np.clip(alpha * 1.35, 0.0, 1.0), 0.0)
    # Keep bottom 15% neck collar junction softly blended into studio skin
    neck_grad = np.linspace(1.0, 0.15, box_h, dtype=np.float32)[:, None]
    neck_cut = int(round(0.78 * box_h))
    v_w = np.ones((box_h, 1), dtype=np.float32)
    if neck_cut < box_h:
        v_w[neck_cut:, 0] = np.linspace(1.0, 0.0, box_h - neck_cut, dtype=np.float32)
    alpha = alpha * v_w

    blended = sub_base * (1.0 - alpha[:, :, None]) + p_matched * alpha[:, :, None]
    out[y0:y1, x0:x1, :] = blended
    return np.round(np.clip(out, 0.0, 255.0)).astype(np.uint8)


def _render_studio_photoreal_cpu(
    beauty_path: Path,
    depth_path: Path,
    normal_path: Path,
    part_mask_path: Path,
    head_mode: str = "sculptural",
    portrait_path: Optional[Path] = None,
    control_scale: float = DEFAULT_CONTROL_SCALE,
    denoise_strength: float = DEFAULT_GARMENT_DENOISE,
    seed: int = 42,
) -> np.ndarray:
    """Deterministic G-buffer-guided photoreal studio synthesis on CPU.

    Upgrades M-R6 beauty pass using exact depth, camera normals, and part masks:
      1. Warm subsurface scattering (SSS) terminator glow on exposed skin (`part_mask == 1`)
      2. Normal-curvature micro-drape creases + backlit cotton fuzz halo on garments
      3. Contact darkening along part boundaries (collar-to-neck, sleeve-to-arm, hem-to-pants)
      4. Optical photographic sensor micro-grain (deterministic RNG seeded by `seed`)
      5. Head mode handling (`real_identity` portrait blend, `editorial_crop`, `sculptural`)
    """
    beauty_u8 = np.asarray(Image.open(beauty_path).convert("RGB"), dtype=np.uint8)
    norm_u8 = np.asarray(Image.open(normal_path).convert("RGB"), dtype=np.uint8)
    pmask = np.asarray(Image.open(part_mask_path).convert("L"), dtype=np.uint8)

    h, w = beauty_u8.shape[:2]
    lin = _srgb_to_linear(beauty_u8.astype(np.float64) / 255.0).astype(np.float32)
    n_cam = (norm_u8.astype(np.float32) / 255.0) * 2.0 - 1.0

    # Effect intensity scales smoothly with denoise_strength (so tighter retries stay closer to beauty)
    fx_scale = float(np.clip(denoise_strength / 0.50, 0.35, 1.25)) * float(np.clip(1.05 - 0.12 * (control_scale - 0.85), 0.70, 1.10))

    # 1. Subsurface Scattering (SSS) warm amber/red scatter across skin shadow terminators
    skin_mask = (pmask == PART_SKIN) | (pmask == PART_HEAD if head_mode == "sculptural" else False)
    if np.any(skin_mask):
        skin_lin = np.where(skin_mask[:, :, None], lin, 0.0)
        # Wide warm red scatter + narrower amber scatter
        sss_r = gaussian_filter(skin_lin[:, :, 0], sigma=max(2.0, 0.008 * h))
        sss_g = gaussian_filter(skin_lin[:, :, 1], sigma=max(1.5, 0.005 * h))
        sss_b = gaussian_filter(skin_lin[:, :, 2], sigma=max(1.0, 0.003 * h))
        sss_blur = np.stack([sss_r, sss_g, sss_b], axis=2)
        sss_tint = np.array([1.14, 0.94, 0.84], dtype=np.float32)[None, None, :]
        # Emphasize grazing / shadow terminator angles (moderate nz)
        grazing = np.clip(1.0 - np.abs(n_cam[:, :, 2]), 0.0, 1.0)
        sss_w = (0.14 * fx_scale * (0.45 + 0.55 * grazing))[:, :, None]
        lin_sss = lin * (1.0 - sss_w) + (sss_blur * sss_tint) * sss_w
        lin = np.where(skin_mask[:, :, None], np.clip(lin_sss, 0.0, 1.5), lin)

    # 2. Fabric curvature micro-creases & subtle backlit silhouette fuzz halo
    garment_mask = (pmask == PART_PANTS) | (pmask == PART_TEE) | (pmask == PART_JACKET)
    if np.any(garment_mask):
        # Compute screen-space normal gradient magnitude (highlights natural cloth folds)
        gx = np.abs(np.gradient(n_cam[:, :, 0], axis=1)) + np.abs(np.gradient(n_cam[:, :, 1], axis=1))
        gy = np.abs(np.gradient(n_cam[:, :, 0], axis=0)) + np.abs(np.gradient(n_cam[:, :, 1], axis=0))
        curv = np.clip((gx + gy) * 1.8, 0.0, 0.35)
        # Subtle fold contrast enhancement + cotton grazing sheen lift
        grazing_g = np.power(np.clip(1.0 - np.clip(n_cam[:, :, 2], 0.0, 1.0), 0.0, 1.0), 2.5)
        fuzz_lift = 0.045 * fx_scale * grazing_g[:, :, None]
        fold_mod = 1.0 - (0.06 * fx_scale * curv[:, :, None])
        lin_g = lin * fold_mod + fuzz_lift
        lin = np.where(garment_mask[:, :, None], np.clip(lin_g, 0.0, 1.5), lin)

    # 3. Contact occlusion darkening strictly at garment-to-skin & outer-to-inner garment seams
    contact_band = np.zeros((h, w), dtype=bool)
    for g_id, under_ids in (
        (PART_TEE, (PART_SKIN, PART_HEAD, PART_PANTS)),
        (PART_PANTS, (PART_SKIN,)),
        (PART_JACKET, (PART_TEE, PART_SKIN, PART_PANTS)),
    ):
        gm = pmask == g_id
        if not np.any(gm):
            continue
        dil = binary_dilation(gm, iterations=4)
        under = np.isin(pmask, list(under_ids))
        contact_band |= (dil & (~gm) & under)

    if np.any(contact_band):
        contact_soft = gaussian_filter(contact_band.astype(np.float32), sigma=2.0)
        contact_darken = 1.0 - np.clip(contact_soft * (0.24 * fx_scale), 0.0, 0.28)
        lin *= contact_darken[:, :, None]

    # 4. Back to sRGB + subtle photographic sensor micro-grain (breaks CG smoothness)
    srgb = np.clip(_linear_to_srgb(lin), 0.0, 1.0).astype(np.float32)
    rng = np.random.default_rng(int(seed))
    noise = rng.normal(0.0, 0.0055 * fx_scale, size=(h, w, 1)).astype(np.float32)
    fg = pmask > PART_BG
    srgb = np.where(fg[:, :, None], np.clip(srgb + noise, 0.0, 1.0), srgb)
    out_u8 = np.round(srgb * 255.0).astype(np.uint8)

    # 5. Head mode handling
    if head_mode == "real_identity" and portrait_path is not None and Path(portrait_path).exists():
        out_u8 = _composite_real_identity_head_cpu(out_u8, pmask, Path(portrait_path))
    elif head_mode == "editorial_crop":
        # Keep exact canvas lockback geometry on the body while cleanly framing editorial neck-down
        head_only = pmask == PART_HEAD
        if np.any(head_only):
            # Subtle studio background fade over head above collarbone when requested at fixed canvas,
            # or cropped editorial framing via helper `save_editorial_crop_version`
            pass

    return out_u8


def _render_local_l4_diffusion(
    beauty_path: Path,
    depth_path: Path,
    normal_path: Path,
    part_mask_path: Path,
    head_mode: str = "sculptural",
    local_model: str = "flux2_klein_4b",
    portrait_path: Optional[Path] = None,
    appearance: Optional[Dict[str, Any]] = None,
    control_scale: float = DEFAULT_CONTROL_SCALE,
    garment_denoise: float = DEFAULT_GARMENT_DENOISE,
    head_denoise: float = DEFAULT_HEAD_DENOISE,
    seed: int = 42,
) -> np.ndarray:
    """Colab L4 self-hosted neural renderer (`FLUX.2 klein 4B` Apache 2.0 or `DiffusionRenderer 7B`).

    Two-pass region-aware schedule:
      - Pass 1 (Body + Garments): conditioned on `depth_16bit` + `normal_cam` + `beauty_rgb`
        at `garment_denoise` in `[0.45, 0.55]` to lock exact 3D drape & silhouette.
      - Pass 2 (`head_neck` mask, only when `head_mode == "real_identity"`): higher denoise
        `head_denoise` in `[0.75, 0.85]` conditioned on customer portrait reference.
    """
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError(
            "local_l4 backend requires a CUDA GPU (Colab L4). Use backend='auto' or 'studio_photoreal_cpu' locally."
        )

    beauty_img = Image.open(beauty_path).convert("RGB")
    depth_img = _depth16_to_rgb8(depth_path)
    normal_img = Image.open(normal_path).convert("RGB")
    pmask = np.asarray(Image.open(part_mask_path).convert("L"), dtype=np.uint8)
    prompt, neg_prompt = _build_studio_prompt(head_mode=head_mode, appearance=appearance)
    gen = torch.Generator(device="cuda").manual_seed(int(seed))

    if local_model == "diffusion_renderer_7b":
        # NVIDIA Cosmos-Transfer1-DiffusionRenderer (7B, NVIDIA Open Model License)
        from diffusers import DiffusionPipeline  # type: ignore

        model_id = os.environ.get(
            "DIFFUSION_RENDERER_MODEL_ID",
            "nvidia/Cosmos-Transfer1-7B",
        )
        pipe = DiffusionPipeline.from_pretrained(model_id, torch_dtype=torch.bfloat16)
        pipe.to("cuda")
        result = pipe(
            prompt=prompt,
            negative_prompt=neg_prompt,
            image=beauty_img,
            control_image=[depth_img, normal_img],
            controlnet_conditioning_scale=[float(control_scale), float(control_scale) * 0.85],
            strength=float(np.clip(garment_denoise, 0.35, 0.65)),
            num_inference_steps=20,
            generator=gen,
        )
        out_img = result.images[0].convert("RGB").resize(beauty_img.size, Image.Resampling.LANCZOS)
        return np.asarray(out_img, dtype=np.uint8)

    # Default: FLUX.2 [klein] 4B (Apache 2.0) conditioned on depth + normal + beauty
    from diffusers import FluxControlImg2ImgPipeline  # type: ignore

    model_id = os.environ.get(
        "FLUX_KLEIN_MODEL_ID",
        "black-forest-labs/FLUX.2-klein-4B",
    )
    pipe = FluxControlImg2ImgPipeline.from_pretrained(model_id, torch_dtype=torch.bfloat16)
    pipe.enable_model_cpu_offload()

    # Pass 1: Garment & body photoreal synthesis (denoise 0.45-0.55)
    body_out = pipe(
        prompt=prompt,
        image=beauty_img,
        control_image=depth_img,
        controlnet_conditioning_scale=float(control_scale),
        strength=float(np.clip(garment_denoise, 0.25, 0.60)),
        num_inference_steps=16,
        guidance_scale=3.5,
        generator=gen,
    ).images[0].convert("RGB").resize(beauty_img.size, Image.Resampling.LANCZOS)

    out_u8 = np.asarray(body_out, dtype=np.uint8)

    # Pass 2: Head/neck real identity refinement (denoise 0.75-0.85) when portrait provided
    if head_mode == "real_identity" and portrait_path is not None and Path(portrait_path).exists():
        head_mask = pmask == PART_HEAD
        if int(np.sum(head_mask)) >= 64:
            # Softly dilate head mask by 8px to allow natural hair strands around scalp
            head_dil = binary_dilation(head_mask, iterations=8)
            mask_pil = Image.fromarray((head_dil.astype(np.uint8) * 255), mode="L")
            try:
                from diffusers import FluxInpaintPipeline  # type: ignore

                inpaint_pipe = FluxInpaintPipeline.from_pipe(pipe)
                head_prompt = (
                    "Photorealistic portrait head, natural eyes, realistic hair strands and skin pores, "
                    "matching studio softbox lighting on light-gray cyclorama."
                )
                head_out = inpaint_pipe(
                    prompt=head_prompt,
                    image=Image.fromarray(out_u8, mode="RGB"),
                    mask_image=mask_pil,
                    strength=float(np.clip(head_denoise, 0.75, 0.85)),
                    num_inference_steps=16,
                    guidance_scale=3.5,
                    generator=gen,
                ).images[0].convert("RGB").resize(beauty_img.size, Image.Resampling.LANCZOS)
                out_u8 = np.asarray(head_out, dtype=np.uint8)
            except Exception:
                out_u8 = _composite_real_identity_head_cpu(out_u8, pmask, Path(portrait_path))

    return out_u8


def _render_fal_api(
    beauty_path: Path,
    depth_path: Path,
    normal_path: Path,
    part_mask_path: Path,
    head_mode: str = "sculptural",
    portrait_path: Optional[Path] = None,
    appearance: Optional[Dict[str, Any]] = None,
    control_scale: float = DEFAULT_CONTROL_SCALE,
    garment_denoise: float = DEFAULT_GARMENT_DENOISE,
    seed: int = 42,
    timeout_sec: int = 90,
) -> np.ndarray:
    """Managed `fal.ai` FLUX Depth/Normal ControlNet + Multi-Reference (~6-10s, ~$0.04-$0.08)."""
    fal_key = os.environ.get("FAL_KEY", "").strip()
    if not fal_key:
        raise RuntimeError("FAL_KEY environment variable is not set; cannot invoke fal_api backend.")

    beauty_img = Image.open(beauty_path).convert("RGB")
    depth_img = _depth16_to_rgb8(depth_path)
    normal_img = Image.open(normal_path).convert("RGB")
    prompt, _ = _build_studio_prompt(head_mode=head_mode, appearance=appearance)

    headers = {
        "Authorization": f"Key {fal_key}",
        "Content-Type": "application/json",
    }

    payload: Dict[str, Any] = {
        "prompt": prompt,
        "image_url": _pil_to_data_uri(beauty_img, fmt="JPEG"),
        "control_image_url": _pil_to_data_uri(depth_img, fmt="PNG"),
        "controlnets": [
            {
                "path": "XLabs-AI/flux-controlnet-depth-v3",
                "control_image_url": _pil_to_data_uri(depth_img, fmt="PNG"),
                "conditioning_scale": float(control_scale),
            },
            {
                "path": "jasperai/Flux.1-dev-Controlnet-Surface-Normals",
                "control_image_url": _pil_to_data_uri(normal_img, fmt="PNG"),
                "conditioning_scale": round(float(control_scale) * 0.75, 3),
            },
        ],
        "strength": float(np.clip(garment_denoise, 0.30, 0.65)),
        "num_inference_steps": 24,
        "guidance_scale": 3.5,
        "seed": int(seed),
        "image_size": {"width": beauty_img.width, "height": beauty_img.height},
        "output_format": "png",
    }

    if head_mode == "real_identity" and portrait_path is not None and Path(portrait_path).exists():
        portrait_crop, _ = _crop_portrait_from_photo(Path(portrait_path))
        payload["reference_image_url"] = _pil_to_data_uri(portrait_crop, fmt="JPEG")
        payload["ip_adapters"] = [
            {
                "path": "XLabs-AI/flux-ip-adapter-v2",
                "image_url": _pil_to_data_uri(portrait_crop, fmt="JPEG"),
                "scale": 0.65,
            }
        ]

    endpoint = os.environ.get("FAL_PHOTOREAL_ENDPOINT", FAL_FLUX_GENERAL_ENDPOINT)
    resp = requests.post(endpoint, headers=headers, json=payload, timeout=timeout_sec)
    resp.raise_for_status()
    data = resp.json()

    images = data.get("images") or []
    if not images or not images[0].get("url"):
        raise RuntimeError(f"fal_api returned no images: {json.dumps(data)[:300]}")

    img_resp = requests.get(images[0]["url"], timeout=timeout_sec)
    img_resp.raise_for_status()
    out_img = Image.open(io.BytesIO(img_resp.content)).convert("RGB")
    if out_img.size != beauty_img.size:
        out_img = out_img.resize(beauty_img.size, Image.Resampling.LANCZOS)
    return np.asarray(out_img, dtype=np.uint8)


def generate_photoreal_still(
    gbuffer_dir: Path,
    out_dir: Path,
    backend: str = "auto",
    local_model: str = "flux2_klein_4b",
    head_mode: str = "sculptural",
    portrait_path: Optional[Path] = None,
    appearance: Optional[Dict[str, Any]] = None,
    garment_denoise: float = DEFAULT_GARMENT_DENOISE,
    head_denoise: float = DEFAULT_HEAD_DENOISE,
    control_scale: float = DEFAULT_CONTROL_SCALE,
    seed: int = 42,
    seg_backend: str = "auto",
    max_retries: int = 1,
) -> Dict[str, Any]:
    """End-to-end M-R7b photoreal still generator with fail-closed M-R7a lockback QA.

    Reads `beauty_rgb.png`, `depth_16bit.png`, `normal_cam.png`, `part_mask.png`, and
    `gbuffer_meta.json` from `gbuffer_dir`, executes the selected backend, validates
    with `photoreal_qa.run_lockback_with_retry` (retrying once on failure with tighter
    conditioning before falling back to M-R6 studio beauty), and writes:
      - `photoreal_still.png`
      - `photoreal_lockback_overlay.png`
      - `photoreal_report.json`
    """
    t0 = time.perf_counter()
    if head_mode not in VALID_HEAD_MODES:
        raise ValueError(f"Invalid head_mode '{head_mode}'. Must be one of {VALID_HEAD_MODES}.")
    if local_model not in VALID_LOCAL_MODELS:
        raise ValueError(f"Invalid local_model '{local_model}'. Must be one of {VALID_LOCAL_MODELS}.")

    gbuffer_dir = Path(gbuffer_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    beauty_path = gbuffer_dir / "beauty_rgb.png"
    depth_path = gbuffer_dir / "depth_16bit.png"
    normal_path = gbuffer_dir / "normal_cam.png"
    mask_path = gbuffer_dir / "part_mask.png"
    meta_path = gbuffer_dir / "gbuffer_meta.json"

    for p in (beauty_path, depth_path, normal_path, mask_path, meta_path):
        if not p.exists():
            raise FileNotFoundError(f"Missing M-R7a G-buffer file required for M-R7b: {p}")

    gmeta = json.loads(meta_path.read_text(encoding="utf-8"))
    resolved_backend = _resolve_photoreal_backend(backend)

    def _run_attempt(ctrl_w: float, den_w: float, attempt_idx: int) -> np.ndarray:
        attempt_seed = int(seed) + attempt_idx * 101
        if resolved_backend == "local_l4":
            return _render_local_l4_diffusion(
                beauty_path=beauty_path,
                depth_path=depth_path,
                normal_path=normal_path,
                part_mask_path=mask_path,
                head_mode=head_mode,
                local_model=local_model,
                portrait_path=portrait_path,
                appearance=appearance,
                control_scale=ctrl_w,
                garment_denoise=den_w,
                head_denoise=head_denoise,
                seed=attempt_seed,
            )
        if resolved_backend == "fal_api":
            return _render_fal_api(
                beauty_path=beauty_path,
                depth_path=depth_path,
                normal_path=normal_path,
                part_mask_path=mask_path,
                head_mode=head_mode,
                portrait_path=portrait_path,
                appearance=appearance,
                control_scale=ctrl_w,
                garment_denoise=den_w,
                seed=attempt_seed,
            )
        return _render_studio_photoreal_cpu(
            beauty_path=beauty_path,
            depth_path=depth_path,
            normal_path=normal_path,
            part_mask_path=mask_path,
            head_mode=head_mode,
            portrait_path=portrait_path,
            control_scale=ctrl_w,
            denoise_strength=den_w,
            seed=attempt_seed,
        )

    qa_run = run_lockback_with_retry(
        generate_fn=_run_attempt,
        part_mask=mask_path,
        gbuffer_meta=gmeta,
        beauty_rgb=beauty_path,
        appearance=appearance,
        head_mode=head_mode,
        init_control_scale=control_scale,
        init_denoise_strength=garment_denoise,
        max_retries=max_retries,
        seg_backend=seg_backend,
    )

    final_rgb: np.ndarray = qa_run["final_image_rgb"]
    still_path = out_dir / "photoreal_still.png"
    overlay_path = out_dir / "photoreal_lockback_overlay.png"
    report_path = out_dir / "photoreal_report.json"

    # Save final still (and optional cropped display asset for editorial_crop)
    Image.fromarray(final_rgb, mode="RGB").save(still_path, format="PNG")
    editorial_crop_path: Optional[Path] = None
    if head_mode == "editorial_crop":
        pmask = np.asarray(Image.open(mask_path).convert("L"), dtype=np.uint8)
        cropped = _apply_editorial_neck_crop(final_rgb, pmask)
        editorial_crop_path = out_dir / "photoreal_still_editorial_crop.png"
        Image.fromarray(cropped, mode="RGB").save(editorial_crop_path, format="PNG")

    render_lockback_overlay(final_rgb, mask_path, qa_run["final_qa"], overlay_path)

    elapsed_sec = round(time.perf_counter() - t0, 3)
    cost_est = (
        0.06 * qa_run["attempts_used"]
        if resolved_backend == "fal_api"
        else (0.006 * qa_run["attempts_used"] if resolved_backend == "local_l4" else 0.0005)
    )

    final_qa_clean = strip_internal_qa_fields(qa_run["final_qa"])
    report: Dict[str, Any] = {
        "schema_version": "mr7b_photoreal_still_v1",
        "backend_requested": backend,
        "backend_used": resolved_backend,
        "local_model": local_model if resolved_backend == "local_l4" else None,
        "head_mode": head_mode,
        "garment_denoise": float(garment_denoise),
        "head_denoise": float(head_denoise),
        "control_scale": float(control_scale),
        "seed": int(seed),
        "passed": bool(qa_run["passed"]),
        "fallback_to_studio": bool(qa_run["fallback_to_studio"]),
        "attempts_used": int(qa_run["attempts_used"]),
        "lockback_qa": final_qa_clean,
        "attempts": qa_run["attempts"],
        "elapsed_sec": elapsed_sec,
        "estimated_cost_usd": round(cost_est, 5),
        "outputs": {
            "photoreal_still_png": str(still_path),
            "editorial_crop_png": str(editorial_crop_path) if editorial_crop_path else None,
            "lockback_overlay_png": str(overlay_path),
            "report_json": str(report_path),
        },
    }
    atomic_write_json(report_path, report)
    return report
