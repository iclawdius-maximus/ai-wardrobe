"""Hair v1.2 engine-side handlers: `avatar_plate_segmentation` + `head_render`.

Job contract (app side, established in ai-wardrobe app/staged/services/
hairSegmentation.ts + hairJobs.ts):

  avatar_plate_segmentation payload:
      avatar_id, subject_id, source_image_uri (public avatar photo URL),
      outputs: { head_plate_uri: "plates/<avatar_id>/head.png",
                 body_plate_uri: "plates/<avatar_id>/body.png" }
  result: { plates: { head_plate_uri, body_plate_uri, head_width_px,
                      neck_y_px, method } }  — the app reads
      result.plates.head_plate_uri / body_plate_uri (hairSegmentation
      extract falls back to top-level keys).

  head_render payload:
      user_ref, avatar_id, base_head_plate_uri (worker-downloadable model
      image URL — the user's neckline-up headshot or segmented head
      plate), hairstyle_id, hair_color, seam_check: true
  result: { head_plate_uri, composite_uri, seam_check: bool, render_mode,
             hairstyle_id, hair_color } — the app reads head_plate_uri +
      seam_check (hairJobs.extractPlateUris); seam-check failure keeps
      the previous head app-side (fail-keep-previous + retry-once).

Segmentation method (documented choice, J task 15:01): the engine's
existing PerceptionSuite stack, no new model weights:
  1. BiRefNet salient matte  (already on every pod; person vs background)
  2. SegFormer-Clothes parse (already on every pod; FACE class + face
     bbox + DWPose shoulder keypoints give the chin/neck anatomy)
  3. The NECK SPLIT: split_y = shoulders midline shifted UP by
     NECK_RISE_FRACTION of (shoulder_y - chin_y) so the jaw shadow stays
     in the head plate; a short 2% feather blends the handoff.
  Head plate = full-width neckline-up band cropped to the matte; body
  plate = neck-down RGBA (garments composite onto the neckline later,
  never into hair) — both uploaded to the `outputs.*` paths the app
  already wrote into its profile row contract.

head_render method (documented choice): Track-1 Qwen-Image-Edit-2511
img2img edit — the repo's proven identity-preserving editor (mode3b
studio normalize, v79 polish, v68 de-occlusion all run through it; NOT
FASHN v1.5, which is a garment-vton specialist with no hair/edit path —
see module docstring rationale in hair_render docs). One pass,
HEADSHOT-ONLY conditioning (zero exemplar style reference images):
  user base headshot -> Qwen edit with the hairstyle's locked definition
  + v105 per-style prompt tuning + colorway -> seam gate (ArcFace
  identity preserved + neck-band color continuity vs the base) ->
  auth-scoped `hair_plates/auth_<uid>/<style>@<color>.png`.
Hard privacy gate: both `avatar_plate_segmentation` and `head_render`
reject payloads whose `user_ref` does not start with `'auth_'`.
Failure semantics per spec: seam gate fail = job `failed` with
error "SEAM_CHECK_FAILED" (app keeps the previous head + retries once).
"""

from __future__ import annotations

import io
import re
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

from .perception import PerceptionSuite

# Catalog-bundled colors are semantic tokens, not CSS names; Qwen edits
# understand natural pigment language, so map palette -> prompt wording.
COLOR_PROMPT = {
    "black": "natural black",
    "dark_brown": "dark brunette brown",
    "chestnut": "warm chestnut brown",
    "blonde": "natural golden blonde",
    "auburn": "reddish auburn",
    "gray": "salt-and-pepper gray",
    "silver": "fully silver white-gray",
    "platinum": "platinum icy blonde",
}

NECK_RISE_FRACTION = 0.62  # split sits this fraction up the chin->shoulder gap
NECK_FEATHER_FRACTION = 0.02  # soft blend band around the split line
HEAD_PLATE_MIN_HEIGHT = 768
HEAD_PLATE_MAX_HEIGHT = 1024
# Per-style geometry prompt tuning (25 men's look-book styles): the catalog
# definition alone can under-specify geometry for Qwen img2img at headshot
# scale. Each entry tunes:
#   prompt  — concise geometry descriptors reinforcing the catalog lane and
#             preserving framing / neckline continuity on longer cuts.
#   ref_weight — reserved for future per-style exemplar weighting.
STYLE_PROMPT_TUNING: Dict[str, Dict[str, Any]] = {
    "high_and_tight": {
        "prompt": (
            "very short closely shaved sides and back with a clean high fade "
            "transition, short neat uniform length on the top crown, crisp "
            "military silhouette"
        ),
        "ref_weight": None,
    },
    "quiff": {
        "prompt": (
            "voluminous front hair brushed up and back from the forehead with "
            "natural matte texture, neat tapered short sides, balanced height"
        ),
        "ref_weight": None,
    },
    "short_afro": {
        "prompt": (
            "short natural coily afro with evenly rounded volume across the "
            "crown and clean natural hairline, dense realistic curl texture"
        ),
        "ref_weight": None,
    },
    "stylish_mess": {
        "prompt": (
            "medium-length layered top with deliberately tousled piecey strands "
            "and casual texture, neat tapered sides around the ears, natural "
            "matte finish"
        ),
        "ref_weight": None,
    },
    "classic_taper": {
        "prompt": (
            "cleanly tapered short sides and back blending smoothly upward into "
            "a short-to-medium top with slight natural lift, tidy low-maintenance "
            "barbershop cut"
        ),
        "ref_weight": None,
    },
    "long_lifted": {
        "prompt": (
            "longer airy hair on top lifted and blown back for healthy natural "
            "volume and loose movement, medium-short clean sides tucked neatly "
            "above the ears"
        ),
        "ref_weight": None,
    },
    "hard_part": {
        "prompt": (
            "crisp shaved razor part line on one side of the crown with longer "
            "top hair combed smoothly over to the opposite side, tight tapered "
            "sides"
        ),
        "ref_weight": None,
    },
    "curtains": {
        "prompt": (
            "longer bangs parted at the center falling to both sides framing the "
            "temples and cheekbones to ear length, full coverage on top and sides, "
            "length stays above the neckline and off the neck"
        ),
        "ref_weight": None,
    },
    "full_bodied_combover": {
        "prompt": (
            "naturally wavy medium-length hair combed across the top with full "
            "lift, soft natural wave body, and cleanly tapered sides"
        ),
        "ref_weight": None,
    },
    "fringe": {
        "prompt": (
            "longer textured hair swept forward across the forehead forming a "
            "natural layered fringe over the brow, shorter neatly tapered sides"
        ),
        "ref_weight": None,
    },
    "side_part": {
        "prompt": (
            "classic gentleman's haircut with a clean natural side part, neatly "
            "combed top with subtle volume, and cleanly tapered sides and back"
        ),
        "ref_weight": None,
    },
    "surfer_style": {
        "prompt": (
            "medium-to-long relaxed beachy waves with natural scrunched texture "
            "swept loosely around the temples and tucked behind the ears, keep "
            "the exact same camera distance and framing (no zoom-in), front neck "
            "skin, jaw shadow, and shoulders stay completely visible and unchanged"
        ),
        "ref_weight": None,
    },
    "crew_cut": {
        "prompt": (
            "short athletic military-adjacent crew cut with tightly tapered "
            "sides and back and short upright textured hair slightly longer at "
            "the front hairline"
        ),
        "ref_weight": None,
    },
    "pompadour": {
        "prompt": (
            "short tapered back and sides with a high sculpted voluminous top "
            "sweeping smoothly upward and back from the forehead"
        ),
        "ref_weight": None,
    },
    "bro_flow": {
        "prompt": (
            "relaxed medium-to-long naturally wavy hair swept loosely back away "
            "from the face and tucked naturally behind the ears, keep the exact "
            "same camera distance and framing (no zoom-in), front neck skin, "
            "jaw shadow, facial hair, and shoulders stay completely visible"
        ),
        "ref_weight": None,
    },
    "fade": {
        "prompt": (
            "clean seamless fade on the sides and back tapering smoothly down "
            "to skin near the ears and temples, distinct textured length on top"
        ),
        "ref_weight": None,
    },
    "mid_length": {
        "prompt": (
            "70s-inspired mid-length layered haircut with relaxed textured volume "
            "around the crown and ears, length stays cleanly above the neckline "
            "with no zoom-in and neck/shoulders unchanged"
        ),
        "ref_weight": None,
    },
    "under_cut": {
        "prompt": (
            "closely shaved sides and back with a clean disconnection to "
            "substantially longer styled hair on top, crisp contrast silhouette"
        ),
        "ref_weight": None,
    },
    "blow_out": {
        "prompt": (
            "tapered temple fade around the ears and sideburns with full, airy "
            "blown-out volume lifted upward and back across the top"
        ),
        "ref_weight": None,
    },
    "long_middle_part": {
        "prompt": (
            "long hair parted cleanly down the middle framing the sides of the "
            "face and falling cleanly behind the ears/back of head, keep the "
            "exact same camera distance and framing (no zoom-in), front neck "
            "skin, jaw shadow, and shoulders remain completely visible"
        ),
        "ref_weight": None,
    },
    "proper_curl": {
        "prompt": (
            "defined natural air-dried curls with controlled volume on top and "
            "short cleanly tapered sides and back, realistic curl definition"
        ),
        "ref_weight": None,
    },
    "slicked_back": {
        "prompt": (
            "classic 1950s slicked-back hair combed straight back from the "
            "forehead with subtle visible comb lines and natural healthy sheen, "
            "neat tapered sides"
        ),
        "ref_weight": None,
    },
    "long_and_textured": {
        "prompt": (
            "long healthy layered hair with tousled natural texture swept back "
            "and resting cleanly behind the ears, keep the exact same camera "
            "distance and framing (no zoom-in), front neck skin, jaw shadow, "
            "and shoulders stay completely visible and unchanged"
        ),
        "ref_weight": None,
    },
    "faux_hawk": {
        "prompt": (
            "short tapered sides framing a pronounced raised center strip of "
            "textured hair running from forehead to crown, softer and more "
            "wearable than a shaved mohawk"
        ),
        "ref_weight": None,
    },
    "caesar": {
        "prompt": (
            "short uniform haircut with a straight horizontal cropped fringe "
            "resting high across the forehead and short neat sides"
        ),
        "ref_weight": None,
    },
}

SEAM_MIN_IDENTITY_COSINE = 0.35  # generous: hairstyle rewrite legal, face swap not
SEAM_MAX_NECKDELTA_MEAN = 0.16  # mean |ΔRGB| across the neck band vs base
HEAD_RENDER_SEAM_RETRY_SEED_OFFSET = 137  # alternate seed for single seam-fail retry


def is_auth_user_ref(user_ref: Any) -> bool:
    """True iff `user_ref` is an authenticated account ref (`auth_<uid>`)."""
    s = str(user_ref or "").strip()
    return s.startswith("auth_") and len(s) > len("auth_")


def _tokenize(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(s or "").lower()).strip()


def _definition_lines(definition: str) -> List[str]:
    """Split a locked taxonomy definition on ';' / ',' into short prompt lines."""
    parts = re.split(r"[;,]", str(definition or ""))
    return [p.strip() for p in parts if p.strip()][:4]


def _placeholder_rgb(color: Tuple[int, int, int]) -> np.ndarray:
    return np.full((64, 64, 3), color, dtype=np.uint8)


def _load_image_rgb(
    uri: Optional[str],
    supa: Any,
    *,
    fallback_color: Tuple[int, int, int] = (220, 224, 230),
) -> np.ndarray:
    """Worker-side image download (EXIF-safe, same conventions as worker._load_image_rgb)."""
    if not uri:
        return _placeholder_rgb(color=fallback_color)
    from PIL import ImageOps  # type: ignore

    def _exif_fix(im: Image.Image) -> Image.Image:
        try:
            return ImageOps.exif_transpose(im)
        except Exception:
            return im

    try:
        if str(uri).startswith(("http://", "https://", "r2://")) and supa is not None:
            raw = supa.download_bytes(uri)
            img = _exif_fix(Image.open(io.BytesIO(raw)))
            if img.mode == "RGBA":
                return np.array(img, dtype=np.uint8)
            return np.array(img.convert("RGB"), dtype=np.uint8)
        from pathlib import Path

        p = Path(uri)
        if p.exists():
            img = _exif_fix(Image.open(p))
            if img.mode == "RGBA":
                return np.array(img, dtype=np.uint8)
            return np.array(img.convert("RGB"), dtype=np.uint8)
    except Exception:
        pass
    return _placeholder_rgb(color=fallback_color)


# ---------------------------------------------------------------------------
# avatar_plate_segmentation
# ---------------------------------------------------------------------------


def _neck_split_y(
    perc: Any,
    image_h: int,
) -> Tuple[Optional[int], Dict[str, Any]]:
    """Chin->shoulder anchored neck split line + anatomy debug metadata."""
    kps = perc.keypoints or {}
    ls, rs = kps.get("left_shoulder"), kps.get("right_shoulder")
    shoulder_y: Optional[int] = None
    meta: Dict[str, Any] = {}
    if ls is not None and rs is not None:
        shoulder_y = int(round(0.5 * (float(ls[1]) + float(rs[1]))))
        meta["shoulder_y"] = int(shoulder_y)
    bbox = getattr(perc, "face_bbox", None)
    if bbox is not None and len(bbox) >= 4:
        meta["face_bbox"] = [round(float(v), 1) for v in bbox[:4]]
    if shoulder_y is None:
        ys, xs = np.where(perc.foreground_matte > 0.5)
        if len(ys) == 0:
            return None, meta
        shoulder_y = int(ys.min() + 0.19 * max(1, ys.max() - ys.min()))
        meta["shoulder_y"] = int(shoulder_y)
        meta["shoulder_source"] = "matte_fallback"
    jaw_gap = 0.16 * image_h  # nominal chin->shoulder gap for the rise offset
    if bbox is not None and len(bbox) >= 4:
        jaw_gap = max(8.0, (shoulder_y - float(bbox[3])) )
    split_y = int(round(shoulder_y - NECK_RISE_FRACTION * max(0.0, jaw_gap)))
    split_y = max(1, min(image_h - 2, split_y))
    meta["split_y"] = int(split_y)
    return split_y, meta


def _split_plates(
    rgb: np.ndarray,
    perc: Any,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Dict[str, Any]]:
    """Cut the matted person into head body plates at the anchored neck line."""
    matte = perc.foreground_matte
    h, w = matte.shape[:2]
    split_y, meta = _neck_split_y(perc, h)
    if split_y is None:
        return None, None, meta
    fg = matte > 0.5
    ys, xs = np.where(fg)
    if len(ys) == 0:
        return None, None, meta

    # Feather: rows near split_y get a linear blend of head/body alpha so
    # the neckline handoff is never a hard composited edge.
    rows = np.arange(h, dtype=np.float32)[:, None]  # [H,1] broadcasts over W
    feather = max(2, int(round(NECK_FEATHER_FRACTION * h)))
    d = np.abs(rows - float(split_y))
    head_soft = np.clip(1.0 - d / max(1.0, feather), 0.0, 1.0)
    head_alpha = np.where(rows <= split_y, 1.0, head_soft)  # [H,1]
    body_soft = np.clip(1.0 - (d / max(1.0, feather)), 0.0, 1.0)
    body_alpha = np.where(rows >= split_y, 1.0, body_soft)

    x0, x1 = int(xs.min()), int(xs.max()) + 1

    head_a3 = (matte * head_alpha * 255.0).astype(np.uint8)[:, :, None]
    body_a3 = (matte * body_alpha * 255.0).astype(np.uint8)[:, :, None]

    head_band_top = max(0, int(ys.min()) - 2)
    head = np.dstack([rgb[:, :, :3], head_a3])[head_band_top : split_y + feather, x0:x1]
    body = np.dstack([rgb[:, :, :3], body_a3])[split_y - feather : int(ys.max()) + 2, x0:x1]

    if head.size == 0 or body.size == 0:
        return None, None, meta
    head = np.ascontiguousarray(head)
    body = np.ascontiguousarray(body)
    meta["head_width_px"] = int(x1 - x0)
    meta["head_rows"] = int(head.shape[0])
    meta["body_rows"] = int(body.shape[0])
    # Normalize the head plate into the Qwen edit sweet band (768-1024 px):
    # a 352px plate renders at 608x352 -> tiny latents lose the hair texture
    # and Qwen rewrites the plate into a studio portrait at its own framing,
    # which the neckline/geometry gate then (correctly) rejects. 2x upsampled
    # plates render at ~704x1216-scale framing and pass the same gate.
    if head.shape[0] > HEAD_PLATE_MAX_HEIGHT:
        scale = HEAD_PLATE_MAX_HEIGHT / float(head.shape[0])
        new_w = max(1, int(round(head.shape[1] * scale)))
        head = np.array(
            Image.fromarray(head).resize((new_w, HEAD_PLATE_MAX_HEIGHT), Image.BILINEAR),
            dtype=np.uint8,
        )
        meta["head_resized_to"] = [new_w, HEAD_PLATE_MAX_HEIGHT]
    if head.shape[0] < HEAD_PLATE_MIN_HEIGHT:
        scale = HEAD_PLATE_MIN_HEIGHT / float(head.shape[0])
        new_h = HEAD_PLATE_MIN_HEIGHT
        new_w = max(1, int(round(head.shape[1] * scale)))
        head = np.array(
            Image.fromarray(head).resize((new_w, new_h), Image.LANCZOS),
            dtype=np.uint8,
        )
        meta["head_upscaled_to"] = [new_w, new_h]
    return head, body, meta


# ---------------------------------------------------------------------------
# head_render
# ---------------------------------------------------------------------------


def _hair_prompt(style: Dict[str, Any], color: str) -> str:
    """Build the Track-1 headshot-only edit prompt: catalog definition (or
    style-specific disambiguated override) + tuned per-style geometry fragment
    + colorway + preservation lock (v107 tuning pass, zero exemplar refs)."""
    tuning = STYLE_PROMPT_TUNING.get(str(style.get("id") or ""), {})
    override = str(tuning.get("definition_override") or "").strip()
    if override:
        defn = override
    else:
        lines = _definition_lines(style.get("definition", ""))
        defn = "; ".join(lines) if lines else "natural realistic men's haircut"
    color_txt = COLOR_PROMPT.get(str(color or "").strip().lower(), str(color or "natural"))
    fragment = str(tuning.get("prompt", "")).strip()
    fragment_txt = f" Styling detail: {fragment}." if fragment else ""
    return (
        "Edit this portrait photo: give the person exactly this hairstyle "
        f"— {defn} — with {color_txt} hair color. Preserve the exact original "
        "camera distance, crop, and subject scale (do not zoom in or reframe). "
        "Keep the face, skin tone, facial hair, expression, head pose, camera "
        "framing and background pixel-identical to the input photo. Realistic "
        "photographic hair texture (no illustration, no wig edge, no helmet "
        f"shape).{fragment_txt} Only the hair above the neckline changes. The "
        "neck, jaw shadow and shoulders below the neckline must stay exactly "
        "as in the input photo."
    )


def _hair_neg_prompt() -> str:
    return (
        "hat, headwear, helmet, wig edge, cartoon, illustration, painting, "
        "face swap, different person, warped face, distorted facial features, "
        "extra hair below the neckline, hair on the neck"
    )


def _neckband_delta(
    base: np.ndarray,
    out: np.ndarray,
    perc_base: Any = None,
) -> float:
    """Mean |ΔRGB| in the neckline band over the BASE FOREGROUND pixels only.

    v103 lesson (runpod-logs 20261226_021606): this plate's band is ~70%
    transparent background. Comparing whole-band RGB punishes any background
    shift (Qwen re-renders white as studio gray) — a false seam failure even
    when the neck/beard pixels are untouched. The seam gate's job is neck
    continuity, so mask to the base person matte (alpha >= 0.5, or a
    non-white RGB mask when the base arrived already flattened).
    """
    hb, wb = base.shape[:2]
    ho, wo = out.shape[:2]
    if hb == 0 or wb == 0 or ho == 0 or wo == 0:
        return 1.0
    bbox = getattr(perc_base, "face_bbox", None)
    if bbox is not None and len(bbox) >= 4:
        y_lo = int(min(hb - 1, max(0, float(bbox[3]))))
    else:
        y_lo = int(hb * 0.60)
    y_hi = hb
    b_band_raw = base[y_lo:y_hi]
    o_y_lo = int(min(ho - 1, max(0, int(ho * (y_lo / max(1, hb))))))
    o_band = np.array(
        Image.fromarray(out[o_y_lo:ho]).resize(
            (max(8, b_band_raw.shape[1]), max(1, b_band_raw.shape[0])),
            Image.BILINEAR,
        ),
        dtype=np.float32,
    )    # Foreground mask from the base band: alpha channel when present,
    # otherwise non-near-white pixels (white-flattened plate convention).
    if b_band_raw.shape[2] == 4:
        fg = b_band_raw[:, :, 3] >= 128
    else:
        fg = (b_band_raw[:, :, :3].astype(np.float32) < 245).any(axis=2)
    if fg.sum() < 64:  # degenerate band -> fall back to whole band
        fg = np.ones(fg.shape, dtype=bool)
    b_rgb = (
        b_band_raw[:, :, :3].astype(np.float32) * (b_band_raw[:, :, 3:4].astype(np.float32) / 255.0)
        + 255.0 * (1.0 - b_band_raw[:, :, 3:4].astype(np.float32) / 255.0)
        if b_band_raw.shape[2] == 4
        else b_band_raw[:, :, :3].astype(np.float32)
    )
    diff = np.abs(b_rgb - o_band[:, :, :3])
    return float(np.mean(diff[fg]) / 255.0)


def _identity_cosine(engine: Any, base: np.ndarray, out: np.ndarray) -> Optional[float]:
    """ArcFace cosine between base and rendered face crops (None w/o insightface)."""
    fn = getattr(engine, "identity_cosine", None)
    if callable(fn):
        try:
            return float(fn(base, out))
        except Exception:
            return None
    return None


def _run_seam_check(
    engine: Any,
    base: np.ndarray,
    out: np.ndarray,
    perc_base: Any,
) -> Dict[str, Any]:
    """Spec's neckline/scale/lighting gate: identity preserved + neck continuity."""
    cos = _identity_cosine(engine, base, out)
    delta = _neckband_delta(base, out, perc_base)
    checks: List[Dict[str, Any]] = [
        {"name": "neckline_continuity", "value": round(delta, 4), "max": SEAM_MAX_NECKDELTA_MEAN},
    ]
    passed = delta <= SEAM_MAX_NECKDELTA_MEAN
    if cos is not None:
        checks.append({"name": "identity_arcface", "value": round(cos, 4), "min": SEAM_MIN_IDENTITY_COSINE})
        passed = passed and cos >= SEAM_MIN_IDENTITY_COSINE
    return {"pass": bool(passed), "checks": checks}


# ---------------------------------------------------------------------------
# Entry points (registered in worker.process_job dispatch)
# ---------------------------------------------------------------------------


def run_avatar_plate_segmentation(
    worker: Any,
    job_id: str,
    payload: Dict[str, Any],
) -> Dict[str, Any]:
    """Split the avatar photo into head + body plates (contract above)."""
    user_ref = str(payload.get("user_ref") or "").strip()
    if not is_auth_user_ref(user_ref):
        return {
            "status": "failed",
            "stage": "failed",
            "render_uri": None,
            "result": {
                "progress_message": "SEGMENT_AUTH_REQUIRED: user_ref must start with 'auth_'",
                "user_ref": user_ref,
            },
            "error": "SEGMENT_AUTH_REQUIRED",
        }
    avatar_id = str(payload.get("avatar_id") or "").strip()
    source_uri = str(
        payload.get("source_image_uri")
        or payload.get("front_image_url")
        or ""
    ).strip()
    outputs = payload.get("outputs") if isinstance(payload.get("outputs"), dict) else {}
    safe_user = re.sub(r"[^A-Za-z0-9_-]", "_", user_ref)[:64]
    out_head = str(outputs.get("head_plate_uri") or f"plates/{safe_user}/head.png").strip()
    out_body = str(outputs.get("body_plate_uri") or f"plates/{safe_user}/body.png").strip()
    if not avatar_id:
        return {
            "status": "failed",
            "stage": "failed",
            "render_uri": None,
            "result": {"progress_message": "SEGMENT_MISSING_AVATAR_ID"},
            "error": "SEGMENT_MISSING_AVATAR_ID",
        }
    if not source_uri:
        return {
            "status": "failed",
            "stage": "failed",
            "render_uri": None,
            "result": {"progress_message": "SEGMENT_MISSING_SOURCE_IMAGE"},
            "error": "SEGMENT_MISSING_SOURCE_IMAGE",
        }

    subject_id = str(payload.get("subject_id") or "").strip()
    worker._emit_job_stage(job_id, "cutout")

    rgb = _load_image_rgb(source_uri, worker.supa)
    if rgb.size <= 3 * 64 * 64:
        msg = "SEGMENT_SOURCE_UNREADABLE"
        log = worker.log if hasattr(worker, "log") else print
        try:
            log(f"FAILED job={job_id} hair segmentation: source unreadable {source_uri}")
        except Exception:
            pass
        return {
            "status": "failed",
            "stage": "failed",
            "render_uri": None,
            "result": {"progress_message": msg, "avatar_id": avatar_id},
            "error": msg,
        }

    perc = worker.perception.analyze_person(rgb) if hasattr(worker.perception, "analyze_person") else worker.perception
    t_split = time.monotonic()
    head, body, meta = _split_plates(rgb, perc)
    if head is None or body is None:
        msg = "SEGMENTATION_FAILED"
        return {
            "status": "failed",
            "stage": "failed",
            "render_uri": None,
            "result": {"progress_message": msg, "avatar_id": avatar_id, **meta},
            "error": msg,
        }
    meta["split_seconds"] = round(time.monotonic() - t_split, 2)

    head_uri = worker._save_and_upload_png_at_path(
        head, job_id, "head_plate.png", out_head
    )
    body_uri = worker._save_and_upload_png_at_path(
        body, job_id, "body_plate.png", out_body
    )

    plates = {
        "head_plate_uri": head_uri,
        "body_plate_uri": body_uri,
        "head_width_px": int(meta.get("head_width_px") or 0),
        "neck_y_px": int(meta.get("split_y") or 0),
        "method": "birefnet_segformer_neck_split",
    }
    return {
        "status": "complete",
        "stage": "complete",
        "render_uri": head_uri,
        "result": {
            "avatar_id": avatar_id,
            **({"subject_id": subject_id} if subject_id else {}),
            "plates": plates,
            "anatomy": meta,
        },
        "error": None,
    }


def run_head_render(
    worker: Any,
    job_id: str,
    payload: Dict[str, Any],
) -> Dict[str, Any]:
    """Render one head plate: user headshot x hairstyle x colorway.

    Headshot-only conditioning (zero exemplar reference images) and strict
    authenticated `auth_<uid>` user_ref enforcement.
    """
    from .hair_styles import resolve_style

    user_ref = str(payload.get("user_ref") or "").strip()
    if not is_auth_user_ref(user_ref):
        return {
            "status": "failed",
            "stage": "failed",
            "render_uri": None,
            "result": {
                "progress_message": "HEAD_RENDER_AUTH_REQUIRED: user_ref must start with 'auth_'",
                "user_ref": user_ref,
            },
            "error": "HEAD_RENDER_AUTH_REQUIRED",
        }
    avatar_id = str(payload.get("avatar_id") or "").strip()
    base_uri = str(payload.get("base_head_plate_uri") or "").strip()
    hairstyle_id = str(payload.get("hairstyle_id") or "").strip()
    hair_color = str(payload.get("hair_color") or "").strip()
    seam_check = bool(payload.get("seam_check", True))

    if not base_uri:
        return {
            "status": "failed",
            "stage": "failed",
            "render_uri": None,
            "result": {"progress_message": "HEAD_RENDER_MISSING_BASE"},
            "error": "HEAD_RENDER_MISSING_BASE",
        }
    style = resolve_style(hairstyle_id)
    if style is None:
        return {
            "status": "failed",
            "stage": "failed",
            "render_uri": None,
            "result": {
                "progress_message": "HEAD_RENDER_UNKNOWN_HAIRSTYLE",
                "hairstyle_id": hairstyle_id,
            },
            "error": "HEAD_RENDER_UNKNOWN_HAIRSTYLE",
        }

    base_rgb = _load_image_rgb(base_uri, worker.supa)
    if base_rgb.size <= 3 * 64 * 64:
        return {
            "status": "failed",
            "stage": "failed",
            "render_uri": None,
            "result": {
                "progress_message": "HEAD_RENDER_BASE_UNREADABLE",
                "base_uri": base_uri,
            },
            "error": "HEAD_RENDER_BASE_UNREADABLE",
        }
    if base_rgb.ndim == 3 and base_rgb.shape[2] == 4:
        # Qwen edit VAE needs a 3-channel RGB base; flatten RGBA plates on white.
        a = base_rgb[:, :, 3:4].astype(np.float32) / 255.0
        white = np.full_like(base_rgb[:, :, :3].astype(np.float32), 255.0)
        base_rgb = np.clip(
            base_rgb[:, :, :3].astype(np.float32) * a + white * (1.0 - a), 0, 255
        ).astype(np.uint8)

    # Headshot-only conditioning: strictly the user's own head plate / headshot.
    # Hairstyle exemplar style references are removed (prompt-conditioned only).
    refs = [base_rgb]

    worker._emit_job_stage(job_id, "rendering")
    prompt = _hair_prompt(style, hair_color)
    neg = _hair_neg_prompt()
    seed = int(payload.get("seed") or 42)

    def _run_edit_attempt(attempt_prompt: str, attempt_seed: int) -> np.ndarray:
        # Headshot-only conditioning (`ref_mode='single'`, `len(refs) == 1`):
        # user headshot + v107 per-style prompt conditioning, zero exemplar refs.
        #
        # quant_mode='int8' (mosaic-free steering, POSE_TRACK1 evidence
        # 2026-12-02 attempt 34b): plain NF4 produces full-frame Van-Gogh
        # mosaic on headshot-scale edits too (v104 runpod-logs
        # 20261226_033145: head_render @1024x768 NF4 → pebbled mosaic over
        # the whole frame → neckline gate correctly rejected 0.20). int8 +
        # BF16 sensitive skip-modules + Lightning 8-step is the proven
        # mosaic-free config on the 24GB 4090 / L40 fleet.
        prev_flags = dict(getattr(worker.track1_qwen, "debug_flags", None) or {})
        worker.track1_qwen.debug_flags = {
            **prev_flags,
            "ref_mode": "single",
            **(
                {"quant_mode": "int8", "lightning_scheduler": True}
                if not str(prev_flags.get("quant_mode") or "").strip()
                else {}
            ),
        }
        try:
            return worker.track1_qwen._run_multiref_edit(
                [Image.fromarray(r) for r in refs],
                attempt_prompt,
                seed=attempt_seed,
                width=min(1024, max(256, int(base_rgb.shape[1]))),
                height=min(1024, max(256, int(base_rgb.shape[0]))),
            )
        finally:
            worker.track1_qwen.debug_flags = prev_flags

    try:
        out = _run_edit_attempt(prompt, seed)
    except Exception as render_exc:
        return {
            "status": "failed",
            "stage": "failed",
            "render_uri": None,
            "result": {
                "progress_message": f"HEAD_RENDER_GENERATION_FAILED: {render_exc}"[:400],
                "hairstyle_id": hairstyle_id,
                "hair_color": hair_color,
            },
            "error": "HEAD_RENDER_GENERATION_FAILED",
        }

    attempts = 1
    seam = {"pass": True, "checks": [], "skipped": True}
    if seam_check:
        try:
            perc_base = worker.perception.analyze_person(base_rgb)
        except Exception as perc_exc:
            perc_base = None
            try:
                print(f"WARN seam-check perception unavailable (degraded gate): {perc_exc}")
            except Exception:
                pass
        seam = _run_seam_check(worker.track1_qwen, base_rgb, out, perc_base)
        if not seam.get("pass"):
            # v107: retry ONCE with a fresh seed and explicit framing/neck-lock
            # reminder before failing the job with SEAM_CHECK_FAILED. Keeps the
            # 0.16 neckline seam gate strictly enforced (bad plates never ship).
            retry_prompt = (
                f"{prompt} Strict framing lock: keep the exact input scale, "
                "neck, shoulders, and beard pixel-identical; do not zoom in "
                "or let hair cover the neck."
            )
            retry_seed = seed + HEAD_RENDER_SEAM_RETRY_SEED_OFFSET
            try:
                retry_out = _run_edit_attempt(retry_prompt, retry_seed)
                attempts = 2
                retry_seam = _run_seam_check(worker.track1_qwen, base_rgb, retry_out, perc_base)
                if retry_seam.get("pass"):
                    out = retry_out
                    seam = retry_seam
                else:
                    # Keep whichever attempt had the tighter neckline delta for diagnostics
                    prev_delta = next(
                        (c.get("value", 1.0) for c in (seam.get("checks") or []) if c.get("name") == "neckline_continuity"),
                        1.0,
                    )
                    new_delta = next(
                        (c.get("value", 1.0) for c in (retry_seam.get("checks") or []) if c.get("name") == "neckline_continuity"),
                        1.0,
                    )
                    if new_delta <= prev_delta:
                        out = retry_out
                        seam = retry_seam
            except Exception as retry_exc:
                try:
                    print(f"WARN head_render seam-retry failed for job={job_id}: {retry_exc}")
                except Exception:
                    pass
        if not seam.get("pass"):
            # Spec seam rule: job FAILS with SEAM_CHECK_FAILED; the app keeps
            # the previous head + retries once — a bad plate never ships.
            # Debug aid (never shipped app-side): persist the rejected render
            # under jobs/{job_id}/ so operator review of WHY it failed is one
            # URL away (v104 tuning used these).
            seam_vector = {
                c.get("name"): c.get("value")
                for c in (seam.get("checks") or [])
                if isinstance(c, dict)
            }
            try:
                debug_uri = worker._save_and_upload_png_at_path(
                    out,
                    job_id,
                    f"seam_failed_{hairstyle_id}@{hair_color}.png".replace("@", "_at_"),
                    f"jobs/{job_id}/seam_failed_{hairstyle_id}_{hair_color}.png",
                )
            except Exception:
                debug_uri = None
            return {
                "status": "failed",
                "stage": "failed_seam_check",
                "render_uri": None,
                "inter_pass_qa": {"hair_seam": seam},
                "result": {
                    "progress_message": "SEAM_CHECK_FAILED",
                    "hairstyle_id": hairstyle_id,
                    "hair_color": hair_color,
                    "attempts": attempts,
                    # v105 diagnostics: full seam vector in one glance —
                    # neckline_continuity < max and identity_arcface >= min.
                    # A mosaic-render failure shows neckline >> 0.16 with no
                    # identity value (Qwen quantization artifact destroys the
                    # band AND the face); a pure geometry drift shows identity
                    # low while neckline stays tight.
                    "seam_vector": {
                        **seam_vector,
                        "attempts": attempts,
                        "quant_mode": str(
                            getattr(
                                worker.track1_qwen,
                                "_loaded_quant_mode",
                                "",
                            )
                            or "n/a"
                        ),
                    },
                    **({"failed_render_debug": seam.get("checks")} if seam else {}),
                    **({"failed_render_uri": debug_uri} if debug_uri else {}),
                },
                "error": "SEAM_CHECK_FAILED",
            }

    safe_user = re.sub(r"[^A-Za-z0-9_-]", "_", user_ref or "user")[:64] or "user"
    safe_style = re.sub(r"[^A-Za-z0-9_-]", "_", hairstyle_id)[:60]
    safe_color = re.sub(r"[^A-Za-z0-9_-]", "_", hair_color)[:24]
    remote_path = f"hair_plates/{safe_user}/{safe_style}@{safe_color}.png"
    head_uri = worker._save_and_upload_png_at_path(out, job_id, "head_plate.png", remote_path)

    composite_uri: Optional[str] = None
    body_plate_uri = str(payload.get("body_plate_uri") or "").strip()
    if body_plate_uri:
        try:
            body_rgb = _load_image_rgb(body_plate_uri, worker.supa)
            if body_rgb.size > 3 * 64 * 64:
                perc = worker.perception.analyze_person(out)
                comp = compose_plates(out, body_rgb, perc)
                comp_path = f"hair_plates/{safe_user}/{safe_style}@{safe_color}_composite.png"
                composite_uri = worker._save_and_upload_png_at_path(
                    comp, job_id, "composite.png", comp_path
                )
        except Exception as comp_exc:
            try:
                print(f"WARN composite build failed for job={job_id}: {comp_exc}")
            except Exception:
                pass

    # Cache marker row (hairApplyFlow/hairCardHydration convention): the
    # app instantly resolves this (user, style, color) triple next time.
    _upsert_hair_cache_marker(worker, user_ref, hairstyle_id, hair_color, head_uri)

    return {
        "status": "complete",
        "stage": "complete",
        "render_uri": head_uri,
        "inter_pass_qa": {"hair_seam": seam},
        "result": {
            "head_plate_uri": head_uri,
            "composite_uri": composite_uri,
            "seam_check": bool(seam.get("pass")),
            "attempts": attempts,
            "render_mode": "qwen_edit",
            "hairstyle_id": hairstyle_id,
            "hair_color": hair_color,
            "user_ref": user_ref,
        },
        "error": None,
    }


def compose_plates(
    head: np.ndarray,
    body: np.ndarray,
    perc_head: Any,
) -> np.ndarray:
    """Stack the new head plate over the body plate on a shared white canvas."""
    hh, hw = head.shape[:2]
    bh, bw = body.shape[:2]
    W = max(hw, bw)
    head_a = head[:, :, 3:4].astype(np.float32) / 255.0 if head.shape[2] == 4 else np.ones((hh, hw, 1), dtype=np.float32)
    body_a = body[:, :, 3:4].astype(np.float32) / 255.0 if body.shape[2] == 4 else np.ones((bh, bw, 1), dtype=np.float32)
    split_y = int(getattr(perc_head, "neck_mask", np.zeros((1, 1))).shape[0]) if False else hh  # head plate is placed directly above the body plate
    H = split_y + bh
    canvas = np.full((H, W, 3), 255, dtype=np.float32)
    canvas[0:split_y, 0:hw] = head[:, :, :3].astype(np.float32)
    canvas[split_y : split_y + bh, 0:bw] = (
        canvas[split_y : split_y + bh, 0:bw] * (1.0 - body_a) + body[:, :, :3].astype(np.float32) * body_a
    )
    return np.clip(np.round(canvas), 0, 255).astype(np.uint8)


def _upsert_hair_cache_marker(
    worker: Any,
    user_ref: str,
    style_id: str,
    color: str,
    head_uri: str,
) -> None:
    """Best-effort marker row upsert (never fails the job).

    Marker convention (hairApplyFlow/hairCardHydration): profiles row with
    avatar_id = `hair_<userRef>_<style>_<color>` (truncated to 80) and
    head_plate_uri = rendered plate URL. Tests may inject a
    `record_marker(key, uri)` callable on the supa client; prod path is
    the Supabase REST upsert.
    """
    if worker.supa is None:
        return
    key = f"hair_{user_ref}_{style_id}_{color}"[:80]
    record = getattr(worker.supa, "record_marker", None)
    if callable(record):
        record(key, head_uri)
        return
    try:
        import json as _json

        url = f"{worker.supa.url}/rest/v1/profiles"
        resp = worker.supa.session.post(
            url,
            params={"on_conflict": "avatar_id"},
            headers={
                "Content-Type": "application/json",
                "Prefer": "resolution=merge-duplicates",
            },
            data=_json.dumps(
                {
                    "avatar_id": key,
                    "head_plate_uri": head_uri,
                    "plates_segmented": True,
                }
            ),
            timeout=worker.supa.timeout,
        )
        if not resp.ok and hasattr(worker, "log"):
            try:
                print(f"WARN hair cache marker upsert failed: {resp.status_code}")
            except Exception:
                pass
    except Exception:
        pass
