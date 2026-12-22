"""openai_edit_backend.py - OpenAI images.edit backend for polish experiments.

Phase 4 (J 2026-12-22): interchangeable with Track1QwenEngine.polish_subject_light
behind the polish backend interface. Runs gpt-image-1 /v1/images/edits with the
reconstruction prompt, aspect-preserving (API handles sizes: 1024x1536 portrait).
QA gates in worker.py apply to its output identically.
"""
from __future__ import annotations

import os
import time
from typing import Any, Optional

import base64
import io
import numpy as np

try:
    import cv2  # type: ignore
except Exception:  # pragma: no cover
    cv2 = None


class OpenAIPolishBackend:
    """Implements polish_subject_light(front_rgb, seed=...) -> Optional[np.ndarray]."""

    def __init__(self, api_key: str, model: str = "gpt-image-1", quality: str = "high"):
        self.api_key = api_key
        self.model = model
        self.quality = quality
        self.synthetic_mode = False
        self.last_latency_s: Optional[float] = None
        self.last_cost_note: str = ""

    def polish_subject_light(
        self,
        front_rgb: np.ndarray,
        *,
        seed: int = 42,  # OpenAI endpoint does not accept a seed; kept for interface parity
        extra_refs: Optional[list] = None,
        ref_roles: str = "",
        prompt_override: Optional[str] = None,
    ) -> Optional[np.ndarray]:
        """Edit `front_rgb` per the reconstruction prompt. Returns RGB or None."""
        import requests  # type: ignore

        if not self.api_key:
            print("[openai-polish] no API key configured", flush=True)
            return None
        t0 = time.monotonic()

        from approach2_worker.track1_synth import PROMPT_POLISH_RECONSTRUCTION

        # v80: verbatim spec passthrough - the full text goes to the API as-is.
        prompt = str(prompt_override) if prompt_override else PROMPT_POLISH_RECONSTRUCTION
        if prompt_override:
            print(f"[openai-polish] VERBATIM override prompt ({len(prompt)} chars)", flush=True)
        if ref_roles:
            prompt = ref_roles + " " + prompt

        ih, iw = front_rgb.shape[:2]
        aspect = ih / max(iw, 1)
        size = "1024x1536" if aspect >= 1.15 else ("1536x1024" if aspect <= 0.87 else "1024x1024")
        # Encode input as PNG bytes (aspect preserved; API rescales natively).
        from PIL import Image

        buf = io.BytesIO()
        Image.fromarray(front_rgb).save(buf, format="PNG")
        png = buf.getvalue()

        files = {"image": ("input.png", png, "image/png")}
        data = {
            "model": self.model,
            "prompt": prompt,
            "n": "1",
            "size": size,
            "quality": self.quality,
        }
        # Optional style/target reference (Phase 4 optional variant / exp B):
        if extra_refs:
            eb = io.BytesIO()
            Image.fromarray(extra_refs[0]).save(eb, format="PNG")
            files["image"] = [
                ("input.png", png, "image/png"),
                ("ref_b.png", eb.getvalue(), "image/png"),
            ]
        try:
            resp = requests.post(
                "https://api.openai.com/v1/images/edits",
                headers={"Authorization": f"Bearer {self.api_key}"},
                files=files,
                data=data,
                timeout=300,
            )
            self.last_latency_s = round(time.monotonic() - t0, 2)
            if resp.status_code != 200:
                print(f"[openai-polish] HTTP {resp.status_code}: {resp.text[:200]}", flush=True)
                return None
            rj = resp.json()
            b64 = (rj.get("data") or [{}])[0].get("b64_json")
            if not b64:
                print("[openai-polish] no b64_json in response", flush=True)
                return None
            out = np.array(Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB"))
            self.last_cost_note = f"{self.model}/{self.quality}/{size} latency={self.last_latency_s}s"
            print(f"[openai-polish] ok {out.shape[1]}x{out.shape[0]} {self.last_cost_note}", flush=True)
            # Resize back to input dims for downstream geometry parity.
            if cv2 is not None and (out.shape[1], out.shape[0]) != (iw, ih):
                out = cv2.resize(out, (iw, ih), interpolation=cv2.INTER_AREA)
            return out
        except Exception as e:
            self.last_latency_s = round(time.monotonic() - t0, 2)
            print(f"[openai-polish] failed: {str(e)[:200]}", flush=True)
            return None

    def de_occlude_garment(self, *args, **kwargs):  # interface parity stub
        return None

    def normalize_garment_flatlay(self, *args, **kwargs):
        return None
