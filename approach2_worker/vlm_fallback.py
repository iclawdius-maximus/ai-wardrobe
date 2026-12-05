"""Self-Hosted Open VLM Fallback: `Qwen/Qwen2.5-VL-7B-Instruct` (4-bit, Apache-2.0).

Serves non-synthetic QA & parsing roles on Colab L4 (V2 §4 & §7A):
  - Capture QA & clothing-loft audit (camera tilt, cropping, clothing tightness)
  - Garment tag / size-chart JSON parsing

Managed via VRAMResidencyManager (~6–9 GB VRAM) so it swaps cleanly with synthesis DiTs.
"""

from __future__ import annotations

import json
from typing import Any, Dict

from PIL import Image

from .config import MODEL_IDS
from .vram_manager import VRAMResidencyManager


class LocalQwenVLMFallback:
    """Self-hosted Apache-2.0 Qwen2.5-VL-7B-Instruct (4-bit) JSON auditor/parser."""

    group_name = "vlm_qwen25vl"
    model_id = MODEL_IDS["vlm_qwen25vl"]

    def __init__(self, vram: VRAMResidencyManager, *, synthetic_mode: bool = False) -> None:
        self.vram = vram
        self.synthetic_mode = synthetic_mode

    def _load_vlm(self) -> Dict[str, Any]:
        import torch
        from transformers import (
            AutoProcessor,
            BitsAndBytesConfig,
            Qwen2_5_VLForConditionalGeneration,
        )

        bnb = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            self.model_id,
            quantization_config=bnb,
            device_map="auto",
        )
        processor = AutoProcessor.from_pretrained(self.model_id)
        return {"model": model, "processor": processor}

    def _infer_json(self, image: Image.Image, instruction: str) -> Dict[str, Any]:
        import torch

        bundle = self.vram.acquire(self.group_name, self._load_vlm)
        model = bundle["model"]
        processor = bundle["processor"]
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": instruction},
                ],
            }
        ]
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[text], images=[image], return_tensors="pt").to(model.device)
        with torch.no_grad():
            out_ids = model.generate(**inputs, max_new_tokens=384)
        decoded = processor.batch_decode(out_ids[:, inputs.input_ids.shape[1] :], skip_special_tokens=True)[0]
        start = decoded.find("{")
        end = decoded.rfind("}")
        if start != -1 and end > start:
            try:
                return json.loads(decoded[start : end + 1])
            except json.JSONDecodeError:
                pass
        return {"raw_text": decoded}

    def audit_capture(self, image: Image.Image) -> Dict[str, Any]:
        """Non-synthetic capture QA & clothing-loft audit."""
        if self.synthetic_mode:
            return {
                "provider": "local_qwen25vl_synthetic",
                "camera_tilt_ok": True,
                "full_body_visible": True,
                "clothing_bulk_class": "fitted",
                "estimated_loft_cm": 0.8,
                "recommended_avatar_mode": "mode3a",
                "qa_flags": [],
            }
        prompt = (
            "Return ONLY valid JSON with keys: camera_tilt_ok (bool), full_body_visible (bool), "
            "clothing_bulk_class ('fitted'|'moderate'|'bulky'), estimated_loft_cm (number), "
            "recommended_avatar_mode ('mode3a'|'mode3b'), qa_flags (string array)."
        )
        res = self._infer_json(image, prompt)
        res.setdefault("provider", "local_qwen25vl")
        return res

    def parse_garment_tag_or_chart(self, image: Image.Image) -> Dict[str, Any]:
        """Non-synthetic garment size-chart / care-tag JSON extraction."""
        if self.synthetic_mode:
            return {
                "provider": "local_qwen25vl_synthetic",
                "size_label": "M",
                "fabric_stretch": "medium",
                "specs_cm": {"chest_cm": 104.0, "body_length_cm": 70.0},
                "confidence": 0.9,
                "flatlay_confidence": 0.92,
            }
        prompt = (
            "Extract garment size chart or tag info. Return ONLY valid JSON with keys: "
            "size_label (string), fabric_stretch ('rigid'|'low'|'medium'|'high'), "
            "specs_cm (object with optional chest_cm, waist_cm, hip_cm, shoulder_cm, sleeve_cm, body_length_cm, inseam_cm), "
            "confidence (0..1 float), flatlay_confidence (0..1 float indicating whether image is already a clean flat-lay)."
        )
        res = self._infer_json(image, prompt)
        res.setdefault("provider", "local_qwen25vl")
        return res
