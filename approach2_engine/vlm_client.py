"""Non-Synthetic VLM QA & Garment Tag/Chart Parser Adapter (V2 §4 & §7.2).

Strictly non-synthetic roles only:
  - Primary optional managed API: `Gemini 2.5 Flash` (when `VLM_PROVIDER=gemini` and `GEMINI_API_KEY` is set)
  - Named self-hosted open fallback: `Qwen2.5-VL-7B-Instruct` (4-bit) queued to Colab L4 (`vlm_audit` job).
"""

from __future__ import annotations

import json
from typing import Any, Dict, Optional

import requests


def call_gemini_flash_json(
    api_key: str,
    prompt: str,
    *,
    image_url: Optional[str] = None,
    timeout: int = 20,
) -> Dict[str, Any]:
    """Call Gemini 2.5 Flash non-synthetic JSON endpoint if configured."""
    if not api_key:
        return {"provider": "disabled", "note": "GEMINI_API_KEY unset; use local_qwen25vl Colab fallback"}

    endpoint = (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        "gemini-2.5-flash:generateContent"
    )
    parts = [{"text": prompt}]
    if image_url:
        parts.append({"text": f"Reference image URL: {image_url}"})

    resp = requests.post(
        endpoint,
        params={"key": api_key},
        json={
            "contents": [{"parts": parts}],
            "generationConfig": {"responseMimeType": "application/json"},
        },
        timeout=timeout,
    )
    resp.raise_for_status()
    body = resp.json()
    text = (
        body.get("candidates", [{}])[0]
        .get("content", {})
        .get("parts", [{}])[0]
        .get("text", "{}")
    )
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            parsed.setdefault("provider", "gemini-2.5-flash")
            return parsed
    except json.JSONDecodeError:
        pass
    return {"provider": "gemini-2.5-flash", "raw_text": text}
