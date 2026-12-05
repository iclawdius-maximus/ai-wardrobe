"""Deterministic Outfit Cache Key Hashing & Z-Index Plan Compilation (V2 §3 & §5A).

Formula (V2 §3):
    cache_key = sha256(avatar_hash + sorted_layers_with_sizes + styling + engine_ver)
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Dict, Iterable, List, Optional

from approach2_worker.zindex_compiler import compile_outfit_plan


def compute_avatar_hash(avatar_id: str) -> str:
    """Compute the canonical 16-hex-char avatar hash."""
    return hashlib.sha256(str(avatar_id).encode("utf-8")).hexdigest()[:16]


def compute_layer_asset_cache_key(
    avatar_id: str,
    garment_id: str,
    z_index: int,
) -> str:
    """Compute deterministic per-garment plain layer asset cache key (matches worker)."""
    avatar_hash = compute_avatar_hash(avatar_id)
    digest = hashlib.sha256(
        f"{avatar_hash}:{str(garment_id)}:{int(z_index)}".encode("utf-8")
    ).hexdigest()
    return f"{digest}-layer"


def normalize_rendered_over(context_garment_ids: Optional[Iterable[str]]) -> List[str]:
    """Return canonical sorted unique list of underlying garment_ids (matches worker)."""
    if not context_garment_ids:
        return []
    return sorted({str(gid).strip() for gid in context_garment_ids if str(gid).strip()})


def compute_context_hash(context_garment_ids: Optional[Iterable[str]]) -> str:
    """Compute canonical 16-hex-char hash of sorted underlying garment_ids (matches worker)."""
    normalized = normalize_rendered_over(context_garment_ids)
    joined = ",".join(normalized)
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()[:16]


def compute_layer_context_cache_key(
    avatar_hash: str,
    garment_id: str,
    z_index: int,
    context_garment_ids: Optional[Iterable[str]] = None,
) -> str:
    """Compute deterministic context-pair draped layer asset cache key (matches worker).

    Formula:
        sha256(avatar_hash + ':' + garment_id + ':' + z_index + ':' + context_hash) + '-layer'
    """
    av_hash = str(avatar_hash or "").strip()
    ctx_hash = compute_context_hash(context_garment_ids)
    digest = hashlib.sha256(
        f"{av_hash}:{str(garment_id)}:{int(z_index)}:{ctx_hash}".encode("utf-8")
    ).hexdigest()
    return f"{digest}-layer"


def compute_outfit_cache_key(
    avatar_id: str,
    layers: List[Dict[str, Any]],
    styling: Dict[str, Any],
    engine_version: str = "a2-v2.0",
) -> str:
    """Compute a deterministic SHA-256 hex cache key invariant to input layer ordering."""
    canonical_layers = sorted(
        [
            {
                "garment_id": str(l.get("garment_id", "")),
                "slot": str(l.get("slot", "")),
                "z_index": int(l.get("z_index", 20)),
                "size": str(l.get("size", "")),
            }
            for l in layers
        ],
        key=lambda x: (x["z_index"], x["slot"], x["garment_id"], x["size"]),
    )
    canonical_styling = {
        "tuck_mode": str(styling.get("tuck_mode") or styling.get("tuckMode") or "untucked"),
        "outerwear_closure": str(
            styling.get("outerwear_closure") or styling.get("outerwearClosure") or "open"
        ),
        "sleeve_style": str(styling.get("sleeve_style") or styling.get("sleeveStyle") or "full"),
    }
    payload = {
        "avatar_hash": compute_avatar_hash(avatar_id),
        "layers": canonical_layers,
        "styling": canonical_styling,
        "engine_version": engine_version,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def build_compiled_plan(
    outfit_id: str,
    layers: List[Dict[str, Any]],
    styling: Dict[str, Any],
    accessories: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Compile topological z-index pass plan using the authoritative worker compiler."""
    plan = compile_outfit_plan(
        outfit_id=outfit_id,
        raw_layers=layers,
        raw_styling=styling,
        raw_accessories=accessories,
    )
    return plan.to_summary_dict()
