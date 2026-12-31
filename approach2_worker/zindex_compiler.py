"""Z-Index Topological Pass Compiler for Multi-Garment Outfits (V2 §3A & §3B).

Compiles an OutfitSpec (1–4 garments + styling flags) into:
  1. Ordered Track 2 sequential DAG passes (`CompiledPass`), automatically
     inverting bottom/inner_top pass order when `tuck_mode` is `tucked` or
     `french_tuck` so the trouser waistband deterministically occludes the
     tucked shirt hem via waistband-override pixel-lock.
  2. Split-lapel hollow-center occlusion mask directives when `outerwear_closure`
     is `open` (freezing the central ~36% chest/waistband corridor with a
     16–20 px soft inner-lapel feather) vs. dilated closed outerwear masks
     when `zipped`/`buttoned`.
  3. Track 1 joint multi-reference stage grouping:
     - 1–3 garments -> 1 single joint pass (all garments in joint attention)
     - 4 garments   -> 2 joint stages (`[bottom, inner_top]` -> Inter-Pass QA -> `[mid_layer, outerwear]`).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional

GarmentSlot = Literal[
    "shoes",
    "bottom",
    "legwear",
    "base_layer",
    "inner_top",
    "mid_layer",
    "outerwear",
    "one_piece",
    "accessories",
    "watch",
]
TuckMode = Literal["untucked", "tucked", "french_tuck"]
OuterwearClosure = Literal["open", "zipped", "buttoned"]
SleeveStyle = Literal["full", "rolled"]

MaskStrategy = Literal[
    "footwear_region",
    "full_bottom",
    "waistband_override",
    "legwear_skintight",
    "base_layer_fitted",
    "full_torso",
    "one_piece_full",
    "mid_layer_open",
    "mid_layer_closed",
    "split_lapel_hollow_center",
    "closed_outerwear_dilated",
]

DEFAULT_SLOT_Z: Dict[str, int] = {
    "shoes": 5,
    "bottom": 10,
    "legwear": 12,
    "base_layer": 15,
    "inner_top": 20,
    "one_piece": 20,
    "mid_layer": 25,
    "outerwear": 30,
    "watch": 45,
}

# Shared ankle-break phrasing reused across metric_fit_guide.py and Track-1 shoes clauses
# (docs/SHOE-LAYER-SPEC.md P2).
ANKLE_BREAK_PHRASE: str = "single-break hem on shoes at ankle with no stacking"

# Small data-driven footwear subtype -> Track-1 prompt clause fragments (docs/SHOE-LAYER-SPEC.md P2).
SHOE_SUBTYPE_PROMPT_HINTS: Dict[str, str] = {
    "heels": "heels: elevate heel, toe contacts floor, preserve arch pitch",
    "boots": "boots: wrap shaft smoothly around ankle and lower calf with natural cuff-to-leg transition",
    "sneakers": "sneakers: flat athletic outsole flush on floor plane, preserve collar height around ankle",
    "sandals": "sandals: flat sole flush on floor plane, keep exposed foot skin and straps natural",
    "flats": "flats: low-profile sole flush on floor plane, clean vamp line below ankle",
}

_SHOE_SUBTYPE_ALIASES: Dict[str, str] = {
    "heel": "heels",
    "heels": "heels",
    "high heel": "heels",
    "high heels": "heels",
    "stiletto": "heels",
    "stilettos": "heels",
    "pump": "heels",
    "pumps": "heels",
    "wedge": "heels",
    "wedges": "heels",
    "boot": "boots",
    "boots": "boots",
    "bootie": "boots",
    "booties": "boots",
    "ankle boot": "boots",
    "ankle boots": "boots",
    "chelsea boot": "boots",
    "chelsea boots": "boots",
    "knee high boot": "boots",
    "knee high boots": "boots",
    "sneaker": "sneakers",
    "sneakers": "sneakers",
    "trainer": "sneakers",
    "trainers": "sneakers",
    "running shoe": "sneakers",
    "running shoes": "sneakers",
    "sandal": "sandals",
    "sandals": "sandals",
    "slide": "sandals",
    "slides": "sandals",
    "flip flop": "sandals",
    "flip flops": "sandals",
    "espadrille": "sandals",
    "espadrilles": "sandals",
    "flat": "flats",
    "flats": "flats",
    "ballet flat": "flats",
    "ballet flats": "flats",
    "loafer": "flats",
    "loafers": "flats",
    "moccasin": "flats",
    "moccasins": "flats",
    "oxford": "flats",
    "oxfords": "flats",
    "derby": "flats",
}


def format_ankle_break_phrase(ankle_pct: Optional[int] = None) -> str:
    """Format canonical ankle-break hem phrasing shared with metric_fit_guide.py."""
    if ankle_pct is not None:
        return f"single-break hem on shoes at ankle (~{int(ankle_pct)}%) with no stacking"
    return ANKLE_BREAK_PHRASE


def resolve_shoe_subtype(category: Any) -> Optional[str]:
    """Map free-text footwear category to a canonical subtype key in SHOE_SUBTYPE_PROMPT_HINTS."""
    raw = str(category or "").strip().lower()
    if not raw:
        return None
    normalized = re.sub(r"[-_/]+", " ", raw)
    normalized = re.sub(r"\s+", " ", normalized).strip()
    if normalized in SHOE_SUBTYPE_PROMPT_HINTS:
        return normalized
    if normalized in _SHOE_SUBTYPE_ALIASES:
        return _SHOE_SUBTYPE_ALIASES[normalized]
    # Substring fallback on canonical subtype keys / aliases (longest match first)
    for token in sorted(_SHOE_SUBTYPE_ALIASES.keys(), key=len, reverse=True):
        if re.search(rf"\b{re.escape(token)}\b", normalized):
            return _SHOE_SUBTYPE_ALIASES[token]
    return None


def build_shoes_prompt_clause(
    category: str = "",
    size: str = "",
    *,
    ankle_pct: Optional[int] = None,
) -> str:
    """Build the dedicated Track-1 shoes prompt clause with optional subtype hints (docs/SHOE-LAYER-SPEC.md P2)."""
    ankle_break = format_ankle_break_phrase(ankle_pct)
    base_clause = (
        "place the footwear on the model's feet, anchored to the floor plane at the "
        "ankle-to-ground contact line, preserve the model's existing feet pose and leg "
        f"garment hems, {ankle_break}, no floating or merged shoes"
    )
    subtype = resolve_shoe_subtype(category)
    if not subtype:
        return base_clause
    hint = SHOE_SUBTYPE_PROMPT_HINTS[subtype]
    size_clean = str(size or "").strip()
    if (
        subtype == "boots"
        and size_clean
        and bool(re.search(r"[a-zA-Z]", size_clean))
        and size_clean.lower() not in ("os", "xs", "s", "m", "l", "xl", "xxl")
    ):
        hint = f"{hint}; shaft height and fit described by size label '{size_clean}'"
    return f"{base_clause}; {hint}"


@dataclass(frozen=True)
class LayerInput:
    garment_id: str
    slot: GarmentSlot
    size: str
    z_index: int
    image_uri: str = ""
    category: str = ""
    specs_cm: Dict[str, float] = field(default_factory=dict)
    fabric_stretch: str = "medium"


@dataclass(frozen=True)
class StylingFlags:
    tuck_mode: TuckMode = "untucked"
    outerwear_closure: OuterwearClosure = "open"
    sleeve_style: SleeveStyle = "full"


@dataclass(frozen=True)
class CompiledPass:
    pass_index: int
    garment_id: str
    slot: GarmentSlot
    z_index: int
    size: str
    mask_strategy: MaskStrategy
    feather_px: int
    freeze_rules: List[str]
    dilation_cm: float = 0.0
    central_corridor_freeze_ratio: float = 0.0
    tuck_transition_band_px: int = 0
    requires_inter_pass_qa: bool = True
    layer: Optional[LayerInput] = None
    prompt_clause: str = ""


@dataclass(frozen=True)
class Track1StagePlan:
    stage_index: int
    garment_ids: List[str]
    slots: List[GarmentSlot]
    preserve_inner_center_chest: bool = False
    prompt_clauses: Dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class AccessoriesPostPassPlan:
    """Single combined Qwen post-composite edit pass for all accessories (P4).

    Accessories (scarf, hat, belt, jewelry, bag) are NOT individual z-index
    garment layers; they run together in ONE non-destructive edit pass on the
    final compiled render.
    """

    garment_ids: List[str]
    items: List[LayerInput]
    prompt_clause: str


@dataclass(frozen=True)
class CompiledOutfitPlan:
    outfit_id: str
    styling: StylingFlags
    tuck_order_inverted: bool
    passes: List[CompiledPass]
    track1_stages: List[Track1StagePlan]
    accessories_post_pass: Optional[AccessoriesPostPassPlan] = None

    def to_summary_dict(self) -> Dict[str, Any]:
        return {
            "outfit_id": self.outfit_id,
            "tuck_mode": self.styling.tuck_mode,
            "outerwear_closure": self.styling.outerwear_closure,
            "sleeve_style": self.styling.sleeve_style,
            "tuck_order_inverted": self.tuck_order_inverted,
            "track2_passes": [
                {
                    "pass_index": p.pass_index,
                    "garment_id": p.garment_id,
                    "slot": p.slot,
                    "z_index": p.z_index,
                    "mask_strategy": p.mask_strategy,
                    "feather_px": p.feather_px,
                    "freeze_rules": list(p.freeze_rules),
                    "central_corridor_freeze_ratio": p.central_corridor_freeze_ratio,
                    "tuck_transition_band_px": p.tuck_transition_band_px,
                    "dilation_cm": p.dilation_cm,
                    **({"prompt_clause": p.prompt_clause} if p.prompt_clause else {}),
                }
                for p in self.passes
            ],
            "track1_stages": [
                {
                    "stage_index": s.stage_index,
                    "garment_ids": list(s.garment_ids),
                    "slots": list(s.slots),
                    "preserve_inner_center_chest": s.preserve_inner_center_chest,
                    **({"prompt_clauses": dict(s.prompt_clauses)} if s.prompt_clauses else {}),
                }
                for s in self.track1_stages
            ],
            "accessories_post_pass": (
                {
                    "garment_ids": list(self.accessories_post_pass.garment_ids),
                    "item_count": len(self.accessories_post_pass.items),
                    "pass_count": 1,
                    "prompt_clause": self.accessories_post_pass.prompt_clause,
                }
                if self.accessories_post_pass is not None
                else None
            ),
        }


def _normalize_styling(raw: Dict[str, Any]) -> StylingFlags:
    tuck = raw.get("tuck_mode") or raw.get("tuckMode") or "untucked"
    closure = raw.get("outerwear_closure") or raw.get("outerwearClosure") or "open"
    sleeve = raw.get("sleeve_style") or raw.get("sleeveStyle") or "full"
    if tuck not in ("untucked", "tucked", "french_tuck"):
        tuck = "untucked"
    if closure not in ("open", "zipped", "buttoned"):
        closure = "open"
    if sleeve not in ("full", "rolled"):
        sleeve = "full"
    return StylingFlags(
        tuck_mode=tuck,
        outerwear_closure=closure,
        sleeve_style=sleeve,
    )


def _is_accessory_slot(raw_slot: Any) -> bool:
    return str(raw_slot or "").strip().lower() in ("accessories", "accessory")


def _normalize_accessory_item(item: Dict[str, Any], idx: int) -> LayerInput:
    garment = item.get("garment") or {}
    specs = garment.get("specsCm") or garment.get("specs_cm") or item.get("specs_cm") or {}
    return LayerInput(
        garment_id=str(item.get("garment_id") or garment.get("id") or f"acc_{idx}"),
        slot="accessories",
        size=str(item.get("size") or garment.get("sizeLabel") or "OS"),
        z_index=int(item.get("z_index", 40)),
        image_uri=str(item.get("image_uri") or garment.get("imageUri") or ""),
        category=str(item.get("category") or garment.get("category") or item.get("name") or ""),
        specs_cm={str(k): float(v) for k, v in specs.items() if isinstance(v, (int, float))},
        fabric_stretch=str(
            item.get("fabric_stretch") or garment.get("fabricStretch") or "rigid"
        ),
    )


def _build_accessories_post_pass(
    raw_layers: List[Dict[str, Any]],
    raw_accessories: Optional[List[Dict[str, Any]]] = None,
) -> Optional[AccessoriesPostPassPlan]:
    items: List[LayerInput] = []
    seen_ids: set[str] = set()
    combined = [l for l in (raw_layers or []) if _is_accessory_slot(l.get("slot"))] + list(
        raw_accessories or []
    )
    for idx, item in enumerate(combined):
        if not isinstance(item, dict):
            continue
        norm = _normalize_accessory_item(item, idx)
        if norm.garment_id in seen_ids:
            continue
        seen_ids.add(norm.garment_id)
        items.append(norm)
    if not items:
        return None
    labels = [it.category or it.garment_id for it in items]
    clause = (
        f"Non-destructive post-composite addition of {len(items)} accessory item(s) "
        f"({', '.join(labels)}) onto the final compiled render in one combined Qwen edit pass, "
        "preserving face, pose, lighting, and all compiled garments verbatim."
    )
    return AccessoriesPostPassPlan(
        garment_ids=[it.garment_id for it in items],
        items=items,
        prompt_clause=clause,
    )


def _normalize_layers(raw_layers: List[Dict[str, Any]]) -> List[LayerInput]:
    out: List[LayerInput] = []
    for idx, item in enumerate(raw_layers):
        if _is_accessory_slot(item.get("slot")):
            continue
        if str(item.get("slot") or "").strip().lower() == "watch":
            # Watches render via dedicated `watch_render` (z=45), never via garment VTON passes.
            continue
        slot = str(item.get("slot", "inner_top"))
        if slot not in DEFAULT_SLOT_Z:
            slot = "inner_top"
        z_index = int(item.get("z_index", DEFAULT_SLOT_Z[slot] + idx))
        garment = item.get("garment") or {}
        specs = garment.get("specsCm") or garment.get("specs_cm") or item.get("specs_cm") or {}
        out.append(
            LayerInput(
                garment_id=str(item.get("garment_id") or garment.get("id") or f"g_{idx}"),
                slot=slot,  # type: ignore[arg-type]
                size=str(item.get("size") or garment.get("sizeLabel") or "M"),
                z_index=z_index,
                image_uri=str(item.get("image_uri") or garment.get("imageUri") or ""),
                category=str(item.get("category") or garment.get("category") or ""),
                specs_cm={str(k): float(v) for k, v in specs.items() if isinstance(v, (int, float))},
                fabric_stretch=str(
                    item.get("fabric_stretch") or garment.get("fabricStretch") or "medium"
                ),
            )
        )
    return out


def compile_outfit_plan(
    outfit_id: str,
    raw_layers: List[Dict[str, Any]],
    raw_styling: Optional[Dict[str, Any]] = None,
    raw_accessories: Optional[List[Dict[str, Any]]] = None,
) -> CompiledOutfitPlan:
    """Compile OutfitSpec into deterministic Track 2 DAG passes, Track 1 stages, and optional accessories post-pass."""
    styling = _normalize_styling(raw_styling or {})
    accessories_post_pass = _build_accessories_post_pass(raw_layers, raw_accessories)
    layers = _normalize_layers(raw_layers)
    if not layers:
        return CompiledOutfitPlan(
            outfit_id=outfit_id,
            styling=styling,
            tuck_order_inverted=False,
            passes=[],
            track1_stages=[],
            accessories_post_pass=accessories_post_pass,
        )

    by_slot: Dict[str, List[LayerInput]] = {
        "shoes": [],
        "bottom": [],
        "legwear": [],
        "base_layer": [],
        "one_piece": [],
        "inner_top": [],
        "mid_layer": [],
        "outerwear": [],
    }
    for layer in sorted(layers, key=lambda l: (l.z_index, l.garment_id)):
        by_slot[layer.slot].append(layer)

    has_bottom = len(by_slot["bottom"]) > 0
    has_inner_top = len(by_slot["inner_top"]) > 0
    has_mid = len(by_slot["mid_layer"]) > 0
    is_tucked = styling.tuck_mode in ("tucked", "french_tuck")
    tuck_inverted = is_tucked and has_bottom and has_inner_top

    ordered: List[LayerInput] = []
    ordered.extend(by_slot["shoes"])
    if tuck_inverted:
        # Case 2 (V2 §3B): Tucked -> inner_top FIRST, then bottom with waistband-override!
        ordered.extend(by_slot["legwear"])
        ordered.extend(by_slot["base_layer"])
        ordered.extend(by_slot["inner_top"])
        ordered.extend(by_slot["one_piece"])
        ordered.extend(by_slot["bottom"])
    else:
        # Case 1 (V2 §3B): Untucked -> bottom FIRST, then legwear/base_layer/one_piece/inner_top
        ordered.extend(by_slot["bottom"])
        ordered.extend(by_slot["legwear"])
        ordered.extend(by_slot["base_layer"])
        ordered.extend(by_slot["one_piece"])
        ordered.extend(by_slot["inner_top"])

    ordered.extend(by_slot["mid_layer"])
    ordered.extend(by_slot["outerwear"])

    compiled_passes: List[CompiledPass] = []
    for idx, layer in enumerate(ordered, start=1):
        if layer.slot == "shoes":
            compiled_passes.append(
                CompiledPass(
                    pass_index=idx,
                    garment_id=layer.garment_id,
                    slot=layer.slot,
                    z_index=layer.z_index,
                    size=layer.size,
                    mask_strategy="footwear_region",
                    feather_px=6,
                    freeze_rules=[
                        "pixel_lock_face_hair_hands_bg",
                        "preserve_feet_pose_floor_plane",
                    ],
                    layer=layer,
                    prompt_clause=build_shoes_prompt_clause(layer.category, layer.size),
                )
            )

        elif layer.slot == "bottom":
            if tuck_inverted:
                # Waistband-override pixel-lock: freeze everything above waist_row - 12px
                band = 12 if styling.tuck_mode == "tucked" else 18
                compiled_passes.append(
                    CompiledPass(
                        pass_index=idx,
                        garment_id=layer.garment_id,
                        slot=layer.slot,
                        z_index=layer.z_index,
                        size=layer.size,
                        mask_strategy="waistband_override",
                        feather_px=10,
                        freeze_rules=[
                            "pixel_lock_above_waist_row_minus_12px",
                            "waistband_occludes_tucked_shirt_hem",
                        ],
                        tuck_transition_band_px=band,
                        layer=layer,
                    )
                )
            else:
                compiled_passes.append(
                    CompiledPass(
                        pass_index=idx,
                        garment_id=layer.garment_id,
                        slot=layer.slot,
                        z_index=layer.z_index,
                        size=layer.size,
                        mask_strategy="full_bottom",
                        feather_px=8,
                        freeze_rules=["pixel_lock_face_hair_hands_bg"],
                        layer=layer,
                    )
                )

        elif layer.slot == "legwear":
            compiled_passes.append(
                CompiledPass(
                    pass_index=idx,
                    garment_id=layer.garment_id,
                    slot=layer.slot,
                    z_index=layer.z_index,
                    size=layer.size,
                    mask_strategy="legwear_skintight",
                    feather_px=6,
                    freeze_rules=[
                        "pixel_lock_face_hair_hands_bg",
                        "skintight_leg_contour_no_drape",
                    ],
                    layer=layer,
                )
            )

        elif layer.slot == "base_layer":
            compiled_passes.append(
                CompiledPass(
                    pass_index=idx,
                    garment_id=layer.garment_id,
                    slot=layer.slot,
                    z_index=layer.z_index,
                    size=layer.size,
                    mask_strategy="base_layer_fitted",
                    feather_px=8,
                    freeze_rules=[
                        "pixel_lock_face_hair_hands_bg",
                        "preserve_underlayer_silhouette_neckline",
                    ],
                    layer=layer,
                )
            )

        elif layer.slot == "inner_top":
            freeze = ["pixel_lock_face_hair_hands_bg"]
            if has_bottom and not tuck_inverted:
                freeze.append("pixel_lock_bottom_below_top_hem_plus_12px")
            compiled_passes.append(
                CompiledPass(
                    pass_index=idx,
                    garment_id=layer.garment_id,
                    slot=layer.slot,
                    z_index=layer.z_index,
                    size=layer.size,
                    mask_strategy="full_torso",
                    feather_px=8,
                    freeze_rules=freeze,
                    layer=layer,
                )
            )

        elif layer.slot == "one_piece":
            compiled_passes.append(
                CompiledPass(
                    pass_index=idx,
                    garment_id=layer.garment_id,
                    slot=layer.slot,
                    z_index=layer.z_index,
                    size=layer.size,
                    mask_strategy="one_piece_full",
                    feather_px=8,
                    freeze_rules=["pixel_lock_face_hair_hands_bg"],
                    layer=layer,
                )
            )

        elif layer.slot == "mid_layer":
            is_open_mid = layer.category.lower() in ("cardigan", "vest", "open_hoodie")
            if is_open_mid:
                compiled_passes.append(
                    CompiledPass(
                        pass_index=idx,
                        garment_id=layer.garment_id,
                        slot=layer.slot,
                        z_index=layer.z_index,
                        size=layer.size,
                        mask_strategy="mid_layer_open",
                        feather_px=16,
                        freeze_rules=[
                            "freeze_central_chest_corridor_32pct",
                            "pixel_lock_lower_legs_below_hem",
                        ],
                        dilation_cm=2.0,
                        central_corridor_freeze_ratio=0.32,
                        layer=layer,
                    )
                )
            else:
                compiled_passes.append(
                    CompiledPass(
                        pass_index=idx,
                        garment_id=layer.garment_id,
                        slot=layer.slot,
                        z_index=layer.z_index,
                        size=layer.size,
                        mask_strategy="mid_layer_closed",
                        feather_px=10,
                        freeze_rules=[
                            "freeze_inner_collar_peek",
                            "pixel_lock_lower_legs_below_hem",
                        ],
                        dilation_cm=2.5,
                        layer=layer,
                    )
                )

        elif layer.slot == "outerwear":
            if styling.outerwear_closure == "open":
                # V2 §3B: Split-lapel hollow-center occlusion mask
                # Outer ~32% each side, central ~36% corridor frozen (wider 40% if 4-layer stack)
                corridor_ratio = 0.40 if has_mid else 0.36
                compiled_passes.append(
                    CompiledPass(
                        pass_index=idx,
                        garment_id=layer.garment_id,
                        slot=layer.slot,
                        z_index=layer.z_index,
                        size=layer.size,
                        mask_strategy="split_lapel_hollow_center",
                        feather_px=18,
                        freeze_rules=[
                            f"freeze_central_corridor_{int(corridor_ratio * 100)}pct",
                            "soft_feather_inner_lapel_16_20px",
                            "pixel_lock_lower_legs_below_coat_hem",
                        ],
                        dilation_cm=4.0 if has_mid else 2.5,
                        central_corridor_freeze_ratio=corridor_ratio,
                        layer=layer,
                    )
                )
            else:
                # V2 §3B: Zipped / buttoned full closed torso/coat mask dilated by stacked ease (+3-5 cm)
                compiled_passes.append(
                    CompiledPass(
                        pass_index=idx,
                        garment_id=layer.garment_id,
                        slot=layer.slot,
                        z_index=layer.z_index,
                        size=layer.size,
                        mask_strategy="closed_outerwear_dilated",
                        feather_px=10,
                        freeze_rules=[
                            "freeze_inner_collar_peek",
                            "pixel_lock_lower_legs_below_coat_hem",
                        ],
                        dilation_cm=5.0 if has_mid else 3.5,
                        layer=layer,
                    )
                )

    def _stage_prompt_clauses(stage_layers: List[LayerInput]) -> Dict[str, str]:
        clauses: Dict[str, str] = {}
        for lyr in stage_layers:
            if lyr.slot == "shoes":
                clauses[lyr.garment_id] = build_shoes_prompt_clause(lyr.category, lyr.size)
        return clauses

    # Track 1 Stage Plan (V2 §3A):
    # 1–3 garments -> 1 single joint pass; 4+ garments -> 2 joint stages
    if len(ordered) <= 3:
        track1_stages = [
            Track1StagePlan(
                stage_index=1,
                garment_ids=[l.garment_id for l in ordered],
                slots=[l.slot for l in ordered],
                preserve_inner_center_chest=False,
                prompt_clauses=_stage_prompt_clauses(ordered),
            )
        ]
    else:
        stage_a = [
            l
            for l in ordered
            if l.slot in ("shoes", "bottom", "legwear", "base_layer", "inner_top", "one_piece")
        ]
        stage_b = [l for l in ordered if l.slot in ("mid_layer", "outerwear")]
        track1_stages = []
        if stage_a:
            track1_stages.append(
                Track1StagePlan(
                    stage_index=1,
                    garment_ids=[l.garment_id for l in stage_a],
                    slots=[l.slot for l in stage_a],
                    preserve_inner_center_chest=False,
                    prompt_clauses=_stage_prompt_clauses(stage_a),
                )
            )
        if stage_b:
            track1_stages.append(
                Track1StagePlan(
                    stage_index=len(track1_stages) + 1,
                    garment_ids=[l.garment_id for l in stage_b],
                    slots=[l.slot for l in stage_b],
                    preserve_inner_center_chest=(styling.outerwear_closure == "open"),
                    prompt_clauses=_stage_prompt_clauses(stage_b),
                )
            )

    return CompiledOutfitPlan(
        outfit_id=outfit_id,
        styling=styling,
        tuck_order_inverted=tuck_inverted,
        passes=compiled_passes,
        track1_stages=track1_stages,
        accessories_post_pass=accessories_post_pass,
    )
