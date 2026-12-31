"""Watch style catalog resolver (engine side) — mirrors the app's
features/watches/watch_catalog.json rows (9 shipped watch taxonomy presets).
The worker bundle carries this snapshot so `watch_plate_segmentation` and
`watch_render` jobs can resolve any `watch_style_id` without app/network
dependency. The app catalog is the source of truth; ids, names, case profiles,
strap materials, and prompt hints must stay identically worded (tests assert
exact parity).
"""

from __future__ import annotations

from typing import Any, Dict, Optional

WATCH_STYLES: Dict[str, Dict[str, Any]] = {
    "custom_upload": {
        "id": "custom_upload",
        "name": "Custom Watch",
        "case_profile": "standard round or shaped case matching the uploaded watch photo",
        "strap_material": "exact strap or bracelet shown in the uploaded watch photo",
        "prompt_hint": (
            "Preserve the exact dial layout, bezel, case silhouette, and strap/bracelet "
            "material directly from Picture 2 without altering any watch details."
        ),
    },
    "dress_leather": {
        "id": "dress_leather",
        "name": "Dress Leather",
        "case_profile": "slim polished dress case with narrow bezel and clean lugs",
        "strap_material": "supple stitched calfskin or alligator-grain leather strap",
        "prompt_hint": (
            "Slim low-profile dress case sitting flat and refined against the wrist bone "
            "with a supple leather strap wrapping smoothly and tucking cleanly beside a cuff."
        ),
    },
    "diver_steel": {
        "id": "diver_steel",
        "name": "Diver Steel",
        "case_profile": "robust stainless steel diver case with unidirectional rotating bezel and crown guards",
        "strap_material": "brushed and polished stainless steel oyster link bracelet",
        "prompt_hint": (
            "Crisp unidirectional rotating bezel, luminous dial indices, substantial steel case "
            "presence, and articulated brushed steel links hugging the wrist contour."
        ),
    },
    "chronograph_metal": {
        "id": "chronograph_metal",
        "name": "Chronograph Metal",
        "case_profile": "sculpted chronograph case with tachymeter bezel and twin side pushers",
        "strap_material": "multi-link stainless steel bracelet",
        "prompt_hint": (
            "Preserve sharp sub-dials, tachymeter markings, and twin flank pushers on a "
            "structured steel bracelet with realistic metallic specular highlights."
        ),
    },
    "field_nato": {
        "id": "field_nato",
        "name": "Field NATO",
        "case_profile": "matte bead-blasted field watch case with legible Arabic numerals",
        "strap_material": "woven nylon NATO pull-through strap with steel keeper hardware",
        "prompt_hint": (
            "Utilitarian matte steel case resting cleanly on a woven nylon NATO strap with "
            "subtle fabric weave texture and matte metallic keepers."
        ),
    },
    "pilot_leather": {
        "id": "pilot_leather",
        "name": "Pilot Leather",
        "case_profile": "broad aviation case with prominent fluted onion crown and high-contrast dial",
        "strap_material": "thick riveted leather pilot strap with contrast stitching",
        "prompt_hint": (
            "High-contrast instrument dial, oversized crown detail, and thick riveted leather "
            "strap wrapping solidly around the wrist."
        ),
    },
    "minimalist_mesh": {
        "id": "minimalist_mesh",
        "name": "Minimalist Mesh",
        "case_profile": "ultra-thin minimalist round case with clean baton indices",
        "strap_material": "fine woven Milanese stainless steel mesh bracelet",
        "prompt_hint": (
            "Ultra-slim case profile and fluid fine-gauge Milanese steel mesh conforming "
            "tightly and smoothly to the wrist curve."
        ),
    },
    "gold_bracelet": {
        "id": "gold_bracelet",
        "name": "Gold Bracelet",
        "case_profile": "warm yellow or rose gold-tone polished case with integrated lugs",
        "strap_material": "polished and brushed gold-tone articulated metal bracelet",
        "prompt_hint": (
            "Warm metallic gold reflections matched naturally to the studio lighting without "
            "over-saturating adjacent skin tone, with crisp link articulation."
        ),
    },
    "smartwatch_silicone": {
        "id": "smartwatch_silicone",
        "name": "Smartwatch Silicone",
        "case_profile": "rounded rectangular aluminum or titanium smartwatch case with curved glass screen",
        "strap_material": "smooth matte fluoroelastomer sport silicone band",
        "prompt_hint": (
            "Clean rounded-rectangle smartwatch chassis with subtle glass screen reflection "
            "and a smooth matte silicone sport band fitting snugly around the wrist."
        ),
    },
}


def resolve_watch_style(style_id: str) -> Optional[Dict[str, Any]]:
    return WATCH_STYLES.get(str(style_id or "").strip())
