"""Hairstyle catalog resolver (engine side) — mirrors the app's
features/hairstyles/hairstyle_catalog.json rows (6 shipped styles; v1
palette of 8 natural colorways). The worker bundle carries this snapshot
so a `head_render` job can resolve any hairstyle_id without app/network
dependency. The app catalog is the source of truth; ids + definitions
must stay identically worded (test asserts equality of id sets)."""

from __future__ import annotations

from typing import Any, Dict, Optional

HAIRSTYLES: Dict[str, Dict[str, Any]] = {
    "buzz": {
        "id": "buzz",
        "name": "Buzz",
        "definition": "uniform ~#1-#3 guard length all over, no taper artistry",
        "primary_exemplar": "assets/extra/hairstyles_male/buzz_2.jpg",
    },
    "crop_fade": {
        "id": "crop_fade",
        "name": "Crop Fade",
        "definition": "skin/low fade sides + blunt textured top w/ fringe",
        "primary_exemplar": "assets/extra/hairstyles_male/crop_fade_1.jpg",
    },
    "curtains": {
        "id": "curtains",
        "name": "Curtains",
        "definition": "center or slight-side part, face-framing falls L+R, ear-to-chin",
        "primary_exemplar": "assets/extra/hairstyles_male/curtains_5.jpg",
    },
    "man_bun_long": {
        "id": "man_bun_long",
        "name": "Man-Bun / Long Tied",
        "definition": "chin+ length, tied (bun/topknot/pony), or loose past shoulder",
        "primary_exemplar": "assets/extra/hairstyles_male/man_bun_long_1.jpg",
    },
    "textured_quiff": {
        "id": "textured_quiff",
        "name": "Textured Quiff",
        "definition": "volume swept up+back from forehead, tapered sides, 5-10cm top",
        "primary_exemplar": "assets/extra/hairstyles_male/textured_quiff_2.jpg",
    },
    "waves": {
        "id": "waves",
        "name": "Waves",
        "definition": "shoulder-length w/ visible S-curl/wave pattern, natural fall",
        "primary_exemplar": "assets/extra/hairstyles_male/waves_1.jpg",
    },
}

PALETTE = [
    "black",
    "dark_brown",
    "chestnut",
    "blonde",
    "auburn",
    "gray",
    "silver",
    "platinum",
]


def resolve_style(style_id: str) -> Optional[Dict[str, Any]]:
    return HAIRSTYLES.get(str(style_id or "").strip())
