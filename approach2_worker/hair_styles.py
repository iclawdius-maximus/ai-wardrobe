"""Hairstyle catalog resolver (engine side) — mirrors the app's
features/hairstyles/hairstyle_catalog.json rows (25 shipped men's look-book
styles; v1 palette of 8 natural colorways). The worker bundle carries this
snapshot so a `head_render` job can resolve any hairstyle_id without
app/network dependency. The app catalog is the source of truth; ids, names,
and definitions must stay identically worded (tests assert exact parity).

Zero hairstyle exemplar photos are referenced — `head_render` uses
headshot-only conditioning + per-style prompt descriptors.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

HAIRSTYLES: Dict[str, Dict[str, Any]] = {
    "high_and_tight": {
        "id": "high_and_tight",
        "name": "High and Tight",
        "definition": (
            "Shaved or closely cut sides and back with slightly longer hair on top. "
            "A crisp, military-inspired low-maintenance cut."
        ),
    },
    "quiff": {
        "id": "quiff",
        "name": "Quiff",
        "definition": (
            "Voluminous top brushed up and back at the front with neat, tapered sides. "
            "A classic-modern hybrid of a pompadour and flattop."
        ),
    },
    "short_afro": {
        "id": "short_afro",
        "name": "Short Afro",
        "definition": (
            "Natural, low-maintenance cut with short, evenly rounded volume tailored "
            "for coily and curly textures."
        ),
    },
    "stylish_mess": {
        "id": "stylish_mess",
        "name": "Stylish Mess",
        "definition": (
            "Medium-length layered cut with purposefully tousled, piecey texture for "
            "a relaxed yet put-together casual look."
        ),
    },
    "classic_taper": {
        "id": "classic_taper",
        "name": "Classic Taper",
        "definition": (
            "Short sides that gradually taper down cleanly with subtle length and lift "
            "on top. Timeless and low-maintenance."
        ),
    },
    "long_lifted": {
        "id": "long_lifted",
        "name": "Long Lifted",
        "definition": (
            "Longer hair on top lifted and swept back for airy, healthy volume with "
            "balanced medium-short sides."
        ),
    },
    "hard_part": {
        "id": "hard_part",
        "name": "Hard Part",
        "definition": (
            "Clean shaved razor line defining a sharp side part paired with neatly "
            "combed-over top length."
        ),
    },
    "curtains": {
        "id": "curtains",
        "name": "Curtains",
        "definition": (
            "Longer bangs parted at the center or slight side that fall forward to "
            "frame both sides of the face."
        ),
    },
    "full_bodied_combover": {
        "id": "full_bodied_combover",
        "name": "Full Bodied Combover",
        "definition": (
            "Naturally wavy mid-length hair combed across the top for full volume, "
            "soft flow, and natural body."
        ),
    },
    "fringe": {
        "id": "fringe",
        "name": "Fringe",
        "definition": (
            "Longer textured layers swept forward across the forehead to form a bold, "
            "natural fringe over shorter sides."
        ),
    },
    "side_part": {
        "id": "side_part",
        "name": "Side Part",
        "definition": (
            "The timeless gentleman's cut featuring a clean natural side part, neatly "
            "tapered sides, and combed top."
        ),
    },
    "surfer_style": {
        "id": "surfer_style",
        "name": "Surfer Style",
        "definition": (
            "Effortless medium-to-long beachy waves with natural scrunched texture "
            "and relaxed, sun-kissed movement."
        ),
    },
    "crew_cut": {
        "id": "crew_cut",
        "name": "Crew Cut",
        "definition": (
            "Short, athletic military-adjacent classic with tightly tapered sides and "
            "slightly longer upright hair on top."
        ),
    },
    "pompadour": {
        "id": "pompadour",
        "name": "Pompadour",
        "definition": (
            "Short back and sides paired with a high, voluminous top swept smoothly "
            "up and back from the forehead."
        ),
    },
    "bro_flow": {
        "id": "bro_flow",
        "name": "Flow (Bro Flow)",
        "definition": (
            "Relaxed medium-to-long hair swept loosely back off the face, letting "
            "natural waves and movement fall freely."
        ),
    },
    "fade": {
        "id": "fade",
        "name": "Fade",
        "definition": (
            "Short sides and back seamlessly fading down to skin or stubble, "
            "highlighting clean contrast with length on top."
        ),
    },
    "mid_length": {
        "id": "mid_length",
        "name": "Mid Length",
        "definition": (
            "70s-inspired mid-length cut with layered, casually textured movement "
            "around the ears and crown."
        ),
    },
    "under_cut": {
        "id": "under_cut",
        "name": "Under Cut",
        "definition": (
            "Closely shaved sides and back disconnected from substantially longer "
            "hair on top; adaptable to straight, wavy, or curly hair."
        ),
    },
    "blow_out": {
        "id": "blow_out",
        "name": "Blow Out",
        "definition": (
            "Tapered temple fade on the sides paired with full, airy volume lifted "
            "up and back across the top."
        ),
    },
    "long_middle_part": {
        "id": "long_middle_part",
        "name": "Long Middle Part",
        "definition": (
            "Low-maintenance long hair parted cleanly down the middle with relaxed, "
            "rocker-inspired length framing the face."
        ),
    },
    "proper_curl": {
        "id": "proper_curl",
        "name": "Proper Curl",
        "definition": (
            "Defined natural curls with short, tapered back and sides and controlled "
            "length on top for an air-dried finish."
        ),
    },
    "slicked_back": {
        "id": "slicked_back",
        "name": "Slicked Back",
        "definition": (
            "Classic 1950s-inspired slicked-back style combed straight back from the "
            "forehead with crisp comb lines and natural sheen."
        ),
    },
    "long_and_textured": {
        "id": "long_and_textured",
        "name": "Long & Textured",
        "definition": (
            "Healthy long hair with layered, tousled texture that balances effortless "
            "movement with a put-together silhouette."
        ),
    },
    "faux_hawk": {
        "id": "faux_hawk",
        "name": "Faux Hawk",
        "definition": (
            "Short tapered sides framing a dramatic raised strip of textured hair "
            "through the center—bolder than a taper, softer than a mohawk."
        ),
    },
    "caesar": {
        "id": "caesar",
        "name": "Caesar",
        "definition": (
            "Short, uniform cut featuring a straight, horizontal cropped fringe "
            "across the forehead and a low-profile silhouette."
        ),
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
