"""Deterministic studio PBR renderer for AI Wardrobe (M-R1).

Replaces the strided matplotlib Poly3DCollection debug renderer with a true
Z-buffered, smooth-shaded PBR studio renderer supporting two backends that share
identical camera framing, 6-light softbox rig, role-based PBR material presets,
editorial cyclorama backdrop, grounded contact shadow, and ACES Narkowicz tone
mapping:

1. `pyrender` EGL primary (Colab L4 headless GPU):
   - Full-resolution triangle buffers (NO `faces[::step]` decimation)
   - Smooth vertex normals & glTF MetallicRoughness PBR materials
   - Directional shadow map (`RenderFlags.SHADOWS_DIRECTIONAL`)
   - 2x SSAA (`1440x1800`) downsampled via deterministic PIL `LANCZOS` to `720x900`

2. Deterministic PyTorch/NumPy Z-buffer PBR fallback (macOS / non-EGL CPU):
   - Full-resolution triangles rasterized via vectorized uint64 `(depth << 32) | tri`
     Z-buffer (`np.minimum.at` — associative, commutative, 100% bit-deterministic)
   - Smooth perspective-correct barycentric normal / color / UV interpolation
   - 9-tap deterministic PCF directional shadow map + grounded floor contact shadow
   - Cook-Torrance GGX specular + Lambert diffuse + fabric sheen + hemisphere & rim
   - Exact ACES Narkowicz tone map + 2x SSAA downsampled via PIL `LANCZOS`

Both backends write fixed PNG metadata (`Software: ai-wardrobe-studio-deterministic`)
so independent passes remain byte-identical for the M3b determinism hard gate.
"""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps, PngImagePlugin

STUDIO_PNG_SOFTWARE = "ai-wardrobe-studio-deterministic"
DEFAULT_TEXTURES_DIR = Path(__file__).resolve().parent / "assets" / "textures" / "v1"
_TEXTURE_CACHE: Dict[str, Any] = {}


def load_role_pbr_textures(role: str, textures_dir: Optional[Path] = None) -> Dict[str, Any]:
    """Load cached M-R3 procedural PBR normal/roughness maps for a material role."""
    tdir = Path(textures_dir) if textures_dir is not None else DEFAULT_TEXTURES_DIR
    role_map = {
        "skin": ("skin_micro_normal.png", "skin_roughness_atlas.png", 0.22, 6.0, 1.0),
        "tee": ("cotton_jersey_normal.png", "cotton_jersey_roughness.png", 0.65, 1.0, 1.0),
        "pants": ("denim_twill_normal.png", "denim_twill_roughness.png", 0.80, 1.0, 1.0),
        "jacket": ("wool_weave_normal.png", "wool_weave_roughness.png", 0.72, 1.0, 1.0),
        "garment": ("cotton_jersey_normal.png", "cotton_jersey_roughness.png", 0.60, 1.0, 1.0),
    }
    entry = role_map.get(role)
    if entry is None:
        return {}
    norm_name, rough_name, norm_scale, norm_uv_scale, rough_uv_scale = entry
    out: Dict[str, Any] = {
        "normal_scale": norm_scale,
        "normal_uv_scale": norm_uv_scale,
        "roughness_uv_scale": rough_uv_scale,
    }
    for key, fname, mode in (
        ("normal_image", norm_name, "RGB"),
        ("roughness_image", rough_name, "L"),
    ):
        fpath = tdir / fname
        if fpath.exists():
            ckey = str(fpath.resolve())
            if ckey not in _TEXTURE_CACHE:
                _TEXTURE_CACHE[ckey] = Image.open(fpath).convert(mode)
            out[key] = _TEXTURE_CACHE[ckey]
    return out

# Editorial Light Studio (#E8EAEF) and Dark Studio (#181B22) theme palettes
STUDIO_THEMES: Dict[str, Dict[str, Any]] = {
    "light": {
        "bg_hex": "#E8EAEF",
        "bg_rgb": (232, 234, 239),
        "wall_top": np.array([0.925, 0.933, 0.953], dtype=np.float32),
        "wall_mid": np.array([0.898, 0.908, 0.930], dtype=np.float32),
        "floor_near": np.array([0.858, 0.870, 0.896], dtype=np.float32),
        "floor_far": np.array([0.885, 0.896, 0.920], dtype=np.float32),
        "spot_lift": 0.045,
        "vignette": 0.055,
        "shadow_strength": 0.30,
        "plinth_color": np.array([0.74, 0.76, 0.80], dtype=np.float32),
        "header_bg": (232, 234, 239),
        "title_fg": (28, 34, 46),
        "subtitle_fg": (75, 85, 99),
        "border_rgb": (209, 214, 224),
        "hemi_sky": np.array([0.953, 0.965, 0.984], dtype=np.float32),
        "hemi_ground": np.array([0.36, 0.38, 0.43], dtype=np.float32),
        "hemi_intensity": 0.34,
    },
    "dark": {
        "bg_hex": "#181B22",
        "bg_rgb": (24, 27, 34),
        "wall_top": np.array([0.105, 0.118, 0.148], dtype=np.float32),
        "wall_mid": np.array([0.094, 0.106, 0.133], dtype=np.float32),
        "floor_near": np.array([0.075, 0.084, 0.108], dtype=np.float32),
        "floor_far": np.array([0.092, 0.102, 0.128], dtype=np.float32),
        "spot_lift": 0.032,
        "vignette": 0.040,
        "shadow_strength": 0.42,
        "plinth_color": np.array([0.18, 0.21, 0.27], dtype=np.float32),
        "header_bg": (24, 27, 34),
        "title_fg": (243, 244, 246),
        "subtitle_fg": (176, 184, 198),
        "border_rgb": (42, 48, 62),
        "hemi_sky": np.array([0.90, 0.93, 0.98], dtype=np.float32),
        "hemi_ground": np.array([0.14, 0.16, 0.21], dtype=np.float32),
        "hemi_intensity": 0.28,
    },
}

# Role-based PBR presets (matched to lib/rendering3d/materials.ts)
PBR_PRESETS: Dict[str, Dict[str, Any]] = {
    "skin": {
        "roughness": 0.58,
        "metallic": 0.0,
        "sheen": 0.22,
        "sheen_roughness": 0.65,
        "sheen_color": (0.961, 0.816, 0.737),
        "double_sided": False,
        "f0": 0.036,
    },
    "tee": {
        "roughness": 0.88,
        "metallic": 0.0,
        "sheen": 0.45,
        "sheen_roughness": 0.78,
        "sheen_color": (1.0, 1.0, 1.0),
        "double_sided": True,
        "f0": 0.030,
    },
    "pants": {
        "roughness": 0.82,
        "metallic": 0.0,
        "sheen": 0.30,
        "sheen_roughness": 0.70,
        "sheen_color": (0.90, 0.92, 0.96),
        "double_sided": True,
        "f0": 0.035,
    },
    "jacket": {
        "roughness": 0.72,
        "metallic": 0.02,
        "sheen": 0.25,
        "sheen_roughness": 0.68,
        "sheen_color": (0.95, 0.95, 0.95),
        "double_sided": True,
        "f0": 0.040,
    },
    "garment": {
        "roughness": 0.80,
        "metallic": 0.0,
        "sheen": 0.30,
        "sheen_roughness": 0.72,
        "sheen_color": (0.96, 0.96, 0.96),
        "double_sided": True,
        "f0": 0.035,
    },
}

# 6-light studio softbox rig in camera-anchored studio coordinates:
#   (right, up, back_toward_camera), color_linear_rgb, intensity, casts_shadow
STUDIO_SOFTBOX_RIG: Tuple[Dict[str, Any], ...] = (
    {
        "name": "key_main",
        "dir_cam": (0.56, 0.62, 0.55),
        "color": (1.000, 0.945, 0.885),  # #fff6ec warm studio key
        "intensity": 1.72,
        "casts_shadow": True,
    },
    {
        "name": "key_octabox_fill",
        "dir_cam": (0.24, 0.36, 0.90),
        "color": (1.000, 0.960, 0.915),
        "intensity": 0.32,
        "casts_shadow": False,
    },
    {
        "name": "cool_fill",
        "dir_cam": (-0.76, 0.32, 0.56),
        "color": (0.765, 0.865, 1.000),  # #dce9ff cool fill (~3:1 key:fill contrast)
        "intensity": 0.58,
        "casts_shadow": False,
    },
    {
        "name": "overhead_diffuser",
        "dir_cam": (0.00, 0.96, 0.28),
        "color": (0.935, 0.955, 0.990),
        "intensity": 0.28,
        "casts_shadow": False,
    },
    {
        "name": "rim_back_left",
        "dir_cam": (-0.52, 0.54, -0.66),
        "color": (1.000, 1.000, 1.000),  # #ffffff crisp silhouette rim
        "intensity": 0.95,
        "casts_shadow": False,
    },
    {
        "name": "rim_back_right",
        "dir_cam": (0.62, -0.22, -0.75),
        "color": (0.910, 0.935, 0.980),
        "intensity": 0.26,
        "casts_shadow": False,
    },
)


def aces_narkowicz(x: np.ndarray) -> np.ndarray:
    """ACES Filmic tone mapping curve (Krzysztof Narkowicz 2015)."""
    x = np.maximum(np.asarray(x, dtype=np.float32), 0.0)
    num = x * (2.51 * x + 0.03)
    den = x * (2.43 * x + 0.59) + 0.14
    return np.clip(num / np.maximum(den, 1e-6), 0.0, 1.0)


def srgb_to_linear(c: np.ndarray) -> np.ndarray:
    c = np.clip(np.asarray(c, dtype=np.float32), 0.0, 1.0)
    return np.where(c <= 0.04045, c / 12.92, np.power((c + 0.055) / 1.055, 2.4))


def linear_to_srgb(c: np.ndarray) -> np.ndarray:
    c = np.clip(np.asarray(c, dtype=np.float32), 0.0, 1.0)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * np.power(c, 1.0 / 2.4) - 0.055)


def parse_color_rgb(color: Any, default: Tuple[float, float, float] = (0.839, 0.749, 0.663)) -> np.ndarray:
    """Parse hex string or RGB/RGBA sequence into float32 sRGB [0, 1] triple."""
    if color is None:
        return np.asarray(default, dtype=np.float32)
    if isinstance(color, str):
        s = color.strip().lstrip("#")
        if len(s) == 3:
            s = "".join(ch * 2 for ch in s)
        if len(s) >= 6:
            r = int(s[0:2], 16) / 255.0
            g = int(s[2:4], 16) / 255.0
            b = int(s[4:6], 16) / 255.0
            return np.array([r, g, b], dtype=np.float32)
        return np.asarray(default, dtype=np.float32)
    arr = np.asarray(color, dtype=np.float32).ravel()
    if arr.size >= 3:
        rgb = arr[:3]
        if float(rgb.max()) > 1.0:
            rgb = rgb / 255.0
        return np.clip(rgb, 0.0, 1.0).astype(np.float32)
    return np.asarray(default, dtype=np.float32)


def infer_material_role(name: str = "", color_hex: str = "") -> str:
    """Infer PBR material role from mesh name (or fallback color heuristic)."""
    low = (name or "").lower()
    if any(tok in low for tok in ("anny", "mhr", "body", "skin", "mannequin")):
        return "skin"
    if any(tok in low for tok in ("tee", "shirt", "top", "tank")):
        return "tee"
    if any(tok in low for tok in ("pants", "pant", "jean", "trouser", "short", "legging")):
        return "pants"
    if any(tok in low for tok in ("jacket", "coat", "hoodie", "blazer", "outer")):
        return "jacket"
    if any(tok in low for tok in ("layer", "draped", "garment", "dress")):
        return "garment"
    # Fallback heuristic when callers omit mesh name (legacy m2/m3 render_specs)
    c = (color_hex or "").strip().lower()
    if c in ("#d6bfa9", "#d6c5b3", "#ceb29c"):
        return "skin"
    if c in ("#3b82f6", "#2563eb"):
        return "tee"
    if c in ("#334155", "#1e293b", "#475569"):
        return "pants"
    if c in ("#92400e", "#78350f"):
        return "jacket"
    return "garment"


def resolve_pbr_params(mesh_spec: Dict[str, Any]) -> Dict[str, Any]:
    """Resolve calibrated PBR parameters for a mesh_spec dict."""
    role = str(
        mesh_spec.get("role")
        or infer_material_role(str(mesh_spec.get("name", "")), str(mesh_spec.get("color", "")))
    )
    base = dict(PBR_PRESETS.get(role, PBR_PRESETS["garment"]))
    for key in ("roughness", "metallic", "sheen", "sheen_roughness", "double_sided", "f0"):
        if key in mesh_spec and mesh_spec[key] is not None:
            base[key] = mesh_spec[key]
    if "sheen_color" in mesh_spec and mesh_spec["sheen_color"] is not None:
        base["sheen_color"] = tuple(float(v) for v in parse_color_rgb(mesh_spec["sheen_color"]))
    base["role"] = role
    return base


def compute_smooth_vertex_normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Compute area-weighted smooth vertex normals deterministically in pure NumPy."""
    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    normals = np.zeros_like(v, dtype=np.float64)
    if len(v) == 0 or len(f) == 0:
        return normals.astype(np.float32)
    v0 = v[f[:, 0]]
    v1 = v[f[:, 1]]
    v2 = v[f[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)  # area-weighted (2 * area * unit_normal)
    for k in range(3):
        np.add.at(normals, f[:, k], fn)
    lens = np.linalg.norm(normals, axis=1, keepdims=True)
    safe = np.where(lens > 1e-12, normals / np.maximum(lens, 1e-12), np.array([0.0, 1.0, 0.0]))
    return safe.astype(np.float32)


def compute_studio_camera(
    all_verts: np.ndarray,
    azim_deg: float,
    elev_deg: float,
    width: int,
    height: int,
    fov_y_deg: float = 34.0,
) -> Dict[str, Any]:
    """Compute consistent perspective camera basis shared by pyrender & fallback."""
    pts = np.asarray(all_verts, dtype=np.float64)
    mins = pts.min(axis=0)
    maxs = pts.max(axis=0)
    center = 0.5 * (mins + maxs)
    ext = maxs - mins
    fig_h = max(float(ext[1]), 0.5)
    fig_w = max(float(ext[0]), 0.3)
    fig_d = max(float(ext[2]), 0.25)
    y_floor = float(mins[1])

    # Target slightly below vertical midpoint so head has clean headroom and feet show shadow
    target = np.array([center[0], y_floor + 0.49 * fig_h, center[2]], dtype=np.float64)

    aspect = float(width) / float(max(height, 1))
    fov_y_rad = math.radians(fov_y_deg)
    tan_half_y = math.tan(0.5 * fov_y_rad)
    tan_half_x = tan_half_y * aspect

    half_h_req = 0.5 * fig_h * 1.24
    half_w_req = 0.5 * max(fig_w, fig_d) * 1.26
    dist_y = half_h_req / tan_half_y
    dist_x = half_w_req / max(tan_half_x, 1e-4)
    dist = max(dist_y, dist_x) + 0.45 * max(fig_w, fig_d)

    az = math.radians(float(azim_deg))
    el = math.radians(float(elev_deg))
    cam_dir = np.array(
        [math.cos(el) * math.cos(az), math.sin(el), math.cos(el) * math.sin(az)],
        dtype=np.float64,
    )
    cam_dir /= max(float(np.linalg.norm(cam_dir)), 1e-8)
    cam_pos = target + dist * cam_dir

    forward = target - cam_pos
    forward /= max(float(np.linalg.norm(forward)), 1e-8)
    world_up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    right = np.cross(forward, world_up)
    rlen = float(np.linalg.norm(right))
    if rlen < 1e-6:
        right = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    else:
        right /= rlen
    up = np.cross(right, forward)
    up /= max(float(np.linalg.norm(up)), 1e-8)

    # OpenGL camera-to-world 4x4 matrix (columns = right, up, -forward, cam_pos)
    cam_pose = np.eye(4, dtype=np.float64)
    cam_pose[:3, 0] = right
    cam_pose[:3, 1] = up
    cam_pose[:3, 2] = -forward
    cam_pose[:3, 3] = cam_pos

    near = max(0.05, dist - 2.2 * fig_h)
    far = dist + 2.6 * fig_h
    fy = 1.0 / tan_half_y
    fx = fy / aspect

    return {
        "cam_pos": cam_pos,
        "target": target,
        "right": right,
        "up": up,
        "forward": forward,
        "cam_pose": cam_pose,
        "fov_y_rad": fov_y_rad,
        "fx": fx,
        "fy": fy,
        "near": near,
        "far": far,
        "dist": dist,
        "y_floor": y_floor,
        "fig_h": fig_h,
        "fig_radius": 0.5 * max(fig_w, fig_d),
        "center": center,
    }


def build_world_studio_lights(cam: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Transform the 6-light camera-anchored softbox rig into world space."""
    right = cam["right"]
    up = cam["up"]
    cam_back = -cam["forward"]
    world_lights: List[Dict[str, Any]] = []
    for spec in STUDIO_SOFTBOX_RIG:
        dx, dy, dz = spec["dir_cam"]
        d_world = dx * right + dy * up + dz * cam_back
        d_world = d_world / max(float(np.linalg.norm(d_world)), 1e-8)
        world_lights.append({
            "name": spec["name"],
            "dir_to_light": d_world.astype(np.float32),
            "color": np.asarray(spec["color"], dtype=np.float32),
            "intensity": float(spec["intensity"]),
            "casts_shadow": bool(spec["casts_shadow"]),
        })
    return world_lights


def render_cyclorama_backdrop(width: int, height: int, theme: str = "light") -> np.ndarray:
    """Generate a smooth studio seamless cyclorama plate in linear RGB [H, W, 3]."""
    cfg = STUDIO_THEMES.get(theme, STUDIO_THEMES["light"])
    y = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None]
    x = np.linspace(-1.0, 1.0, width, dtype=np.float32)[None, :]

    # Seamless studio paper curve: wall -> soft horizon cove -> floor
    cove_t = np.clip((y - 0.62) / 0.24, 0.0, 1.0)
    cove_smooth = cove_t * cove_t * (3.0 - 2.0 * cove_t)

    wall_t = np.clip(y / 0.72, 0.0, 1.0)
    wall_col = cfg["wall_top"][None, None, :] * (1.0 - wall_t[:, :, None]) + cfg["wall_mid"][None, None, :] * wall_t[:, :, None]

    floor_t = np.clip((y - 0.74) / 0.26, 0.0, 1.0)
    floor_col = cfg["floor_far"][None, None, :] * (1.0 - floor_t[:, :, None]) + cfg["floor_near"][None, None, :] * floor_t[:, :, None]

    srgb_bg = wall_col * (1.0 - cove_smooth[:, :, None]) + floor_col * cove_smooth[:, :, None]

    # Soft studio cyclorama spotlight with subtle warm key falloff behind subject + corner vignette
    r2_spot = (x * 0.92) ** 2 + ((y - 0.43) * 1.42) ** 2
    spot = np.exp(-1.65 * r2_spot) * float(cfg["spot_lift"])
    # Subtle warm studio key sweep from upper-right softbox
    r2_warm = ((x - 0.32) * 0.85) ** 2 + ((y - 0.28) * 1.15) ** 2
    warm_sweep = np.exp(-1.9 * r2_warm) * (float(cfg["spot_lift"]) * 0.45)
    warm_tint = np.array([1.0, 0.96, 0.90], dtype=np.float32)[None, None, :]
    r2_vig = x ** 2 + ((y - 0.5) * 1.8) ** 2
    vig = np.clip(r2_vig - 0.35, 0.0, 1.5) * float(cfg["vignette"])

    srgb_bg = np.clip(
        srgb_bg + spot[:, :, None] + warm_sweep[:, :, None] * warm_tint - vig[:, :, None],
        0.0,
        1.0,
    )
    return srgb_bg.astype(np.float32)


# Fixed 16-tap Poisson disc offsets inside the unit circle (deterministic M-R6 SSAO)
_SSAO_POISSON_16: Tuple[Tuple[float, float], ...] = (
    (-0.94201624, -0.39906216),
    ( 0.94558609, -0.76890725),
    (-0.09418410, -0.92938870),
    ( 0.34495938,  0.29387760),
    (-0.91588581,  0.45771432),
    (-0.81544232, -0.87912464),
    (-0.38277543,  0.27676845),
    ( 0.97484398,  0.75648379),
    ( 0.44323325, -0.97511554),
    ( 0.53742981, -0.47373420),
    (-0.26496911, -0.41893023),
    ( 0.79197514,  0.19090188),
    (-0.24188840,  0.99706507),
    (-0.81409955,  0.91437590),
    ( 0.19984126,  0.78641367),
    ( 0.14383161, -0.14100790),
)


def _apply_depth_ssao(
    lin_rgb: np.ndarray,
    depth_cam: np.ndarray,
    hit_mask: np.ndarray,
    cam: Dict[str, Any],
    strength: float = 0.30,
    radius_m: float = 0.035,
    bias_m: float = 0.004,
) -> np.ndarray:
    """Deterministic 16-tap Poisson-disc depth-buffer SSAO (M-R6).

    Adds soft contact darkening at collar-to-neck, sleeve-to-arm, waistband-to-tee,
    and underarm crevices. Strictly deterministic float32 NumPy (0 RNG).
    """
    if strength <= 0.0 or not np.any(hit_mask):
        return lin_rgb

    h, w = depth_cam.shape
    ys, xs = np.where(hit_mask)
    z0 = depth_cam[ys, xs].astype(np.float32)

    # Project world-space radius (35mm) to screen pixel radius per foreground pixel
    fy_px = float(cam["fy"]) * (0.5 * float(h))
    r_px = np.clip((float(radius_m) * fy_px) / np.maximum(z0, 0.25), 2.5, max(10.0, 0.03 * float(h)))

    # Deterministic per-pixel rotation angle from integer coordinate hash (16 discrete angles)
    rot_idx = ((xs.astype(np.int64) * 73856093) ^ (ys.astype(np.int64) * 19349663)) & 15
    angles = rot_idx.astype(np.float32) * np.float32(2.0 * math.pi / 16.0)
    cos_a = np.cos(angles)
    sin_a = np.sin(angles)

    occ = np.zeros(len(xs), dtype=np.float32)
    range_max = np.float32(radius_m * 3.5)
    bias = np.float32(bias_m)
    z_far_fill = np.float32(cam["far"] * 2.0)
    z_grid = np.where(hit_mask, depth_cam, z_far_fill).astype(np.float32)

    for ox, oy in _SSAO_POISSON_16:
        rx = (np.float32(ox) * cos_a - np.float32(oy) * sin_a) * r_px
        ry = (np.float32(ox) * sin_a + np.float32(oy) * cos_a) * r_px
        sx = np.clip(np.round(xs + rx).astype(np.int64), 0, w - 1)
        sy = np.clip(np.round(ys + ry).astype(np.int64), 0, h - 1)

        zs = z_grid[sy, sx]
        # Neighbor is closer to camera than center pixel -> occludes center
        dz = z0 - zs
        is_occ = (dz > bias) & (dz < range_max)
        # Smooth distance range attenuation
        range_w = np.clip(1.0 - dz / range_max, 0.0, 1.0)
        occ += np.where(is_occ, range_w, 0.0).astype(np.float32)

    occ = np.clip(occ / np.float32(len(_SSAO_POISSON_16)), 0.0, 1.0)
    # Mild smoothstep to emphasize crevices without muddying flat surfaces
    occ = occ * occ * (np.float32(3.0) - np.float32(2.0) * occ)
    ao_factor = np.clip(np.float32(1.0) - np.float32(strength) * occ, 0.55, 1.0)

    out = lin_rgb.copy()
    out[ys, xs] *= ao_factor[:, None]
    return out


def _apply_linear_bloom(
    lin_rgb: np.ndarray,
    sigma_frac: float = 0.012,
    threshold: float = 0.90,
    mix: float = 0.07,
) -> np.ndarray:
    """Subtle deterministic linear highlight bloom before ACES tone mapping (M-R6)."""
    if mix <= 0.0:
        return lin_rgb
    h = lin_rgb.shape[0]
    sigma = max(1.0, float(sigma_frac) * float(h))
    lum = (
        np.float32(0.2126) * lin_rgb[:, :, 0]
        + np.float32(0.7152) * lin_rgb[:, :, 1]
        + np.float32(0.0722) * lin_rgb[:, :, 2]
    )
    knee = np.float32(0.08)
    soft = np.clip((lum - np.float32(threshold) + knee) / np.float32(2.0 * knee), 0.0, 1.0)
    contrib = np.maximum(lum - np.float32(threshold), np.float32(0.0)) + soft * soft * knee
    scale = contrib / np.maximum(lum, np.float32(1e-5))
    bright = (lin_rgb * scale[:, :, None]).astype(np.float32)

    if float(bright.max()) <= 1e-5:
        return lin_rgb

    try:
        from scipy.ndimage import gaussian_filter

        blurred = np.stack(
            [gaussian_filter(bright[:, :, c], sigma=sigma, mode="nearest") for c in range(3)],
            axis=2,
        ).astype(np.float32)
    except Exception:
        # Pure-PIL deterministic GaussianBlur fallback
        from PIL import ImageFilter

        bright_u8 = np.round(np.clip(bright, 0.0, 1.0) * 255.0).astype(np.uint8)
        blurred = (
            np.asarray(
                Image.fromarray(bright_u8, mode="RGB").filter(ImageFilter.GaussianBlur(radius=sigma)),
                dtype=np.float32,
            )
            / np.float32(255.0)
        )

    return (lin_rgb + np.float32(mix) * blurred).astype(np.float32)


def _apply_editorial_grade(srgb_img: np.ndarray, contrast_strength: float = 0.08) -> np.ndarray:
    """Deterministic float32 editorial S-curve + clean neutral white point (M-R6)."""
    x = np.clip(np.asarray(srgb_img, dtype=np.float32), 0.0, 1.0)
    # Gentle smoothstep contrast S-curve mixed at contrast_strength
    scurve = x * x * (np.float32(3.0) - np.float32(2.0) * x)
    graded = x * np.float32(1.0 - contrast_strength) + scurve * np.float32(contrast_strength)
    # Clean neutral white point micro-balance (preserves studio gray neutrality)
    return np.clip(graded, 0.0, 1.0).astype(np.float32)


def _rasterize_triangles_zbuffer(
    x_px: np.ndarray,
    y_px: np.ndarray,
    z_norm: np.ndarray,
    width: int,
    height: int,
    cull_mask: Optional[np.ndarray] = None,
    chunk_pixels: int = 600_000,
) -> np.ndarray:
    """Deterministic vectorized uint64 Z-buffer rasterizer.

    Args:
        x_px, y_px: float64 [F, 3] screen pixel coordinates for each triangle
        z_norm: float64 [F, 3] monotonically increasing depth in [0, 1]
        cull_mask: optional bool [F] mask of triangles to rasterize

    Returns:
        z_tri_buf: uint64 [height * width] where high 32 bits = quantized depth
        and low 32 bits = winning triangle index (0xFFFFFFFFFFFFFFFF = empty).
    """
    n_tris = len(x_px)
    z_tri_buf = np.full(height * width, np.uint64(0xFFFFFFFFFFFFFFFF), dtype=np.uint64)
    if n_tris == 0:
        return z_tri_buf

    x0, x1, x2 = x_px[:, 0], x_px[:, 1], x_px[:, 2]
    y0, y1, y2 = y_px[:, 0], y_px[:, 1], y_px[:, 2]

    area = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
    valid = np.abs(area) > 1e-6
    if cull_mask is not None:
        valid &= cull_mask
    # Reject triangles completely behind near or beyond far
    valid &= (z_norm.min(axis=1) >= 0.0) & (z_norm.max(axis=1) <= 1.0)

    xmin = np.floor(np.minimum(np.minimum(x0, x1), x2)).astype(np.int64)
    xmax = np.ceil(np.maximum(np.maximum(x0, x1), x2)).astype(np.int64)
    ymin = np.floor(np.minimum(np.minimum(y0, y1), y2)).astype(np.int64)
    ymax = np.ceil(np.maximum(np.maximum(y0, y1), y2)).astype(np.int64)

    xmin = np.clip(xmin, 0, width - 1)
    xmax = np.clip(xmax, 0, width - 1)
    ymin = np.clip(ymin, 0, height - 1)
    ymax = np.clip(ymax, 0, height - 1)

    bw = xmax - xmin + 1
    bh = ymax - ymin + 1
    valid &= (bw > 0) & (bh > 0)
    # Clip extreme out-of-frame degenerate boxes
    box_area = np.where(valid, bw * bh, 0)
    valid &= box_area > 0

    tri_ids = np.where(valid)[0]
    if len(tri_ids) == 0:
        return z_tri_buf

    areas_sel = box_area[tri_ids]
    cum_pixels = np.cumsum(areas_sel)
    total_candidates = int(cum_pixels[-1])
    if total_candidates == 0:
        return z_tri_buf

    # Process in deterministic contiguous chunks bounded by chunk_pixels
    start_idx = 0
    n_sel = len(tri_ids)
    scale_u32 = float((1 << 32) - 2)

    while start_idx < n_sel:
        base_cum = int(cum_pixels[start_idx - 1]) if start_idx > 0 else 0
        target_cum = base_cum + chunk_pixels
        end_idx = int(np.searchsorted(cum_pixels, target_cum, side="right"))
        if end_idx <= start_idx:
            end_idx = start_idx + 1

        chunk_tris = tri_ids[start_idx:end_idx]
        chunk_areas = areas_sel[start_idx:end_idx]
        c_bw = bw[chunk_tris]
        c_xmin = xmin[chunk_tris]
        c_ymin = ymin[chunk_tris]

        total_c = int(chunk_areas.sum())
        rep_idx = np.repeat(np.arange(len(chunk_tris), dtype=np.int64), chunk_areas)
        offsets = np.zeros(len(chunk_tris), dtype=np.int64)
        if len(chunk_tris) > 1:
            offsets[1:] = np.cumsum(chunk_areas[:-1])
        local = np.arange(total_c, dtype=np.int64) - np.repeat(offsets, chunk_areas)

        bw_rep = c_bw[rep_idx]
        px = c_xmin[rep_idx] + (local % bw_rep)
        py = c_ymin[rep_idx] + (local // bw_rep)
        t_rep = chunk_tris[rep_idx]

        # Pixel center evaluation (+0.5)
        fx = px.astype(np.float64) + 0.5
        fy = py.astype(np.float64) + 0.5

        tx0, tx1, tx2 = x0[t_rep], x1[t_rep], x2[t_rep]
        ty0, ty1, ty2 = y0[t_rep], y1[t_rep], y2[t_rep]
        inv_a = 1.0 / area[t_rep]

        w0 = ((tx1 - fx) * (ty2 - fy) - (tx2 - fx) * (ty1 - fy)) * inv_a
        w1 = ((tx2 - fx) * (ty0 - fy) - (tx0 - fx) * (ty2 - fy)) * inv_a
        w2 = 1.0 - w0 - w1

        inside = (w0 >= -1e-5) & (w1 >= -1e-5) & (w2 >= -1e-5)
        if np.any(inside):
            px_in = px[inside]
            py_in = py[inside]
            t_in = t_rep[inside]
            w0_in = w0[inside]
            w1_in = w1[inside]
            w2_in = w2[inside]

            z_in = w0_in * z_norm[t_in, 0] + w1_in * z_norm[t_in, 1] + w2_in * z_norm[t_in, 2]
            z_clip = np.clip(z_in, 0.0, 1.0)
            z_u32 = np.floor(z_clip * scale_u32).astype(np.uint64)
            key = (z_u32 << np.uint64(32)) | t_in.astype(np.uint64)
            pix_flat = py_in * width + px_in
            np.minimum.at(z_tri_buf, pix_flat, key)

        start_idx = end_idx

    return z_tri_buf


def _build_key_shadow_map(
    world_verts: np.ndarray,
    faces: np.ndarray,
    key_dir_to_light: np.ndarray,
    center: np.ndarray,
    fig_h: float,
    fig_radius: float,
    map_size: int = 512,
) -> Dict[str, Any]:
    """Rasterize a deterministic orthographic shadow map from the Key Softbox."""
    l_dir = np.asarray(key_dir_to_light, dtype=np.float64)
    l_dir /= max(float(np.linalg.norm(l_dir)), 1e-8)
    world_up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    if abs(float(np.dot(l_dir, world_up))) > 0.98:
        world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    l_right = np.cross(world_up, l_dir)
    l_right /= max(float(np.linalg.norm(l_right)), 1e-8)
    l_up = np.cross(l_dir, l_right)
    l_up /= max(float(np.linalg.norm(l_up)), 1e-8)

    rel = world_verts.astype(np.float64) - center[None, :]
    lx = rel @ l_right
    ly = rel @ l_up
    # Depth increases going away from light (along -l_dir)
    lz = -(rel @ l_dir)

    half_ext = max(0.75 * fig_h, 1.35 * fig_radius, 0.9)
    z_min = float(lz.min()) - 0.15
    z_max = float(lz.max()) + 0.45
    z_span = max(z_max - z_min, 0.5)

    sx = (lx / half_ext * 0.5 + 0.5) * float(map_size)
    sy = (0.5 - ly / half_ext * 0.5) * float(map_size)
    sz = (lz - z_min) / z_span

    z_tri_buf = _rasterize_triangles_zbuffer(
        sx[faces], sy[faces], sz[faces], map_size, map_size
    )
    depth_u32 = (z_tri_buf >> np.uint64(32)).astype(np.uint64)
    empty = z_tri_buf == np.uint64(0xFFFFFFFFFFFFFFFF)
    depth_map = np.where(
        empty,
        1.0,
        depth_u32.astype(np.float64) / float((1 << 32) - 2),
    ).reshape(map_size, map_size)

    return {
        "depth_map": depth_map.astype(np.float32),
        "l_dir": l_dir,
        "l_right": l_right,
        "l_up": l_up,
        "center": center,
        "half_ext": half_ext,
        "z_min": z_min,
        "z_span": z_span,
        "map_size": map_size,
    }


def _sample_shadow_pcf9(
    points_world: np.ndarray,
    normals_world: Optional[np.ndarray],
    smap: Dict[str, Any],
    bias: float = 0.0045,
    normal_bias: float = 0.014,
    spread: int = 1,
) -> np.ndarray:
    """Evaluate deterministic PCF shadow visibility in [0, 1]."""
    pts = np.asarray(points_world, dtype=np.float64)
    if normals_world is not None:
        pts = pts + np.asarray(normals_world, dtype=np.float64) * normal_bias
    rel = pts - smap["center"][None, :]
    lx = rel @ smap["l_right"]
    ly = rel @ smap["l_up"]
    lz = -(rel @ smap["l_dir"])

    ms = int(smap["map_size"])
    u = (lx / smap["half_ext"] * 0.5 + 0.5) * float(ms)
    v = (0.5 - ly / smap["half_ext"] * 0.5) * float(ms)
    z = (lz - smap["z_min"]) / smap["z_span"]

    depth_map = smap["depth_map"]
    margin = float(max(1, spread)) * 2.0 + 0.5
    in_bounds = (
        (u >= margin)
        & (u < ms - margin)
        & (v >= margin)
        & (v < ms - margin)
        & (z >= 0.0)
        & (z <= 1.0)
    )
    vis = np.ones(len(pts), dtype=np.float32)
    if not np.any(in_bounds):
        return vis

    ui = np.floor(u[in_bounds]).astype(np.int64)
    vi = np.floor(v[in_bounds]).astype(np.int64)
    z_cmp = (z[in_bounds] - bias).astype(np.float32)

    lit_acc = np.zeros(len(ui), dtype=np.float32)
    if spread <= 1:
        taps = (
            (-1, -1, 1.0), (0, -1, 2.0), (1, -1, 1.0),
            (-1,  0, 2.0), (0,  0, 4.0), (1,  0, 2.0),
            (-1,  1, 1.0), (0,  1, 2.0), (1,  1, 1.0),
        )
        w_sum = 16.0
    else:
        # Softbox penumbra 5x5 Gaussian kernel for studio floor cast shadow
        s = int(spread)
        taps = (
            (-2 * s, -2 * s, 1.0), (-s, -2 * s, 2.0), (0, -2 * s, 3.0), (s, -2 * s, 2.0), (2 * s, -2 * s, 1.0),
            (-2 * s, -s,     2.0), (-s, -s,     4.0), (0, -s,     6.0), (s, -s,     4.0), (2 * s, -s,     2.0),
            (-2 * s,  0,     3.0), (-s,  0,     6.0), (0,  0,     8.0), (s,  0,     6.0), (2 * s,  0,     3.0),
            (-2 * s,  s,     2.0), (-s,  s,     4.0), (0,  s,     6.0), (s,  s,     4.0), (2 * s,  s,     2.0),
            (-2 * s,  2 * s, 1.0), (-s,  2 * s, 2.0), (0,  2 * s, 3.0), (s,  2 * s, 2.0), (2 * s,  2 * s, 1.0),
        )
        w_sum = 80.0
    for dx, dy, wt in taps:
        d_s = depth_map[vi + dy, ui + dx]
        lit_acc += np.where(z_cmp <= d_s, wt, 0.0).astype(np.float32)
    vis[in_bounds] = lit_acc / np.float32(w_sum)
    return vis


def _compute_triangle_tangents(
    verts: np.ndarray,
    faces: np.ndarray,
    uvs: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute per-triangle unit tangent T and bitangent sign for OpenGL +Y tangent-space normal maps."""
    p0 = verts[faces[:, 0]].astype(np.float64)
    p1 = verts[faces[:, 1]].astype(np.float64)
    p2 = verts[faces[:, 2]].astype(np.float64)
    u0 = uvs[faces[:, 0]].astype(np.float64)
    u1 = uvs[faces[:, 1]].astype(np.float64)
    u2 = uvs[faces[:, 2]].astype(np.float64)

    dp1 = p1 - p0
    dp2 = p2 - p0
    du1 = u1[:, 0] - u0[:, 0]
    dv1 = u1[:, 1] - u0[:, 1]
    du2 = u2[:, 0] - u0[:, 0]
    dv2 = u2[:, 1] - u0[:, 1]

    det = du1 * dv2 - du2 * dv1
    valid = np.abs(det) > 1e-10
    inv_det = np.where(valid, 1.0 / np.where(valid, det, 1.0), 0.0)

    t_raw = (dp1 * dv2[:, None] - dp2 * dv1[:, None]) * inv_det[:, None]
    b_raw = (dp2 * du1[:, None] - dp1 * du2[:, None]) * inv_det[:, None]

    t_len = np.linalg.norm(t_raw, axis=1, keepdims=True)
    # Deterministic fallback tangent when UV is degenerate or constant
    fb_t = np.broadcast_to(np.array([[1.0, 0.0, 0.0]], dtype=np.float64), t_raw.shape)
    T = np.where(t_len > 1e-8, t_raw / np.maximum(t_len, 1e-8), fb_t)

    fn = np.cross(dp1, dp2)
    fn_len = np.linalg.norm(fn, axis=1, keepdims=True)
    fn = np.where(fn_len > 1e-12, fn / np.maximum(fn_len, 1e-12), np.array([0.0, 0.0, 1.0]))
    sign = np.where(np.sum(np.cross(fn, T) * b_raw, axis=1) < 0.0, -1.0, 1.0)
    return T.astype(np.float32), sign.astype(np.float32)


def _sample_texture_bilinear(tex_arr: np.ndarray, uv: np.ndarray) -> np.ndarray:
    """Deterministically bilinear-sample an [H, W, C] float32 texture with repeat wrap."""
    h, w = tex_arr.shape[:2]
    u = np.mod(uv[:, 0], 1.0) * float(w - 1)
    v = np.mod(1.0 - uv[:, 1], 1.0) * float(h - 1)  # glTF UV origin top-left / standard flip
    x0 = np.floor(u).astype(np.int64)
    y0 = np.floor(v).astype(np.int64)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    fx = (u - x0).astype(np.float32)[:, None]
    fy = (v - y0).astype(np.float32)[:, None]

    c00 = tex_arr[y0, x0]
    c10 = tex_arr[y0, x1]
    c01 = tex_arr[y1, x0]
    c11 = tex_arr[y1, x1]
    if c00.ndim == 1:
        fx = fx[:, 0]
        fy = fy[:, 0]
    return (c00 * (1.0 - fx) + c10 * fx) * (1.0 - fy) + (c01 * (1.0 - fx) + c11 * fx) * fy


def _apply_grounded_floor_shadow(
    bg_srgb: np.ndarray,
    cam: Dict[str, Any],
    all_verts: np.ndarray,
    smap: Optional[Dict[str, Any]],
    theme: str,
) -> Tuple[np.ndarray, np.ndarray]:
    """Composite soft studio contact shadow + cast shadow + plinth ring on y = y_floor.

    Returns:
        bg_with_shadow_srgb: float32 [H, W, 3] in sRGB [0, 1]
        floor_z_cam: float32 [H, W] positive camera-space depth of floor plane (+inf above horizon)
    """
    h, w = bg_srgb.shape[:2]
    cfg = STUDIO_THEMES.get(theme, STUDIO_THEMES["light"])
    out = bg_srgb.copy()

    # Camera ray directions per pixel
    px = (np.arange(w, dtype=np.float64) + 0.5) / float(w) * 2.0 - 1.0
    py = 1.0 - (np.arange(h, dtype=np.float64) + 0.5) / float(h) * 2.0
    xx, yy = np.meshgrid(px, py)
    rx = xx / cam["fx"]
    ry = yy / cam["fy"]
    ray_dir = (
        cam["forward"][None, None, :]
        + rx[:, :, None] * cam["right"][None, None, :]
        + ry[:, :, None] * cam["up"][None, None, :]
    )

    y_floor = float(cam["y_floor"])
    cam_pos = cam["cam_pos"]
    denom = ray_dir[:, :, 1]
    valid = denom < -1e-4
    t_hit = np.where(valid, (y_floor - cam_pos[1]) / np.where(valid, denom, -1.0), -1.0)
    valid &= (t_hit > 0.05) & (t_hit < cam["far"] * 1.4)

    floor_z = np.full((h, w), np.inf, dtype=np.float32)
    if not np.any(valid):
        return out, floor_z

    hit_x = cam_pos[0] + t_hit[valid] * ray_dir[valid, 0]
    hit_z = cam_pos[2] + t_hit[valid] * ray_dir[valid, 2]
    hit_pts = np.stack([hit_x, np.full_like(hit_x, y_floor), hit_z], axis=1)
    # Camera-space forward depth of floor hit points
    rel_cam = hit_pts - cam_pos[None, :]
    floor_z[valid] = (rel_cam @ cam["forward"]).astype(np.float32)

    # 1. Soft radial contact shadow under feet & stance
    fig_h = cam["fig_h"]
    feet_mask = all_verts[:, 1] <= (y_floor + 0.075 * fig_h)
    feet_pts = all_verts[feet_mask] if np.any(feet_mask) else all_verts
    # Subsample feet deterministically (max 120 points) for fast smooth ambient contact field
    if len(feet_pts) > 120:
        stride = max(1, len(feet_pts) // 120)
        feet_pts = feet_pts[::stride]

    # Distance from each floor hit to nearest foot cluster (in XZ)
    fx_c = float(cam["center"][0])
    fz_c = float(cam["center"][2])
    r_center2 = (hit_x - fx_c) ** 2 + (hit_z - fz_c) ** 2
    near_stage = r_center2 < (1.45 * fig_h) ** 2

    shadow_occ = np.zeros(len(hit_pts), dtype=np.float32)
    if np.any(near_stage):
        hx_n = hit_x[near_stage]
        hz_n = hit_z[near_stage]
        dx = hx_n[:, None] - feet_pts[None, :, 0]
        dz = hz_n[:, None] - feet_pts[None, :, 2]
        min_d2 = (dx * dx + dz * dz).min(axis=1)
        # Tight dark sole contact + broader soft studio bounce occlusion
        sole_occ = 0.58 * np.exp(-min_d2 / (0.065 ** 2))
        broad_occ = 0.28 * np.exp(-min_d2 / (0.24 ** 2))
        occ_n = np.clip(sole_occ + broad_occ, 0.0, 0.78).astype(np.float32)

        # 2. Directional cast shadow from key softbox shadow map onto floor (wide softbox penumbra)
        if smap is not None:
            floor_n = np.zeros((len(hx_n), 3), dtype=np.float64)
            floor_n[:, 1] = 1.0
            vis_key = _sample_shadow_pcf9(
                hit_pts[near_stage], floor_n, smap, bias=0.0025, normal_bias=0.004, spread=3
            )
            cast_fade = np.exp(-r_center2[near_stage] / ((0.55 * fig_h) ** 2))
            cast_occ = (1.0 - vis_key) * 0.34 * cast_fade.astype(np.float32)
            occ_n = np.clip(np.maximum(occ_n, cast_occ) + 0.25 * np.minimum(occ_n, cast_occ), 0.0, 0.85)

        shadow_occ[near_stage] = occ_n

    # 3. Subtle studio plinth ring grounding the subject
    r_plinth = np.sqrt(r_center2)
    plinth_r = max(0.46, float(cam["fig_radius"]) * 1.18)
    ring_band = np.exp(-((r_plinth - plinth_r) / 0.010) ** 2).astype(np.float32) * 0.24

    strength = float(cfg["shadow_strength"])
    bg_lin = srgb_to_linear(out[valid])
    bg_lin *= (1.0 - shadow_occ[:, None] * strength)
    plinth_lin = srgb_to_linear(cfg["plinth_color"])[None, :]
    bg_lin = bg_lin * (1.0 - ring_band[:, None]) + plinth_lin * ring_band[:, None]
    out[valid] = linear_to_srgb(bg_lin)

    return out, floor_z


def _ggx_shade_pixels(
    pos_w: np.ndarray,
    norm_w: np.ndarray,
    albedo_lin: np.ndarray,
    roughness: np.ndarray,
    metallic: np.ndarray,
    sheen: np.ndarray,
    sheen_rough: np.ndarray,
    sheen_col_lin: np.ndarray,
    f0_dielectric: np.ndarray,
    cam_pos: np.ndarray,
    world_lights: Sequence[Dict[str, Any]],
    smap: Optional[Dict[str, Any]],
    theme: str,
    y_floor: float,
    fig_h: float,
) -> np.ndarray:
    """Cook-Torrance GGX + Lambert + Charlie cloth sheen + Hemisphere + PCF shadows."""
    cfg = STUDIO_THEMES.get(theme, STUDIO_THEMES["light"])
    N = norm_w / np.maximum(np.linalg.norm(norm_w, axis=1, keepdims=True), 1e-6)
    V = cam_pos[None, :].astype(np.float32) - pos_w
    V /= np.maximum(np.linalg.norm(V, axis=1, keepdims=True), 1e-6)

    NdotV = np.clip(np.sum(N * V, axis=1), 1e-4, 1.0)
    r = np.clip(roughness, 0.08, 0.98)
    a = r * r
    a2 = a * a
    k_g = ((r + 1.0) ** 2) / 8.0

    # Base reflectance F0
    f0_d = f0_dielectric[:, None]
    F0 = f0_d * (1.0 - metallic[:, None]) + albedo_lin * metallic[:, None]
    diffuse_albedo = albedo_lin * (1.0 - metallic[:, None]) / np.float32(math.pi)

    # Subtle vertical ambient occlusion near floor + upward normal exposure
    h_frac = np.clip((pos_w[:, 1] - y_floor) / max(fig_h, 0.5), 0.0, 1.0)
    floor_ao = 0.86 + 0.14 * np.clip(h_frac / 0.14, 0.0, 1.0)

    # Hemisphere studio ambient + soft specular environment approximation
    hemi_t = np.clip(0.5 * N[:, 1] + 0.5, 0.0, 1.0)[:, None]
    sky_lin = srgb_to_linear(cfg["hemi_sky"])[None, :]
    gnd_lin = srgb_to_linear(cfg["hemi_ground"])[None, :]
    hemi_rad = (gnd_lin * (1.0 - hemi_t) + sky_lin * hemi_t) * np.float32(cfg["hemi_intensity"])

    # Approximate studio IBL specular reflection (sky/ground lookup along reflection vector R)
    R = 2.0 * NdotV[:, None] * N - V
    env_t = np.clip(0.5 * R[:, 1] + 0.5, 0.0, 1.0)[:, None]
    env_rad = (gnd_lin * (1.0 - env_t) + sky_lin * env_t) * np.float32(cfg["hemi_intensity"] * 1.15)
    fresnel_env = F0 + (np.maximum(1.0 - r[:, None], F0) - F0) * np.power(1.0 - NdotV[:, None], 5.0)

    color_lin = (albedo_lin * (1.0 - metallic[:, None]) * hemi_rad + env_rad * fresnel_env) * floor_ao[:, None]

    # Soft sheen ambient grazing boost (fabric velvet/cotton scatter)
    grazing = np.power(1.0 - NdotV, 3.0)
    color_lin += (
        sheen[:, None]
        * sheen_col_lin
        * (0.14 * grazing[:, None])
        * hemi_rad
    )

    # Precompute Key Softbox shadow visibility once for shadow-casting light
    key_vis: Optional[np.ndarray] = None
    if smap is not None:
        raw_vis = _sample_shadow_pcf9(pos_w, N, smap, bias=0.0045, normal_bias=0.013)
        # Soften shadow floor so dark areas retain studio bounce (never pitch black)
        key_vis = 0.28 + 0.72 * raw_vis

    for light in world_lights:
        L = light["dir_to_light"][None, :]
        NdotL = np.sum(N * L, axis=1)
        # Subtle wrap diffuse for organic skin/cloth falloff
        lit_mask = NdotL > 0.0
        if not np.any(lit_mask):
            continue

        NdotL_pos = np.clip(NdotL, 0.0, 1.0)
        H = V + L
        H /= np.maximum(np.linalg.norm(H, axis=1, keepdims=True), 1e-6)
        NdotH = np.clip(np.sum(N * H, axis=1), 0.0, 1.0)
        VdotH = np.clip(np.sum(V * H, axis=1), 0.0, 1.0)

        # GGX normal distribution D
        denom_d = (NdotH * NdotH) * (a2 - 1.0) + 1.0
        D = a2 / np.maximum(np.float32(math.pi) * denom_d * denom_d, 1e-6)

        # Smith GGX geometry G
        g_v = NdotV / np.maximum(NdotV * (1.0 - k_g) + k_g, 1e-5)
        g_l = NdotL_pos / np.maximum(NdotL_pos * (1.0 - k_g) + k_g, 1e-5)
        G = g_v * g_l

        # Schlick Fresnel F
        F = F0 + (1.0 - F0) * np.power(1.0 - VdotH[:, None], 5.0)
        spec = (D * G)[:, None] * F / np.maximum(4.0 * NdotV * NdotL_pos + 1e-4, 1e-4)[:, None]

        # Charlie-inspired micro-fiber sheen lobe for cotton / twill
        inv_sr = 1.0 / np.maximum(sheen_rough * sheen_rough, 0.08)
        sin2_h = np.maximum(1.0 - NdotH * NdotH, 1e-5)
        d_sheen = (2.0 + inv_sr) * np.power(sin2_h, 0.5 * inv_sr) / np.float32(2.0 * math.pi)
        sheen_term = sheen[:, None] * sheen_col_lin * (d_sheen / np.maximum(4.0 * (NdotL_pos + NdotV - NdotL_pos * NdotV), 0.25))[:, None] * 0.35

        kD = 1.0 - F
        radiance = light["color"][None, :] * np.float32(light["intensity"])
        contrib = (kD * diffuse_albedo + spec + sheen_term) * radiance * NdotL_pos[:, None]

        if light["casts_shadow"] and key_vis is not None:
            contrib *= key_vis[:, None]

        color_lin += contrib

    return color_lin.astype(np.float32)


def _render_panel_torch_pbr_core(
    panel: Dict[str, Any],
    width: int,
    height: int,
    ssaa: int = 2,
    theme: str = "light",
    return_gbuffers: bool = False,
    enable_ssao: bool = True,
    enable_bloom: bool = True,
    enable_grade: bool = True,
) -> Tuple[Image.Image, Optional[Dict[str, Any]]]:
    """Deterministic PyTorch/NumPy Z-buffer PBR studio panel renderer with M-R6 post
    and optional M-R7a G-buffer extraction."""
    ssaa = max(1, int(ssaa))
    rw = width * ssaa
    rh = height * ssaa

    meshes = panel.get("meshes", [])
    bg_srgb = render_cyclorama_backdrop(rw, rh, theme=theme)
    if not meshes:
        img = Image.fromarray(np.round(np.clip(bg_srgb, 0.0, 1.0) * 255.0).astype(np.uint8), mode="RGB")
        out_img = img.resize((width, height), Image.Resampling.LANCZOS) if ssaa > 1 else img
        return out_img, None

    # Concatenate all meshes into unified deterministic buffers while preserving per-mesh PBR & textures
    v_list: List[np.ndarray] = []
    n_list: List[np.ndarray] = []
    f_list: List[np.ndarray] = []
    vc_list: List[np.ndarray] = []
    uv_list: List[np.ndarray] = []
    tri_mesh_id_list: List[np.ndarray] = []
    mesh_records: List[Dict[str, Any]] = []

    v_offset = 0
    for m_idx, mspec in enumerate(meshes):
        v = np.asarray(mspec["vertices"], dtype=np.float32)
        f = np.asarray(mspec["faces"], dtype=np.int64)
        if len(v) == 0 or len(f) == 0:
            continue

        if mspec.get("normals") is not None and len(mspec["normals"]) == len(v):
            n = np.asarray(mspec["normals"], dtype=np.float32)
        else:
            n = compute_smooth_vertex_normals(v, f)

        base_srgb = parse_color_rgb(mspec.get("color", "#D6BFA9"))
        if mspec.get("vertex_colors") is not None and len(mspec["vertex_colors"]) == len(v):
            vc = np.asarray(mspec["vertex_colors"], dtype=np.float32)
            if vc.shape[1] >= 3:
                vc = vc[:, :3]
            if float(vc.max()) > 1.0:
                vc = vc / 255.0
            vc_lin = srgb_to_linear(vc)
        else:
            vc_lin = np.broadcast_to(srgb_to_linear(base_srgb)[None, :], (len(v), 3)).copy()

        if mspec.get("uv") is not None and len(mspec["uv"]) == len(v):
            uv = np.asarray(mspec["uv"], dtype=np.float32)[:, :2]
        else:
            uv = np.zeros((len(v), 2), dtype=np.float32)

        pbr = resolve_pbr_params(mspec)
        albedo_tex: Optional[np.ndarray] = None
        if mspec.get("albedo_image") is not None:
            a_img = mspec["albedo_image"]
            if isinstance(a_img, Image.Image):
                albedo_tex = srgb_to_linear(np.asarray(a_img.convert("RGB"), dtype=np.float32) / 255.0)
            else:
                arr = np.asarray(a_img, dtype=np.float32)
                if arr.max() > 1.0:
                    arr = arr / 255.0
                albedo_tex = srgb_to_linear(arr[:, :, :3])

        rough_tex: Optional[np.ndarray] = None
        if mspec.get("roughness_image") is not None:
            r_img = mspec["roughness_image"]
            if isinstance(r_img, Image.Image):
                r_arr = np.asarray(r_img, dtype=np.float32) / 255.0
            else:
                r_arr = np.asarray(r_img, dtype=np.float32)
                if r_arr.max() > 1.0:
                    r_arr = r_arr / 255.0
            rough_tex = r_arr[:, :, 1] if r_arr.ndim == 3 else r_arr

        normal_tex: Optional[np.ndarray] = None
        if mspec.get("normal_image") is not None:
            n_img = mspec["normal_image"]
            if isinstance(n_img, Image.Image):
                n_arr = np.asarray(n_img.convert("RGB"), dtype=np.float32) / 255.0
            else:
                n_arr = np.asarray(n_img, dtype=np.float32)
                if n_arr.max() > 1.0:
                    n_arr = n_arr / 255.0
                n_arr = n_arr[:, :, :3]
            normal_tex = n_arr

        normal_scale = float(mspec.get("normal_scale", 0.55))
        normal_uv_scale = float(mspec.get("normal_uv_scale", mspec.get("uv_scale", 1.0)))
        rough_uv_scale = float(mspec.get("roughness_uv_scale", mspec.get("uv_scale", 1.0)))
        albedo_uv_scale = float(mspec.get("albedo_uv_scale", mspec.get("uv_scale", 1.0)))
        has_uv = mspec.get("uv") is not None and len(mspec["uv"]) == len(v)

        v_list.append(v)
        n_list.append(n)
        f_list.append(f + v_offset)
        vc_list.append(vc_lin)
        uv_list.append(uv)
        tri_mesh_id_list.append(np.full(len(f), len(mesh_records), dtype=np.int32))
        mesh_records.append({
            "name": str(mspec.get("name", f"mesh_{m_idx}")),
            "pbr": pbr,
            "albedo_tex": albedo_tex,
            "rough_tex": rough_tex,
            "normal_tex": normal_tex,
            "normal_scale": normal_scale,
            "normal_uv_scale": normal_uv_scale,
            "rough_uv_scale": rough_uv_scale,
            "albedo_uv_scale": albedo_uv_scale,
            "has_uv": has_uv,
            "albedo_modulate_vc": bool(mspec.get("albedo_modulate_vc", False)),
            "v_start": v_offset,
            "v_count": len(v),
        })
        v_offset += len(v)

    if not v_list:
        img = Image.fromarray(np.round(np.clip(bg_srgb, 0.0, 1.0) * 255.0).astype(np.uint8), mode="RGB")
        out_img = img.resize((width, height), Image.Resampling.LANCZOS) if ssaa > 1 else img
        return out_img, None

    all_v = np.vstack(v_list)
    all_n = np.vstack(n_list)
    all_f = np.vstack(f_list)
    all_vc_lin = np.vstack(vc_list)
    all_uv = np.vstack(uv_list)
    tri_mid = np.concatenate(tri_mesh_id_list)

    azim = float(panel.get("azim", 90.0))
    elev = float(panel.get("elev", 8.0))
    fov_y_deg = float(panel.get("fov_y_deg", 34.0))
    cam = compute_studio_camera(all_v, azim_deg=azim, elev_deg=elev, width=rw, height=rh, fov_y_deg=fov_y_deg)
    world_lights = build_world_studio_lights(cam)

    # Build key directional shadow map (shared between floor shadow & mesh self-shadowing)
    key_light = next((lt for lt in world_lights if lt["casts_shadow"]), world_lights[0])
    smap = _build_key_shadow_map(
        all_v, all_f, key_light["dir_to_light"], cam["center"], cam["fig_h"], cam["fig_radius"], map_size=512
    )

    # Grounded studio floor shadow plate
    canvas_srgb, floor_z_cam = _apply_grounded_floor_shadow(bg_srgb, cam, all_v, smap, theme=theme)
    canvas_lin = srgb_to_linear(canvas_srgb)

    # Project all vertices to screen space
    rel = all_v.astype(np.float64) - cam["cam_pos"][None, :]
    x_cam = rel @ cam["right"]
    y_cam = rel @ cam["up"]
    z_cam = rel @ cam["forward"]  # positive depth into scene

    z_safe = np.maximum(z_cam, cam["near"])
    x_ndc = (x_cam * cam["fx"]) / z_safe
    y_ndc = (y_cam * cam["fy"]) / z_safe
    x_scr = (x_ndc * 0.5 + 0.5) * float(rw)
    y_scr = (0.5 - y_ndc * 0.5) * float(rh)

    # Linearized normalized depth in [0, 1] for 32-bit Z-buffer
    z_norm_v = (z_cam - cam["near"]) / max(cam["far"] - cam["near"], 1e-4)

    tx = x_scr[all_f]
    ty = y_scr[all_f]
    tz = z_norm_v[all_f]

    # Backface culling for single-sided meshes; double-sided garments keep both faces
    signed_area = (tx[:, 1] - tx[:, 0]) * (ty[:, 2] - ty[:, 0]) - (tx[:, 2] - tx[:, 0]) * (ty[:, 1] - ty[:, 0])
    double_sided_arr = np.array([rec["pbr"]["double_sided"] for rec in mesh_records], dtype=bool)
    tri_ds = double_sided_arr[tri_mid]
    in_front = (z_cam[all_f].min(axis=1) > cam["near"])
    cull_mask = in_front & (tri_ds | (signed_area < 0.0))

    z_tri_buf = _rasterize_triangles_zbuffer(tx, ty, tz, rw, rh, cull_mask=cull_mask)

    depth_cam_img = np.zeros((rh, rw), dtype=np.float32)
    normal_cam_img = np.zeros((rh, rw, 3), dtype=np.float32)
    normal_cam_img[:, :, 2] = 1.0  # background neutral facing camera
    mesh_id_img = np.full((rh, rw), -1, dtype=np.int16)
    pos_world_img = np.zeros((rh, rw, 3), dtype=np.float32) if return_gbuffers else None
    fg_visible_mask = np.zeros((rh, rw), dtype=bool)

    # Deferred shading ONLY on winning pixels
    hit_mask = z_tri_buf != np.uint64(0xFFFFFFFFFFFFFFFF)
    if np.any(hit_mask):
        hit_flat = np.where(hit_mask)[0]
        win_tri = (z_tri_buf[hit_flat] & np.uint64(0xFFFFFFFF)).astype(np.int64)
        py_h = (hit_flat // rw).astype(np.float64) + 0.5
        px_h = (hit_flat % rw).astype(np.float64) + 0.5

        x0, x1, x2 = tx[win_tri, 0], tx[win_tri, 1], tx[win_tri, 2]
        y0, y1, y2 = ty[win_tri, 0], ty[win_tri, 1], ty[win_tri, 2]
        area_h = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
        inv_a = 1.0 / np.where(np.abs(area_h) > 1e-12, area_h, 1.0)
        w0 = np.clip(((x1 - px_h) * (y2 - py_h) - (x2 - px_h) * (y1 - py_h)) * inv_a, 0.0, 1.0)
        w1 = np.clip(((x2 - px_h) * (y0 - py_h) - (x0 - px_h) * (y2 - py_h)) * inv_a, 0.0, 1.0)
        w2 = np.clip(1.0 - w0 - w1, 0.0, 1.0)

        # Perspective-correct barycentric weights using 1/z_cam
        f0 = all_f[win_tri, 0]
        f1 = all_f[win_tri, 1]
        f2 = all_f[win_tri, 2]
        iz0 = 1.0 / z_safe[f0]
        iz1 = 1.0 / z_safe[f1]
        iz2 = 1.0 / z_safe[f2]
        pw0 = w0 * iz0
        pw1 = w1 * iz1
        pw2 = w2 * iz2
        pw_sum = np.maximum(pw0 + pw1 + pw2, 1e-12)
        b0 = (pw0 / pw_sum).astype(np.float32)[:, None]
        b1 = (pw1 / pw_sum).astype(np.float32)[:, None]
        b2 = (pw2 / pw_sum).astype(np.float32)[:, None]

        pos_w = b0 * all_v[f0] + b1 * all_v[f1] + b2 * all_v[f2]
        norm_w = b0 * all_n[f0] + b1 * all_n[f1] + b2 * all_n[f2]
        albedo_lin = b0 * all_vc_lin[f0] + b1 * all_vc_lin[f1] + b2 * all_vc_lin[f2]
        uv_h = b0 * all_uv[f0] + b1 * all_uv[f1] + b2 * all_uv[f2]

        # Flip normal for back-facing double-sided garment interiors
        is_back = signed_area[win_tri] > 0.0
        if np.any(is_back):
            norm_w[is_back] = -norm_w[is_back]

        # Per-pixel PBR params from winning mesh_id
        mid_h = tri_mid[win_tri]
        rough_arr = np.array([rec["pbr"]["roughness"] for rec in mesh_records], dtype=np.float32)[mid_h]
        metal_arr = np.array([rec["pbr"]["metallic"] for rec in mesh_records], dtype=np.float32)[mid_h]
        sheen_arr = np.array([rec["pbr"]["sheen"] for rec in mesh_records], dtype=np.float32)[mid_h]
        srough_arr = np.array([rec["pbr"]["sheen_roughness"] for rec in mesh_records], dtype=np.float32)[mid_h]
        f0_arr = np.array([rec["pbr"]["f0"] for rec in mesh_records], dtype=np.float32)[mid_h]
        scol_lut = np.array([srgb_to_linear(rec["pbr"]["sheen_color"]) for rec in mesh_records], dtype=np.float32)
        sheen_col_lin = scol_lut[mid_h]

        # Optional UV texture overrides: albedo, roughness, and tangent-space normal maps (M-R3 / M-R5)
        any_normal_tex = any(rec["normal_tex"] is not None and rec["has_uv"] for rec in mesh_records)
        tri_T: Optional[np.ndarray] = None
        tri_sign: Optional[np.ndarray] = None
        if any_normal_tex:
            tri_T, tri_sign = _compute_triangle_tangents(all_v, all_f, all_uv)

        for m_i, rec in enumerate(mesh_records):
            if not rec["has_uv"]:
                continue
            has_any = (
                rec["albedo_tex"] is not None
                or rec["rough_tex"] is not None
                or rec["normal_tex"] is not None
            )
            if not has_any:
                continue
            sel = mid_h == m_i
            if not np.any(sel):
                continue
            uv_sel = uv_h[sel]

            if rec["albedo_tex"] is not None:
                tex_albedo = _sample_texture_bilinear(rec["albedo_tex"], uv_sel * np.float32(rec["albedo_uv_scale"]))
                if rec["albedo_modulate_vc"]:
                    albedo_lin[sel] = albedo_lin[sel] * tex_albedo
                else:
                    albedo_lin[sel] = tex_albedo

            if rec["rough_tex"] is not None:
                r_samp = _sample_texture_bilinear(rec["rough_tex"], uv_sel * np.float32(rec["rough_uv_scale"]))
                rough_arr[sel] = np.clip(r_samp, 0.08, 0.98)

            if rec["normal_tex"] is not None and tri_T is not None and tri_sign is not None:
                n_samp = _sample_texture_bilinear(rec["normal_tex"], uv_sel * np.float32(rec["normal_uv_scale"]))
                n_ts = n_samp * np.float32(2.0) - np.float32(1.0)
                ns = np.float32(rec["normal_scale"])
                n_ts[:, 0] *= ns
                n_ts[:, 1] *= ns
                n_ts_len = np.maximum(np.linalg.norm(n_ts, axis=1, keepdims=True), 1e-6)
                n_ts /= n_ts_len

                N_base = norm_w[sel]
                N_base = N_base / np.maximum(np.linalg.norm(N_base, axis=1, keepdims=True), 1e-6)
                T_tri = tri_T[win_tri[sel]]
                T_orth = T_tri - np.sum(T_tri * N_base, axis=1, keepdims=True) * N_base
                t_olen = np.linalg.norm(T_orth, axis=1, keepdims=True)
                up_fb = np.where(np.abs(N_base[:, 1:2]) < 0.9, np.array([[0.0, 1.0, 0.0]], dtype=np.float32), np.array([[1.0, 0.0, 0.0]], dtype=np.float32))
                T_fb = np.cross(up_fb, N_base)
                T_fb /= np.maximum(np.linalg.norm(T_fb, axis=1, keepdims=True), 1e-6)
                T_unit = np.where(t_olen > 1e-5, T_orth / np.maximum(t_olen, 1e-5), T_fb)
                B_unit = np.cross(N_base, T_unit) * tri_sign[win_tri[sel]][:, None]

                N_pert = (
                    T_unit * n_ts[:, 0:1]
                    + B_unit * n_ts[:, 1:2]
                    + N_base * n_ts[:, 2:3]
                )
                norm_w[sel] = N_pert / np.maximum(np.linalg.norm(N_pert, axis=1, keepdims=True), 1e-6)
                if rec["pbr"]["role"] in ("tee", "pants", "jacket", "garment"):
                    weave_ao = np.clip(0.90 + 0.10 * n_ts[:, 2:3], 0.86, 1.0)
                    albedo_lin[sel] = albedo_lin[sel] * weave_ao

        shaded_lin = _ggx_shade_pixels(
            pos_w=pos_w,
            norm_w=norm_w,
            albedo_lin=albedo_lin,
            roughness=rough_arr,
            metallic=metal_arr,
            sheen=sheen_arr,
            sheen_rough=srough_arr,
            sheen_col_lin=sheen_col_lin,
            f0_dielectric=f0_arr,
            cam_pos=cam["cam_pos"],
            world_lights=world_lights,
            smap=smap,
            theme=theme,
            y_floor=cam["y_floor"],
            fig_h=cam["fig_h"],
        )

        # Depth-aware foreground write into linear buffer & G-buffers
        pix_y = hit_flat // rw
        pix_x = hit_flat % rw
        mesh_z_cam = ((pos_w.astype(np.float64) - cam["cam_pos"][None, :]) @ cam["forward"]).astype(np.float32)
        in_front_of_floor = mesh_z_cam <= (floor_z_cam[pix_y, pix_x] + 0.015)

        vis_y = pix_y[in_front_of_floor]
        vis_x = pix_x[in_front_of_floor]
        fg_visible_mask[vis_y, vis_x] = True
        depth_cam_img[vis_y, vis_x] = mesh_z_cam[in_front_of_floor]
        mesh_id_img[vis_y, vis_x] = mid_h[in_front_of_floor].astype(np.int16)

        if return_gbuffers:
            n_unit = norm_w[in_front_of_floor]
            n_unit = n_unit / np.maximum(np.linalg.norm(n_unit, axis=1, keepdims=True), 1e-6)
            # OpenGL camera-space normal: (+X right, +Y up, +Z toward camera = -forward)
            nx_c = n_unit @ cam["right"].astype(np.float32)
            ny_c = n_unit @ cam["up"].astype(np.float32)
            nz_c = n_unit @ (-cam["forward"]).astype(np.float32)
            n_cam = np.stack([nx_c, ny_c, nz_c], axis=1)
            n_cam /= np.maximum(np.linalg.norm(n_cam, axis=1, keepdims=True), 1e-6)
            normal_cam_img[vis_y, vis_x] = n_cam
            if pos_world_img is not None:
                pos_world_img[vis_y, vis_x] = pos_w[in_front_of_floor]

        # Write linear foreground into linear frame buffer for M-R6 SSAO + linear bloom
        fg_lin_buf = canvas_lin.copy()
        fg_lin_buf[vis_y, vis_x] = shaded_lin[in_front_of_floor] * np.float32(1.05)

        if enable_ssao:
            fg_lin_buf = _apply_depth_ssao(
                fg_lin_buf,
                depth_cam_img,
                fg_visible_mask,
                cam,
                strength=0.30,
                radius_m=0.035,
            )

        if enable_bloom:
            fg_lin_buf = _apply_linear_bloom(
                fg_lin_buf,
                sigma_frac=0.012,
                threshold=0.90,
                mix=0.07,
            )

        # Tone map ONLY foreground with ACES (preserve calibrated studio cyclorama background!)
        fg_tm_srgb = linear_to_srgb(aces_narkowicz(fg_lin_buf))
        canvas_srgb[fg_visible_mask] = fg_tm_srgb[fg_visible_mask]
        if enable_bloom:
            # Allow subtle highlight bloom halo to lift adjacent background cleanly
            bg_halo = np.clip(linear_to_srgb(fg_lin_buf) - linear_to_srgb(canvas_lin), 0.0, 0.25)
            canvas_srgb[~fg_visible_mask] = np.clip(canvas_srgb[~fg_visible_mask] + bg_halo[~fg_visible_mask], 0.0, 1.0)

    if enable_grade:
        canvas_srgb = _apply_editorial_grade(canvas_srgb, contrast_strength=0.08)

    img_hi = Image.fromarray(
        np.round(np.clip(canvas_srgb, 0.0, 1.0) * 255.0).astype(np.uint8),
        mode="RGB",
    )
    out_img = img_hi.resize((width, height), Image.Resampling.LANCZOS) if ssaa > 1 else img_hi

    if not return_gbuffers:
        return out_img, None

    gbuffers: Dict[str, Any] = {
        "beauty_img": out_img,
        "depth_cam": depth_cam_img,
        "normal_cam": normal_cam_img,
        "mesh_id": mesh_id_img,
        "pos_world": pos_world_img,
        "hit_mask": fg_visible_mask,
        "cam": cam,
        "mesh_records": mesh_records,
        "width": rw,
        "height": rh,
        "ssaa": ssaa,
    }
    return out_img, gbuffers


def render_panel_buffers(
    panel: Dict[str, Any],
    width: int = 768,
    height: int = 1024,
    ssaa: int = 1,
    theme: str = "light",
    enable_ssao: bool = True,
    enable_bloom: bool = True,
    enable_grade: bool = True,
) -> Dict[str, Any]:
    """Render a single studio panel and return both beauty image and pixel-aligned 3D G-buffers."""
    img, gbuf = _render_panel_torch_pbr_core(
        panel=panel,
        width=width,
        height=height,
        ssaa=ssaa,
        theme=theme,
        return_gbuffers=True,
        enable_ssao=enable_ssao,
        enable_bloom=enable_bloom,
        enable_grade=enable_grade,
    )
    if gbuf is None:
        return {
            "beauty_img": img,
            "depth_cam": np.zeros((height, width), dtype=np.float32),
            "normal_cam": np.dstack([
                np.zeros((height, width), dtype=np.float32),
                np.zeros((height, width), dtype=np.float32),
                np.ones((height, width), dtype=np.float32),
            ]),
            "mesh_id": np.full((height, width), -1, dtype=np.int16),
            "pos_world": np.zeros((height, width, 3), dtype=np.float32),
            "hit_mask": np.zeros((height, width), dtype=bool),
            "cam": None,
            "mesh_records": [],
            "width": width,
            "height": height,
            "ssaa": ssaa,
        }
    return gbuf


def _render_panel_torch_pbr(
    panel: Dict[str, Any],
    width: int,
    height: int,
    ssaa: int = 2,
    theme: str = "light",
) -> Image.Image:
    """Deterministic PyTorch/NumPy Z-buffer PBR studio panel renderer (M-R1 + M-R6 post)."""
    img, _ = _render_panel_torch_pbr_core(
        panel=panel,
        width=width,
        height=height,
        ssaa=ssaa,
        theme=theme,
        return_gbuffers=False,
        enable_ssao=True,
        enable_bloom=True,
        enable_grade=True,
    )
    return img


def _render_panel_pyrender(
    panel: Dict[str, Any],
    width: int,
    height: int,
    ssaa: int = 2,
    theme: str = "light",
) -> Image.Image:
    """Colab L4 primary renderer via pyrender EGL + directional shadow map + 2x SSAA."""
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
    import pyrender  # type: ignore
    import trimesh

    ssaa = max(1, int(ssaa))
    rw = width * ssaa
    rh = height * ssaa

    meshes = panel.get("meshes", [])
    bg_srgb = render_cyclorama_backdrop(rw, rh, theme=theme)
    if not meshes:
        img = Image.fromarray(np.round(np.clip(bg_srgb, 0.0, 1.0) * 255.0).astype(np.uint8), mode="RGB")
        return img.resize((width, height), Image.Resampling.LANCZOS) if ssaa > 1 else img

    all_v = np.vstack([np.asarray(m["vertices"], dtype=np.float32) for m in meshes if len(m["vertices"]) > 0])
    azim = float(panel.get("azim", 90.0))
    elev = float(panel.get("elev", 8.0))
    cam = compute_studio_camera(all_v, azim_deg=azim, elev_deg=elev, width=rw, height=rh)
    world_lights = build_world_studio_lights(cam)
    cfg = STUDIO_THEMES.get(theme, STUDIO_THEMES["light"])

    # Grounded studio floor shadow plate (exact same floor shadow geometry as fallback)
    all_f_list = []
    v_off = 0
    for m in meshes:
        v = np.asarray(m["vertices"], dtype=np.float32)
        f = np.asarray(m["faces"], dtype=np.int64)
        if len(v) > 0 and len(f) > 0:
            all_f_list.append(f + v_off)
            v_off += len(v)
    all_f = np.vstack(all_f_list) if all_f_list else np.zeros((0, 3), dtype=np.int64)
    key_light = next((lt for lt in world_lights if lt["casts_shadow"]), world_lights[0])
    smap = _build_key_shadow_map(
        all_v, all_f, key_light["dir_to_light"], cam["center"], cam["fig_h"], cam["fig_radius"], map_size=512
    )
    canvas_srgb, _ = _apply_grounded_floor_shadow(bg_srgb, cam, all_v, smap, theme=theme)

    amb_val = float(cfg["hemi_intensity"]) * 0.48
    scene = pyrender.Scene(
        bg_color=[0.0, 0.0, 0.0, 0.0],
        ambient_light=[amb_val, amb_val, amb_val * 1.03],
    )

    for mspec in meshes:
        v = np.asarray(mspec["vertices"], dtype=np.float32)
        f = np.asarray(mspec["faces"], dtype=np.int32)
        if len(v) == 0 or len(f) == 0:
            continue
        pbr = resolve_pbr_params(mspec)
        base_srgb = parse_color_rgb(mspec.get("color", "#D6BFA9"))
        base_lin = srgb_to_linear(base_srgb)

        tm = trimesh.Trimesh(vertices=v, faces=f, process=False)
        # Attach explicit smooth vertex normals so pyrender never flat-shades
        tm.vertex_normals = compute_smooth_vertex_normals(v, f)

        mat_kwargs: Dict[str, Any] = {
            "baseColorFactor": [float(base_lin[0]), float(base_lin[1]), float(base_lin[2]), 1.0],
            "metallicFactor": float(pbr["metallic"]),
            "roughnessFactor": float(pbr["roughness"]),
            "doubleSided": bool(pbr["double_sided"]),
        }
        if mspec.get("albedo_image") is not None:
            mat_kwargs["baseColorTexture"] = mspec["albedo_image"]
            mat_kwargs["baseColorFactor"] = [1.0, 1.0, 1.0, 1.0]
        if mspec.get("normal_image") is not None:
            mat_kwargs["normalTexture"] = mspec["normal_image"]
        if mspec.get("roughness_image") is not None:
            mat_kwargs["metallicRoughnessTexture"] = mspec["roughness_image"]

        if mspec.get("uv") is not None and len(mspec["uv"]) == len(v):
            tm.visual = trimesh.visual.TextureVisuals(
                uv=np.asarray(mspec["uv"], dtype=np.float32),
            )
        elif mspec.get("vertex_colors") is not None and len(mspec["vertex_colors"]) == len(v):
            vc = np.asarray(mspec["vertex_colors"], dtype=np.float32)
            if vc.max() <= 1.0:
                vc = np.round(vc * 255.0)
            if vc.shape[1] == 3:
                vc = np.hstack([vc, np.full((len(vc), 1), 255.0, dtype=np.float32)])
            tm.visual.vertex_colors = np.clip(vc, 0, 255).astype(np.uint8)
            mat_kwargs["baseColorFactor"] = [1.0, 1.0, 1.0, 1.0]

        material = pyrender.MetallicRoughnessMaterial(**mat_kwargs)
        pmesh = pyrender.Mesh.from_trimesh(tm, material=material, smooth=True)
        scene.add(pmesh)

    # Add 6-light softbox rig matching fallback directions & intensities
    for light in world_lights:
        d_to_light = np.asarray(light["dir_to_light"], dtype=np.float64)
        # pyrender DirectionalLight shines along its local -Z axis, so +Z points toward light
        z_axis = d_to_light / max(float(np.linalg.norm(d_to_light)), 1e-8)
        up_ref = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        if abs(float(np.dot(z_axis, up_ref))) > 0.98:
            up_ref = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        x_axis = np.cross(up_ref, z_axis)
        x_axis /= max(float(np.linalg.norm(x_axis)), 1e-8)
        y_axis = np.cross(z_axis, x_axis)
        l_pose = np.eye(4, dtype=np.float64)
        l_pose[:3, 0] = x_axis
        l_pose[:3, 1] = y_axis
        l_pose[:3, 2] = z_axis
        l_pose[:3, 3] = cam["target"] + z_axis * (cam["fig_h"] * 2.5)
        plight = pyrender.DirectionalLight(
            color=light["color"].tolist(),
            intensity=float(light["intensity"]) * 1.45,
        )
        scene.add(plight, pose=l_pose)

    pcam = pyrender.PerspectiveCamera(
        yfov=float(cam["fov_y_rad"]),
        aspectRatio=float(rw) / float(max(rh, 1)),
        znear=float(cam["near"]),
        zfar=float(cam["far"]),
    )
    scene.add(pcam, pose=cam["cam_pose"])

    renderer = pyrender.OffscreenRenderer(viewport_width=rw, viewport_height=rh)
    try:
        flags = pyrender.RenderFlags.RGBA | pyrender.RenderFlags.SHADOWS_DIRECTIONAL
        color_rgba, _depth = renderer.render(scene, flags=flags)
    finally:
        renderer.delete()

    fg_rgb = color_rgba[:, :, :3].astype(np.float32) / 255.0
    fg_alpha = (color_rgba[:, :, 3:4].astype(np.float32) / 255.0)
    fg_hit = (_depth > 0.0) & (fg_alpha[:, :, 0] > 0.05)

    # Apply M-R6 deterministic SSAO + linear highlight bloom + ACES Narkowicz + editorial grade
    fg_lin = srgb_to_linear(fg_rgb) * np.float32(1.05)
    canvas_lin = srgb_to_linear(canvas_srgb)
    comp_lin = canvas_lin * (1.0 - fg_alpha) + fg_lin * fg_alpha
    if np.any(fg_hit):
        comp_lin = _apply_depth_ssao(
            comp_lin,
            _depth.astype(np.float32),
            fg_hit,
            cam,
            strength=0.30,
            radius_m=0.035,
        )
    comp_lin = _apply_linear_bloom(comp_lin, sigma_frac=0.012, threshold=0.90, mix=0.07)
    fg_srgb = linear_to_srgb(aces_narkowicz(comp_lin))

    comp = canvas_srgb * (1.0 - fg_alpha) + fg_srgb * fg_alpha
    comp = _apply_editorial_grade(comp, contrast_strength=0.08)
    img_hi = Image.fromarray(
        np.round(np.clip(comp, 0.0, 1.0) * 255.0).astype(np.uint8),
        mode="RGB",
    )
    if ssaa > 1:
        return img_hi.resize((width, height), Image.Resampling.LANCZOS)
    return img_hi


def _load_studio_font(size: int, bold: bool = False) -> ImageFont.ImageFont:
    """Load a crisp deterministic sans-serif font, falling back to PIL default."""
    candidates = (
        "/System/Library/Fonts/Helvetica.ttc",
        "/System/Library/Fonts/SFNS.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    )
    for path in candidates:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                continue
    return ImageFont.load_default()


def _resolve_backend(backend: str) -> str:
    req = (backend or "auto").strip().lower()
    if req in ("torch", "numpy", "cpu", "fallback"):
        return "torch"
    if req == "pyrender":
        return "pyrender"
    # auto: prefer pyrender EGL when available and functional (Colab L4), else torch fallback
    try:
        os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
        import pyrender  # type: ignore # noqa: F401

        # Quick check: EGL offscreen requires Linux/EGL; macOS cannot use EGL
        if os.name == "posix" and os.uname().sysname.lower() == "darwin":
            return "torch"
        return "pyrender"
    except Exception:
        return "torch"


def render_studio_panels(
    panels: Sequence[Dict[str, Any]],
    out_path: Path,
    suptitle: str = "",
    backend: str = "auto",
    ssaa: int = 2,
    theme: str = "light",
    panel_size: Tuple[int, int] = (720, 900),
    ncols: Optional[int] = None,
) -> Path:
    """Render 1..N 3D studio PBR panels deterministically to a single PNG sheet.

    Args:
        panels: sequence of panel dicts with `title`, `meshes`, `azim`, `elev`
        out_path: destination PNG path
        suptitle: optional top banner title
        backend: "auto" | "pyrender" | "torch"
        ssaa: supersampling factor (default 2 -> 1440x1800 downsampled to 720x900)
        theme: "light" (#E8EAEF editorial default) | "dark" (#181B22)
        panel_size: final (width, height) per panel after SSAA downsample
        ncols: optional grid column count (defaults to 2 for 4 panels, else len(panels))

    Returns:
        Path to saved deterministic PNG (metadata Software=ai-wardrobe-studio-deterministic).
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cfg = STUDIO_THEMES.get(theme, STUDIO_THEMES["light"])

    n = max(1, len(panels))
    if ncols is None:
        ncols = 2 if n == 4 else n
    nrows = int(math.ceil(n / float(max(1, ncols))))

    pw, ph = int(panel_size[0]), int(panel_size[1])
    pad = 18
    header_h = 64 if suptitle else 20
    title_h = 36

    sheet_w = ncols * pw + (ncols + 1) * pad
    sheet_h = header_h + nrows * (ph + title_h + pad) + pad
    sheet = Image.new("RGB", (sheet_w, sheet_h), cfg["header_bg"])
    draw = ImageDraw.Draw(sheet)

    title_font = _load_studio_font(22, bold=True)
    panel_font = _load_studio_font(16, bold=False)

    if suptitle:
        bbox = draw.textbbox((0, 0), suptitle, font=title_font)
        tw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]
        draw.text(
            ((sheet_w - tw) // 2, (header_h - th) // 2),
            suptitle,
            fill=cfg["title_fg"],
            font=title_font,
        )

    chosen = _resolve_backend(backend)

    for idx, panel in enumerate(panels):
        row = idx // ncols
        col = idx % ncols
        ox = pad + col * (pw + pad)
        oy = header_h + row * (ph + title_h + pad)

        p_img: Optional[Image.Image] = None
        if chosen == "pyrender":
            try:
                p_img = _render_panel_pyrender(panel, pw, ph, ssaa=ssaa, theme=theme)
            except Exception:
                # Graceful deterministic fallback if EGL context is unavailable
                p_img = _render_panel_torch_pbr(panel, pw, ph, ssaa=ssaa, theme=theme)
        else:
            p_img = _render_panel_torch_pbr(panel, pw, ph, ssaa=ssaa, theme=theme)

        panel_title = str(panel.get("title", ""))
        if panel_title:
            tb = draw.textbbox((0, 0), panel_title, font=panel_font)
            ptw = tb[2] - tb[0]
            pth = tb[3] - tb[1]
            draw.text(
                (ox + max(4, (pw - ptw) // 2), oy + max(2, (title_h - pth) // 2)),
                panel_title,
                fill=cfg["subtitle_fg"],
                font=panel_font,
            )

        img_y = oy + title_h
        sheet.paste(p_img, (ox, img_y))
        draw.rectangle(
            [ox - 1, img_y - 1, ox + pw, img_y + ph],
            outline=cfg["border_rgb"],
            width=1,
        )

    pnginfo = PngImagePlugin.PngInfo()
    pnginfo.add_text("Software", STUDIO_PNG_SOFTWARE)
    sheet.save(out_path, format="PNG", pnginfo=pnginfo, compress_level=6, optimize=False)
    return out_path


def _fit_photo_to_panel(
    photo_img: Image.Image,
    panel_w: int,
    panel_h: int,
    bg_rgb: Tuple[int, int, int],
) -> Image.Image:
    """Aspect-matched center crop/fit of a customer input photo into `(panel_w, panel_h)`."""
    img = ImageOps.exif_transpose(photo_img).convert("RGB")
    src_w, src_h = img.size
    if src_w <= 0 or src_h <= 0:
        return Image.new("RGB", (panel_w, panel_h), bg_rgb)

    target_aspect = float(panel_w) / float(max(panel_h, 1))
    src_aspect = float(src_w) / float(max(src_h, 1))

    # If portrait photo is close to panel aspect, use cover-crop (keeps head-to-toe large);
    # if extreme landscape/mismatch, letterbox cleanly onto studio backdrop so feet/head aren't sliced.
    if abs(src_aspect - target_aspect) <= 0.35:
        if src_aspect > target_aspect:
            new_w = int(round(src_h * target_aspect))
            left = max(0, (src_w - new_w) // 2)
            cropped = img.crop((left, 0, left + new_w, src_h))
        else:
            new_h = int(round(src_w / target_aspect))
            top = max(0, (src_h - new_h) // 2)
            cropped = img.crop((0, top, src_w, top + new_h))
        return cropped.resize((panel_w, panel_h), Image.Resampling.LANCZOS)

    # Letterbox fit preserving full head-to-toe subject
    scale = min(float(panel_w) / float(src_w), float(panel_h) / float(src_h))
    nw = max(1, int(round(src_w * scale)))
    nh = max(1, int(round(src_h * scale)))
    resized = img.resize((nw, nh), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (panel_w, panel_h), bg_rgb)
    canvas.paste(resized, ((panel_w - nw) // 2, (panel_h - nh) // 2))
    return canvas


def render_side_by_side_gate_sheet(
    input_photo: Optional[Any],
    studio_panels: Sequence[Any],
    metrics: Optional[Dict[str, Any]],
    out_path: Path,
    suptitle: str = "M-R6 Visual Realism Gate — Input Photo vs Studio Digital Twin",
    theme: str = "light",
    panel_size: Tuple[int, int] = (540, 720),
    backend: str = "auto",
    ssaa: int = 2,
) -> Path:
    """Render deterministic 4-panel Side-by-Side Visual Realism Gate Sheet (M-R6).

    Layout:
      `[Real Subject Photo] | [Studio Front] | [Studio 3/4] | [Studio Back]`
      (plus any extra panel such as `[Photoreal Digital Twin]` if supplied in `studio_panels`)
      followed by a clean metadata footer (`M1b MAE`, `Sanity clip/float`, `Tri count`,
      `Atlas coverage %`, `Lockback IoU / Drift`, `GPU cost`).

    Each element of `studio_panels` can be either:
      - a pre-rendered `(title, PIL.Image)` tuple / `{"title": str, "image": PIL.Image}` dict, OR
      - a standard `render_studio_panels` panel spec dict `{"title", "meshes", "azim", "elev"}`.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cfg = STUDIO_THEMES.get(theme, STUDIO_THEMES["light"])
    pw, ph = int(panel_size[0]), int(panel_size[1])

    rendered_cols: List[Tuple[str, Image.Image]] = []

    # Column 0: Input Photo (if provided)
    if input_photo is not None:
        if isinstance(input_photo, Image.Image):
            p_in = input_photo
        else:
            p_in = Image.open(Path(input_photo))
        rendered_cols.append(("Input Photo (Reference)", _fit_photo_to_panel(p_in, pw, ph, cfg["bg_rgb"])))

    # Columns 1..N: Studio panels (render on demand or accept pre-rendered PIL images)
    chosen = _resolve_backend(backend)
    for idx, item in enumerate(studio_panels):
        if isinstance(item, tuple) and len(item) == 2 and isinstance(item[1], Image.Image):
            title, img = str(item[0]), item[1]
            if img.size != (pw, ph):
                img = img.convert("RGB").resize((pw, ph), Image.Resampling.LANCZOS)
            rendered_cols.append((title, img.convert("RGB")))
        elif isinstance(item, dict) and isinstance(item.get("image"), Image.Image):
            title = str(item.get("title", f"View {idx + 1}"))
            img = item["image"].convert("RGB")
            if img.size != (pw, ph):
                img = img.resize((pw, ph), Image.Resampling.LANCZOS)
            rendered_cols.append((title, img))
        elif isinstance(item, dict) and item.get("image_path"):
            title = str(item.get("title", f"View {idx + 1}"))
            img = _fit_photo_to_panel(Image.open(Path(item["image_path"])), pw, ph, cfg["bg_rgb"])
            rendered_cols.append((title, img))
        elif isinstance(item, dict):
            title = str(item.get("title", f"Studio View {idx + 1}"))
            if chosen == "pyrender":
                try:
                    img = _render_panel_pyrender(item, pw, ph, ssaa=ssaa, theme=theme)
                except Exception:
                    img = _render_panel_torch_pbr(item, pw, ph, ssaa=ssaa, theme=theme)
            else:
                img = _render_panel_torch_pbr(item, pw, ph, ssaa=ssaa, theme=theme)
            rendered_cols.append((title, img))

    n_cols = max(1, len(rendered_cols))
    pad = 18
    header_h = 58
    title_h = 34
    footer_h = 68

    sheet_w = n_cols * pw + (n_cols + 1) * pad
    sheet_h = header_h + title_h + ph + pad + footer_h + pad
    sheet = Image.new("RGB", (sheet_w, sheet_h), cfg["header_bg"])
    draw = ImageDraw.Draw(sheet)

    title_font = _load_studio_font(22, bold=True)
    panel_font = _load_studio_font(16, bold=False)
    footer_font = _load_studio_font(14, bold=False)

    if suptitle:
        bbox = draw.textbbox((0, 0), suptitle, font=title_font)
        tw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]
        draw.text(
            ((sheet_w - tw) // 2, (header_h - th) // 2),
            suptitle,
            fill=cfg["title_fg"],
            font=title_font,
        )

    for col_i, (col_title, col_img) in enumerate(rendered_cols):
        ox = pad + col_i * (pw + pad)
        oy = header_h
        tb = draw.textbbox((0, 0), col_title, font=panel_font)
        ptw = tb[2] - tb[0]
        pth = tb[3] - tb[1]
        draw.text(
            (ox + max(4, (pw - ptw) // 2), oy + max(2, (title_h - pth) // 2)),
            col_title,
            fill=cfg["subtitle_fg"],
            font=panel_font,
        )
        img_y = oy + title_h
        sheet.paste(col_img, (ox, img_y))
        draw.rectangle(
            [ox - 1, img_y - 1, ox + pw, img_y + ph],
            outline=cfg["border_rgb"],
            width=1,
        )

    # Clean metadata footer strip
    m = metrics or {}
    fy0 = header_h + title_h + ph + pad
    draw.rectangle(
        [pad, fy0, sheet_w - pad, fy0 + footer_h],
        fill=(242, 244, 248) if theme == "light" else (30, 34, 44),
        outline=cfg["border_rgb"],
        width=1,
    )

    line1_parts: List[str] = []
    if m.get("subject_id"):
        line1_parts.append(f"Subject: {m['subject_id']}")
    if m.get("m1b_mae_cm") is not None:
        line1_parts.append(f"M1b MAE: {float(m['m1b_mae_cm']):.2f} cm (<2.0)")
    if m.get("clip_verts") is not None or m.get("float_verts") is not None:
        line1_parts.append(f"Sanity: clip={m.get('clip_verts', 0)} / float={m.get('float_verts', 0)}")
    if m.get("hero_tris") is not None or m.get("mobile_tris") is not None:
        line1_parts.append(
            f"Tris: mobile={m.get('mobile_tris', '?')} / hero={m.get('hero_tris', '?')}"
        )
    if m.get("atlas_coverage_pct") is not None:
        line1_parts.append(f"Atlas Exposed Skin: {float(m['atlas_coverage_pct']):.1f}%")

    line2_parts: List[str] = []
    if m.get("lockback_iou") is not None:
        line2_parts.append(f"Lockback IoU: {float(m['lockback_iou']):.4f} (>=0.92)")
    if m.get("boundary_drift_median_cm") is not None:
        line2_parts.append(
            f"Boundary Drift: med={float(m['boundary_drift_median_cm']):.2f}cm / "
            f"p95={float(m.get('boundary_drift_p95_cm', 0.0)):.2f}cm"
        )
    if m.get("garment_de2000") is not None:
        line2_parts.append(f"Garment dE2000: {float(m['garment_de2000']):.2f} (<=8.0)")
    if m.get("max_pixel_diff") is not None:
        line2_parts.append(f"Determinism diff: {int(m['max_pixel_diff'])}")
    if m.get("gpu_cost_usd") is not None:
        line2_parts.append(f"Est. GPU Cost: ${float(m['gpu_cost_usd']):.4f}")

    line1 = "  |  ".join(line1_parts) if line1_parts else "AI Wardrobe — M-R6 Deterministic Studio Gate Sheet"
    line2 = "  |  ".join(line2_parts) if line2_parts else "SSAO 16-tap (0.30, 35mm) · Linear Bloom (0.90, 7%) · ACES Narkowicz · Editorial Grade"

    draw.text((pad + 16, fy0 + 12), line1, fill=cfg["title_fg"], font=footer_font)
    draw.text((pad + 16, fy0 + 38), line2, fill=cfg["subtitle_fg"], font=footer_font)

    pnginfo = PngImagePlugin.PngInfo()
    pnginfo.add_text("Software", STUDIO_PNG_SOFTWARE)
    sheet.save(out_path, format="PNG", pnginfo=pnginfo, compress_level=6, optimize=False)
    return out_path


# ---------------------------------------------------------------------------
# M-R7a Additive G-Buffer Pass (synchronized beauty + depth + normal + mask)
# ---------------------------------------------------------------------------

PART_CLASS_IDS: Dict[str, int] = {
    "bg": 0,
    "skin_body": 1,
    "head_neck": 2,
    "pants": 3,
    "tee": 4,
    "jacket": 5,
}

PART_CLASS_NAMES: Dict[int, str] = {v: k for k, v in PART_CLASS_IDS.items()}


def infer_part_class_id(mesh_spec: Dict[str, Any]) -> int:
    """Resolve integer M-R7a part_mask class ID for a mesh spec."""
    if mesh_spec.get("part_id") is not None:
        return int(mesh_spec["part_id"])
    role = str(
        mesh_spec.get("role")
        or infer_material_role(str(mesh_spec.get("name", "")), str(mesh_spec.get("color", "")))
    )
    if role == "skin":
        return PART_CLASS_IDS["skin_body"]
    if role == "pants":
        return PART_CLASS_IDS["pants"]
    if role == "tee":
        return PART_CLASS_IDS["tee"]
    if role == "jacket":
        return PART_CLASS_IDS["jacket"]
    return PART_CLASS_IDS["tee"]


def _rasterize_gbuffer_geometry_torch(
    panel: Dict[str, Any],
    width: int,
    height: int,
    fov_y_deg: float = 34.0,
) -> Dict[str, Any]:
    """Deterministic 1x Z-buffer pass emitting exact synchronized depth, normal_cam, and part_mask.

    Uses the exact same `compute_studio_camera` and `_rasterize_triangles_zbuffer`
    as `_render_panel_torch_pbr` so geometry buffers align pixel-for-pixel with
    the PBR studio beauty pass (both at 1x and 2x SSAA).
    """
    meshes = panel.get("meshes", [])
    depth_m = np.full((height, width), np.nan, dtype=np.float32)
    depth_u16 = np.full((height, width), 65535, dtype=np.uint16)
    normal_cam_rgb = np.zeros((height, width, 3), dtype=np.uint8)
    normal_cam_rgb[:, :, 0] = 128
    normal_cam_rgb[:, :, 1] = 128
    normal_cam_rgb[:, :, 2] = 255
    part_mask = np.zeros((height, width), dtype=np.uint8)

    if not meshes:
        return {
            "depth_m": depth_m,
            "depth_u16": depth_u16,
            "normal_cam_rgb": normal_cam_rgb,
            "part_mask": part_mask,
            "camera": None,
        }

    v_list: List[np.ndarray] = []
    n_list: List[np.ndarray] = []
    f_list: List[np.ndarray] = []
    vp_list: List[np.ndarray] = []
    tri_ds_list: List[np.ndarray] = []
    v_offset = 0

    for mspec in meshes:
        v = np.asarray(mspec["vertices"], dtype=np.float32)
        f = np.asarray(mspec["faces"], dtype=np.int64)
        if len(v) == 0 or len(f) == 0:
            continue
        if mspec.get("normals") is not None and len(mspec["normals"]) == len(v):
            n = np.asarray(mspec["normals"], dtype=np.float32)
        else:
            n = compute_smooth_vertex_normals(v, f)

        pbr = resolve_pbr_params(mspec)
        default_pid = infer_part_class_id(mspec)
        if mspec.get("vertex_part_ids") is not None and len(mspec["vertex_part_ids"]) == len(v):
            v_pids = np.asarray(mspec["vertex_part_ids"], dtype=np.uint8)
        else:
            v_pids = np.full(len(v), default_pid, dtype=np.uint8)

        v_list.append(v)
        n_list.append(n)
        f_list.append(f + v_offset)
        vp_list.append(v_pids)
        tri_ds_list.append(np.full(len(f), bool(pbr["double_sided"]), dtype=bool))
        v_offset += len(v)

    if not v_list:
        return {
            "depth_m": depth_m,
            "depth_u16": depth_u16,
            "normal_cam_rgb": normal_cam_rgb,
            "part_mask": part_mask,
            "camera": None,
        }

    all_v = np.vstack(v_list)
    all_n = np.vstack(n_list)
    all_f = np.vstack(f_list)
    all_vp = np.concatenate(vp_list)
    tri_ds = np.concatenate(tri_ds_list)

    azim = float(panel.get("azim", 90.0))
    elev = float(panel.get("elev", 8.0))
    cam = compute_studio_camera(
        all_v, azim_deg=azim, elev_deg=elev, width=width, height=height, fov_y_deg=fov_y_deg
    )

    z_near = float(cam["near"])
    z_far = float(cam["far"])
    z_span = max(z_far - z_near, 1e-4)
    depth_m.fill(np.float32(z_far))

    rel = all_v.astype(np.float64) - cam["cam_pos"][None, :]
    x_cam = rel @ cam["right"]
    y_cam = rel @ cam["up"]
    z_cam = rel @ cam["forward"]

    z_safe = np.maximum(z_cam, z_near)
    x_ndc = (x_cam * cam["fx"]) / z_safe
    y_ndc = (y_cam * cam["fy"]) / z_safe
    x_scr = (x_ndc * 0.5 + 0.5) * float(width)
    y_scr = (0.5 - y_ndc * 0.5) * float(height)
    z_norm_v = (z_cam - z_near) / z_span

    tx = x_scr[all_f]
    ty = y_scr[all_f]
    tz = z_norm_v[all_f]

    signed_area = (tx[:, 1] - tx[:, 0]) * (ty[:, 2] - ty[:, 0]) - (tx[:, 2] - tx[:, 0]) * (ty[:, 1] - ty[:, 0])
    in_front = z_cam[all_f].min(axis=1) > z_near
    cull_mask = in_front & (tri_ds | (signed_area < 0.0))

    z_tri_buf = _rasterize_triangles_zbuffer(tx, ty, tz, width, height, cull_mask=cull_mask)
    hit_mask = z_tri_buf != np.uint64(0xFFFFFFFFFFFFFFFF)

    if np.any(hit_mask):
        hit_flat = np.where(hit_mask)[0]
        win_tri = (z_tri_buf[hit_flat] & np.uint64(0xFFFFFFFF)).astype(np.int64)
        py_h = (hit_flat // width).astype(np.float64) + 0.5
        px_h = (hit_flat % width).astype(np.float64) + 0.5

        x0, x1, x2 = tx[win_tri, 0], tx[win_tri, 1], tx[win_tri, 2]
        y0, y1, y2 = ty[win_tri, 0], ty[win_tri, 1], ty[win_tri, 2]
        area_h = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
        inv_a = 1.0 / np.where(np.abs(area_h) > 1e-12, area_h, 1.0)
        w0 = np.clip(((x1 - px_h) * (y2 - py_h) - (x2 - px_h) * (y1 - py_h)) * inv_a, 0.0, 1.0)
        w1 = np.clip(((x2 - px_h) * (y0 - py_h) - (x0 - px_h) * (y2 - py_h)) * inv_a, 0.0, 1.0)
        w2 = np.clip(1.0 - w0 - w1, 0.0, 1.0)

        f0 = all_f[win_tri, 0]
        f1 = all_f[win_tri, 1]
        f2 = all_f[win_tri, 2]
        iz0 = 1.0 / z_safe[f0]
        iz1 = 1.0 / z_safe[f1]
        iz2 = 1.0 / z_safe[f2]
        pw0 = w0 * iz0
        pw1 = w1 * iz1
        pw2 = w2 * iz2
        pw_sum = np.maximum(pw0 + pw1 + pw2, 1e-12)
        b0 = (pw0 / pw_sum).astype(np.float32)[:, None]
        b1 = (pw1 / pw_sum).astype(np.float32)[:, None]
        b2 = (pw2 / pw_sum).astype(np.float32)[:, None]

        # Exact metric camera-space depth at winning pixel
        pos_w = b0 * all_v[f0] + b1 * all_v[f1] + b2 * all_v[f2]
        pix_z = ((pos_w.astype(np.float64) - cam["cam_pos"][None, :]) @ cam["forward"]).astype(np.float32)

        # Smooth camera-space surface normals (+X right, +Y up, +Z toward camera)
        norm_w = b0 * all_n[f0] + b1 * all_n[f1] + b2 * all_n[f2]
        is_back = signed_area[win_tri] > 0.0
        if np.any(is_back):
            norm_w[is_back] = -norm_w[is_back]
        norm_w = norm_w / np.maximum(np.linalg.norm(norm_w, axis=1, keepdims=True), 1e-6)

        nx_c = (norm_w.astype(np.float64) @ cam["right"]).astype(np.float32)
        ny_c = (norm_w.astype(np.float64) @ cam["up"]).astype(np.float32)
        nz_c = (norm_w.astype(np.float64) @ (-cam["forward"])).astype(np.float32)
        n_cam = np.stack([nx_c, ny_c, nz_c], axis=1)
        n_cam = n_cam / np.maximum(np.linalg.norm(n_cam, axis=1, keepdims=True), 1e-6)
        n_rgb = np.round(np.clip(n_cam * 0.5 + 0.5, 0.0, 1.0) * 255.0).astype(np.uint8)

        # Sharp integer part_mask using dominant barycentric vertex
        b_stack = np.concatenate([b0, b1, b2], axis=1)
        dom_k = np.argmax(b_stack, axis=1)
        tri_pids = np.stack([all_vp[f0], all_vp[f1], all_vp[f2]], axis=1)
        pix_pid = tri_pids[np.arange(len(hit_flat)), dom_k]

        pix_y = hit_flat // width
        pix_x = hit_flat % width
        depth_m[pix_y, pix_x] = pix_z
        d_norm = np.clip((pix_z.astype(np.float64) - z_near) / z_span, 0.0, 1.0)
        # Keep foreground strictly in [0, 65534] so 65535 unambiguously marks background
        depth_u16[pix_y, pix_x] = np.round(d_norm * 65534.0).astype(np.uint16)
        normal_cam_rgb[pix_y, pix_x] = n_rgb
        part_mask[pix_y, pix_x] = pix_pid

    # Enrich camera metadata with explicit pixel-space intrinsics for lockback QA
    cam_out = dict(cam)
    cam_out["width"] = int(width)
    cam_out["height"] = int(height)
    cam_out["fov_y_deg"] = float(fov_y_deg)
    cam_out["azim_deg"] = float(azim)
    cam_out["elev_deg"] = float(elev)
    cam_out["fx_px"] = float(0.5 * width * cam["fx"])
    cam_out["fy_px"] = float(0.5 * height * cam["fy"])
    cam_out["cx_px"] = float(0.5 * width)
    cam_out["cy_px"] = float(0.5 * height)

    return {
        "depth_m": depth_m,
        "depth_u16": depth_u16,
        "normal_cam_rgb": normal_cam_rgb,
        "part_mask": part_mask,
        "camera": cam_out,
    }


def render_panel_gbuffer(
    panel: Dict[str, Any],
    width: int = 768,
    height: int = 1024,
    ssaa: int = 2,
    theme: str = "light",
    backend: str = "auto",
    fov_y_deg: float = 34.0,
) -> Dict[str, Any]:
    """Render a synchronized M-R7a G-buffer pack for a single studio camera view.

    Returns dict with:
      - `beauty_rgb`: PIL.Image (RGB, width x height)
      - `depth_m`: float32 [H, W] camera-space metric depth in meters (bg = z_far)
      - `depth_u16`: uint16 [H, W] linearized depth normalized to [z_near, z_far] (bg = 65535)
      - `normal_cam_rgb`: uint8 [H, W, 3] smooth camera-space surface normals RGB
      - `part_mask`: uint8 [H, W] integer class map (0=bg, 1=skin_body, 2=head_neck, 3=pants, 4=tee, 5=jacket)
      - `bg_rgb`: uint8 [H, W, 3] studio cyclorama plate (for studio foreground segmentation QA)
      - `camera`: camera intrinsics & extrinsics metadata dict
      - `backend_used`: "pyrender" | "torch"
    """
    chosen = _resolve_backend(backend)
    backend_used = chosen
    if chosen == "pyrender":
        try:
            beauty_img = _render_panel_pyrender(panel, width, height, ssaa=ssaa, theme=theme)
        except Exception:
            backend_used = "torch"
            beauty_img = _render_panel_torch_pbr(panel, width, height, ssaa=ssaa, theme=theme)
    else:
        beauty_img = _render_panel_torch_pbr(panel, width, height, ssaa=ssaa, theme=theme)

    geom = _rasterize_gbuffer_geometry_torch(panel, width=width, height=height, fov_y_deg=fov_y_deg)
    bg_plate = render_cyclorama_backdrop(width, height, theme=theme)
    bg_u8 = np.round(np.clip(bg_plate, 0.0, 1.0) * 255.0).astype(np.uint8)

    return {
        "beauty_rgb": beauty_img,
        "depth_m": geom["depth_m"],
        "depth_u16": geom["depth_u16"],
        "normal_cam_rgb": geom["normal_cam_rgb"],
        "part_mask": geom["part_mask"],
        "bg_rgb": bg_u8,
        "camera": geom["camera"],
        "backend_used": backend_used,
    }
