#!/usr/bin/env python3
"""Deterministic 512x512 seamless procedural PBR texture pack generator (M-R3).

Generates tileable tangent-space normal maps (OpenGL +Y convention, matching
glTF 2.0, Three.js, and `spike/render_studio.py`) and roughness maps for:
  - cotton_jersey_{normal,roughness}.png
  - denim_twill_{normal,roughness}.png
  - wool_weave_{normal,roughness}.png
  - skin_micro_normal.png
  - skin_roughness_atlas.png  (aligned to canonical `anny_uv_atlas_v1.npz`)
  - uv_checker_orientation.png (EXGL vs Colab flipY parity check)

All maps are 100% deterministic (fixed numpy PCG64 seeds, zero external assets)
and saved into `spike/assets/textures/v1/` ready for one-time upload to
Supabase Storage `spike-artifacts/assets/textures/v1/`.

Usage:
    ./venv/bin/python tools/generate_pbr_textures.py
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Tuple

import numpy as np
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT_DIR = REPO_ROOT / "spike" / "assets" / "textures" / "v1"
DEFAULT_UV_ATLAS = REPO_ROOT / "spike" / "assets" / "anny_uv_atlas_v1.npz"
DEFAULT_REGIONS_JSON = REPO_ROOT / "spike" / "assets" / "anny_regions_v1.json"


def _periodic_value_noise(size: int, freq: int, seed: int) -> np.ndarray:
    """Seamless periodic bicubic/bilinear value noise on a [size, size] torus."""
    rng = np.random.default_rng(seed)
    grid = rng.standard_normal((freq, freq)).astype(np.float64)
    # Periodic coordinates in [0, freq)
    t = np.linspace(0.0, float(freq), size, endpoint=False)
    i0 = np.floor(t).astype(np.int64) % freq
    i1 = (i0 + 1) % freq
    f = t - np.floor(t)
    # Smoothstep (quintic Perlin fade) for C2 continuity
    s = f * f * f * (f * (f * 6.0 - 15.0) + 10.0)

    sx = s[None, :]
    sy = s[:, None]
    v00 = grid[i0[:, None], i0[None, :]]
    v10 = grid[i0[:, None], i1[None, :]]
    v01 = grid[i1[:, None], i0[None, :]]
    v11 = grid[i1[:, None], i1[None, :]]
    top = v00 * (1.0 - sx) + v10 * sx
    bot = v01 * (1.0 - sx) + v11 * sx
    return top * (1.0 - sy) + bot * sy


def _periodic_fbm(size: int, freqs: Tuple[int, ...], weights: Tuple[float, ...], seed: int) -> np.ndarray:
    acc = np.zeros((size, size), dtype=np.float64)
    w_sum = 0.0
    for idx, (fr, wt) in enumerate(zip(freqs, weights)):
        acc += wt * _periodic_value_noise(size, fr, seed + idx * 97)
        w_sum += wt
    acc /= max(w_sum, 1e-8)
    # Normalize to roughly [-1, 1]
    std = float(acc.std())
    if std > 1e-6:
        acc /= (2.5 * std)
    return np.clip(acc, -1.0, 1.0)


def height_to_normal_opengl(height: np.ndarray, strength: float = 2.0) -> np.ndarray:
    """Convert periodic [H, W] float heightfield to OpenGL +Y tangent-space uint8 normal map.

    Convention (glTF 2.0 / Three.js):
      R = +X (right), G = +Y (up, i.e. -row), B = +Z (out of surface)
      Flat normal = (128, 128, 255).
    """
    h = np.asarray(height, dtype=np.float64)
    # Periodic central differences (guarantees seamless tile wrap!)
    dx = 0.5 * (np.roll(h, -1, axis=1) - np.roll(h, 1, axis=1))
    # Row increases downward, so +Y tangent points toward -row: dH/dY = -(H[y+1] - H[y-1]) / 2
    dy = -0.5 * (np.roll(h, -1, axis=0) - np.roll(h, 1, axis=0))

    nx = -dx * strength
    ny = -dy * strength
    nz = np.ones_like(h)
    inv_len = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz)
    nx *= inv_len
    ny *= inv_len
    nz *= inv_len

    rgb = np.stack([nx * 0.5 + 0.5, ny * 0.5 + 0.5, nz * 0.5 + 0.5], axis=-1)
    return np.round(np.clip(rgb, 0.0, 1.0) * 255.0).astype(np.uint8)


def generate_cotton_jersey(size: int = 512) -> Tuple[Image.Image, Image.Image]:
    """Fine vertical knit wales + interlocking chevron courses + organic cotton slub."""
    y = np.linspace(0.0, 2.0 * math.pi, size, endpoint=False)[:, None]
    x = np.linspace(0.0, 2.0 * math.pi, size, endpoint=False)[None, :]

    # ~48 vertical knit wales across 25cm (clearly legible jersey ribs without moire)
    n_wales = 48.0
    n_courses = 64.0
    # Interlocking knit V-loop chevron phase
    wale_phase = x * n_wales
    chevron = 0.55 * np.sin(y * n_courses + 0.55 * np.abs(np.sin(0.5 * wale_phase)))
    wales = np.cos(wale_phase)
    # Subtle micro-thread twist + organic cotton fiber slub
    slub_x = _periodic_fbm(size, (8, 16, 32), (0.5, 0.35, 0.15), seed=101)
    slub_y = _periodic_fbm(size, (4, 12, 24), (0.5, 0.35, 0.15), seed=137)
    fine_grain = _periodic_fbm(size, (32, 64, 128), (0.4, 0.4, 0.2), seed=173)

    height = (
        0.46 * wales
        + 0.30 * chevron
        + 0.14 * slub_x
        + 0.10 * slub_y
        + 0.16 * fine_grain
    )
    normal_rgb = height_to_normal_opengl(height, strength=2.6)

    # Roughness in [0.80, 0.94] — soft matte jersey with subtle yarn crest sheen breakup
    r_field = 0.87 - 0.045 * wales + 0.035 * slub_x + 0.025 * fine_grain
    r_u8 = np.round(np.clip(r_field, 0.80, 0.94) * 255.0).astype(np.uint8)

    return Image.fromarray(normal_rgb, mode="RGB"), Image.fromarray(r_u8, mode="L")


def generate_denim_twill(size: int = 512) -> Tuple[Image.Image, Image.Image]:
    """45-degree 3x1 diagonal twill ridges + warp/weft grain + subtle slub."""
    y = np.linspace(0.0, 2.0 * math.pi, size, endpoint=False)[:, None]
    x = np.linspace(0.0, 2.0 * math.pi, size, endpoint=False)[None, :]

    # 3x1 diagonal twill lines at 45 degrees (64 ridges per 25cm)
    n_twill = 56.0
    diag = (x + y) * n_twill
    # Asymmetric 3-over-1 twill ridge profile (fundamental + 2nd harmonic)
    twill = 0.68 * np.sin(diag) + 0.22 * np.sin(2.0 * diag + 0.4)
    # Orthogonal warp & weft yarn micro-texture
    warp = np.cos(x * n_twill * 1.0)
    weft = np.cos(y * n_twill * 1.0)
    # Characteristic denim vertical warp slub streaks
    slub = _periodic_fbm(size, (6, 16, 48), (0.45, 0.35, 0.20), seed=211)
    fine = _periodic_fbm(size, (32, 64, 128), (0.35, 0.40, 0.25), seed=251)

    height = (
        0.55 * twill
        + 0.16 * warp
        + 0.14 * weft
        + 0.14 * slub
        + 0.14 * fine
    )
    normal_rgb = height_to_normal_opengl(height, strength=3.1)

    # Roughness in [0.72, 0.88]
    r_field = 0.80 - 0.045 * twill + 0.035 * slub + 0.025 * fine
    r_u8 = np.round(np.clip(r_field, 0.72, 0.88) * 255.0).astype(np.uint8)

    return Image.fromarray(normal_rgb, mode="RGB"), Image.fromarray(r_u8, mode="L")


def generate_wool_weave(size: int = 512) -> Tuple[Image.Image, Image.Image]:
    """Coarser 2x2 outerwear plain/basket weave + organic fiber grain."""
    y = np.linspace(0.0, 2.0 * math.pi, size, endpoint=False)[:, None]
    x = np.linspace(0.0, 2.0 * math.pi, size, endpoint=False)[None, :]

    n_weave = 36.0
    checker = np.sin(x * n_weave) * np.sin(y * n_weave)
    diag = np.sin((x - y) * n_weave * 0.75)
    fiber = _periodic_fbm(size, (12, 32, 96), (0.4, 0.35, 0.25), seed=307)

    height = 0.50 * checker + 0.25 * diag + 0.25 * fiber
    normal_rgb = height_to_normal_opengl(height, strength=2.8)

    # Roughness in [0.68, 0.82]
    r_field = 0.75 - 0.035 * checker + 0.035 * fiber
    r_u8 = np.round(np.clip(r_field, 0.68, 0.82) * 255.0).astype(np.uint8)

    return Image.fromarray(normal_rgb, mode="RGB"), Image.fromarray(r_u8, mode="L")


def generate_skin_micro_normal(size: int = 512) -> Image.Image:
    """Isotropic organic skin micro-pore / fine grain normal map (breaks up CG plastic sheen)."""
    macro = _periodic_fbm(size, (8, 16, 32), (0.35, 0.40, 0.25), seed=401)
    mid = _periodic_fbm(size, (32, 64), (0.55, 0.45), seed=433)
    pores = _periodic_fbm(size, (64, 128), (0.5, 0.5), seed=467)
    # Soft micro-dimples: gently sharpen negative valleys to mimic subtle skin pores
    pore_relief = pores - 0.35 * np.maximum(-pores, 0.0) ** 2
    height = 0.25 * macro + 0.35 * mid + 0.40 * pore_relief
    # Gentle amplitude so skin reads natural/silky rather than pebbled
    normal_rgb = height_to_normal_opengl(height, strength=1.15)
    return Image.fromarray(normal_rgb, mode="RGB")


def generate_skin_roughness_atlas(
    size: int = 512,
    uv_atlas_path: Path = DEFAULT_UV_ATLAS,
    regions_json_path: Path = DEFAULT_REGIONS_JSON,
) -> Image.Image:
    """Canonical 512x512 anatomical skin roughness atlas aligned to `anny_uv_atlas_v1.npz`.

    Anatomical roughness profile:
      - sculptural head_face / head_scalp / interior: 0.72 (calm matte sculptural finish)
      - neck / torso_upper (collarbone & shoulders):  0.50 (subtle natural sheen)
      - torso_lower / arms_upper / forearms / legs:   0.58 (balanced natural skin)
    """
    base_rough = np.full((size, size), 0.58, dtype=np.float32)

    if uv_atlas_path.exists() and regions_json_path.exists():
        atlas = np.load(uv_atlas_path)
        uv = np.asarray(atlas["uv_coords"], dtype=np.float64)
        uv_f = np.asarray(atlas["uv_faces"], dtype=np.int64)
        orig_idx = np.asarray(atlas["orig_vert_idx"], dtype=np.int64)
        regions = json.loads(regions_json_path.read_text(encoding="utf-8"))["regions"]

        # Per-original-vertex roughness target
        v_rough = np.full(int(orig_idx.max()) + 1, 0.58, dtype=np.float32)
        for rn, rval in (
            ("head_face", 0.72),
            ("head_scalp", 0.74),
            ("eyes_mouth_interior", 0.78),
            ("neck", 0.54),
            ("torso_upper", 0.49),
            ("arms_upper", 0.54),
            ("forearms_hands", 0.58),
            ("torso_lower", 0.56),
            ("thighs", 0.58),
            ("calves_feet", 0.60),
        ):
            idxs = np.asarray(regions.get(rn, []), dtype=np.int64)
            if len(idxs) > 0:
                v_rough[idxs] = rval

        uv_r = v_rough[orig_idx]
        # Rasterize face-mean roughness into [size, size] using PIL polygon draw (fast & deterministic)
        r_img = Image.new("L", (size, size), int(round(0.58 * 255)))
        draw = ImageDraw.Draw(r_img)
        f_r = uv_r[uv_f].mean(axis=1)
        # Convert glTF UV (v=0 bottom -> row=size-1) to image pixel coords
        px = uv[:, 0] * (size - 1)
        py = (1.0 - uv[:, 1]) * (size - 1)
        for fi in range(len(uv_f)):
            a, b, c = int(uv_f[fi, 0]), int(uv_f[fi, 1]), int(uv_f[fi, 2])
            val = int(round(float(np.clip(f_r[fi], 0.35, 0.90)) * 255.0))
            draw.polygon([(px[a], py[a]), (px[b], py[b]), (px[c], py[c])], fill=val)
        base_rough = np.asarray(r_img, dtype=np.float32) / 255.0

    # Add subtle micro-roughness breakup (+-0.03) so specular highlights feel organic
    micro = _periodic_fbm(size, (16, 48, 96), (0.4, 0.35, 0.25), seed=509).astype(np.float32)
    out = np.clip(base_rough + 0.03 * micro, 0.42, 0.85)
    return Image.fromarray(np.round(out * 255.0).astype(np.uint8), mode="L")


def generate_uv_checker_orientation(size: int = 512) -> Image.Image:
    """Explicit asymmetric orientation checker (TOP/UP markers) for EXGL vs Colab flipY parity."""
    img = Image.new("RGB", (size, size), (240, 240, 244))
    draw = ImageDraw.Draw(img)
    cells = 8
    step = size // cells
    quad_colors = (
        ((232, 93, 93), (248, 200, 200)),   # Top-Left: Red
        ((72, 169, 108), (196, 236, 210)),  # Top-Right: Green
        ((74, 132, 224), (198, 218, 248)),  # Bottom-Left: Blue
        ((230, 174, 62), (250, 232, 190)),  # Bottom-Right: Gold
    )
    for row in range(cells):
        for col in range(cells):
            q = (0 if row < cells // 2 else 2) + (0 if col < cells // 2 else 1)
            c_pair = quad_colors[q]
            fill = c_pair[(row + col) % 2]
            draw.rectangle([col * step, row * step, (col + 1) * step, (row + 1) * step], fill=fill)

    # Bold TOP/UP arrow + corner labels so any vertical flip is immediately obvious
    draw.rectangle([0, 0, size - 1, 34], fill=(24, 28, 36))
    draw.text((16, 10), "TOP (V=1.0 / ROW=0)  --->  U+", fill=(255, 255, 255))
    draw.rectangle([0, size - 34, size - 1, size - 1], fill=(24, 28, 36))
    draw.text((16, size - 24), "BOTTOM (V=0.0 / ROW=H)", fill=(220, 220, 226))
    cx, cy = size // 2, size // 2
    draw.polygon([(cx, cy - 90), (cx - 55, cy + 15), (cx + 55, cy + 15)], fill=(20, 24, 32))
    draw.rectangle([cx - 20, cy + 15, cx + 20, cy + 90], fill=(20, 24, 32))
    return img


def generate_all_pbr_textures(out_dir: Path = DEFAULT_OUT_DIR, size: int = 512) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    c_norm, c_rough = generate_cotton_jersey(size)
    d_norm, d_rough = generate_denim_twill(size)
    w_norm, w_rough = generate_wool_weave(size)
    s_norm = generate_skin_micro_normal(size)
    s_rough = generate_skin_roughness_atlas(size)
    checker = generate_uv_checker_orientation(size)

    outputs = {
        "cotton_jersey_normal.png": c_norm,
        "cotton_jersey_roughness.png": c_rough,
        "denim_twill_normal.png": d_norm,
        "denim_twill_roughness.png": d_rough,
        "wool_weave_normal.png": w_norm,
        "wool_weave_roughness.png": w_rough,
        "skin_micro_normal.png": s_norm,
        "skin_roughness_atlas.png": s_rough,
        "uv_checker_orientation.png": checker,
    }
    manifest = {}
    for fname, im in outputs.items():
        dest = out_dir / fname
        im.save(dest, format="PNG", compress_level=6, optimize=False)
        manifest[fname] = {
            "path": str(dest),
            "size": list(im.size),
            "mode": im.mode,
            "bytes": int(dest.stat().st_size),
        }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    manifest = generate_all_pbr_textures()
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
