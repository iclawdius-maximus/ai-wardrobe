#!/usr/bin/env python3
"""Standalone unit tests for alpha_repair (no pytest needed; run directly).

Regression cases from the 2026-12-21 flat-lay tearing incident (J's gray
henley, severed midsection + floating island + halo):
- fully severed midsection (no side bridges) -> detected torn, repaired
- detached floating island -> dropped
- enclosed interior hole -> sealed + inpainted with garment color
- healthy garment untouched (area preserved)
"""
import sys

import numpy as np

sys.path.insert(0, __file__.rsplit("/", 1)[0] + "/../approach2_worker")
from alpha_repair import analyze_cutout_tears, sanitize_garment_cutout  # noqa: E402

FAILURES = []


def check(name, cond):
    if cond:
        print(f"  PASS {name}")
    else:
        print(f"  FAIL {name}")
        FAILURES.append(name)


def shirt_mask(h=256, w=256):
    """Heather-gray shirt-like blob: torso + two sleeves."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    torso = ((xx - 128) / 60.0) ** 2 + ((yy - 128) / 78.0) ** 2 < 1.0
    sleeve_l = ((xx - 55) / 28.0) ** 2 + ((yy - 90) / 45.0) ** 2 < 1.0
    sleeve_r = ((xx - 201) / 28.0) ** 2 + ((yy - 90) / 45.0) ** 2 < 1.0
    return torso | sleeve_l | sleeve_r


def rgba_from(mask, rgb=(105, 108, 112)):
    rgb_img = np.full((*mask.shape, 3), rgb[0], dtype=np.uint8)
    rgb_img[:, :] = rgb
    return np.dstack([rgb_img, np.where(mask, 255, 0).astype(np.uint8)])


print("== incident case 1: fully severed midsection (no side bridges) ==")
base = shirt_mask()
severed = base & ~((np.mgrid[0:256, 0:256][0] > 150) & (np.mgrid[0:256, 0:256][0] < 182))
tears = analyze_cutout_tears(severed)
check("detected torn (2 fragments)", tears["torn"] and tears["fragments"] == 2)

repaired, meta = sanitize_garment_cutout(rgba_from(severed))
a = repaired[:, :, 3] >= 128
check("midsection reconnected", a[164:171, 100:161].mean() > 0.95)
check("repaired mask single piece", analyze_cutout_tears(a)["fragments"] == 1)
check("heal pixels reported", meta.get("healed_px", 0) > 0)
# Repaired region alpha must be fully opaque, not feathered mid-tear
check("seam alpha opaque", repaired[166, 120:150, 3].min() >= 250)

print("== incident case 2: detached floating island ==")
yy, xx = np.mgrid[0:256, 0:256].astype(np.float32)
island = severed.copy()
island[5:26, 235:256] = True  # far corner, clearly detached
check("island flagged torn (2+ fragments)", analyze_cutout_tears(island)["torn"])
rep_i, m_i = sanitize_garment_cutout(rgba_from(island))
check("island dropped", (rep_i[5:26, 235:256, 3] >= 128).sum() == 0)
check("garment kept after island removal", rep_i[:, :, 3].max() == 255)

print("== incident case 3: enclosed interior hole + inpaint ==")
inner = (yy > 140) & (yy < 178) & (xx > 96) & (xx < 164)
holed = base & ~inner
check("interior hole flagged torn", analyze_cutout_tears(holed)["torn"])
rgb_img = np.full((256, 256, 3), 105, dtype=np.uint8)
rgb_img[inner] = (250, 250, 250)  # hole shows background color underneath
holed_rgba = np.dstack([rgb_img, np.where(holed, 255, 0).astype(np.uint8)])
rep_h, _ = sanitize_garment_cutout(holed_rgba)
hole_rgb = rep_h[158, 130, :3]
check("hole sealed (alpha opaque)", rep_h[158, 130, 3] >= 250)
check("hole inpainted with garment color (not 250-bg)", abs(int(hole_rgb[0]) - 105) <= 12)

print("== healthy garment is preserved ==")
healthy = base
check("healthy not flagged torn", not analyze_cutout_tears(healthy)["torn"])
rep_w, _ = sanitize_garment_cutout(rgba_from(healthy))
area_ratio = float((rep_w[:, :, 3] >= 128).sum()) / float(healthy.sum())
check("healthy area preserved (+-15%)", 0.85 <= area_ratio <= 1.15)

print("== shoes slot keeps a pair (2 pieces allowed) ==")
left = np.zeros((128, 128), dtype=bool)
left[40:70, 20:50] = True
right = np.zeros((128, 128), dtype=bool)
right[40:70, 78:108] = True
pair = left | right
check("equal-large pair = occluded split (not torn)", not analyze_cutout_tears(pair)["torn"])
check("pair NOT torn with max_fragments=2", not analyze_cutout_tears(pair, max_fragments=2)["torn"])
check("occluded_split metadata set", analyze_cutout_tears(pair).get("occluded_split") is True)
rep_p, _ = sanitize_garment_cutout(rgba_from(pair), slot="shoes")
both = (rep_p[40:70, 20:50, 3] >= 128).sum() > 0 and (rep_p[40:70, 78:108, 3] >= 128).sum() > 0
check("both shoe pieces kept for slot=shoes", both)

print("== chip fragment beside garment = auto-filtered (v67 rule) ==")
chip = base.copy()
chip[5:14, 235:250] = True  # tiny disconnected chip (~135 px vs ~18k garment)
t = analyze_cutout_tears(chip)
check("chip island-filtered pre-analysis (not torn, 1 fragment)", not t["torn"] and t["fragments"] == 1)
rep_c, _ = sanitize_garment_cutout(rgba_from(chip))
check("chip dropped in repair", (rep_c[5:14, 235:250, 3] >= 128).sum() == 0)
check("garment survives chip removal", not analyze_cutout_tears(rep_c[:, :, 3] >= 128)["torn"])

print()
if FAILURES:
    print(f"FAILED: {len(FAILURES)} -> {FAILURES}")
    sys.exit(1)
print("ALL ALPHA-REPAIR TESTS PASSED")
