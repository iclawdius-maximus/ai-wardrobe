/**
 * Approach 2 — O1–O6 Multi-Garment Outfit Fixtures & Layer Utilities (V2 §6).
 *
 * Mirrors the 6 core physical garments (G1–G6) and 6 mandatory Outfit-First
 * PoC test scenarios (O1–O6) defined in docs/APPROACH-2-RECOMMENDATION-V2.md §6.
 */

import type {
  GarmentItemInput,
  GarmentSlot,
  OutfitFixtureId,
  OutfitFixturePreset,
  OutfitLayerSpec,
  OutfitSpec,
  OutfitStylingFlags,
} from './types';

export const DEFAULT_SLOT_Z_INDEX: Record<GarmentSlot, number> = {
  shoes: 5,
  bottom: 10,
  legwear: 12,
  base_layer: 15,
  inner_top: 20,
  one_piece: 20,
  mid_layer: 25,
  outerwear: 30,
  accessories: 40,
  watch: 45,
};

/** Six core PoC garments (G1–G6) with realistic Tier-1 cm specs. */
export const CORE_GARMENT_FIXTURES: Record<string, GarmentItemInput> = {
  G1: {
    id: 'g1_true_tee_M',
    name: 'G1 True-Size Cotton Tee',
    imageUri: 'fixture://garments/g1_true_tee_M.png',
    slot: 'inner_top',
    sizeLabel: 'M',
    category: 'tee',
    fabricStretch: 'medium',
    specsCm: {
      chestCm: 104,
      waistCm: 102,
      shoulderCm: 45.5,
      sleeveCm: 22.5,
      bodyLengthCm: 70,
      loftMm: 1.5,
      specTier: 1,
      confidence: 0.95,
    },
  },
  G2: {
    id: 'g2_tight_shirt_S',
    name: 'G2 Undersized Low-Stretch Shirt',
    imageUri: 'fixture://garments/g2_tight_shirt_S.png',
    slot: 'inner_top',
    sizeLabel: 'S',
    category: 'shirt',
    fabricStretch: 'low',
    specsCm: {
      chestCm: 93,
      waistCm: 88,
      shoulderCm: 42,
      sleeveCm: 60,
      bodyLengthCm: 64,
      loftMm: 1.2,
      specTier: 1,
      confidence: 0.95,
    },
  },
  G3: {
    id: 'g3_oversized_hoodie_XL',
    name: 'G3 Oversized Heavyweight Hoodie',
    imageUri: 'fixture://garments/g3_oversized_hoodie_XL.png',
    slot: 'mid_layer',
    sizeLabel: 'XL',
    category: 'hoodie',
    fabricStretch: 'medium',
    specsCm: {
      chestCm: 126,
      waistCm: 118,
      shoulderCm: 56,
      sleeveCm: 66,
      bodyLengthCm: 75,
      loftMm: 7.5,
      specTier: 1,
      confidence: 0.92,
    },
  },
  G4: {
    id: 'g4_graphic_tee_M',
    name: 'G4 Graphic / Striped Logo Top',
    imageUri: 'fixture://garments/g4_graphic_tee_M.png',
    slot: 'inner_top',
    sizeLabel: 'M',
    category: 'tee',
    fabricStretch: 'medium',
    specsCm: {
      chestCm: 105,
      waistCm: 103,
      shoulderCm: 46,
      sleeveCm: 23,
      bodyLengthCm: 71,
      loftMm: 1.6,
      specTier: 1,
      confidence: 0.94,
    },
  },
  G5: {
    id: 'g5_jeans_32x30',
    name: 'G5 Straight-Leg Denim Jeans',
    imageUri: 'fixture://garments/g5_jeans_32x30.png',
    slot: 'bottom',
    sizeLabel: '32x30',
    category: 'jeans',
    fabricStretch: 'rigid',
    specsCm: {
      waistCm: 84,
      hipCm: 103,
      inseamCm: 76.2,
      riseCm: 28,
      loftMm: 2.5,
      specTier: 1,
      confidence: 0.96,
    },
  },
  G6: {
    id: 'g6_chore_jacket_L',
    name: 'G6 Structured Open Chore Jacket',
    imageUri: 'fixture://garments/g6_chore_jacket_L.png',
    slot: 'outerwear',
    sizeLabel: 'L',
    category: 'jacket',
    fabricStretch: 'rigid',
    specsCm: {
      chestCm: 114,
      waistCm: 110,
      shoulderCm: 49,
      sleeveCm: 64.5,
      bodyLengthCm: 73,
      loftMm: 4.0,
      specTier: 1,
      confidence: 0.95,
    },
  },
};

/** Six mandatory Outfit-First PoC test scenarios (O1–O6) from V2 §6. */
export const OUTFIT_FIXTURES: OutfitFixturePreset[] = [
  {
    id: 'O1',
    title: 'O1 • 2-Piece Untucked',
    subtitle: 'G5 Jeans + G1 Tee (untucked)',
    stressTest: 'Baseline 2-garment waist overlap & hem placement',
    defaultStyling: {
      tuckMode: 'untucked',
      outerwearClosure: 'open',
      sleeveStyle: 'full',
    },
    garments: [CORE_GARMENT_FIXTURES.G5, CORE_GARMENT_FIXTURES.G1],
  },
  {
    id: 'O2',
    title: 'O2 • 2-Piece Tucked',
    subtitle: 'G5 Jeans + G4 Graphic Top (tucked)',
    stressTest: 'Tucked waistband occlusion + logo/pattern legibility',
    defaultStyling: {
      tuckMode: 'tucked',
      outerwearClosure: 'open',
      sleeveStyle: 'full',
    },
    garments: [CORE_GARMENT_FIXTURES.G5, CORE_GARMENT_FIXTURES.G4],
  },
  {
    id: 'O3',
    title: 'O3 • 3-Piece Open Outerwear',
    subtitle: 'G5 Jeans + G1 Tee + G6 Open Jacket',
    stressTest: 'Core MVP: 3-layer z-order & open-lapel hollow-center occlusion',
    defaultStyling: {
      tuckMode: 'untucked',
      outerwearClosure: 'open',
      sleeveStyle: 'full',
    },
    garments: [
      CORE_GARMENT_FIXTURES.G5,
      CORE_GARMENT_FIXTURES.G1,
      CORE_GARMENT_FIXTURES.G6,
    ],
  },
  {
    id: 'O4',
    title: 'O4 • 3-Piece Tucked + Coat',
    subtitle: 'G5 Jeans + G4 Graphic Tee (tucked) + G6 Open Jacket',
    stressTest: 'Compound boundary: tucked waistband + open lapel framing logo',
    defaultStyling: {
      tuckMode: 'tucked',
      outerwearClosure: 'open',
      sleeveStyle: 'full',
    },
    garments: [
      CORE_GARMENT_FIXTURES.G5,
      CORE_GARMENT_FIXTURES.G4,
      CORE_GARMENT_FIXTURES.G6,
    ],
  },
  {
    id: 'O5',
    title: 'O5 • Stacked Fit-Delta Stress',
    subtitle: 'G5 Jeans + G2 Tight Shirt + G3 Oversized Hoodie',
    stressTest: 'Per-garment fit accuracy: tight inner vs. oversized outer',
    defaultStyling: {
      tuckMode: 'untucked',
      outerwearClosure: 'open',
      sleeveStyle: 'full',
    },
    garments: [
      CORE_GARMENT_FIXTURES.G5,
      CORE_GARMENT_FIXTURES.G2,
      { ...CORE_GARMENT_FIXTURES.G3, slot: 'outerwear' },
    ],
  },
  {
    id: 'O6',
    title: 'O6 • 4-Piece Layered Stack',
    subtitle: 'G5 Jeans + G1 Tee + G3 Hoodie + G6 Jacket',
    stressTest: '4-garment 2-stage Track 1 vs. 4-pass DAG + outer-over-hoodie bulk conflict',
    defaultStyling: {
      tuckMode: 'untucked',
      outerwearClosure: 'open',
      sleeveStyle: 'full',
    },
    garments: [
      CORE_GARMENT_FIXTURES.G5,
      CORE_GARMENT_FIXTURES.G1,
      CORE_GARMENT_FIXTURES.G3,
      CORE_GARMENT_FIXTURES.G6,
    ],
  },
];

export function getOutfitFixture(id: OutfitFixtureId): OutfitFixturePreset {
  return OUTFIT_FIXTURES.find((f) => f.id === id) ?? OUTFIT_FIXTURES[0];
}

/**
 * Deterministic client-side cache key preview (FNV-1a 64-bit hex).
 * Authoritative SHA-256 cache key is computed on the Engine Server.
 */
export function computeClientCacheKey(
  avatarId: string,
  layers: OutfitLayerSpec[],
  styling: OutfitStylingFlags,
  engineVersion = 'a2-v2.0',
): string {
  const sortedLayers = [...layers]
    .sort((a, b) => a.z_index - b.z_index || a.garment_id.localeCompare(b.garment_id))
    .map((l) => `${l.slot}:${l.z_index}:${l.garment_id}:${l.size}`);
  const canonical = JSON.stringify({
    avatar_id: avatarId,
    layers: sortedLayers,
    styling,
    engine_version: engineVersion,
  });
  let h1 = 0x811c9dc5;
  let h2 = 0x01000193;
  for (let i = 0; i < canonical.length; i += 1) {
    const c = canonical.charCodeAt(i);
    h1 = Math.imul(h1 ^ c, 0x01000193) >>> 0;
    h2 = Math.imul(h2 ^ (c + i), 0x85ebca6b) >>> 0;
  }
  return `a2ck_${h1.toString(16).padStart(8, '0')}${h2.toString(16).padStart(8, '0')}`;
}

/** Build an OutfitSpec from garments + styling flags. */
export function buildOutfitSpec(params: {
  outfitId: string;
  avatarId: string;
  garments: GarmentItemInput[];
  styling: OutfitStylingFlags;
}): OutfitSpec {
  const layers: OutfitLayerSpec[] = params.garments.map((g, idx) => ({
    garment_id: g.id,
    slot: g.slot,
    z_index: DEFAULT_SLOT_Z_INDEX[g.slot] ?? 20 + idx,
    size: g.sizeLabel,
    ...(g.source ? { garment_photo_type: g.source } : {}),
    ...(g.originalImageUri ? { garment_source_image_uri: g.originalImageUri } : {}),
    garment: g,
  }));
  layers.sort((a, b) => a.z_index - b.z_index);
  return {
    outfit_id: params.outfitId,
    avatar_id: params.avatarId,
    layers,
    styling: params.styling,
    cache_key: computeClientCacheKey(params.avatarId, layers, params.styling),
  };
}
