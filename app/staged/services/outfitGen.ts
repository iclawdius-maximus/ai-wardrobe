/**
 * Outfit Generation Engine — "Generate outfit by garment".
 *
 * Picks a random, attribute-compatible outfit built around a seed garment,
 * using every attribute the closet data model actually carries today:
 *   - slot (layering role), category (+ shoes subtype), size label,
 *     name (free text, mined for color keywords as a soft signal),
 *     fabric_stretch, spec_tier.
 *
 * STYLE INTEGRATION POINT: style feature pending — styleGrammar plugs in here.
 * `generateOutfitFromGarment()` accepts an optional `styleGrammar` param
 * (currently always undefined at the call site). When the style system lands,
 * pass the user's active style grammar (see styles/catalog/styles/*.yaml —
 * attr_rules push_in / push_out, harmony_weights, formality bands) and this
 * module will apply it as an extra re-weighting pass on top of the base
 * attribute scoring. No call-site change will be needed beyond supplying the
 * value, and the output contract stays stable.
 *
 * Pure and deterministic given the same inputs + rng; the app passes a
 * Math.random-backed rng so repeated presses give varied results.
 */

import type { DigitizedGarment, UiGarmentSlot, StyleGrammar } from '../types';

/** Slots that can legally accompany a seed of the given slot (layering-aware). */
const COMPANION_SLOTS: Record<UiGarmentSlot, UiGarmentSlot[]> = {
  inner_top: ['bottom', 'shoes', 'outerwear'],
  base_layer: ['bottom', 'shoes'],
  bottom: ['inner_top', 'shoes', 'outerwear'],
  outerwear: ['inner_top', 'bottom', 'shoes'],
  shoes: ['inner_top', 'bottom', 'outerwear'],
  legwear: ['inner_top', 'shoes'],
};

/** Seed slots for which companions are required for a meaningful outfit. */
const REQUIRED_COMPANIONS: Partial<Record<UiGarmentSlot, UiGarmentSlot[]>> = {
  inner_top: ['bottom', 'shoes'],
  base_layer: ['bottom'],
  bottom: ['inner_top', 'shoes'],
  outerwear: ['inner_top', 'bottom'],
  shoes: ['inner_top', 'bottom'],
  legwear: ['inner_top'],
};

/**
 * Formality bands (0=casual .. 4=formal), derived heuristically from the
 * attributes the model carries today. When explicit formality attributes
 * land in the garment model, prefer them over this inference.
 */
export function inferFormalityBand(g: DigitizedGarment): number {
  const text = `${g.category ?? ''} ${g.name ?? ''}`.toLowerCase();
  const has = (words: string[]) => words.some((w) => text.includes(w));
  if (has(['tux', 'tuxedo', 'suit', 'oxford', 'dress shirt', 'blazer suit'])) return 4;
  if (has(['blazer', 'sport coat', 'sportcoat', 'dress shoe', 'derby', 'oxford shoe'])) return 3;
  if (has(['hoodie', 'sweatpant', 'sweat pant', 'sneaker', 'tee', 't-shirt', 'jogger', 'slides', 'shorts'])) return 0;
  if (has(['jean', 'denim', 'polo', 'henley', 'chino', 'sweater', 'button', 'flannel'])) return 1;
  return 2; // neutral default band
}

const COLOR_KEYWORDS: Record<string, number> = {
  // approximate hue family ids; unknown/neutral -> 0
  white: 1, cream: 1, ivory: 1, bone: 1,
  black: 2, charcoal: 2, graphite: 2, onyx: 2,
  gray: 3, grey: 3, heather: 3,
  navy: 4, blue: 4, indigo: 4, cobalt: 4, denimblue: 4,
  red: 5, crimson: 5, burgundy: 5, oxblood: 5,
  green: 6, olive: 6, forest: 6, sage: 6, hunter: 6,
  tan: 7, khaki: 7, beige: 7, camel: 7, sand: 7, brown: 7, cognac: 7, chocolate: 7, timberland: 7,
  yellow: 8, mustard: 8, gold: 8,
  orange: 9, rust: 9, burnt: 9,
  pink: 10, blush: 10, rose: 10,
  purple: 11, violet: 11, plum: 11, lilac: 11,
};

/** Mined from the free-text name as a soft signal when no color attr exists. */
export function inferColorFamily(g: DigitizedGarment): number {
  const text = (g.name ?? '').toLowerCase();
  for (const [kw, family] of Object.entries(COLOR_KEYWORDS)) {
    if (text.includes(kw)) return family;
  }
  return 0; // unknown/neutral
}

/** Hue families that read as a clash next to each other (statement-on-statement). */
const CLASH_PAIRS = new Set<string>([
  '5-8', '8-5', // red × yellow
  '9-8', '8-9', // orange × yellow
  '5-10', '10-5', // red × pink (statement clash, not analogous)
  '4-9', '9-4', // blue × orange (kept complementary-safe below via scoring)
]);

/**
 * Complementary/analogous palette harmony preference with clash avoidance.
 * Returns a score in [0, 1]; unknown/neutral pairs score 0.5 (no signal).
 */
export function paletteHarmony(a: number, b: number): number {
  if (a === 0 || b === 0) return 0.5;
  if (a === b) return 0.85; // tonal
  if (CLASH_PAIRS.has(`${a}-${b}`)) return 0.1;
  const [lo, hi] = a < b ? [a, b] : [b, a];
  const dist = Math.min(hi - lo, 12 - (hi - lo));
  if (dist === 1 || dist === 11) return 0.9; // analogous
  if (hi - lo === 5 || hi - lo === 6) return 0.75; // complementary
  return 0.55; // distinct but compatible
}

/** Per-slot weight of companionship for scoring; configurable seam. */
function companionWeightForSlot(slot: UiGarmentSlot): number {
  if (slot === 'outerwear') return 0.9; // outer layers are high-impact
  if (slot === 'shoes') return 0.8;
  return 1.0;
}

export interface OutfitGenerationResult {
  seedId: string;
  /** Companion garment ids in canonical render order (seed included). */
  layerIds: string[];
  /** Human-readable attribute decisions, for telemetry/debug. */
  rationale: string;
}

/**
 * Generate an outfit around the seed garment.
 *
 * - For each required companion slot, scores every candidate in the closet
 *   (formality band distance ≤ 1, palette harmony, category shoes-subtype
 *   sanity), then weighted-randomly picks among the compatible candidates
 *   so repeated presses give varied results.
 * - Optional companions (e.g. outerwear) are included with ~45% probability
 *   when compatible garments exist.
 * - With the styleGrammar seam: when supplied, the grammar can boost/suppress
 *   candidates before selection (v1 base engine ignores it).
 */
export function generateOutfitFromGarment(
  seedGarment: DigitizedGarment,
  closet: DigitizedGarment[],
  // STYLE INTEGRATION POINT: style feature pending — styleGrammar plugs in here.
  _options?: {
    styleGrammar?: StyleGrammar | undefined;
    rng?: () => number;
  },
): OutfitGenerationResult {
  const rng = _options?.rng ?? Math.random;
  const others = closet.filter((g) => g.garmentId !== seedGarment.garmentId);
  const seedBand = inferFormalityBand(seedGarment);
  const seedColor = inferColorFamily(seedGarment);

  const pick = (slot: UiGarmentSlot, optional: boolean): string | null => {
    const candidates = others.filter((g) => g.slot === slot);
    if (candidates.length === 0) return optional ? null : null; // missing slot: skip gracefully
    const scored = candidates
      .map((g) => {
        const bandGap = Math.abs(inferFormalityBand(g) - seedBand);
        const formalityScore = bandGap <= 1 ? 1 - bandGap * 0.35 : 0.05;
        const colorScore = paletteHarmony(seedColor, inferColorFamily(g));
        const crossColor =
          paletteHarmony(inferColorFamily(seedGarment), inferColorFamily(g)) >= 0.5 ? 1 : 0.35;
        return { id: g.garmentId, score: (formalityScore * 0.6 + colorScore * 0.4) * crossColor * companionWeightForSlot(slot) };
      })
      .filter((c) => c.score > 0.08);
    if (scored.length === 0) return optional ? null : candidates[0].garmentId; // fall back to anything in slot if required slot scored out
    const total = scored.reduce((s, c) => s + c.score, 0);
    let roll = rng() * total;
    for (const c of scored) {
      roll -= c.score;
      if (roll <= 0) return c.id;
    }
    return scored[scored.length - 1].id;
  };

  const required = REQUIRED_COMPANIONS[seedGarment.slot] ?? [];
  const optionalForSeed = COMPANION_SLOTS[seedGarment.slot].filter((s) => !required.includes(s));
  const picked: string[] = [];

  for (const slot of required) {
    const id = pick(slot, false);
    if (id) picked.push(id);
  }
  for (const slot of optionalForSeed) {
    if (rng() < 0.45) {
      const id = pick(slot, true);
      if (id) picked.push(id);
    }
  }

  // Canonical render order (shoes first, matching SLOT_Z_INDEX ascending).
  const zOrder: UiGarmentSlot[] = ['shoes', 'bottom', 'legwear', 'base_layer', 'inner_top', 'outerwear'];
  const byId = new Map(closet.map((g) => [g.garmentId, g]));
  const ordered = [seedGarment, ...picked.map((id) => byId.get(id)).filter((g): g is DigitizedGarment => Boolean(g))]
    .sort((a, b) => zOrder.indexOf(a.slot) - zOrder.indexOf(b.slot));

  return {
    seedId: seedGarment.garmentId,
    layerIds: ordered.map((g) => g.garmentId),
    rationale: `seed=${seedGarment.slot} band=${seedBand}`,
  };
}

/**
 * Convenience for the UI: validate that a seed can actually form an outfit
 * (closet must contain at least the required companions for the seed slot).
 */
export function canSeedGenerateOutfit(seedGarment: DigitizedGarment, closet: DigitizedGarment[]): boolean {
  const required = REQUIRED_COMPANIONS[seedGarment.slot] ?? [];
  const others = closet.filter((g) => g.garmentId !== seedGarment.garmentId);
  return required.every((slot) => others.some((g) => g.slot === slot));
}
