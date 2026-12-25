import assert from 'node:assert/strict';
import {
  canSeedGenerateOutfit,
  generateOutfitFromGarment,
  inferFormalityBand,
  inferColorFamily,
  paletteHarmony,
} from '../app/staged/services/outfitGen';
import { getOutfitNotificationTarget } from '../app/staged/services/outfitNotifications';
import type { DigitizedGarment } from '../app/staged/types';

function g(
  garmentId: string,
  slot: DigitizedGarment['slot'],
  name = '',
  category = '',
): DigitizedGarment {
  return {
    garmentId,
    name: name || garmentId,
    slot,
    size: 'M',
    category,
    source: 'flat-lay',
    originalImageUri: `https://cdn.example.com/${garmentId}_orig.jpg`,
    cutoutUri: `https://cdn.example.com/${garmentId}.png`,
    createdAt: '2026-12-24T00:00:00Z',
  };
}

const CLOSET: DigitizedGarment[] = [
  g('white_tee', 'inner_top', 'White Tee'),
  g('henley_navy', 'inner_top', 'Navy Henley'),
  g('hoodie_black', 'inner_top', 'Black Hoodie'),
  g('jeans_light', 'bottom', 'Light Wash Jeans'),
  g('jeans_black', 'bottom', 'Black Jeans'),
  g('sneakers_white', 'shoes', 'White Sneakers', 'sneakers'),
  g('boots_brown', 'shoes', 'Brown Boots', 'boots'),
  g('jacket_olive', 'outerwear', 'Olive Jacket'),
];

// ── Slot rule tests ──────────────────────────────────────────────────────────

const seedTee = CLOSET[0];

it('generation includes ONLY companions (seed + required companions at minimum)', () => {
  const res = generateOutfitFromGarment(seedTee, CLOSET, { rng: () => 0.99 });
  const byId = new Map(CLOSET.map((x) => [x.garmentId, x]));
  const slots = res.layerIds.map((id) => byId.get(id)!.slot);
  assert.ok(slots.includes('inner_top'), 'seed present');
  assert.ok(slots.includes('bottom'), 'required bottom');
  assert.ok(slots.includes('shoes'), 'required shoes');
  // No duplicate slots in a single generated outfit
  assert.equal(new Set(slots).size, slots.length, 'no duplicate slots');
});

it('seed garment is always part of the result', () => {
  for (let i = 0; i < 10; i++) {
    const res = generateOutfitFromGarment(seedTee, CLOSET, { rng: Math.random });
    assert.ok(res.layerIds.includes(seedTee.garmentId));
  }
});

it('bottom seed produces top + shoes (required companions)', () => {
  const seed = CLOSET[3]; // light jeans
  const res = generateOutfitFromGarment(seed, CLOSET, { rng: () => 0.5 });
  const byId = new Map(CLOSET.map((x) => [x.garmentId, x]));
  const slots = res.layerIds.map((id) => byId.get(id)!.slot);
  assert.ok(slots.includes('inner_top'));
  assert.ok(slots.includes('shoes'));
});

it('repeated presses give varied results (randomization seam works)', () => {
  const seen = new Set<string>();
  for (let i = 0; i < 40; i++) {
    const res = generateOutfitFromGarment(seedTee, CLOSET, { rng: Math.random });
    seen.add(res.layerIds.join(','));
  }
  assert.ok(seen.size > 1, `expected variety, got ${seen.size} distinct results`);
});

it('deterministic given the same rng', () => {
  const a = generateOutfitFromGarment(seedTee, CLOSET, { rng: () => 0.42 });
  const b = generateOutfitFromGarment(seedTee, CLOSET, { rng: () => 0.42 });
  assert.deepEqual(a.layerIds, b.layerIds);
});

// ── Attribute scoring tests ──────────────────────────────────────────────────

it('formality band inference maps casual/neutral/formal attributes', () => {
  assert.ok(inferFormalityBand(g('x', 'inner_top', 'Ripped Tee')) < 2);
  assert.ok(inferFormalityBand(g('x', 'shoes', 'Brown Dress Shoe Derby')) >= 2);
  assert.equal(inferFormalityBand(g('x', 'bottom', 'Plain Trousers')), 2);
});

it('color family inference reads the name as soft signal', () => {
  assert.equal(inferColorFamily(g('x', 'inner_top', 'Black Hoodie')), 2);
  assert.equal(inferColorFamily(g('x', 'inner_top', 'Mystery Top')), 0);
});

it('palette harmony prefers tonal/analogous, discourages clashes', () => {
  assert.ok(paletteHarmony(1, 1) > paletteHarmony(5, 8)); // red vs yellow is worse than tonal
  assert.ok(paletteHarmony(0, 4) > paletteHarmony(5, 8)); // unknown beats clash
  assert.ok(paletteHarmony(4, 9) < paletteHarmony(10, 11)); // clash pair worse than analogous
});

it('formality-matched companions preferred within 1 band', () => {
  // hoodie (band 0) with dress-shoe-level footwear would violate the ≤1 rule
  const hoodie = g('hoodie2', 'inner_top', 'Black Hoodie');
  const closet = [
    hoodie,
    g('tux_shoes', 'shoes', 'Oxford Dress Shoes'),
    g('sneaks2', 'shoes', 'White Sneakers'),
  ];
  let sneakerPicks = 0;
  for (let i = 0; i < 50; i++) {
    const res = generateOutfitFromGarment(hoodie, closet, { rng: Math.random });
    const shoesId = res.layerIds.find((id) => id.startsWith('tux') || id.startsWith('sneaks'));
    if (shoesId === 'sneaks2') sneakerPicks++;
  }
  assert.ok(sneakerPicks >= 40, `casual seed should usually pick casual shoes (${sneakerPicks}/50)`);
});

// ── Feasibility guard ────────────────────────────────────────────────────────

it('canSeedGenerateOutfit true only when required companions exist', () => {
  assert.ok(canSeedGenerateOutfit(seedTee, CLOSET));
  const lonelyCloset = [seedTee, g('lone_shoes', 'shoes', 'Boots')];
  assert.ok(!canSeedGenerateOutfit(seedTee, lonelyCloset));
});

// ── Notification payload contract ────────────────────────────────────────────

it('notification target parses generated-outfit payloads only', () => {
  const ok = getOutfitNotificationTarget({ kind: 'generated-outfit', outfitId: 'out_1' });
  assert.ok(ok);
  assert.equal(ok.outfitId, 'out_1');
  assert.equal(getOutfitNotificationTarget({ kind: 'other' }), null);
  assert.equal(getOutfitNotificationTarget({ kind: 'generated-outfit' }), null);
  assert.equal(getOutfitNotificationTarget(null), null);
});
