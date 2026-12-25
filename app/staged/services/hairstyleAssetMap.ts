/**
 * GENERATED-SHAPE map — hairstyle exemplar assets (Hairstyles v1 deck cards).
 *
 * Metro requires literal require() calls (no dynamic paths), so this map
 * pairs each catalog exemplar file path with its bundled module, following
 * exemplarAssetMap.ts. Source of truth: features/hairstyles/
 * hairstyle_catalog.json (only >=3-approved exemplars; excluded files
 * deliberately NOT bundled).
 *
 * SWAP POINT (deck cards v1 → v2): cards currently render the style's
 * FIRST approved exemplar as a head-focused frame (portrait crop via
 * HairStyleCard styling) because the generated one-face template heads do
 * not exist yet. When the hair_catalog_batch job (see
 * features/hairstyles/head_template_batch_manifest.json) completes and
 * template heads are bundled under assets/catalog/hairstyle_heads/, add
 * `require(...)` entries to HAIR_TEMPLATE_REQUIRE with keys
 * '{style_id}@{color}' and set CARDS_USE_TEMPLATES = true
 * (app/staged/services/hairTemplateAssets.ts) — HairStyleCard swaps source
 * automatically with zero card-code changes.
 */

export const CARDS_USE_TEMPLATES = false;

export const HAIRSTYLE_EXEMPLAR_REQUIRE: Record<string, number> = {
  'buzz@0': require('../../../assets/extra/hairstyles_male/buzz_2.jpg'),
  'buzz@1': require('../../../assets/extra/hairstyles_male/buzz_3.jpg'),
  'buzz@2': require('../../../assets/extra/hairstyles_male/buzz_5.jpg'),
  'crop_fade@0': require('../../../assets/extra/hairstyles_male/crop_fade_1.jpg'),
  'crop_fade@1': require('../../../assets/extra/hairstyles_male/crop_fade_3.jpg'),
  'crop_fade@2': require('../../../assets/extra/hairstyles_male/crop_fade_4.jpg'),
  'crop_fade@3': require('../../../assets/extra/hairstyles_male/crop_fade_5.jpg'),
  'curtains@0': require('../../../assets/extra/hairstyles_male/curtains_5.jpg'),
  'curtains@1': require('../../../assets/extra/hairstyles_male/curtains_6.jpg'),
  'curtains@2': require('../../../assets/extra/hairstyles_male/curtains_8.jpg'),
  'curtains@3': require('../../../assets/extra/hairstyles_male/curtains_9.jpg'),
  'man_bun_long@0': require('../../../assets/extra/hairstyles_male/man_bun_long_1.jpg'),
  'man_bun_long@1': require('../../../assets/extra/hairstyles_male/man_bun_long_2.jpg'),
  'man_bun_long@2': require('../../../assets/extra/hairstyles_male/man_bun_long_4.jpg'),
  'man_bun_long@3': require('../../../assets/extra/hairstyles_male/man_bun_long_5.jpg'),
  'textured_quiff@0': require('../../../assets/extra/hairstyles_male/textured_quiff_2.jpg'),
  'textured_quiff@1': require('../../../assets/extra/hairstyles_male/textured_quiff_3.jpg'),
  'textured_quiff@2': require('../../../assets/extra/hairstyles_male/textured_quiff_7.jpg'),
  'waves@0': require('../../../assets/extra/hairstyles_male/waves_1.jpg'),
  'waves@1': require('../../../assets/extra/hairstyles_male/waves_2.jpg'),
  'waves@2': require('../../../assets/extra/hairstyles_male/waves_3.jpg'),
  'waves@3': require('../../../assets/extra/hairstyles_male/waves_4.jpg'),
};

/** Bundled asset for a style's Nth approved exemplar (null on drift). */
export function hairstyleExemplarAsset(styleId: string, index: number): number | null {
  return HAIRSTYLE_EXEMPLAR_REQUIRE[`${styleId}@${index}`] ?? null;
}
