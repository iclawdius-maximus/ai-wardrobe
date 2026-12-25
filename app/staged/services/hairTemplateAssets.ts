/**
 * Hair template assets (Hairstyles v1 deck-card source resolution).
 *
 * THE DOCUMENTED SWAP POINT between deck cards v1 and v2:
 *   - v1 (CARDS_USE_TEMPLATES = false): every card shows the style's FIRST
 *     approved exemplar as a head-focused (portrait-crop) frame — template
 *     heads are not yet batch-generated.
 *   - v2: once the hair_catalog_batch job
 *     (features/hairstyles/head_template_batch_manifest.json — manifest +
 *     runner function in hairJobs.runHeadCatalogBatch) completes and the
 *     generated one-face template heads are bundled under
 *     assets/catalog/hairstyle_heads/, add literal require() entries to
 *     HAIR_TEMPLATE_REQUIRE keyed '{style_id}@{color}' and flip
 *     CARDS_USE_TEMPLATES to true. HairStyleCard then renders the
 *     generated one-face head per (style × color) with ZERO card-code
 *     changes (it consults only this module).
 */

export const CARDS_USE_TEMPLATES = false;

/** Template head bundled assets, keyed '{style_id}@{color}'.
 * EMPTY until the batch runs and templates are bundled. */
export const HAIR_TEMPLATE_REQUIRE: Record<string, number> = {};

/**
 * Resolve the bundled source for a deck card. Returns the generated
 * one-face template when available (v2), else falls back to the style's
 * approved exemplar index (v1 — hairstyleAssetMap).
 */
export function hairCardAsset(
  styleId: string,
  color: string,
  exemplarIndex: number,
): number | null {
  if (CARDS_USE_TEMPLATES) {
    const template = HAIR_TEMPLATE_REQUIRE[`${styleId}@${color}`];
    if (template != null) return template;
  }
  // Lazy require kept OUT: hairstyleAssetMap is the v1 source map.
  // eslint-disable-next-line @typescript-eslint/no-var-requires
  const { hairstyleExemplarAsset } = require('./hairstyleAssetMap') as {
    hairstyleExemplarAsset: (s: string, i: number) => number | null;
  };
  return hairstyleExemplarAsset(styleId, exemplarIndex);
}
