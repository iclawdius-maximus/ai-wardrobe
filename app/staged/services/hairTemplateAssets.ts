/**
 * Hair template assets — exemplar fallback REMOVED (owner directive).
 *
 * Deck cards render strictly the signed-in user's own headshot base and
 * per-user engine renders (`hair_plates/auth_<uid>/<style>@<color>.png`).
 * No bundled exemplar or generic template faces are returned.
 */

export const CARDS_USE_TEMPLATES = false;

export const HAIR_TEMPLATE_REQUIRE: Record<string, number> = {};

/** Always returns null — no hairstyle exemplar/template faces are bundled. */
export function hairCardAsset(
  _styleId: string,
  _color: string,
  _exemplarIndex: number,
): number | null {
  return null;
}
