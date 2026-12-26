/**
 * Hairstyle exemplar assets — REMOVED (owner privacy & exemplar removal directive).
 *
 * Zero hairstyle exemplar photos are bundled in the app. Every deck card uses
 * strictly the user's own avatar headshot (or a clean no-avatar placeholder
 * prompt when no avatar exists).
 */

export const CARDS_USE_TEMPLATES = false;

export const HAIRSTYLE_EXEMPLAR_REQUIRE: Record<string, number> = {};

/** Always returns null — hairstyle exemplar photos have been removed. */
export function hairstyleExemplarAsset(_styleId: string, _index: number): number | null {
  return null;
}
