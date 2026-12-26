/**
 * Auth Gate v1 — pure gating and identity-scoping helpers.
 *
 * Owner rules (2026-12-26):
 * 1. Garment upload gate:
 *    - Logged out + 0 garments → UNGATED (first anon upload stays open).
 *    - Logged out + ≥1 garments → GATED (redirect to sign-in; resume upload after auth).
 *    - Logged in → UNGATED.
 * 2. Tab CTA overlays:
 *    - Closet tab: non-blocking login/register CTA overlay while signed out
 *      (browsing stays open; Add garment still hits upload gate).
 *    - Favorites tab: login/register CTA overlay covering tab content while signed out.
 *    - Mirror tab: no overlay.
 *    - Signed in: all overlays dismissed.
 * 3. Identity scoping:
 *    - Mirrors `hairPreferences.resolveHairUserId()`: signed-in account resolves
 *      to `auth_<uid>` everywhere; logged-out sessions fall back to device subjectId.
 */

export const AUTH_GATE_MARKER = 'Auth Gate v1';

export const ANON_RETENTION_DAYS = 7;

export type GatedTabId = 'closet' | 'favorites' | 'mirror';

export interface GarmentUploadGateInput {
  isAuthenticated: boolean;
  garmentCount: number;
}

/**
 * Returns true when attempting a garment upload must redirect to sign-in.
 * First anonymous upload (garmentCount === 0) stays ungated.
 */
export function shouldGateGarmentUpload(input: GarmentUploadGateInput): boolean {
  if (input.isAuthenticated) return false;
  return input.garmentCount >= 1;
}

/**
 * Returns true when the login/register CTA overlay should display on a post-grad tab.
 */
export function shouldShowTabAuthOverlay(
  isAuthenticated: boolean,
  tab: GatedTabId,
): boolean {
  if (isAuthenticated) return false;
  return tab === 'closet' || tab === 'favorites';
}

/**
 * Returns true when the tab's content itself is gated behind sign-in (blocking overlay).
 * Closet browsing remains open (non-blocking CTA); Favorites is gated until sign-in.
 */
export function isTabContentBlockedByAuth(
  isAuthenticated: boolean,
  tab: GatedTabId,
): boolean {
  if (isAuthenticated) return false;
  return tab === 'favorites';
}

/**
 * Canonical account-first user ref (consistent with `resolveHairUserId`).
 * Returns `auth_<uid>` when authenticated, else the anonymous subject id.
 */
export function resolveAccountOrAnonRef(
  authUid: string | null | undefined,
  anonSubjectId?: string | null,
): string {
  const uid = authUid?.trim();
  if (uid) return `auth_${uid}`;
  const sid = anonSubjectId?.trim();
  if (sid) return sid;
  return 'anon_unknown_user';
}

/**
 * Pure helper mirroring the 7-day anonymous expiry SQL cutoff logic (unit-testable).
 */
export function isAnonRowExpired(
  row: { user_id?: string | null; created_at: string | Date },
  now: Date = new Date(),
  retentionDays: number = ANON_RETENTION_DAYS,
): boolean {
  // Claimed/authenticated rows NEVER expire.
  if (row.user_id && String(row.user_id).trim().length > 0) {
    return false;
  }
  const created = row.created_at instanceof Date ? row.created_at : new Date(row.created_at);
  if (Number.isNaN(created.getTime())) return false;
  const cutoffMs = now.getTime() - retentionDays * 24 * 60 * 60 * 1000;
  return created.getTime() < cutoffMs;
}
