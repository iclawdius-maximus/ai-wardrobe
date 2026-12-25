/**
 * Style onboarding trigger detection (Onboard v2).
 *
 * SPEC: the two-stage style onboarding modal shows in application onboarding
 * AFTER the user has uploaded their body AND their first garment.
 *
 * DETECTION DESIGN — the staged flow's own state machine already encodes
 * both events, so no new pipeline instrumentation is needed:
 *   - Body uploaded        ⇔ wardrobeStore.avatar != null (set via
 *     setAvatar() when S2 AvatarBuildStage returns its profile; skip rules
 *     also hydrate it from Supabase on returning sessions).
 *   - First garment exists ⇔ wardrobeStore.garments.length > 0 (addDigitizedGarment
 *     fires after runGarmentDigitizeStage completes; hydration restores them).
 *   Both conditions combined are exactly the store's `graduated` transition
 *   (skip rule, wardrobeStore hydration: avatar && garments.length > 0).
 *
 * The modal is therefore rendered as an overlay ON TOP of the flow the moment
 * `graduated` first becomes true (and stage-5 Reveal's first post-garment
 * entry into the Closet), gated by:
 *   - onboard never previously completed for this user (persisted
 *     user_style_preferences.onboard_completed flag via styleOnboarding), and
 *   - not already completed in this session (in-memory latch in the store
 *     controller so a completed run can't re-trigger on re-render).
 *
 * The completed/skipped flag lives on the USER record
 * (user_style_preferences.onboard_completed), so a user who finished or
 * explicitly skipped never sees the modal again on this identity.
 */

import type { DigitizedGarment, AvatarProfile } from '../types';

export interface OnboardingTriggerInputs {
  avatar: AvatarProfile | null;
  garments: DigitizedGarment[];
}

/**
 * Pure predicate: true when both the body upload and the first garment are
 * present — the spec's trigger condition. Exported for tests.
 */
export function hasBodyAndFirstGarment({
  avatar,
  garments,
}: OnboardingTriggerInputs): boolean {
  return Boolean(avatar) && garments.length > 0;
}
