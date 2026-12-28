/**
 * Hairstyle intro questionnaire model & Supabase `profiles` persistence.
 *
 * Questions:
 *   Q1 — Hair color   (all colors from the existing hair catalog; saved to `profiles.hair_color`)
 *   Q2 — Hair texture (straight | wavy | curly; saved to `profiles.hair_texture`)
 *   Q3 — Face shape   (oval | square | oblong | triangular | round | diamond | heart;
 *                      saved to `profiles.face_shape`)
 *
 * Persistence model:
 * - Primary store: Supabase `public.profiles` row keyed by `id = auth.uid()`,
 *   respecting own-row RLS (migration 20261228140000_profile_hair_questionnaire_fields.sql).
 * - Local mirror: AsyncStorage `@ai_wardrobe_hair_profile_v1:<scope>` so answers
 *   survive restarts offline or prior to sign-in without leaking across accounts.
 *
 * OUTFIT INVARIANT (spec decision 2): zero coupling to outfitGen / outfit_render.
 */

import AsyncStorage from '@react-native-async-storage/async-storage';
import { supabase } from '../../../lib/supabase';
import {
  HAIRSTYLE_CATALOG,
  hairColorLabel,
} from './hairstyleCatalog';

const MIRROR_PREFIX = '@ai_wardrobe_hair_profile_v1:';

export const HAIR_TEXTURE_OPTIONS = ['straight', 'wavy', 'curly'] as const;
export type HairTexture = (typeof HAIR_TEXTURE_OPTIONS)[number];

export const FACE_SHAPE_OPTIONS = [
  'oval',
  'square',
  'oblong',
  'triangular',
  'round',
  'diamond',
  'heart',
] as const;
export type FaceShape = (typeof FACE_SHAPE_OPTIONS)[number];

export interface HairQuestionnaireProfile {
  hairColor: string | null;
  hairTexture: HairTexture | null;
  faceShape: FaceShape | null;
}

export const EMPTY_HAIR_PROFILE: HairQuestionnaireProfile = {
  hairColor: null,
  hairTexture: null,
  faceShape: null,
};

export interface HairColorSwatchOption {
  id: string;
  label: string;
  swatchHex: string;
  /** True for light swatches so circles render a crisper contrast border. */
  isLight: boolean;
}

const HAIR_COLOR_HEX: Record<string, { hex: string; isLight?: boolean }> = {
  black: { hex: '#18181B' },
  dark_brown: { hex: '#3B2417' },
  chestnut: { hex: '#6E3B23' },
  blonde: { hex: '#D8B672', isLight: true },
  auburn: { hex: '#8C3B24' },
  gray: { hex: '#7B8088' },
  silver: { hex: '#B8BEC7', isLight: true },
  platinum: { hex: '#E6E2D6', isLight: true },
};

/**
 * Derive ALL unique hair colors directly from `HAIRSTYLE_CATALOG` (preserving
 * catalog order) with swatch colors for Q1 selectable circles.
 */
export function getQuestionnaireHairColors(): HairColorSwatchOption[] {
  const seen = new Set<string>();
  const options: HairColorSwatchOption[] = [];
  for (const style of HAIRSTYLE_CATALOG) {
    for (const raw of style.colorways ?? []) {
      const id = raw.trim();
      if (!id || seen.has(id)) continue;
      seen.add(id);
      const swatch = HAIR_COLOR_HEX[id];
      options.push({
        id,
        label: hairColorLabel(id),
        swatchHex: swatch?.hex ?? '#9CA3AF',
        isLight: Boolean(swatch?.isLight),
      });
    }
  }
  return options;
}

export const HAIR_TEXTURE_META: Record<
  HairTexture,
  { label: string; description: string }
> = {
  straight: {
    label: 'Straight',
    description: 'Smooth strands with minimal natural bend',
  },
  wavy: {
    label: 'Wavy',
    description: 'Soft S-shaped bends and natural movement',
  },
  curly: {
    label: 'Curly',
    description: 'Defined curls, spirals, or springy coils',
  },
};

export const FACE_SHAPE_META: Record<
  FaceShape,
  { label: string; cue: string }
> = {
  oval: { label: 'Oval', cue: 'Balanced proportions, gently rounded jaw' },
  square: { label: 'Square', cue: 'Strong, angular jawline & even width' },
  oblong: { label: 'Oblong', cue: 'Longer length with straight sides' },
  triangular: { label: 'Triangular', cue: 'Wider jawline, narrower forehead' },
  round: { label: 'Round', cue: 'Soft curves with similar width & length' },
  diamond: { label: 'Diamond', cue: 'High cheekbones, tapered forehead & chin' },
  heart: { label: 'Heart', cue: 'Wider forehead tapering to a pointed chin' },
};

export function isValidCatalogHairColor(value: unknown): value is string {
  if (typeof value !== 'string') return false;
  const trimmed = value.trim();
  if (!trimmed) return false;
  return getQuestionnaireHairColors().some((opt) => opt.id === trimmed);
}

export function isValidHairTexture(value: unknown): value is HairTexture {
  return (
    typeof value === 'string' &&
    (HAIR_TEXTURE_OPTIONS as readonly string[]).includes(value)
  );
}

export function isValidFaceShape(value: unknown): value is FaceShape {
  return (
    typeof value === 'string' &&
    (FACE_SHAPE_OPTIONS as readonly string[]).includes(value)
  );
}

export function sanitizeHairProfile(raw: unknown): HairQuestionnaireProfile {
  if (!raw || typeof raw !== 'object') return { ...EMPTY_HAIR_PROFILE };
  const rec = raw as Record<string, unknown>;
  const rawColor = rec.hairColor ?? rec.hair_color;
  const rawTexture = rec.hairTexture ?? rec.hair_texture;
  const rawFace = rec.faceShape ?? rec.face_shape;
  return {
    hairColor: isValidCatalogHairColor(rawColor) ? rawColor.trim() : null,
    hairTexture: isValidHairTexture(rawTexture) ? rawTexture : null,
    faceShape: isValidFaceShape(rawFace) ? rawFace : null,
  };
}

/** True ONLY when all three intro questionnaire answers (Q1, Q2, Q3) are set. */
export function isHairQuestionnaireComplete(
  profile: HairQuestionnaireProfile | null | undefined,
): boolean {
  if (!profile) return false;
  return (
    isValidCatalogHairColor(profile.hairColor) &&
    isValidHairTexture(profile.hairTexture) &&
    isValidFaceShape(profile.faceShape)
  );
}

/** Count of answered questions (0..3) for progress messaging. */
export function countAnsweredHairQuestions(
  profile: HairQuestionnaireProfile | null | undefined,
): number {
  if (!profile) return 0;
  let count = 0;
  if (isValidCatalogHairColor(profile.hairColor)) count += 1;
  if (isValidHairTexture(profile.hairTexture)) count += 1;
  if (isValidFaceShape(profile.faceShape)) count += 1;
  return count;
}

async function resolveProfileAuthUid(explicitAuthUid?: string | null): Promise<string | null> {
  const direct = explicitAuthUid?.trim();
  if (direct) return direct;
  try {
    if (typeof supabase.auth?.getSession === 'function') {
      const { data } = await supabase.auth.getSession();
      const uid = data?.session?.user?.id?.trim();
      if (uid) return uid;
    }
    if (typeof supabase.auth?.getUser === 'function') {
      const { data } = await supabase.auth.getUser();
      const uid = data?.user?.id?.trim();
      if (uid) return uid;
    }
  } catch {
    // offline / mocked auth
  }
  return null;
}

function mirrorKeyForScope(authUid: string | null, subjectId?: string | null): string {
  if (authUid) return `${MIRROR_PREFIX}auth_${authUid}`;
  const subj = subjectId?.trim();
  if (subj) return `${MIRROR_PREFIX}${subj}`;
  return `${MIRROR_PREFIX}anon`;
}

export async function readLocalHairProfile(
  opts: { authUid?: string | null; subjectId?: string | null } = {},
): Promise<HairQuestionnaireProfile> {
  try {
    const key = mirrorKeyForScope(opts.authUid?.trim() || null, opts.subjectId);
    const raw = await AsyncStorage.getItem(key);
    return raw ? sanitizeHairProfile(JSON.parse(raw)) : { ...EMPTY_HAIR_PROFILE };
  } catch {
    return { ...EMPTY_HAIR_PROFILE };
  }
}

async function writeLocalHairProfile(
  profile: HairQuestionnaireProfile,
  opts: { authUid?: string | null; subjectId?: string | null } = {},
): Promise<void> {
  try {
    const key = mirrorKeyForScope(opts.authUid?.trim() || null, opts.subjectId);
    await AsyncStorage.setItem(key, JSON.stringify(profile));
  } catch {
    // non-fatal local mirror
  }
}

/**
 * Load the user's hair questionnaire profile from Supabase `public.profiles`
 * (own row: `id = auth.uid()`), falling back to the scoped AsyncStorage mirror
 * when unauthenticated, offline, or before the migration is applied.
 */
export async function loadHairProfile(
  opts: { authUid?: string | null; subjectId?: string | null } = {},
): Promise<HairQuestionnaireProfile> {
  const uid = await resolveProfileAuthUid(opts.authUid);
  const local = await readLocalHairProfile({ authUid: uid, subjectId: opts.subjectId });
  if (!uid) return local;

  try {
    const res = await supabase
      .from('profiles')
      .select('hair_color, hair_texture, face_shape')
      .eq('id', uid)
      .maybeSingle();
    if (!res.error && res.data) {
      const remote = sanitizeHairProfile(res.data);
      // Prefer authoritative remote values when present; keep local values for any
      // unset remote column (e.g., answered offline prior to sync).
      const merged: HairQuestionnaireProfile = {
        hairColor: remote.hairColor ?? local.hairColor,
        hairTexture: remote.hairTexture ?? local.hairTexture,
        faceShape: remote.faceShape ?? local.faceShape,
      };
      await writeLocalHairProfile(merged, { authUid: uid, subjectId: opts.subjectId });
      return merged;
    }
  } catch (err) {
    console.warn(
      '[hairQuestionnaire] profile load failed; using local mirror:',
      String((err as Error)?.message ?? err).slice(0, 120),
    );
  }
  return local;
}

/**
 * Persist one or more questionnaire fields (`hairColor`, `hairTexture`, `faceShape`)
 * to the scoped AsyncStorage mirror and (when authenticated) to `public.profiles`
 * for the user's own row (`id = auth.uid()`), respecting RLS.
 */
export async function saveHairProfileFields(
  patch: Partial<HairQuestionnaireProfile>,
  opts: { authUid?: string | null; subjectId?: string | null } = {},
): Promise<HairQuestionnaireProfile> {
  const uid = await resolveProfileAuthUid(opts.authUid);
  const current = await readLocalHairProfile({ authUid: uid, subjectId: opts.subjectId });

  const next: HairQuestionnaireProfile = {
    hairColor:
      patch.hairColor !== undefined
        ? isValidCatalogHairColor(patch.hairColor)
          ? patch.hairColor.trim()
          : null
        : current.hairColor,
    hairTexture:
      patch.hairTexture !== undefined
        ? isValidHairTexture(patch.hairTexture)
          ? patch.hairTexture
          : null
        : current.hairTexture,
    faceShape:
      patch.faceShape !== undefined
        ? isValidFaceShape(patch.faceShape)
          ? patch.faceShape
          : null
        : current.faceShape,
  };

  await writeLocalHairProfile(next, { authUid: uid, subjectId: opts.subjectId });

  if (!uid) return next;

  const updateFields: Record<string, string | null> = {};
  if (patch.hairColor !== undefined) updateFields.hair_color = next.hairColor;
  if (patch.hairTexture !== undefined) updateFields.hair_texture = next.hairTexture;
  if (patch.faceShape !== undefined) updateFields.face_shape = next.faceShape;
  if (Object.keys(updateFields).length === 0) return next;

  try {
    const table = supabase.from('profiles');
    if (typeof table.upsert === 'function') {
      const { error } = await table.upsert(
        { id: uid, ...updateFields },
        { onConflict: 'id' },
      );
      if (!error) return next;
      // Fallback: if the profiles row already exists and only UPDATE RLS is live,
      // retry with own-row UPDATE.
      if (typeof table.update === 'function') {
        const updateRes = await table.update(updateFields).eq('id', uid);
        if (!updateRes.error) return next;
        console.warn(
          '[hairQuestionnaire] profile update failed; local mirror kept:',
          updateRes.error.message,
        );
      } else {
        console.warn(
          '[hairQuestionnaire] profile upsert failed; local mirror kept:',
          error.message,
        );
      }
    } else if (typeof table.update === 'function') {
      const updateRes = await table.update(updateFields).eq('id', uid);
      if (updateRes.error) {
        console.warn(
          '[hairQuestionnaire] profile update failed; local mirror kept:',
          updateRes.error.message,
        );
      }
    }
  } catch (err) {
    console.warn(
      '[hairQuestionnaire] profile save threw; local mirror kept:',
      String((err as Error)?.message ?? err).slice(0, 120),
    );
  }

  return next;
}
