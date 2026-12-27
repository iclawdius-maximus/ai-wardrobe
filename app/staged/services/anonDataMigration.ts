/**
 * Anonymous-to-Account Data Migration & Account Hydration Service (Auth Gate v1).
 *
 * When a user signs up or signs in with an existing anonymous onboarding session:
 * 1. Invokes the `migrate-anon-data` Supabase Edge Function (server-side service
 *    role) to copy/move anonymous storage objects (body captures, avatar plates,
 *    hair plates, garment cutouts) from anon prefixes into auth-scoped prefixes
 *    (`plates/auth_<uid>/`, `garments/auth_<uid>/`, `captures/auth_<uid>/`,
 *    `hair_plates/auth_<uid>/`) while keeping bucket `approach2-artifacts`
 *    non-public, and atomically claims DB rows via `public.claim_anonymous_data`.
 * 2. Fallback: if the Edge Function is unreachable, calls `claim_anonymous_data`
 *    RPC directly under the authenticated JWT so DB rows are still claimed.
 * 3. Account hydration: loads the authenticated user's own `approach2_subjects`
 *    and `approach2_garments` rows (enforced by RLS `user_id = auth.uid()`) and
 *    upgrades private storage URLs via `resolveApproach2StorageUri`.
 */

import AsyncStorage from '@react-native-async-storage/async-storage';
import { supabase, waitForAuthSession } from '../../../lib/supabase';
import { resolveApproach2StorageUri } from '../../../lib/approach2/storageUrls';
import { isRemoteBodyPhotoUrl, isValidBodyPhotoUrl } from '../utils/bodyPhoto';
import type { AvatarProfile, DigitizedGarment, UiGarmentSlot } from '../types';

const MIGRATED_PAIRS_KEY = '@ai_wardrobe_migrated_anon_pairs_v1';

const VALID_UI_SLOTS: ReadonlySet<string> = new Set([
  'inner_top',
  'bottom',
  'outerwear',
  'shoes',
  'legwear',
  'base_layer',
]);

function normalizeUiSlot(raw: string | null | undefined): UiGarmentSlot {
  if (raw && VALID_UI_SLOTS.has(raw)) {
    return raw as UiGarmentSlot;
  }
  return 'inner_top';
}

export interface MigrateAnonInput {
  userId: string;
  anonSubjectId: string;
  avatar: AvatarProfile | null;
  garments: DigitizedGarment[];
}

export interface MigrateAnonResult {
  migrated: boolean;
  skipped?: boolean;
  method: 'edge_function' | 'rpc_fallback' | 'skipped' | 'failed';
  authRef: string;
  storageCopied: number;
  storageRemoved: number;
  updatedAvatar: AvatarProfile | null;
  updatedGarments: DigitizedGarment[];
  error?: string;
}

async function readMigratedPairs(): Promise<Record<string, string>> {
  try {
    const raw = await AsyncStorage.getItem(MIGRATED_PAIRS_KEY);
    if (!raw) return {};
    const parsed = JSON.parse(raw);
    return parsed && typeof parsed === 'object' ? (parsed as Record<string, string>) : {};
  } catch {
    return {};
  }
}

async function markPairMigrated(userId: string, anonSubjectId: string): Promise<void> {
  try {
    const pairs = await readMigratedPairs();
    pairs[`${userId}:${anonSubjectId}`] = new Date().toISOString();
    await AsyncStorage.setItem(MIGRATED_PAIRS_KEY, JSON.stringify(pairs));
  } catch {
    // non-fatal mirror write
  }
}

export async function clearMigratedPairsCache(): Promise<void> {
  try {
    await AsyncStorage.removeItem(MIGRATED_PAIRS_KEY);
  } catch {
    // non-fatal
  }
}

function applyUriRewritesToAvatar(
  avatar: AvatarProfile | null,
  authRef: string,
  rewrittenUris: Record<string, string>,
  signedUris: Record<string, string>,
): AvatarProfile | null {
  if (!avatar) return null;
  const mapUri = (uri: string) => signedUris[uri] ?? rewrittenUris[uri] ?? uri;
  return {
    ...avatar,
    subjectId: avatar.subjectId || authRef,
    avatarUri: mapUri(avatar.avatarUri),
    frontImageUrl: mapUri(avatar.frontImageUrl),
  };
}

function applyUriRewritesToGarments(
  garments: DigitizedGarment[],
  rewrittenUris: Record<string, string>,
  signedUris: Record<string, string>,
): DigitizedGarment[] {
  const mapUri = (uri: string) => signedUris[uri] ?? rewrittenUris[uri] ?? uri;
  return garments.map((g) => ({
    ...g,
    cutoutUri: mapUri(g.cutoutUri),
    originalImageUri: mapUri(g.originalImageUri),
  }));
}

/**
 * Migrate an anonymous session's avatar + garments + preferences into the
 * authenticated account (`userId`). Safe to call repeatedly (idempotent).
 */
export async function migrateAnonymousDataToAccount(
  input: MigrateAnonInput,
): Promise<MigrateAnonResult> {
  const uid = input.userId?.trim();
  const anonSubjectId = input.anonSubjectId?.trim();
  const authRef = `auth_${uid}`;

  if (!uid || !anonSubjectId || anonSubjectId.startsWith('auth_')) {
    return {
      migrated: false,
      skipped: true,
      method: 'skipped',
      authRef,
      storageCopied: 0,
      storageRemoved: 0,
      updatedAvatar: input.avatar,
      updatedGarments: input.garments,
    };
  }

  // Nothing anonymous to migrate if user has neither avatar nor garments AND
  // we've already migrated this pair.
  const pairs = await readMigratedPairs();
  const pairKey = `${uid}:${anonSubjectId}`;
  if (pairs[pairKey] && !input.avatar && input.garments.length === 0) {
    return {
      migrated: false,
      skipped: true,
      method: 'skipped',
      authRef,
      storageCopied: 0,
      storageRemoved: 0,
      updatedAvatar: input.avatar,
      updatedGarments: input.garments,
    };
  }

  const garmentIds = input.garments.map((g) => g.garmentId).filter(Boolean);
  const avatarPayload = input.avatar
    ? {
        avatarId: input.avatar.avatarId,
        subjectId: anonSubjectId,
        frontImageUrl: input.avatar.frontImageUrl,
        avatarUri: input.avatar.avatarUri,
        pxPerCm: input.avatar.pxPerCm,
        measurementsCm: input.avatar.measurementsCm ?? {},
      }
    : null;
  const garmentsPayload = input.garments.map((g) => ({
    garmentId: g.garmentId,
    name: g.name,
    slot: g.slot,
    size: g.size,
    category: g.category ?? '',
    originalImageUri: g.originalImageUri,
    cutoutUri: g.cutoutUri,
    specsCm: g.specsCm ?? {},
  }));

  // 1. Primary path: Supabase Edge Function `migrate-anon-data` (moves/copies
  //    storage objects to auth-scoped paths with service_role + claims DB rows).
  try {
    const session = await waitForAuthSession();
    const accessToken = session?.access_token;
    if (accessToken && supabase.functions?.invoke) {
      const { data, error } = await supabase.functions.invoke('migrate-anon-data', {
        body: {
          anon_subject_id: anonSubjectId,
          garment_ids: garmentIds,
          avatar: avatarPayload,
          garments: garmentsPayload,
        },
        headers: {
          Authorization: `Bearer ${accessToken}`,
        },
      });
      if (!error && data && (data as Record<string, unknown>).ok) {
        const res = data as {
          storage_copied?: number;
          storage_removed?: number;
          rewritten_uris?: Record<string, string>;
          signed_uris?: Record<string, string>;
        };
        const rewritten = res.rewritten_uris ?? {};
        const signed = res.signed_uris ?? {};
        await markPairMigrated(uid, anonSubjectId);
        return {
          migrated: true,
          method: 'edge_function',
          authRef,
          storageCopied: Number(res.storage_copied ?? 0),
          storageRemoved: Number(res.storage_removed ?? 0),
          updatedAvatar: applyUriRewritesToAvatar(input.avatar, authRef, rewritten, signed),
          updatedGarments: applyUriRewritesToGarments(input.garments, rewritten, signed),
        };
      }
      if (error) {
        console.warn('[anonDataMigration] edge function failed; falling back to RPC:', error.message);
      }
    }
  } catch (err) {
    console.warn(
      '[anonDataMigration] edge function threw; falling back to RPC:',
      String((err as Error)?.message ?? err),
    );
  }

  // 2. Fallback path: direct SECURITY DEFINER RPC `claim_anonymous_data`.
  try {
    if (typeof supabase.rpc === 'function') {
      const { error } = await supabase.rpc('claim_anonymous_data', {
        p_anon_subject_id: anonSubjectId,
        p_garment_ids: garmentIds,
        p_avatar: avatarPayload,
        p_garments: garmentsPayload,
        p_rewritten_uris: {},
      });
      if (!error) {
        await markPairMigrated(uid, anonSubjectId);
        return {
          migrated: true,
          method: 'rpc_fallback',
          authRef,
          storageCopied: 0,
          storageRemoved: 0,
          updatedAvatar: input.avatar,
          updatedGarments: input.garments,
        };
      }
      return {
        migrated: false,
        method: 'failed',
        authRef,
        storageCopied: 0,
        storageRemoved: 0,
        updatedAvatar: input.avatar,
        updatedGarments: input.garments,
        error: error.message,
      };
    }
  } catch (err) {
    return {
      migrated: false,
      method: 'failed',
      authRef,
      storageCopied: 0,
      storageRemoved: 0,
      updatedAvatar: input.avatar,
      updatedGarments: input.garments,
      error: String((err as Error)?.message ?? err),
    };
  }

  return {
    migrated: false,
    method: 'failed',
    authRef,
    storageCopied: 0,
    storageRemoved: 0,
    updatedAvatar: input.avatar,
    updatedGarments: input.garments,
    error: 'No migration transport available',
  };
}

/**
 * Best-effort persistence of a digitized garment row to `approach2_garments`
 * tagged with `subject_id` and (when signed in) `user_id` via DB default trigger.
 * Never throws; offline/anon failures remain local until migration.
 */
export async function persistGarmentRecord(
  subjectId: string,
  garment: DigitizedGarment,
): Promise<void> {
  try {
    const session = await waitForAuthSession();
    const userId = session?.user?.id ?? null;
    const row: Record<string, unknown> = {
      garment_id: garment.garmentId,
      subject_id: subjectId,
      name: garment.name || garment.slot,
      slot: garment.slot,
      size_label: garment.size || 'M',
      category: garment.category ?? '',
      cutout_uri: garment.cutoutUri || garment.originalImageUri,
      specs_cm: garment.specsCm ?? {},
      updated_at: new Date().toISOString(),
    };
    if (userId) {
      row.user_id = userId;
      await supabase
        .from('approach2_garments')
        .upsert(row, { onConflict: 'garment_id' });
    } else {
      // Anon has INSERT-only RLS (no UPDATE/SELECT); insert ignores conflicts cleanly
      await supabase.from('approach2_garments').insert(row);
    }
  } catch {
    // non-fatal best-effort sync
  }
}

/**
 * Best-effort persistence of an avatar subject row to `approach2_subjects`
 * tagged with `user_id` when signed in (or null when anonymous).
 */
export async function persistSubjectAvatarRecord(
  subjectId: string,
  avatar: AvatarProfile,
): Promise<void> {
  try {
    const session = await waitForAuthSession();
    const userId = session?.user?.id ?? null;
    const row: Record<string, unknown> = {
      subject_id: subjectId,
      avatar_id: avatar.avatarId,
      avatar_preview_uri: avatar.avatarUri || avatar.frontImageUrl,
      px_per_cm: avatar.pxPerCm || 4.8,
      measurements_cm: avatar.measurementsCm ?? {},
      updated_at: new Date().toISOString(),
    };
    if (userId) {
      row.user_id = userId;
      await supabase
        .from('approach2_subjects')
        .upsert(row, { onConflict: 'subject_id' });
    } else {
      await supabase.from('approach2_subjects').insert(row);
    }
  } catch {
    // non-fatal best-effort sync
  }
}

interface RemoteGarmentRow {
  garment_id: string;
  name?: string | null;
  slot?: string | null;
  size_label?: string | null;
  category?: string | null;
  cutout_uri?: string | null;
  specs_cm?: Record<string, number> | null;
  created_at?: string | null;
}

interface RemoteSubjectRow {
  subject_id: string;
  avatar_id?: string | null;
  avatar_preview_uri?: string | null;
  px_per_cm?: number | null;
  measurements_cm?: Record<string, number> | null;
  updated_at?: string | null;
}

/**
 * Select the most reliable subject row for a signed-in user:
 *   1. Canonical `auth_<uid>` subject with a server-readable remote URI (`r2://` or `https://`)
 *   2. Most recently updated subject for `user_id = uid` with a remote URI
 *   3. Fallback: most recently updated subject with any valid non-video URI
 * Prevents `null` or stale device-local `file:///var/mobile/...` rows from
 * shadowing the user's canonical remote R2/HTTPS body photo.
 */
export function selectPreferredAccountSubjectRow(
  rows: RemoteSubjectRow[],
  uid: string,
): RemoteSubjectRow | undefined {
  const authSubjectId = `auth_${uid}`;
  const canonicalRemote = rows.find(
    (r) =>
      r?.subject_id === authSubjectId &&
      isRemoteBodyPhotoUrl(r?.avatar_preview_uri),
  );
  if (canonicalRemote) return canonicalRemote;

  const anyRemote = rows.find((r) => isRemoteBodyPhotoUrl(r?.avatar_preview_uri));
  if (anyRemote) return anyRemote;

  return rows.find((r) => isValidBodyPhotoUrl(r?.avatar_preview_uri));
}

/**
 * Load the signed-in user's owned avatar & garments from Supabase (RLS-scoped
 * strictly to `user_id = auth.uid()`), upgrading private storage URLs to fresh
 * signed URLs.
 */
export async function loadAccountWardrobeFromSupabase(userId: string): Promise<{
  avatar: AvatarProfile | null;
  garments: DigitizedGarment[];
}> {
  const uid = userId?.trim();
  if (!uid) return { avatar: null, garments: [] };

  let avatar: AvatarProfile | null = null;
  let garments: DigitizedGarment[] = [];

  try {
    const subjRes = await supabase
      .from('approach2_subjects')
      .select('subject_id, avatar_id, avatar_preview_uri, px_per_cm, measurements_cm, updated_at')
      .eq('user_id', uid)
      .order('updated_at', { ascending: false })
      .limit(10);

    const rows = Array.isArray(subjRes.data)
      ? (subjRes.data as RemoteSubjectRow[])
      : [];
    const row = selectPreferredAccountSubjectRow(rows, uid);
    if (!subjRes.error && row?.avatar_preview_uri) {
      const signedUri = await resolveApproach2StorageUri(row.avatar_preview_uri);
      avatar = {
        avatarId: row.avatar_id || `av_${row.subject_id}_mode3a`,
        subjectId: row.subject_id,
        frontImageUrl: signedUri,
        avatarUri: signedUri,
        pxPerCm:
          typeof row.px_per_cm === 'number' && row.px_per_cm > 0 ? row.px_per_cm : 4.8,
        measurementsCm: row.measurements_cm ?? undefined,
        createdAt: row.updated_at || new Date().toISOString(),
      };
    }
  } catch (err) {
    console.warn('[anonDataMigration] load account subject failed:', err);
  }

  try {
    const garmRes = await supabase
      .from('approach2_garments')
      .select('garment_id, name, slot, size_label, category, cutout_uri, specs_cm, created_at')
      .eq('user_id', uid)
      .order('created_at', { ascending: false })
      .limit(100);

    if (!garmRes.error && Array.isArray(garmRes.data)) {
      const rows = garmRes.data as RemoteGarmentRow[];
      garments = await Promise.all(
        rows
          .filter((r) => Boolean(r?.garment_id && r?.cutout_uri))
          .map(async (r) => {
            const signedCutout = await resolveApproach2StorageUri(String(r.cutout_uri));
            return {
              garmentId: r.garment_id,
              name: r.name || normalizeUiSlot(r.slot),
              slot: normalizeUiSlot(r.slot),
              size: r.size_label || 'M',
              ...(r.category ? { category: r.category } : {}),
              source: 'flat-lay' as const,
              garmentPhotoType: 'flat-lay' as const,
              originalImageUri: signedCutout,
              cutoutUri: signedCutout,
              specsCm: r.specs_cm ?? undefined,
              enhancing: false,
              createdAt: r.created_at || new Date().toISOString(),
            };
          }),
      );
    }
  } catch (err) {
    console.warn('[anonDataMigration] load account garments failed:', err);
  }

  return { avatar, garments };
}
