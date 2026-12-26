// Supabase Edge Function: r2-signed-url
//
// Mints short-TTL Cloudflare R2 presigned GET/PUT URLs for private bucket
// `ai-wardrobe`. Enforces strict Supabase JWT verification and per-prefix
// uid-scoping so no R2 credentials ever ship in the mobile bundle and anon
// or cross-user requests are always denied.

import { createClient, type SupabaseClient } from 'npm:@supabase/supabase-js@2';
import {
  authorizeKeyAccess,
  clampExpiresIn,
  normalizeMethod,
  subjectIdFromAvatarId,
  type OwnershipLookup,
} from './scoping.ts';
import { headR2Object, presignR2Url } from './sigv4.ts';

const CORS_HEADERS = {
  'Access-Control-Allow-Origin': '*',
  'Access-Control-Allow-Headers': 'authorization, x-client-info, apikey, content-type',
  'Access-Control-Allow-Methods': 'POST, OPTIONS',
};

function jsonResp(body: Record<string, unknown>, status: number): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { ...CORS_HEADERS, 'Content-Type': 'application/json' },
  });
}

function createDbOwnershipLookup(admin: SupabaseClient): OwnershipLookup {
  const subjectCache = new Map<string, boolean>();

  async function userOwnsSubject(uid: string, subjectId: string): Promise<boolean> {
    const cleanSid = subjectId.trim();
    if (!cleanSid) return false;
    const cacheKey = `${uid}:${cleanSid}`;
    if (subjectCache.has(cacheKey)) return subjectCache.get(cacheKey)!;

    const { data, error } = await admin
      .from('approach2_subjects')
      .select('subject_id')
      .eq('subject_id', cleanSid)
      .eq('user_id', uid)
      .limit(1);
    const owned = !error && Array.isArray(data) && data.length > 0;
    subjectCache.set(cacheKey, owned);
    return owned;
  }

  async function userOwnsOutfit(uid: string, outfitId: string): Promise<boolean> {
    const cleanOid = outfitId.trim();
    if (!cleanOid) return false;
    const { data, error } = await admin
      .from('approach2_outfits')
      .select('outfit_id')
      .eq('outfit_id', cleanOid)
      .eq('user_id', uid)
      .limit(1);
    return !error && Array.isArray(data) && data.length > 0;
  }

  async function userOwnsGarment(uid: string, garmentId: string): Promise<boolean> {
    const cleanGid = garmentId.trim();
    if (!cleanGid) return false;
    const { data, error } = await admin
      .from('approach2_garments')
      .select('garment_id')
      .eq('garment_id', cleanGid)
      .eq('user_id', uid)
      .limit(1);
    return !error && Array.isArray(data) && data.length > 0;
  }

  async function userOwnsUriReference(uid: string, needle: string): Promise<boolean> {
    const likePattern = `%${needle}%`;

    const subj = await admin
      .from('approach2_subjects')
      .select('subject_id')
      .eq('user_id', uid)
      .ilike('avatar_preview_uri', likePattern)
      .limit(1);
    if (!subj.error && Array.isArray(subj.data) && subj.data.length > 0) return true;

    const garm = await admin
      .from('approach2_garments')
      .select('garment_id')
      .eq('user_id', uid)
      .ilike('cutout_uri', likePattern)
      .limit(1);
    if (!garm.error && Array.isArray(garm.data) && garm.data.length > 0) return true;

    // Check render cache entries linked to outfits owned by uid
    const cacheRes = await admin
      .from('approach2_render_cache')
      .select('outfit_id')
      .ilike('render_uri', likePattern)
      .limit(5);
    if (!cacheRes.error && Array.isArray(cacheRes.data)) {
      for (const row of cacheRes.data) {
        const oid = typeof row?.outfit_id === 'string' ? row.outfit_id : '';
        if (oid && (await userOwnsOutfit(uid, oid))) return true;
      }
    }

    return false;
  }

  async function userOwnsJobOrReference(
    uid: string,
    jobId: string,
    fullKey: string,
  ): Promise<boolean> {
    const authRef = `auth_${uid}`;
    const cleanJobId = jobId.trim();

    // 1. Live job row check in approach2_jobs
    const { data: jobRow, error } = await admin
      .from('approach2_jobs')
      .select('id, outfit_id, payload')
      .eq('id', cleanJobId)
      .maybeSingle();

    if (!error && jobRow) {
      const payload = (jobRow.payload && typeof jobRow.payload === 'object'
        ? jobRow.payload
        : {}) as Record<string, unknown>;

      if (payload.user_id === uid || payload.user_ref === authRef) return true;
      if (payload.subject_id === authRef) return true;

      const candidateSubjects = new Set<string>();
      if (typeof payload.subject_id === 'string' && payload.subject_id.trim()) {
        candidateSubjects.add(payload.subject_id.trim());
      }
      if (typeof payload.avatar_id === 'string') {
        const extracted = subjectIdFromAvatarId(payload.avatar_id);
        if (extracted) candidateSubjects.add(extracted);
      }
      for (const sid of candidateSubjects) {
        if (sid === authRef || (await userOwnsSubject(uid, sid))) return true;
      }

      const outfitId =
        (typeof jobRow.outfit_id === 'string' && jobRow.outfit_id.trim()) ||
        (typeof payload.outfit_id === 'string' && payload.outfit_id.trim()) ||
        '';
      if (outfitId && (await userOwnsOutfit(uid, outfitId))) return true;

      if (
        typeof payload.garment_id === 'string' &&
        (await userOwnsGarment(uid, payload.garment_id))
      ) {
        return true;
      }

      // Job row exists and does NOT belong to uid -> deny immediately
      return false;
    }

    // 2. Fallback for historical objects whose terminal job row was GC'd after 30min:
    //    verify an owned subject/garment/outfit-cache row references this job path.
    return (
      (await userOwnsUriReference(uid, fullKey)) ||
      (await userOwnsUriReference(uid, `jobs/${cleanJobId}/`))
    );
  }

  async function userOwnsRender(uid: string, fullKey: string): Promise<boolean> {
    return userOwnsUriReference(uid, fullKey);
  }

  return {
    userOwnsSubject,
    userOwnsJobOrReference,
    userOwnsRender,
  };
}

interface PresignRequestBody {
  key?: string;
  method?: string;
  expiresIn?: number;
  checkExists?: boolean;
}

Deno.serve(async (req: Request) => {
  if (req.method === 'OPTIONS') {
    return new Response('ok', { headers: CORS_HEADERS });
  }
  if (req.method !== 'POST') {
    return jsonResp({ ok: false, error: 'Method not allowed' }, 405);
  }

  try {
    const supabaseUrl = (Deno.env.get('SUPABASE_URL') ?? '').trim();
    const serviceRoleKey = (Deno.env.get('SUPABASE_SERVICE_ROLE_KEY') ?? '').trim();
    const r2AccountId = (Deno.env.get('R2_ACCOUNT_ID') ?? '').trim();
    const r2AccessKeyId = (Deno.env.get('R2_ACCESS_KEY_ID') ?? '').trim();
    const r2SecretAccessKey = (Deno.env.get('R2_SECRET_ACCESS_KEY') ?? '').trim();
    const r2Bucket = (Deno.env.get('R2_BUCKET') ?? 'ai-wardrobe').trim() || 'ai-wardrobe';

    if (!supabaseUrl || !serviceRoleKey || !r2AccountId || !r2AccessKeyId || !r2SecretAccessKey) {
      return jsonResp({ ok: false, error: 'Server storage configuration incomplete' }, 500);
    }

    const authHeader = req.headers.get('Authorization') ?? '';
    const jwt = authHeader.replace(/^Bearer\s+/i, '').trim();
    if (!jwt) {
      return jsonResp({ ok: false, error: 'Authentication required' }, 401);
    }

    const admin = createClient(supabaseUrl, serviceRoleKey, {
      auth: { autoRefreshToken: false, persistSession: false },
    });

    const { data: userData, error: userErr } = await admin.auth.getUser(jwt);
    if (userErr || !userData?.user?.id) {
      return jsonResp({ ok: false, error: 'Invalid or expired auth token' }, 401);
    }

    const user = userData.user;
    const isAnonymous = Boolean(
      (user as { is_anonymous?: boolean }).is_anonymous === true ||
        user.app_metadata?.provider === 'anonymous',
    );
    if (isAnonymous) {
      return jsonResp({ ok: false, error: 'Anonymous access denied' }, 403);
    }

    const body = (await req.json().catch(() => null)) as PresignRequestBody | null;
    if (!body || typeof body !== 'object') {
      return jsonResp({ ok: false, error: 'Invalid JSON body' }, 400);
    }

    const method = normalizeMethod(body.method);
    if (!method) {
      return jsonResp({ ok: false, error: 'Unsupported method; use GET or PUT' }, 400);
    }

    const expiresIn = clampExpiresIn(body.expiresIn);
    const lookup = createDbOwnershipLookup(admin);
    const decision = await authorizeKeyAccess({
      uid: user.id,
      isAnonymous,
      rawKey: body.key,
      method,
      lookup,
    });

    if (!decision.allowed || !decision.normalizedKey) {
      return jsonResp(
        { ok: false, error: 'Forbidden', reason: decision.reason },
        403,
      );
    }

    const normalizedKey = decision.normalizedKey;

    // Optional server-side existence check (used by hair card hydration probe so
    // missing renders return 404 instead of a presigned URL that would 404 on load).
    if (method === 'GET' && body.checkExists === true) {
      const head = await headR2Object({
        accountId: r2AccountId,
        accessKeyId: r2AccessKeyId,
        secretAccessKey: r2SecretAccessKey,
        bucket: r2Bucket,
        key: normalizedKey,
      });
      if (!head.exists) {
        return jsonResp(
          {
            ok: false,
            exists: false,
            error: 'Object not found',
            key: normalizedKey,
          },
          404,
        );
      }
    }

    const url = await presignR2Url({
      accountId: r2AccountId,
      accessKeyId: r2AccessKeyId,
      secretAccessKey: r2SecretAccessKey,
      bucket: r2Bucket,
      key: normalizedKey,
      method,
      expiresIn,
    });

    const expiresAt = Date.now() + expiresIn * 1000;
    return jsonResp(
      {
        ok: true,
        url,
        key: normalizedKey,
        bucket: r2Bucket,
        method,
        expiresIn,
        expiresAt,
        ...(method === 'GET' && body.checkExists === true ? { exists: true } : {}),
      },
      200,
    );
  } catch (err) {
    return jsonResp(
      {
        ok: false,
        error: err instanceof Error ? err.message : String(err),
      },
      500,
    );
  }
});
