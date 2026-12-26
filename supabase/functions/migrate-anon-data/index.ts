// Supabase Edge Function: migrate-anon-data (Auth Gate v1)
//
// Moves/copies anonymous storage artifacts (body captures, avatar plates,
// hair plates, garment cutouts) from anon-scoped paths into authenticated
// `auth_<uid>` paths in the non-public `approach2-artifacts` bucket using the
// server-side service role key, then calls `public.claim_anonymous_data(...)`
// under the caller's verified JWT so DB rows re-key cleanly to `auth.uid()`.

import { createClient } from 'npm:@supabase/supabase-js@2';

const BUCKET = 'approach2-artifacts';

const CORS_HEADERS = {
  'Access-Control-Allow-Origin': '*',
  'Access-Control-Allow-Headers': 'authorization, x-client-info, apikey, content-type',
  'Access-Control-Allow-Methods': 'POST, OPTIONS',
};

const STORAGE_PATH_RE =
  /\/storage\/v1\/object\/(?:public|sign|authenticated)\/approach2-artifacts\/([^?]+)/;

function extractArtifactPath(uri: string | null | undefined): string | null {
  if (!uri || typeof uri !== 'string') return null;
  const trimmed = uri.trim();
  if (!trimmed) return null;
  const match = trimmed.match(STORAGE_PATH_RE);
  if (match?.[1]) {
    try {
      return decodeURIComponent(match[1]);
    } catch {
      return match[1];
    }
  }
  return null;
}

function belongsToOtherAuthUser(path: string, authRef: string): boolean {
  const m = path.match(/^(?:hair_plates|plates|garments|outfits|captures)\/(auth_[^/]+)\//);
  return Boolean(m && m[1] !== authRef);
}

function sanitizeSegment(raw: string): string {
  return raw.replace(/[^a-zA-Z0-9._-]/g, '_').slice(0, 120) || 'asset';
}

function basename(path: string): string {
  const parts = path.split('/').filter(Boolean);
  return parts[parts.length - 1] || 'file.jpg';
}

function canonicalStorageUrl(supabaseUrl: string, objectPath: string): string {
  return `${supabaseUrl.replace(/\/+$/, '')}/storage/v1/object/public/${BUCKET}/${objectPath}`;
}

interface MigratePayload {
  anon_subject_id?: string;
  garment_ids?: string[];
  avatar?: {
    avatarId?: string;
    subjectId?: string;
    frontImageUrl?: string;
    avatarUri?: string;
    pxPerCm?: number;
    measurementsCm?: Record<string, number>;
  } | null;
  garments?: Array<{
    garmentId?: string;
    name?: string;
    slot?: string;
    size?: string;
    category?: string;
    originalImageUri?: string;
    cutoutUri?: string;
    specsCm?: Record<string, number>;
  }> | null;
}

Deno.serve(async (req: Request) => {
  if (req.method === 'OPTIONS') {
    return new Response('ok', { headers: CORS_HEADERS });
  }
  if (req.method !== 'POST') {
    return new Response(JSON.stringify({ error: 'Method not allowed' }), {
      status: 405,
      headers: { ...CORS_HEADERS, 'Content-Type': 'application/json' },
    });
  }

  try {
    const supabaseUrl = Deno.env.get('SUPABASE_URL') ?? '';
    const serviceRoleKey = Deno.env.get('SUPABASE_SERVICE_ROLE_KEY') ?? '';
    const anonKey = Deno.env.get('SUPABASE_ANON_KEY') ?? '';
    if (!supabaseUrl || !serviceRoleKey) {
      return new Response(JSON.stringify({ error: 'Server configuration missing' }), {
        status: 500,
        headers: { ...CORS_HEADERS, 'Content-Type': 'application/json' },
      });
    }

    const authHeader = req.headers.get('Authorization') ?? '';
    const jwt = authHeader.replace(/^Bearer\s+/i, '').trim();
    if (!jwt) {
      return new Response(JSON.stringify({ error: 'Missing Authorization bearer token' }), {
        status: 401,
        headers: { ...CORS_HEADERS, 'Content-Type': 'application/json' },
      });
    }

    const admin = createClient(supabaseUrl, serviceRoleKey, {
      auth: { autoRefreshToken: false, persistSession: false },
    });

    const { data: userData, error: userErr } = await admin.auth.getUser(jwt);
    if (userErr || !userData?.user?.id) {
      return new Response(JSON.stringify({ error: 'Invalid or expired auth token' }), {
        status: 401,
        headers: { ...CORS_HEADERS, 'Content-Type': 'application/json' },
      });
    }

    const uid = userData.user.id;
    const authRef = `auth_${uid}`;
    const body = (await req.json().catch(() => ({}))) as MigratePayload;
    const anonSubjectId = (body.anon_subject_id ?? '').trim();

    if (!anonSubjectId || anonSubjectId.startsWith('auth_')) {
      return new Response(
        JSON.stringify({
          ok: true,
          skipped: true,
          reason: 'no_anon_subject_id',
          user_id: uid,
          auth_ref: authRef,
        }),
        {
          status: 200,
          headers: { ...CORS_HEADERS, 'Content-Type': 'application/json' },
        },
      );
    }

    // Collect storage copy/move plan: srcPath -> { dstPath, removeSource, originalUris[] }
    const plan = new Map<
      string,
      { dstPath: string; removeSource: boolean; originalUris: Set<string> }
    >();

    const registerMove = (
      srcPath: string,
      dstPath: string,
      removeSource: boolean,
      originalUri?: string,
    ) => {
      if (!srcPath || !dstPath || srcPath === dstPath) return;
      if (belongsToOtherAuthUser(srcPath, authRef)) return;
      const existing = plan.get(srcPath);
      if (existing) {
        if (originalUri) existing.originalUris.add(originalUri);
        return;
      }
      const uris = new Set<string>();
      if (originalUri) uris.add(originalUri);
      plan.set(srcPath, { dstPath, removeSource, originalUris: uris });
    };

    // 1. Enumerate anon-prefixed directories in approach2-artifacts
    const anonDirs: Array<{ prefix: string; targetDir: string }> = [
      { prefix: `captures/${anonSubjectId}`, targetDir: `captures/${authRef}` },
      { prefix: `plates/${anonSubjectId}`, targetDir: `plates/${authRef}` },
      { prefix: `hair_plates/${anonSubjectId}`, targetDir: `hair_plates/${authRef}` },
      { prefix: `garments/${anonSubjectId}`, targetDir: `garments/${authRef}` },
    ];

    for (const dir of anonDirs) {
      const { data: listed } = await admin.storage
        .from(BUCKET)
        .list(dir.prefix, { limit: 200 });
      if (!Array.isArray(listed)) continue;
      for (const obj of listed) {
        if (!obj?.name || obj.id === null) continue;
        const srcPath = `${dir.prefix}/${obj.name}`;
        const dstName =
          dir.prefix.startsWith('hair_plates/')
            ? obj.name
            : `${sanitizeSegment(anonSubjectId)}_${obj.name}`;
        const dstPath = `${dir.targetDir}/${dstName}`;
        registerMove(srcPath, dstPath, true, canonicalStorageUrl(supabaseUrl, srcPath));
      }
    }

    // 2. Include explicitly referenced avatar URIs
    const avatar = body.avatar ?? null;
    for (const rawUri of [avatar?.avatarUri, avatar?.frontImageUrl]) {
      const srcPath = extractArtifactPath(rawUri);
      if (!srcPath || srcPath.startsWith(`plates/${authRef}/`) || srcPath.startsWith(`captures/${authRef}/`)) {
        continue;
      }
      const isAnonOwned =
        srcPath.startsWith(`captures/${anonSubjectId}/`) ||
        srcPath.startsWith(`plates/${anonSubjectId}/`);
      const dstPath = `plates/${authRef}/${sanitizeSegment(anonSubjectId)}_${sanitizeSegment(basename(srcPath))}`;
      registerMove(srcPath, dstPath, isAnonOwned, rawUri ?? undefined);
    }

    // 3. Include explicitly referenced garment URIs
    const garments = Array.isArray(body.garments) ? body.garments : [];
    for (const g of garments) {
      const gid = sanitizeSegment(g.garmentId ?? 'garment');
      for (const rawUri of [g.cutoutUri, g.originalImageUri]) {
        const srcPath = extractArtifactPath(rawUri);
        if (!srcPath || srcPath.startsWith(`garments/${authRef}/`)) {
          continue;
        }
        const isAnonOwned =
          srcPath.startsWith(`captures/${anonSubjectId}/`) ||
          srcPath.startsWith(`garments/${anonSubjectId}/`);
        const dstPath = `garments/${authRef}/${gid}_${sanitizeSegment(basename(srcPath))}`;
        registerMove(srcPath, dstPath, isAnonOwned, rawUri ?? undefined);
      }
    }

    // Execute server-side copies (service role) + remove moved anon originals
    const rewrittenUris: Record<string, string> = {};
    const signedUris: Record<string, string> = {};
    const toRemove: string[] = [];
    let storageCopied = 0;
    const storageErrors: string[] = [];

    for (const [srcPath, entry] of plan.entries()) {
      let copied = false;
      const { error: copyErr } = await admin.storage
        .from(BUCKET)
        .copy(srcPath, entry.dstPath);

      if (!copyErr) {
        copied = true;
      } else if (/already exists|duplicate/i.test(copyErr.message ?? '')) {
        copied = true;
      } else {
        // Fallback: download + upsert upload
        const { data: blob, error: dlErr } = await admin.storage
          .from(BUCKET)
          .download(srcPath);
        if (!dlErr && blob) {
          const buf = await blob.arrayBuffer();
          const { error: upErr } = await admin.storage
            .from(BUCKET)
            .upload(entry.dstPath, buf, {
              contentType: blob.type || 'image/jpeg',
              upsert: true,
            });
          if (!upErr) {
            copied = true;
          } else {
            storageErrors.push(`${srcPath}: ${upErr.message}`);
          }
        } else {
          storageErrors.push(`${srcPath}: ${copyErr.message}`);
        }
      }

      if (copied) {
        storageCopied += 1;
        const canonicalDst = canonicalStorageUrl(supabaseUrl, entry.dstPath);
        const canonicalSrc = canonicalStorageUrl(supabaseUrl, srcPath);
        rewrittenUris[canonicalSrc] = canonicalDst;
        for (const orig of entry.originalUris) {
          rewrittenUris[orig] = canonicalDst;
        }
        const { data: signedData } = await admin.storage
          .from(BUCKET)
          .createSignedUrl(entry.dstPath, 60 * 60 * 24);
        if (signedData?.signedUrl) {
          signedUris[canonicalDst] = signedData.signedUrl;
          signedUris[canonicalSrc] = signedData.signedUrl;
          for (const orig of entry.originalUris) {
            signedUris[orig] = signedData.signedUrl;
          }
        }
        if (entry.removeSource) {
          toRemove.push(srcPath);
        }
      }
    }

    let storageRemoved = 0;
    if (toRemove.length > 0) {
      const { error: rmErr } = await admin.storage.from(BUCKET).remove(toRemove);
      if (!rmErr) {
        storageRemoved = toRemove.length;
      } else {
        storageErrors.push(`remove: ${rmErr.message}`);
      }
    }

    // 4. Claim DB rows via SECURITY DEFINER RPC under the caller's verified JWT
    const userClient = createClient(supabaseUrl, anonKey || serviceRoleKey, {
      global: { headers: { Authorization: `Bearer ${jwt}` } },
      auth: { autoRefreshToken: false, persistSession: false },
    });

    const garmentIds = Array.isArray(body.garment_ids)
      ? body.garment_ids.filter((id): id is string => typeof id === 'string' && id.trim().length > 0)
      : garments
          .map((g) => g.garmentId)
          .filter((id): id is string => typeof id === 'string' && id.trim().length > 0);

    const { data: claimData, error: claimErr } = await userClient.rpc(
      'claim_anonymous_data',
      {
        p_anon_subject_id: anonSubjectId,
        p_garment_ids: garmentIds,
        p_avatar: avatar,
        p_garments: garments,
        p_rewritten_uris: rewrittenUris,
      },
    );

    if (claimErr) {
      return new Response(
        JSON.stringify({
          ok: false,
          error: `DB claim failed: ${claimErr.message}`,
          storage_copied: storageCopied,
          storage_removed: storageRemoved,
          storage_errors: storageErrors,
        }),
        {
          status: 500,
          headers: { ...CORS_HEADERS, 'Content-Type': 'application/json' },
        },
      );
    }

    return new Response(
      JSON.stringify({
        ok: true,
        user_id: uid,
        auth_ref: authRef,
        storage_copied: storageCopied,
        storage_removed: storageRemoved,
        storage_errors: storageErrors,
        rewritten_uris: rewrittenUris,
        signed_uris: signedUris,
        db: claimData,
      }),
      {
        status: 200,
        headers: { ...CORS_HEADERS, 'Content-Type': 'application/json' },
      },
    );
  } catch (err) {
    return new Response(
      JSON.stringify({
        ok: false,
        error: err instanceof Error ? err.message : String(err),
      }),
      {
        status: 500,
        headers: { ...CORS_HEADERS, 'Content-Type': 'application/json' },
      },
    );
  }
});
