/**
 * Fire the head-template catalog batch (Hairstyles v1).
 *
 * Usage (from repo root, Node 18+):
 *   node scripts/enqueue_hair_catalog_batch.mjs [--dry-run]
 *
 * Reads features/hairstyles/head_template_batch_manifest.json and prints
 * the per-(style × color) job payload list. With --dry-run (default) it
 * only PRINTS; without it, it POSTs each job to the engine
 * (/v2/avatar/{genericAvatarId}/head) and falls back to a Supabase
 * approach2_jobs insert of job_type `head_render` — identical payloads to
 * hairJobs.enqueueHeadRenderJob. Fires ONLY when J confirms render
 * capacity (spec: browse is job-free; Apply renders one small job).
 *
 * Generic head plate URI convention: the neutral one-face head plate
 * uploaded to approach2-artifacts at
 * plates/catalog/generic_head.png (documented in the batch manifest).
 */

import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import path from 'node:path';

const repoRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const manifest = JSON.parse(
  readFileSync(path.join(repoRoot, 'features/hairstyles/head_template_batch_manifest.json'), 'utf8'),
);

const USER_REF = (process.env.HAIR_USER_REF ?? '').trim();
const AVATAR_ID = process.env.HAIR_AVATAR_ID ?? process.env.HAIR_GENERIC_AVATAR_ID ?? '';
const BASE_HEAD_PLATE_URI =
  process.env.HAIR_BASE_HEAD_PLATE_URI ?? process.env.HAIR_GENERIC_HEAD_PLATE_URI ?? '';
const ENGINE_BASE_URL =
  process.env.EXPO_PUBLIC_APPROACH2_ENGINE_URL ??
  'https://ai-wardrobe-approach2-engine.fly.dev';

const SUPABASE_URL = process.env.EXPO_PUBLIC_SUPABASE_URL ?? '';
const SUPABASE_ANON_KEY = process.env.EXPO_PUBLIC_SUPABASE_ANON_KEY ?? '';

if (!USER_REF.startsWith('auth_') || USER_REF.length <= 'auth_'.length) {
  console.error('ERROR: HAIR_USER_REF must be an authenticated auth_<uid> identity.');
  process.exit(1);
}

function jobPayload(styleId, color) {
  return {
    user_ref: USER_REF,
    avatar_id: AVATAR_ID || `av_${USER_REF}`,
    base_head_plate_uri: BASE_HEAD_PLATE_URI || `plates/${USER_REF}/head.png`,
    hairstyle_id: styleId,
    hair_color: color,
    seam_check: true,
  };
}

const dryRun = !process.argv.includes('--fire');

let n = 0;
for (const style of manifest.jobs) {
  for (const color of manifest.palette) {
    n++;
    const payload = jobPayload(style.hairstyle_id, color);
    console.log(`[${n}] head_render ${style.hairstyle_id} × ${color}`);
    console.log(JSON.stringify(payload));
    if (dryRun) continue;
    let jobId = null;
    try {
      const res = await fetch(
        `${ENGINE_BASE_URL}/v2/avatar/${encodeURIComponent(payload.avatar_id)}/head`,
        {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(payload),
        },
      );
      if (res.ok) {
        const data = await res.json();
        if (typeof data.job_id === 'string') jobId = data.job_id;
      }
    } catch (e) {
      console.warn(`  engine post failed (${e}); trying Supabase enqueue`);
    }
    if (!jobId) {
      const res = await fetch(`${SUPABASE_URL}/rest/v1/approach2_jobs`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          apikey: SUPABASE_ANON_KEY,
          Authorization: `Bearer ${SUPABASE_ANON_KEY}`,
          Prefer: 'return=representation',
        },
        body: JSON.stringify({
          job_type: 'head_render',
          payload,
          stage: 'queued',
        }),
      });
      if (!res.ok) {
        console.error(`  Supabase enqueue failed: ${res.status}`);
        continue;
      }
      const row = await res.json();
      jobId = Array.isArray(row) ? row[0]?.id : row?.id;
    }
    console.log(`  queued job ${jobId}`);
  }
}
console.log(
  dryRun
    ? `\nDRY RUN — ${n} jobs printed. Re-run with --fire (and HAIR_GENERIC_* env set) to enqueue.`
    : `\nFired ${n} head_render jobs.`,
);
