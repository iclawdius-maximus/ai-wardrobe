/**
 * Approach 2 — app-side queue client.
 *
 * Uploads captures/garments to Supabase Storage `approach2-artifacts`
 * and enqueues jobs to `approach2_jobs`, which the self-hosted Colab L4
 * worker claims and processes (see approach2_worker/worker.py).
 *
 * The authenticated Supabase client (lib/supabase.ts) carries the user's
 * JWT; RLS policies (migration 20261130223600) permit these writes.
 * No service-role key ever lives in the app.
 */

import { supabase } from '../supabase';
import type { CaptureBundle, CaptureSlotId } from './types';
import { Platform } from 'react-native';

export interface QueuedJob {
  id: string;
  jobType: string;
  status: string;
  stage: string;
  renderUri?: string | null;
  result?: Record<string, unknown> | null;
  error?: string | null;
}

const BUCKET = 'approach2-artifacts';

function storagePath(subjectId: string, kind: string, slot: string): string {
  const ts = Date.now();
  return `${kind}/${subjectId}/${ts}_${slot}.jpg`;
}

async function readImageBytes(uri: string): Promise<ArrayBuffer> {
  if (uri.startsWith('file://') || Platform.OS !== 'web') {
    const resp = await fetch(uri);
    if (!resp.ok) throw new Error(`Failed to read local image: ${uri}`);
    return resp.arrayBuffer();
  }
  const resp = await fetch(uri);
  return resp.arrayBuffer();
}

/** Upload one capture image and return its public URL. */
export async function uploadCaptureImage(
  subjectId: string,
  slot: string,
  localUri: string,
): Promise<string> {
  const path = storagePath(subjectId, 'captures', slot);
  const bytes = await readImageBytes(localUri);
  const { error } = await supabase.storage
    .from(BUCKET)
    .upload(path, bytes, { contentType: 'image/jpeg', upsert: false });
  if (error) throw new Error(`Storage upload failed (${slot}): ${error.message}`);
  const { data } = supabase.storage.from(BUCKET).getPublicUrl(path);
  return data.publicUrl;
}

/** Upload the full capture bundle; returns slot -> public URL map. */
export async function uploadCaptureBundle(
  bundle: CaptureBundle,
): Promise<Array<{ slot: CaptureSlotId; url: string }>> {
  const out: Array<{ slot: CaptureSlotId; url: string }> = [];
  for (const img of bundle.images) {
    const url = await uploadCaptureImage(bundle.subjectId, img.slot, img.localUri);
    out.push({ slot: img.slot, url });
  }
  // Persist the subject row (calibration truth for A2-1 verification).
  // Schema: subject_id, mode (M-Blind|M-Calibrated), measurements_in, ...
  await supabase.from('approach2_subjects').upsert(
    {
      subject_id: bundle.subjectId,
      mode:
        bundle.calibration.waistIn != null || bundle.calibration.chestIn != null
          ? 'M-Calibrated'
          : 'M-Blind',
      measurements_in: {
        height_in: bundle.calibration.heightIn,
        waist_in: bundle.calibration.waistIn,
        chest_in: bundle.calibration.chestIn,
      },
      updated_at: new Date().toISOString(),
    },
    { onConflict: 'subject_id' },
  );
  return out;
}

/** Enqueue a job for the Colab worker. */
export async function enqueueJob(
  jobType: string,
  payload: Record<string, unknown>,
  outfitId?: string,
): Promise<string> {
  const { data, error } = await supabase
    .from('approach2_jobs')
    .insert({ job_type: jobType, payload, outfit_id: outfitId ?? null, stage: 'queued' })
    .select('id')
    .single();
  if (error) throw new Error(`Job enqueue failed: ${error.message}`);
  return data.id as string;
}

/** Poll a job until it reaches a terminal status or timeout. */
export async function pollJobUntilDone(
  jobId: string,
  opts: { timeoutMs?: number; intervalMs?: number; onUpdate?: (job: QueuedJob) => void } = {},
): Promise<QueuedJob> {
  const { timeoutMs = 1_200_000, intervalMs = 3_000, onUpdate } = opts;
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    const { data, error } = await supabase
      .from('approach2_jobs')
      .select('id, job_type, status, stage, render_uri, result, error')
      .eq('id', jobId)
      .single();
    if (error) throw new Error(`Job poll failed: ${error.message}`);
    const job: QueuedJob = {
      id: data.id,
      jobType: data.job_type,
      status: data.status,
      stage: data.stage,
      renderUri: data.render_uri,
      result: data.result,
      error: data.error,
    };
    onUpdate?.(job);
    if (job.status === 'complete' || job.status === 'failed') return job;
    await new Promise((r) => setTimeout(r, intervalMs));
  }
  throw new Error(`Job ${jobId} timed out after ${Math.round(timeoutMs / 1000)}s`);
}
