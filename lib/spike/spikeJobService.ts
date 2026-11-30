import * as FileSystem from 'expo-file-system/legacy';
import * as ImageManipulator from 'expo-image-manipulator';
import { supabase } from '../supabase';
import type {
  MeasurementsSummary,
  MultiViewPhotoUrls,
  PhotoSlotKey,
  SpikeGateId,
  SpikeGateRow,
  SpikeGateStatus,
  SpikeJobRow,
  TapeMeasurements,
} from './types';

export const SPIKE_ARTIFACTS_BUCKET = 'spike-artifacts';
export const SPIKE_PHOTO_UPLOAD_WIDTH_PX = 1536;

function sanitizeSubjectId(raw: string): string {
  const cleaned = raw.trim().replace(/[^a-zA-Z0-9_-]+/g, '_');
  return cleaned || 'public_test';
}

/**
 * Resize (preserving full-body portrait aspect ratio at 1536px for M-R5 crisp texels)
 * and upload a captured photo to Supabase Storage (`spike-artifacts` bucket) using
 * the same base64 + expo-file-system pattern used by GarmentUploadScreen.
 */
export async function uploadSpikePhoto(
  localUri: string,
  subjectId: string,
  viewTag?: PhotoSlotKey | 'portrait'
): Promise<string> {
  const safeSubject = sanitizeSubjectId(subjectId);

  // Preserve full-body aspect ratio by constraining width to 1536px (M-R5: 2.25x sharper texels)
  const manipulated = await ImageManipulator.manipulateAsync(
    localUri,
    [{ resize: { width: SPIKE_PHOTO_UPLOAD_WIDTH_PX } }],
    { compress: 0.86, format: ImageManipulator.SaveFormat.JPEG }
  );

  const base64 = await FileSystem.readAsStringAsync(manipulated.uri, {
    encoding: FileSystem.EncodingType.Base64,
  });
  const byteArray = Uint8Array.from(atob(base64), (c) => c.charCodeAt(0));

  const suffix = viewTag ? `_${viewTag}` : '';
  const storagePath = `inputs/${safeSubject}/${Date.now()}${suffix}.jpg`;
  const { error: uploadError } = await supabase.storage
    .from(SPIKE_ARTIFACTS_BUCKET)
    .upload(storagePath, byteArray, {
      contentType: 'image/jpeg',
      upsert: true,
    });

  if (uploadError) {
    throw new Error(`Photo upload failed: ${uploadError.message}`);
  }

  const { data: urlData } = supabase.storage
    .from(SPIKE_ARTIFACTS_BUCKET)
    .getPublicUrl(storagePath);

  if (!urlData?.publicUrl) {
    throw new Error('Could not resolve public URL for uploaded photo.');
  }

  return urlData.publicUrl;
}

export async function createSpikeJob(params: {
  subjectId: string;
  gate: SpikeGateId;
  photoUrl?: string | null;
  photoUrls?: MultiViewPhotoUrls | null;
  measurements?: TapeMeasurements | null;
}): Promise<SpikeJobRow> {
  const safeSubject = sanitizeSubjectId(params.subjectId);
  const cleanMeasurements: TapeMeasurements = {};
  if (params.measurements?.chest_cm && params.measurements.chest_cm > 0) {
    cleanMeasurements.chest_cm = params.measurements.chest_cm;
  }
  if (params.measurements?.waist_cm && params.measurements.waist_cm > 0) {
    cleanMeasurements.waist_cm = params.measurements.waist_cm;
  }
  if (params.measurements?.hips_cm && params.measurements.hips_cm > 0) {
    cleanMeasurements.hips_cm = params.measurements.hips_cm;
  }
  if (params.measurements?.height_cm && params.measurements.height_cm > 0) {
    cleanMeasurements.height_cm = params.measurements.height_cm;
  }

  const mergedPhotoUrls: MultiViewPhotoUrls = {
    ...(params.measurements?._photo_urls || {}),
    ...(params.photoUrls || {}),
  };
  const primaryPhotoUrl = params.photoUrl || mergedPhotoUrls.front || null;
  if (primaryPhotoUrl && !mergedPhotoUrls.front) {
    mergedPhotoUrls.front = primaryPhotoUrl;
  }
  if (Object.keys(mergedPhotoUrls).length > 0) {
    cleanMeasurements._photo_urls = mergedPhotoUrls;
  }

  const { data, error } = await supabase
    .from('spike_jobs')
    .insert([
      {
        subject_id: safeSubject,
        gate: params.gate,
        status: 'pending',
        photo_url: primaryPhotoUrl,
        measurements: cleanMeasurements,
        progress_message: 'Queued — waiting for Colab GPU worker...',
      },
    ])
    .select()
    .single();

  if (error || !data) {
    throw new Error(`Failed to queue spike job: ${error?.message || 'No data returned'}`);
  }

  return data as SpikeJobRow;
}

export async function listSpikeJobs(limit = 30): Promise<SpikeJobRow[]> {
  const { data, error } = await supabase
    .from('spike_jobs')
    .select('*')
    .order('created_at', { ascending: false })
    .limit(limit);

  if (error) {
    throw new Error(`Failed to fetch spike_jobs: ${error.message}`);
  }
  return (data || []) as SpikeJobRow[];
}

export async function listSpikeGates(): Promise<Record<string, SpikeGateRow>> {
  const { data, error } = await supabase
    .from('spike_gates')
    .select('*');

  if (error) {
    throw new Error(`Failed to fetch spike_gates: ${error.message}`);
  }

  const map: Record<string, SpikeGateRow> = {};
  for (const row of (data || []) as SpikeGateRow[]) {
    map[row.gate] = row;
  }
  return map;
}

export async function setSpikeGateStatus(params: {
  gate: SpikeGateId;
  status: SpikeGateStatus;
  job?: SpikeJobRow | null;
  userId?: string | null;
  notes?: string | null;
}): Promise<SpikeGateRow> {
  const payload: Record<string, unknown> = {
    gate: params.gate,
    status: params.status,
    confirmed_by: params.status === 'confirmed' ? params.userId || null : null,
    confirmed_at: params.status === 'confirmed' ? new Date().toISOString() : null,
  };

  if (params.job) {
    payload.latest_job_id = params.job.id;
    if (params.job.artifact_urls) {
      payload.artifact_urls = params.job.artifact_urls;
    }
    if (params.job.progress_message) {
      payload.summary = params.job.progress_message;
    }
  }
  if (params.notes !== undefined) {
    payload.notes = params.notes;
  }

  const { data, error } = await supabase
    .from('spike_gates')
    .upsert(payload, { onConflict: 'gate' })
    .select()
    .single();

  if (error || !data) {
    throw new Error(`Failed to update gate ${params.gate}: ${error?.message || 'Unknown error'}`);
  }

  return data as SpikeGateRow;
}

export async function fetchMeasurementsJson(url: string): Promise<MeasurementsSummary | null> {
  try {
    const res = await fetch(url);
    if (!res.ok) return null;
    return (await res.json()) as MeasurementsSummary;
  } catch {
    return null;
  }
}
