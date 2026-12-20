/**
 * Self-Hosted Virtual Try-On Engine Client
 *
 * Standing rule: ALL virtual try-on renders run on our own self-hosted engine
 * using free, open-source FASHN VTON v1.5 weights (track2_vton).
 * Paid hosted try-on APIs must NEVER be called.
 *
 * Mirrors the engine URL/env pattern and minimal job surface from
 * `deprecated-ai-wardrobe/app/staged/services/stagedPipeline.ts`:
 *   - POST /v2/garments/digitize
 *   - POST /v2/outfits + POST /v2/outfits/{outfit_id}/render
 *   - GET  /v2/jobs/{job_id}
 */

export const DEFAULT_ENGINE_BASE_URL = 'https://ai-wardrobe-approach2-engine.fly.dev';

export const ENGINE_BASE_URL = (
  (typeof process !== 'undefined' && process.env.EXPO_PUBLIC_APPROACH2_ENGINE_URL) ||
  DEFAULT_ENGINE_BASE_URL
)
  .trim()
  .replace(/\/+$/, '');

export const DEFAULT_POLL_INTERVAL_MS = 2_000;
export const DEFAULT_MAX_POLL_ATTEMPTS = 150;

export interface EngineDigitizeRequest {
  garment_id: string;
  subject_id: string;
  name: string;
  image_url: string;
  garment_image_uri?: string;
  slot: string;
  size_label?: string;
  size?: string;
  source?: 'flat-lay' | 'model';
  normalize_flatlay?: boolean;
}

export interface EngineDigitizeAdmission {
  job_id: string;
  garment_id: string;
  estimated_sec?: number;
  stage_estimates?: Record<string, number>;
}

export interface EngineOutfitLayer {
  garment_id: string;
  slot: string;
  z_index: number;
  size: string;
  image_uri: string;
  garment_photo_type: 'flat-lay' | 'model';
  garment_source_image_uri?: string;
  category?: string;
}

export interface EngineOutfitCreateRequest {
  outfit_id: string;
  avatar_id: string;
  pose_id?: string;
  styling: {
    tuck_mode: 'untucked' | 'tucked' | 'french_tuck';
    outerwear_closure: 'open' | 'closed';
    sleeve_style: 'full' | 'rolled';
  };
  layers: EngineOutfitLayer[];
  accessories?: Array<{
    garment_id: string;
    slot: 'accessories';
    z_index: number;
    size: string;
    name?: string;
    category?: string;
    image_uri?: string;
  }>;
  body_measurements_cm?: Record<string, number>;
}

export interface EngineOutfitRenderOptions {
  seed?: number;
  pose_id?: string;
}

export interface EngineOutfitRenderSubmission {
  outfit_id: string;
  cache_hit: boolean;
  render_uri?: string;
  job_id?: string;
  engine: string;
}

export interface EngineJobStatus {
  job_id?: string;
  id?: string;
  job_type?: string;
  status: 'pending' | 'queued' | 'processing' | 'running' | 'complete' | 'failed' | string;
  stage?: string;
  engine?: string | null;
  render_uri?: string | null;
  cutout_uri?: string | null;
  result?: Record<string, unknown> | null;
  error?: string | null;
}

export interface PollJobOptions {
  onProgress?: (status: EngineJobStatus) => void;
  pollIntervalMs?: number;
  maxAttempts?: number;
}

function formatErrorValue(value: unknown): string {
  if (typeof value === 'string') return value;
  if (value == null) return 'Unknown error';
  try {
    return JSON.stringify(value);
  } catch {
    return String(value);
  }
}

export class FashnService {
  private readonly baseUrl: string;

  constructor(baseUrl: string = ENGINE_BASE_URL) {
    const normalized = baseUrl.trim().replace(/\/+$/, '');
    if (!normalized) {
      throw new Error('ENGINE_BASE_URL is required');
    }
    this.baseUrl = normalized;
  }

  public getBaseUrl(): string {
    return this.baseUrl;
  }

  /**
   * Submit a garment digitization job to the self-hosted engine (POST /v2/garments/digitize).
   */
  async submitDigitize(request: EngineDigitizeRequest): Promise<EngineDigitizeAdmission> {
    const response = await fetch(`${this.baseUrl}/v2/garments/digitize`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        ...request,
        garment_image_uri: request.garment_image_uri ?? request.image_url,
      }),
    });

    if (!response.ok) {
      const errorBody = await response.text();
      throw new Error(`Engine digitize submit failed (${response.status}): ${errorBody}`);
    }

    const data = (await response.json()) as Record<string, unknown>;
    const jobId = typeof data.job_id === 'string' ? data.job_id.trim() : '';
    if (!jobId) {
      throw new Error('Engine digitize submit failed: no job_id returned');
    }

    return {
      job_id: jobId,
      garment_id:
        typeof data.garment_id === 'string' && data.garment_id.trim()
          ? data.garment_id.trim()
          : request.garment_id,
      ...(typeof data.estimated_sec === 'number' ? { estimated_sec: data.estimated_sec } : {}),
      ...(data.stage_estimates && typeof data.stage_estimates === 'object'
        ? { stage_estimates: data.stage_estimates as Record<string, number> }
        : {}),
    };
  }

  /**
   * Persist outfit spec and submit an open-weights outfit render (track2_vton)
   * to the self-hosted engine (POST /v2/outfits -> POST /v2/outfits/{id}/render).
   */
  async submitOutfitRender(
    outfit: EngineOutfitCreateRequest,
    options: EngineOutfitRenderOptions = {}
  ): Promise<EngineOutfitRenderSubmission> {
    const createRes = await fetch(`${this.baseUrl}/v2/outfits`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(outfit),
    });

    if (!createRes.ok) {
      const errorBody = await createRes.text();
      throw new Error(`Engine outfit create failed (${createRes.status}): ${errorBody}`);
    }

    const created = (await createRes.json()) as Record<string, unknown>;
    const persistedId =
      typeof created.outfit_id === 'string' && created.outfit_id.trim()
        ? created.outfit_id.trim()
        : outfit.outfit_id;

    const renderRes = await fetch(
      `${this.baseUrl}/v2/outfits/${encodeURIComponent(persistedId)}/render`,
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          engine: 'track2_vton',
          seed: options.seed ?? 43,
          ...(options.pose_id ? { pose_id: options.pose_id } : {}),
        }),
      }
    );

    if (!renderRes.ok) {
      const errorBody = await renderRes.text();
      throw new Error(`Engine outfit render failed (${renderRes.status}): ${errorBody}`);
    }

    const data = (await renderRes.json()) as Record<string, unknown>;
    const engine = typeof data.engine === 'string' ? data.engine : 'track2_vton';

    if (data.cache_hit && typeof data.render_uri === 'string' && data.render_uri.trim()) {
      return {
        outfit_id: persistedId,
        cache_hit: true,
        render_uri: data.render_uri.trim(),
        engine,
      };
    }

    const jobId = typeof data.job_id === 'string' ? data.job_id.trim() : '';
    if (!jobId) {
      throw new Error('Engine outfit render failed: no job_id or cached render_uri returned');
    }

    return {
      outfit_id: persistedId,
      cache_hit: false,
      job_id: jobId,
      engine,
    };
  }

  /**
   * Poll a self-hosted engine job (GET /v2/jobs/{job_id}) until complete or failed.
   */
  async pollStatus(jobId: string, options: PollJobOptions = {}): Promise<EngineJobStatus> {
    const pollIntervalMs = options.pollIntervalMs ?? DEFAULT_POLL_INTERVAL_MS;
    const maxAttempts = options.maxAttempts ?? DEFAULT_MAX_POLL_ATTEMPTS;

    for (let attempt = 1; attempt <= maxAttempts; attempt++) {
      const response = await fetch(`${this.baseUrl}/v2/jobs/${encodeURIComponent(jobId)}`);
      if (!response.ok) {
        throw new Error(`Engine status check failed (${response.status})`);
      }

      const job = (await response.json()) as EngineJobStatus;
      options.onProgress?.(job);

      if (job.status === 'complete') {
        return job;
      }

      if (job.status === 'failed') {
        throw new Error(`Engine job failed: ${formatErrorValue(job.error)}`);
      }

      if (attempt < maxAttempts && pollIntervalMs > 0) {
        await new Promise((resolve) => setTimeout(resolve, pollIntervalMs));
      }
    }

    throw new Error('Engine job timed out');
  }
}

export const SelfHostedEngineService = FashnService;
