/**
 * Approach 2 — Outfit-First Pipeline Client (V2 §5C).
 *
 * Calls the stateless Approach 2 Engine Server (`approach2_engine/`) when
 * EXPO_PUBLIC_APPROACH2_ENGINE_URL (or an explicit engineBaseUrl) is set.
 * Falls back cleanly to a deterministic offline stub when no Engine Server
 * is configured so the Lab UI remains testable without GPU or network access.
 *
 * HARD RULE: Zero AI inference, model weights, or API secrets live in this app.
 */

import { buildOutfitSpec, DEFAULT_SLOT_Z_INDEX } from './fixtures';
import type {
  Approach2AvatarResult,
  Approach2MeasureResult,
  Approach2StageState,
  Approach2TryOnResult,
  AvatarLayerAsset,
  CaptureBundle,
  EngineTrack,
  FitVerdict,
  GarmentItemInput,
  GarmentSlot,
  InterPassQAMetrics,
  LayerFitDelta,
  OutfitSpec,
  StackedFitReport,
} from './types';

export interface Approach2Pipeline {
  name: string;
  /** Validate capture bundle completeness/quality (cheap local checks). */
  validateCapture(bundle: CaptureBundle): { ok: boolean; issues: string[] };
  /** Stage 2: Measurement Oracle (POST /v2/measure). */
  measure(bundle: CaptureBundle): Promise<Approach2MeasureResult>;
  /** Stage 3: Canonical Photo Twin (POST /v2/avatar). */
  buildAvatar(bundle: CaptureBundle): Promise<Approach2AvatarResult>;
  /** Stage 4: Outfit-First multi-garment render (POST /v2/outfits + /render). */
  renderOutfit(
    avatar: Approach2AvatarResult,
    outfitSpec: OutfitSpec,
    engineOverride?: EngineTrack,
  ): Promise<Approach2TryOnResult>;
  /** Fetch cached per-garment RGBA layer assets for an avatar (GET /v2/avatar/{id}/layers). */
  fetchAvatarLayers(avatarId: string, signal?: AbortSignal): Promise<AvatarLayerAsset[]>;
  /** Backward-compatible wrapper that builds a default OutfitSpec and calls renderOutfit. */
  tryOn(
    avatar: Approach2AvatarResult,
    garments: Array<{ id: string; imageUri: string } | GarmentItemInput>,
  ): Promise<Approach2TryOnResult>;
}

const INCH_TO_CM = 2.54;

function isGarmentItemInput(
  item: { id: string; imageUri: string } | GarmentItemInput,
): item is GarmentItemInput {
  return 'slot' in item && 'sizeLabel' in item;
}

function classifyEaseVerdict(easeCm: number, slot: GarmentSlot): FitVerdict {
  if (slot === 'bottom') {
    if (easeCm < 0.5) return 'Too Tight';
    if (easeCm < 3.0) return 'Fitted';
    if (easeCm < 6.0) return 'Tailored';
    if (easeCm < 11.0) return 'Relaxed';
    return 'Oversized';
  }
  if (slot === 'outerwear') {
    if (easeCm < 3.0) return 'Too Tight';
    if (easeCm < 7.0) return 'Fitted';
    if (easeCm < 12.0) return 'Tailored';
    if (easeCm < 19.0) return 'Relaxed';
    return 'Oversized';
  }
  if (easeCm < 1.5) return 'Too Tight';
  if (easeCm < 5.5) return 'Fitted';
  if (easeCm < 10.0) return 'Tailored';
  if (easeCm < 16.0) return 'Relaxed';
  return 'Oversized';
}

/**
 * Pure arithmetic fallback preview for Stacked Fit Card when offline (no Engine Server).
 * Authoritative fit math runs on the Engine Server (`approach2_engine/fit_engine.py`).
 */
export function computeOfflineFitPreview(
  measurementsCm: Record<string, number>,
  outfitSpec: OutfitSpec,
): StackedFitReport {
  const chestCm = measurementsCm.chest_cm ?? 98;
  const waistCm = measurementsCm.waist_cm ?? 82;
  const hipCm = measurementsCm.hip_cm ?? 98;

  const sorted = [...outfitSpec.layers].sort((a, b) => a.z_index - b.z_index);
  let cumulativeTorsoLoftCm = 0;
  const layerDeltas: LayerFitDelta[] = [];
  const crossLayerWarnings: string[] = [];

  for (const layer of sorted) {
    const g = layer.garment;
    const specs = g?.specsCm;
    const isTorso =
      layer.slot !== 'bottom' &&
      layer.slot !== 'shoes' &&
      layer.slot !== 'legwear' &&
      layer.slot !== 'accessories' &&
      layer.slot !== 'watch';
    const loftUnder = isTorso ? cumulativeTorsoLoftCm : 0;
    const deltas: Record<string, number> = {};
    const notes: string[] = [];
    let primaryEase: number | null = null;

    if (layer.slot === 'shoes' || layer.slot === 'accessories' || layer.slot === 'watch') {
      // Footwear, accessories & watches are not evaluated by chest/waist circumference.
    } else if (layer.slot === 'bottom' || layer.slot === 'legwear') {
      if (specs?.waistCm != null) {
        primaryEase = Number((specs.waistCm - waistCm).toFixed(1));
        deltas.waist_cm = primaryEase;
      }
      if (specs?.hipCm != null) {
        deltas.hip_cm = Number((specs.hipCm - hipCm).toFixed(1));
      }
    } else {
      const effectiveChest = chestCm + loftUnder;
      if (specs?.chestCm != null) {
        primaryEase = Number((specs.chestCm - effectiveChest).toFixed(1));
        deltas.chest_cm = primaryEase;
      }
      if (specs?.waistCm != null) {
        deltas.waist_cm = Number((specs.waistCm - (waistCm + loftUnder * 0.7)).toFixed(1));
      }
    }

    const verdict: FitVerdict =
      primaryEase == null ? 'Unknown' : classifyEaseVerdict(primaryEase, layer.slot);

    if (verdict === 'Too Tight') {
      notes.push(`Tight ${layer.slot}: ease ${primaryEase} cm`);
      if (loftUnder > 0.5) {
        crossLayerWarnings.push(
          `${g?.name ?? layer.garment_id} (${layer.size}) becomes Too Tight over +${loftUnder.toFixed(1)} cm inner-layer bulk (net ease ${primaryEase} cm).`,
        );
      }
    } else if (verdict === 'Oversized') {
      notes.push(`Oversized drape (+${primaryEase} cm ease)`);
    }

    layerDeltas.push({
      garment_id: layer.garment_id,
      name: g?.name ?? layer.garment_id,
      slot: layer.slot,
      z_index: layer.z_index,
      size: layer.size,
      verdict,
      primary_ease_cm: primaryEase,
      inner_loft_added_cm: Number(loftUnder.toFixed(1)),
      dimension_deltas_cm: deltas,
      notes,
    });

    if (isTorso) {
      const defaultLoftMm =
        layer.slot === 'base_layer' ? 0.5 : g?.category === 'hoodie' ? 7.5 : 1.5;
      const loftMm = specs?.loftMm ?? defaultLoftMm;
      // Approximate radial loft contribution to circumference: ~2*pi*loft_cm * compress_factor
      cumulativeTorsoLoftCm += Number(((loftMm / 10) * 6.0).toFixed(2));
    }
  }

  let overall: FitVerdict = 'Tailored';
  if (layerDeltas.some((l) => l.verdict === 'Too Tight')) {
    overall = 'Too Tight';
  } else if (layerDeltas.some((l) => l.verdict === 'Oversized')) {
    overall = 'Oversized';
  } else if (layerDeltas.every((l) => l.verdict === 'Unknown')) {
    overall = 'Unknown';
  }

  return {
    outfit_id: outfitSpec.outfit_id,
    overall_verdict: overall,
    layers: layerDeltas,
    cross_layer_warnings: crossLayerWarnings,
  };
}

function getDefaultEngineUrl(): string {
  // Hardcoded live engine (Fly, 2026-11-30 deploy) so the Lab works
  // without env vars. EXPO_PUBLIC_APPROACH2_ENGINE_URL still overrides.
  const HARDCODED = 'https://ai-wardrobe-approach2-engine.fly.dev';
  const fromEnv =
    typeof process !== 'undefined' && process.env
      ? process.env.EXPO_PUBLIC_APPROACH2_ENGINE_URL
      : undefined;
  return (fromEnv || HARDCODED).trim().replace(/\/+$/, '');
}

async function pollJobUntilComplete(
  baseUrl: string,
  jobId: string,
  maxWaitMs = 1_800_000, // 30 min - first-run track1 weight pull needs it
): Promise<Record<string, unknown>> {
  const deadline = Date.now() + maxWaitMs;
  while (Date.now() < deadline) {
    const res = await fetch(`${baseUrl}/v2/jobs/${encodeURIComponent(jobId)}`);
    if (!res.ok) {
      throw new Error(`GET /v2/jobs/${jobId} failed (${res.status})`);
    }
    const payload = (await res.json()) as Record<string, unknown>;
    const status = String(payload.status ?? '');
    if (status === 'complete' || status === 'failed') {
      return payload;
    }
    await new Promise((r) => setTimeout(r, 2000));
  }
  throw new Error(`Timed out waiting for job ${jobId}`);
}

export class Approach2EnginePipeline implements Approach2Pipeline {
  name: string;
  private engineBaseUrl: string;

  constructor(engineBaseUrl?: string) {
    this.engineBaseUrl = (engineBaseUrl ?? getDefaultEngineUrl()).replace(/\/+$/, '');
    this.name = this.engineBaseUrl ? 'approach2-engine-v2' : 'approach2-stub-v2';
  }

  setEngineBaseUrl(url: string): void {
    this.engineBaseUrl = url.trim().replace(/\/+$/, '');
    this.name = this.engineBaseUrl ? 'approach2-engine-v2' : 'approach2-stub-v2';
  }

  getEngineBaseUrl(): string {
    return this.engineBaseUrl;
  }

  validateCapture(bundle: CaptureBundle): { ok: boolean; issues: string[] } {
    const issues: string[] = [];
    if (!bundle.subjectId) issues.push('subjectId missing');
    if (!bundle.images.length) issues.push('no images captured');
    const seen = new Set(bundle.images.map((i) => i.slot));
    if (!seen.has('front')) issues.push('front view required');
    if (bundle.calibration.heightIn == null) issues.push('height calibration missing');
    return { ok: issues.length === 0, issues };
  }

  async measure(bundle: CaptureBundle): Promise<Approach2MeasureResult> {
    const heightIn = bundle.calibration.heightIn;
    const waistIn = bundle.calibration.waistIn;
    const chestIn = bundle.calibration.chestIn;
    const calibrated = waistIn != null || chestIn != null;

    if (!this.engineBaseUrl) {
      const measurementsIn: Record<string, number> = {};
      const measurementsCm: Record<string, number> = {};
      if (heightIn != null) {
        measurementsIn.height_in = heightIn;
        measurementsCm.height_cm = Number((heightIn * INCH_TO_CM).toFixed(1));
      }
      if (chestIn != null) {
        measurementsIn.chest_in = chestIn;
        measurementsCm.chest_cm = Number((chestIn * INCH_TO_CM).toFixed(1));
      } else {
        measurementsCm.chest_cm = 98.0;
        measurementsIn.chest_in = Number((98.0 / INCH_TO_CM).toFixed(1));
      }
      if (waistIn != null) {
        measurementsIn.waist_in = waistIn;
        measurementsCm.waist_cm = Number((waistIn * INCH_TO_CM).toFixed(1));
      } else {
        measurementsCm.waist_cm = 82.0;
        measurementsIn.waist_in = Number((82.0 / INCH_TO_CM).toFixed(1));
      }
      measurementsCm.hip_cm = Number((measurementsCm.waist_cm + 16.0).toFixed(1));
      measurementsIn.hip_in = Number((measurementsCm.hip_cm / INCH_TO_CM).toFixed(1));

      return {
        subjectId: bundle.subjectId,
        measurementsCm,
        measurementsIn,
        pxPerCm: measurementsCm.height_cm ? Number((860 / measurementsCm.height_cm).toFixed(2)) : 4.8,
        mode: calibrated ? 'M-Calibrated' : 'M-Blind',
        qaFlags: ['offline_stub: set EXPO_PUBLIC_APPROACH2_ENGINE_URL for live Colab perception'],
        method: 'offline-tape-preview',
        raw: { stub: true },
      };
    }

    const res = await fetch(`${this.engineBaseUrl}/v2/measure`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        subject_id: bundle.subjectId,
        images: bundle.images.map((i) => ({
          slot: i.slot,
          url: i.remoteUrl ?? i.localUri,
        })),
        calibration: {
          height_in: heightIn,
          waist_in: waistIn,
          chest_in: chestIn,
        },
      }),
    });
    if (!res.ok) {
      throw new Error(`POST /v2/measure failed (${res.status})`);
    }
    const data = (await res.json()) as Record<string, unknown>;
    return {
      subjectId: String(data.subject_id ?? bundle.subjectId),
      measurementsCm: (data.measurements_cm as Record<string, number>) ?? {},
      measurementsIn: (data.measurements_in as Record<string, number>) ?? {},
      pxPerCm: typeof data.px_per_cm === 'number' ? data.px_per_cm : null,
      mode: data.mode === 'M-Calibrated' ? 'M-Calibrated' : 'M-Blind',
      qaFlags: Array.isArray(data.qa_flags) ? data.qa_flags.map(String) : [],
      method: String(data.method ?? 'engine-v2-photogrammetry'),
      raw: data,
    };
  }

  async buildAvatar(bundle: CaptureBundle): Promise<Approach2AvatarResult> {
    const frontImg = bundle.images.find((i) => i.slot === 'front');

    if (!this.engineBaseUrl) {
      const m = await this.measure(bundle);
      return {
        avatarId: `av_${bundle.subjectId || 'local'}_mode3a`,
        previewUri: frontImg?.localUri ?? null,
        measurements: m.measurementsCm,
        pxPerCm: m.pxPerCm,
        method: frontImg ? 'mode3a-offline-front-preview' : 'stub-no-front-image',
        raw: {
          stub: true,
          note: 'Engine URL unset; showing local front capture preview for Lab verification.',
        },
      };
    }

    const res = await fetch(`${this.engineBaseUrl}/v2/avatar`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        subject_id: bundle.subjectId,
        front_image_url: frontImg?.remoteUrl ?? frontImg?.localUri ?? null,
        mode: 'mode3a',
      }),
    });
    if (!res.ok) {
      throw new Error(`POST /v2/avatar failed (${res.status})`);
    }
    const data = (await res.json()) as Record<string, unknown>;
    return {
      avatarId: typeof data.avatar_id === 'string' ? data.avatar_id : undefined,
      previewUri:
        typeof data.preview_uri === 'string'
          ? data.preview_uri
          : frontImg?.localUri ?? null,
      measurements: (data.measurements_cm as Record<string, number>) ?? {},
      pxPerCm: typeof data.px_per_cm === 'number' ? data.px_per_cm : null,
      method: String(data.method ?? 'mode3a-real-matte'),
      raw: data,
    };
  }

  async renderOutfit(
    avatar: Approach2AvatarResult,
    outfitSpec: OutfitSpec,
    engineOverride: EngineTrack = 'track1_qwen',
  ): Promise<Approach2TryOnResult> {
    const started = Date.now();
    const garmentSlots = outfitSpec.layers.map((l) => `${l.slot}:${l.garment_id}`);

    // J directive 2026-12-03 (updated after jeans-mosaic retest): ALL outfit
    // renders route through the FASHN v1.5 api model (track2_vton — FASHN-only,
    // never escalates to Track-1 Qwen). Qwen NF4 produces the "capsulated
    // mosaic" fabric corruption on multi-garment outfits (jobs 8bef053f,
    // 7e65714d); the Track-2 DAG renders multi-garment stacks sequentially
    // (one FASHN pass per garment, QA-gated), so Track-1 is now unreachable.
    const effectiveEngine: EngineTrack = 'track2_vton';

    if (!this.engineBaseUrl) {
      const fitReport = computeOfflineFitPreview(avatar.measurements, outfitSpec);
      const stubQa: InterPassQAMetrics = {
        ip1_arcface: null,
        ip1_keypoint_drift_pct: null,
        ip2_psnr_db: null,
        ip2_l1: null,
        ip3_metric_boundary_pct: null,
        ip3_seam_halo_score: null,
        passed: false,
        warnings: [
          'Offline stub mode — connect Engine Server + Colab L4 worker for live synthesis.',
        ],
        pass_count: outfitSpec.layers.length,
      };
      return {
        renderUri: null,
        garmentSlots,
        outfitId: outfitSpec.outfit_id,
        cacheKey: outfitSpec.cache_key,
        engineUsed: effectiveEngine,
        cacheHit: false,
        fitReport,
        interPassQa: stubQa,
        latencyMs: Date.now() - started,
        fidelityNotes: `Offline stub (${effectiveEngine}) — Fit Card computed; GPU render requires Engine Server + Colab L4`,
        raw: { stub: true, outfitSpec, engineOverride: effectiveEngine },
      };
    }

    // 1) Persist OutfitSpec & receive synchronous Stacked Fit Engine report (<80ms)
    const createRes = await fetch(`${this.engineBaseUrl}/v2/outfits`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        outfit_id: outfitSpec.outfit_id,
        avatar_id: outfitSpec.avatar_id || avatar.avatarId || 'av_default',
        styling: {
          tuck_mode: outfitSpec.styling.tuckMode,
          outerwear_closure: outfitSpec.styling.outerwearClosure,
          sleeve_style: outfitSpec.styling.sleeveStyle,
        },
        layers: outfitSpec.layers.map((l) => {
          const rawPhotoType = l.garment_photo_type ?? l.garment?.source;
          const garmentPhotoType: 'flat-lay' | 'model' =
            rawPhotoType === 'model' ? 'model' : 'flat-lay';
          const garmentSourceImageUri =
            l.garment_source_image_uri ?? l.garment?.originalImageUri ?? l.garment?.imageUri;
          return {
            garment_id: l.garment_id,
            slot: l.slot,
            z_index: l.z_index,
            size: l.size,
            garment_photo_type: garmentPhotoType,
            ...(garmentSourceImageUri ? { garment_source_image_uri: garmentSourceImageUri } : {}),
            garment: l.garment,
          };
        }),
        ...(outfitSpec.accessories && outfitSpec.accessories.length > 0
          ? {
              accessories: outfitSpec.accessories.map((a) => ({
                garment_id: a.garment_id,
                slot: 'accessories' as const,
                z_index: a.z_index ?? 40,
                size: a.size || 'OS',
                ...(a.garment?.imageUri ? { image_uri: a.garment.imageUri } : {}),
                ...(a.garment?.category ? { category: a.garment.category } : {}),
                garment: a.garment,
              })),
            }
          : {}),
        body_measurements_cm: avatar.measurements,
      }),
    });
    if (!createRes.ok) {
      throw new Error(`POST /v2/outfits failed (${createRes.status})`);
    }
    const created = (await createRes.json()) as Record<string, unknown>;
    const persistedOutfitId = String(created.outfit_id ?? outfitSpec.outfit_id);
    const cacheKey = String(created.cache_key ?? outfitSpec.cache_key);
    const fitReport = created.fit_report as StackedFitReport | undefined;

    // 2) Request render (cache hit or enqueue Colab L4 job)
    const renderRes = await fetch(
      `${this.engineBaseUrl}/v2/outfits/${encodeURIComponent(persistedOutfitId)}/render`,
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ engine: effectiveEngine }),
      },
    );
    if (!renderRes.ok) {
      throw new Error(`POST /v2/outfits/${persistedOutfitId}/render failed (${renderRes.status})`);
    }
    const renderPayload = (await renderRes.json()) as Record<string, unknown>;

    if (renderPayload.cache_hit && typeof renderPayload.render_uri === 'string') {
      return {
        renderUri: renderPayload.render_uri,
        garmentSlots,
        outfitId: persistedOutfitId,
        cacheKey,
        engineUsed: String(renderPayload.engine ?? effectiveEngine),
        cacheHit: true,
        fitReport,
        interPassQa: renderPayload.inter_pass_qa as InterPassQAMetrics | undefined,
        latencyMs: Date.now() - started,
        fidelityNotes: `Cache hit (${effectiveEngine})`,
        raw: renderPayload,
      };
    }

    const jobId = String(renderPayload.job_id ?? '');
    if (!jobId) {
      return {
        renderUri: null,
        garmentSlots,
        outfitId: persistedOutfitId,
        cacheKey,
        engineUsed: effectiveEngine,
        cacheHit: false,
        fitReport,
        latencyMs: Date.now() - started,
        fidelityNotes: 'No job_id returned by Engine Server',
        raw: renderPayload,
      };
    }

    const jobResult = await pollJobUntilComplete(this.engineBaseUrl, jobId);
    const renderUri =
      typeof jobResult.render_uri === 'string' ? jobResult.render_uri : null;
    const interPassQa = jobResult.inter_pass_qa as InterPassQAMetrics | undefined;

    return {
      renderUri,
      garmentSlots,
      outfitId: persistedOutfitId,
      cacheKey,
      engineUsed: String(jobResult.engine ?? effectiveEngine),
      cacheHit: false,
      fitReport,
      interPassQa,
      latencyMs: Date.now() - started,
      fidelityNotes:
        jobResult.status === 'complete'
          ? `Rendered via ${effectiveEngine}`
          : String(jobResult.error ?? 'Render job failed'),
      raw: jobResult,
    };
  }

  /**
   * Backward-compatible wrapper around renderOutfit().
   * Converts legacy `{ id, imageUri }[]` or `GarmentItemInput[]` into a default OutfitSpec.
   */
  async tryOn(
    avatar: Approach2AvatarResult,
    garments: Array<{ id: string; imageUri: string } | GarmentItemInput>,
  ): Promise<Approach2TryOnResult> {
    const normalized: GarmentItemInput[] = garments.map((g, index) => {
      if (isGarmentItemInput(g)) return g;
      const fallbackSlot: GarmentSlot = index === 0 ? 'inner_top' : 'outerwear';
      return {
        id: g.id,
        imageUri: g.imageUri,
        slot: fallbackSlot,
        sizeLabel: 'M',
      };
    });

    const outfitSpec = buildOutfitSpec({
      outfitId: `out_compat_${Date.now()}`,
      avatarId: avatar.avatarId ?? 'av_compat',
      garments: normalized,
      styling: {
        tuckMode: 'untucked',
        outerwearClosure: 'open',
        sleeveStyle: 'full',
      },
    });
    // Ensure z-index defaults are valid even if empty
    outfitSpec.layers.forEach((l) => {
      if (!l.z_index) l.z_index = DEFAULT_SLOT_Z_INDEX[l.slot];
    });
    return this.renderOutfit(avatar, outfitSpec, 'track1_qwen');
  }

  async fetchAvatarLayers(avatarId: string, signal?: AbortSignal): Promise<AvatarLayerAsset[]> {
    const cleanId = avatarId.trim();
    if (!cleanId || !this.engineBaseUrl) {
      return [];
    }
    const res = await fetch(
      `${this.engineBaseUrl}/v2/avatar/${encodeURIComponent(cleanId)}/layers`,
      { signal },
    );
    if (!res.ok) {
      throw new Error(`GET /v2/avatar/${cleanId}/layers failed (${res.status})`);
    }
    const data = (await res.json()) as unknown;
    return parseAvatarLayersPayload(data);
  }
}

const VALID_SLOTS = new Set<GarmentSlot>([
  'shoes',
  'bottom',
  'legwear',
  'base_layer',
  'inner_top',
  'mid_layer',
  'outerwear',
  'one_piece',
  'accessories',
  'watch',
]);

export function parseAvatarLayersPayload(data: unknown): AvatarLayerAsset[] {
  const rawList: unknown[] = Array.isArray(data)
    ? data
    : data && typeof data === 'object' && Array.isArray((data as { layers?: unknown }).layers)
      ? ((data as { layers: unknown[] }).layers)
      : [];

  const parsed: AvatarLayerAsset[] = [];
  for (const item of rawList) {
    if (!item || typeof item !== 'object') continue;
    const row = item as Record<string, unknown>;
    const garmentId = String(row.garment_id ?? row.garmentId ?? '').trim();
    const uri = String(row.uri ?? row.render_uri ?? '').trim();
    const rawSlot = String(row.slot ?? '').trim() as GarmentSlot;
    if (!garmentId || !uri) continue;
    const slot: GarmentSlot = VALID_SLOTS.has(rawSlot) ? rawSlot : 'inner_top';
    const rawZ = row.z_index ?? row.zIndex;
    const zIndex =
      typeof rawZ === 'number' && Number.isFinite(rawZ)
        ? rawZ
        : DEFAULT_SLOT_Z_INDEX[slot] ?? 20;
    const rawVariant = String(row.variant ?? '').trim().toLowerCase();
    const variant = rawVariant === 'context' ? 'context' : 'plain';
    const rawRenderedOver = row.rendered_over ?? row.renderedOver;
    const renderedOver = Array.isArray(rawRenderedOver)
      ? Array.from(
          new Set(
            rawRenderedOver
              .map((id) => String(id ?? '').trim())
              .filter(Boolean),
          ),
        ).sort()
      : [];
    const rawPoseId = String(row.pose_id ?? row.poseId ?? '').trim();
    const rawWrist = String(row.wrist ?? '').trim().toLowerCase();
    const wrist = rawWrist === 'left' || rawWrist === 'right' ? rawWrist : undefined;
    const rawWatchId = String(row.watch_id ?? row.watchId ?? '').trim();
    parsed.push({
      garmentId,
      slot,
      zIndex,
      uri,
      ...(rawPoseId ? { poseId: rawPoseId } : {}),
      ...(wrist ? { wrist } : {}),
      ...(rawWatchId ? { watchId: rawWatchId } : {}),
      variant,
      renderedOver: variant === 'context' ? renderedOver : [],
      cacheKey:
        typeof row.cache_key === 'string'
          ? row.cache_key
          : typeof row.cacheKey === 'string'
            ? row.cacheKey
            : undefined,
      avatarHash:
        typeof row.avatar_hash === 'string'
          ? row.avatar_hash
          : typeof row.avatarHash === 'string'
            ? row.avatarHash
            : undefined,
      sourceComboKey:
        typeof row.source_combo_key === 'string'
          ? row.source_combo_key
          : typeof row.sourceComboKey === 'string'
            ? row.sourceComboKey
            : null,
      createdAt:
        typeof row.created_at === 'string'
          ? row.created_at
          : typeof row.createdAt === 'string'
            ? row.createdAt
            : null,
    });
  }
  parsed.sort((a, b) => {
    if (a.zIndex !== b.zIndex) return a.zIndex - b.zIndex;
    const gidCmp = a.garmentId.localeCompare(b.garmentId);
    if (gidCmp !== 0) return gidCmp;
    const vA = a.variant === 'context' ? 1 : 0;
    const vB = b.variant === 'context' ? 1 : 0;
    if (vA !== vB) return vA - vB;
    const overA = a.renderedOver ?? [];
    const overB = b.renderedOver ?? [];
    if (overA.length !== overB.length) return overA.length - overB.length;
    return overA.join(',').localeCompare(overB.join(','));
  });
  return parsed;
}

class DefaultStageTracker {
  stages: Approach2StageState[] = [
    { id: 'capture', status: 'idle' },
    { id: 'measure', status: 'idle' },
    { id: 'avatar', status: 'idle' },
    { id: 'tryon', status: 'idle' },
  ];
}

export function createApproach2Pipeline(engineBaseUrl?: string): Approach2EnginePipeline {
  return new Approach2EnginePipeline(engineBaseUrl);
}

export const approach2Pipeline: Approach2EnginePipeline = new Approach2EnginePipeline();
export const initialStageState = (): Approach2StageState[] =>
  new DefaultStageTracker().stages;
