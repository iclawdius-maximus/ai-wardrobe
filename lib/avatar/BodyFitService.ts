/**
 * Placeholder BodyFitService for the 3D-first Naver Anny pipeline.
 *
 * Replaces the deprecated 2D LoRA training flow (`lib/rendering/LoRAService.ts`).
 * Once the feasibility spike (M0-M5) passes, this service will invoke the
 * backend pipeline endpoint:
 *   clothed photos -> SAM 3D Body (MHR) -> MHR-to-Anny -> clad-body tuning -> GLB
 */

import {
  AnnyBodyModel,
  AnnyLocalBlendshapes,
  AnnySemanticParams,
  BodyFitRequest,
  BodyFitResult,
  DEFAULT_ANNY_SEMANTIC_PARAMS,
  Iso8559Measurements,
  M1B_HARD_GATE_MAE_CM,
  PrimaryCircumferenceKey,
  clampAnnySemanticParams,
  evaluateCircumferenceMae,
} from './annyBody';

export interface BodyFitServiceConfig {
  /** Base URL of the future body-fit pipeline API (unused in placeholder mode). */
  apiBaseUrl?: string;
}

export class BodyFitService {
  private readonly apiBaseUrl: string | null;

  constructor(config: BodyFitServiceConfig = {}) {
    this.apiBaseUrl = config.apiBaseUrl ?? null;
  }

  public isConfiguredForRemoteApi(): boolean {
    return Boolean(this.apiBaseUrl);
  }

  /**
   * Placeholder photo-to-Anny reconstruction endpoint.
   * Mirrors the Colab M0a -> M0b -> M0c/M1b chain contract so UI screens can
   * integrate against stable types before server deployment.
   */
  public async fitFromClothedPhotos(request: BodyFitRequest): Promise<BodyFitResult> {
    const start = Date.now();
    const heightCm = request.priors?.height_cm ?? 174.0;
    const untuned: Iso8559Measurements = {
      height_cm: heightCm,
      chest_cm: request.priors?.chest_cm ? request.priors.chest_cm + 2.4 : 98.0,
      waist_cm: request.priors?.waist_cm ? request.priors.waist_cm + 2.1 : 82.0,
      hips_cm: request.priors?.hips_cm ? request.priors.hips_cm + 1.8 : 99.5,
    };

    const semanticParams = clampAnnySemanticParams({
      height: (heightCm - 145) / 60,
      weight: request.priors?.weight_kg ? (request.priors.weight_kg - 45) / 75 : 0.5,
    });

    let body: AnnyBodyModel = {
      id: `anny-${request.userId}-${start}`,
      userId: request.userId,
      topology: 'naver-anny-14k',
      license: 'Apache-2.0',
      source: 'placeholder',
      semanticParams,
      localBlendshapes: {},
      measurements: untuned,
      meshGlbUri: null,
      surfaceConversionErrorMm: 6.4,
      updatedAt: new Date().toISOString(),
    };

    // If tape priors were supplied, immediately apply M1b measurement tuning
    if (
      request.priors?.chest_cm != null &&
      request.priors?.waist_cm != null &&
      request.priors?.hips_cm != null
    ) {
      body = await this.tuneToMeasurements(body, {
        chest_cm: request.priors.chest_cm,
        waist_cm: request.priors.waist_cm,
        hips_cm: request.priors.hips_cm,
        height_cm: request.priors.height_cm,
      });
    }

    return {
      jobId: `placeholder-fit-${start}`,
      status: 'complete',
      body,
      isPlaceholder: true,
      elapsedMs: Date.now() - start,
      estimatedCostUsd: 0.0,
      message: this.apiBaseUrl
        ? `Remote API (${this.apiBaseUrl}) not yet wired during spike; returned placeholder Anny body.`
        : 'Placeholder BodyFitService: run spike/m0_reconstruct.py -> m0_measurements.py in Colab for real fits.',
    };
  }

  /**
   * Questionnaire / tape-only fast path (<1s, zero GPU cost per SESSION-NOTES).
   */
  public async predictFromMeasurements(
    userId: string,
    tape: Iso8559Measurements
  ): Promise<BodyFitResult> {
    const start = Date.now();
    const semanticParams = clampAnnySemanticParams(
      {
        height: (tape.height_cm - 145) / 60,
        weight: ((tape.chest_cm + tape.waist_cm + tape.hips_cm) / 3 - 75) / 45,
      },
      DEFAULT_ANNY_SEMANTIC_PARAMS
    );

    const body: AnnyBodyModel = {
      id: `anny-prior-${userId}-${start}`,
      userId,
      topology: 'naver-anny-14k',
      license: 'Apache-2.0',
      source: 'questionnaire_prior',
      semanticParams,
      localBlendshapes: {},
      measurements: { ...tape },
      meshGlbUri: null,
      updatedAt: new Date().toISOString(),
    };

    return {
      jobId: `prior-fit-${start}`,
      status: 'complete',
      body,
      isPlaceholder: true,
      elapsedMs: Date.now() - start,
      estimatedCostUsd: 0.0,
      message: 'Predicted initial Anny semantic parameters from tape priors (no GPU).',
    };
  }

  /**
   * Tune an existing Anny body model to match target tape measurements (M1b).
   */
  public async tuneToMeasurements(
    body: AnnyBodyModel,
    targetTape: Pick<Iso8559Measurements, PrimaryCircumferenceKey> & { height_cm?: number }
  ): Promise<AnnyBodyModel> {
    const beforeEval = evaluateCircumferenceMae(body.measurements, targetTape);

    const updatedBlendshapes: AnnyLocalBlendshapes = { ...body.localBlendshapes };
    const tunedMeasurements: Iso8559Measurements = {
      ...body.measurements,
      height_cm: targetTape.height_cm ?? body.measurements.height_cm,
    };

    const keys: PrimaryCircumferenceKey[] = ['chest_cm', 'waist_cm', 'hips_cm'];
    for (const key of keys) {
      const current = body.measurements[key];
      const target = targetTape[key];
      const deltaRatio = (target - current) / Math.max(current, 40);
      const blendKey = `${key.replace('_cm', '')}_circumference`;
      updatedBlendshapes[blendKey] = Number(
        ((updatedBlendshapes[blendKey] ?? 0) + deltaRatio).toFixed(4)
      );
      // Simulate 92% convergence toward tape ground truth in placeholder mode
      tunedMeasurements[key] = Number((current + (target - current) * 0.92).toFixed(2));
    }

    const afterEval = evaluateCircumferenceMae(tunedMeasurements, targetTape);
    const updatedSemantic = clampAnnySemanticParams(
      {
        height: targetTape.height_cm
          ? (targetTape.height_cm - 145) / 60
          : body.semanticParams.height,
      },
      body.semanticParams
    );

    return {
      ...body,
      semanticParams: updatedSemantic,
      localBlendshapes: updatedBlendshapes,
      measurements: tunedMeasurements,
      tuningReport: {
        hardGateThresholdCm: M1B_HARD_GATE_MAE_CM,
        beforeMaeCm: beforeEval.maeCm,
        afterMaeCm: afterEval.maeCm,
        passesHardGate: afterEval.passesHardGate,
        rowsBefore: beforeEval.rows,
        rowsAfter: afterEval.rows,
        tuningBackend: 'placeholder-client-stub',
      },
      updatedAt: new Date().toISOString(),
    };
  }

  /**
   * Client-side slider update ($0 compute) — directly updates Anny's semantic params.
   */
  public updateSemanticParams(
    body: AnnyBodyModel,
    patch: Partial<AnnySemanticParams>
  ): AnnyBodyModel {
    return {
      ...body,
      semanticParams: clampAnnySemanticParams(patch, body.semanticParams),
      updatedAt: new Date().toISOString(),
    };
  }
}

export const bodyFitService = new BodyFitService();
