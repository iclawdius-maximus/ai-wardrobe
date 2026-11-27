/**
 * Naver Anny (Apache 2.0) body model types and ISO 8559-1 measurement contracts.
 *
 * Grounded in MVP-PLAN.md & SESSION-NOTES-2026-11-27.md:
 * - Topology: Naver Anny (14K vertices, 163 bones, differentiable)
 * - 11 semantic phenotype shape parameters in [0, 1] (maps directly to slider UX)
 * - 256 sparse local blendshapes for regional measurement tuning
 * - ISO 8559-1 circumferences extracted via `clad-body` (hard gate M1b: MAE < 2.0cm)
 */

export const ANNY_SEMANTIC_PARAM_KEYS = [
  'gender',
  'age',
  'muscle',
  'weight',
  'height',
  'proportions',
  'cupsize',
  'firmness',
  'african',
  'asian',
  'caucasian',
] as const;

export type AnnySemanticParamKey = (typeof ANNY_SEMANTIC_PARAM_KEYS)[number];

/**
 * Naver Anny's 11 semantic shape parameters. Each value is normalized to [0, 1].
 */
export interface AnnySemanticParams {
  gender: number;
  age: number;
  muscle: number;
  weight: number;
  height: number;
  proportions: number;
  cupsize: number;
  firmness: number;
  african: number;
  asian: number;
  caucasian: number;
}

export const DEFAULT_ANNY_SEMANTIC_PARAMS: AnnySemanticParams = {
  gender: 0.5,
  age: 0.5,
  muscle: 0.5,
  weight: 0.5,
  height: 0.5,
  proportions: 0.5,
  cupsize: 0.3,
  firmness: 0.5,
  african: 0.33,
  asian: 0.33,
  caucasian: 0.34,
};

/**
 * Sparse map of Anny local blendshape overrides (subset of 256 named regions,
 * typically in [-1, 1], e.g. `waist_circumference`, `chest_circumference`).
 */
export type AnnyLocalBlendshapes = Record<string, number>;

/**
 * ISO 8559-1 body measurements in centimeters (as extracted by `clad-body`).
 */
export interface Iso8559Measurements {
  height_cm: number;
  chest_cm: number;
  waist_cm: number;
  hips_cm: number;
  neck_cm?: number;
  shoulder_width_cm?: number;
  inseam_cm?: number;
  thigh_cm?: number;
  upper_arm_cm?: number;
}

export type PrimaryCircumferenceKey = 'chest_cm' | 'waist_cm' | 'hips_cm';

export interface MeasurementErrorRow {
  metric: PrimaryCircumferenceKey;
  predicted_cm: number;
  tape_cm: number;
  signed_error_cm: number;
  abs_error_cm: number;
}

/**
 * M1b measurement-tuning accuracy report (Hard Go/No-Go threshold: MAE < 2.0cm).
 */
export interface MeasurementTuningReport {
  hardGateThresholdCm: number;
  beforeMaeCm: number;
  afterMaeCm: number;
  passesHardGate: boolean;
  rowsBefore: MeasurementErrorRow[];
  rowsAfter: MeasurementErrorRow[];
  tuningBackend: string;
}

export type BodyFitSource = 'photo_sam3d_mhr' | 'questionnaire_prior' | 'placeholder';

export interface AnnyBodyModel {
  id: string;
  userId: string;
  topology: 'naver-anny-14k';
  license: 'Apache-2.0';
  source: BodyFitSource;
  semanticParams: AnnySemanticParams;
  localBlendshapes: AnnyLocalBlendshapes;
  measurements: Iso8559Measurements;
  /** Optional GLB URL or local file URI exported by the spike/server pipeline. */
  meshGlbUri?: string | null;
  surfaceConversionErrorMm?: number;
  tuningReport?: MeasurementTuningReport;
  updatedAt: string;
}

export interface GuidedCapturePhoto {
  uri: string;
  angle: 'front' | 'side' | 'three_quarter';
}

export interface BodyFitRequest {
  userId: string;
  photos: GuidedCapturePhoto[];
  /** Self-reported priors (dramatically improve fit per SESSION-NOTES-2026-11-27). */
  priors?: Partial<Iso8559Measurements> & { weight_kg?: number };
}

export type BodyFitJobStatus = 'queued' | 'processing' | 'complete' | 'failed';

export interface BodyFitResult {
  jobId: string;
  status: BodyFitJobStatus;
  body: AnnyBodyModel;
  /** True while BodyFitService runs against placeholder logic rather than the live pipeline API. */
  isPlaceholder: boolean;
  elapsedMs: number;
  estimatedCostUsd: number;
  message: string;
}

export const M1B_HARD_GATE_MAE_CM = 2.0;

export function clampUnit(value: number): number {
  if (Number.isNaN(value)) return 0.5;
  return Math.max(0, Math.min(1, value));
}

export function clampAnnySemanticParams(
  params: Partial<AnnySemanticParams>,
  base: AnnySemanticParams = DEFAULT_ANNY_SEMANTIC_PARAMS
): AnnySemanticParams {
  return {
    gender: clampUnit(params.gender ?? base.gender),
    age: clampUnit(params.age ?? base.age),
    muscle: clampUnit(params.muscle ?? base.muscle),
    weight: clampUnit(params.weight ?? base.weight),
    height: clampUnit(params.height ?? base.height),
    proportions: clampUnit(params.proportions ?? base.proportions),
    cupsize: clampUnit(params.cupsize ?? base.cupsize),
    firmness: clampUnit(params.firmness ?? base.firmness),
    african: clampUnit(params.african ?? base.african),
    asian: clampUnit(params.asian ?? base.asian),
    caucasian: clampUnit(params.caucasian ?? base.caucasian),
  };
}

/**
 * Evaluate BWH (chest / waist / hips) MAE in cm against tape ground truth.
 */
export function evaluateCircumferenceMae(
  predicted: Pick<Iso8559Measurements, PrimaryCircumferenceKey>,
  tape: Pick<Iso8559Measurements, PrimaryCircumferenceKey>
): { rows: MeasurementErrorRow[]; maeCm: number; passesHardGate: boolean } {
  const keys: PrimaryCircumferenceKey[] = ['chest_cm', 'waist_cm', 'hips_cm'];
  const rows: MeasurementErrorRow[] = keys.map((metric) => {
    const predVal = Number(predicted[metric].toFixed(2));
    const tapeVal = Number(tape[metric].toFixed(2));
    const signed = Number((predVal - tapeVal).toFixed(2));
    const abs = Number(Math.abs(signed).toFixed(2));
    return {
      metric,
      predicted_cm: predVal,
      tape_cm: tapeVal,
      signed_error_cm: signed,
      abs_error_cm: abs,
    };
  });
  const maeCm = Number(
    (rows.reduce((sum, r) => sum + r.abs_error_cm, 0) / rows.length).toFixed(3)
  );
  return {
    rows,
    maeCm,
    passesHardGate: maeCm < M1B_HARD_GATE_MAE_CM,
  };
}
