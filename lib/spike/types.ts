export type SpikeGateId =
  | 'M0a'
  | 'M0b'
  | 'M0c'
  | 'M1a'
  | 'M1b'
  | 'M2a'
  | 'M2b'
  | 'M3a'
  | 'M3b'
  | 'M4a'
  | 'M4b'
  | 'M5';

export type SpikeJobStatus = 'pending' | 'running' | 'complete' | 'failed';

export type SpikeGateStatus = 'pending' | 'ready_for_review' | 'confirmed' | 'failed';

export interface TapeMeasurements {
  chest_cm?: number;
  waist_cm?: number;
  hips_cm?: number;
  height_cm?: number;
}

export interface OverlayArtifact {
  label: string;
  url: string;
}

export type HardGateVerdict = 'PASS' | 'FAIL';

export type GoNoGoState = 'GO' | 'NO-GO';

export interface MeasurementErrorRow {
  metric: string;
  predicted_cm: number;
  tape_cm: number;
  signed_error_cm: number;
  abs_error_cm: number;
}

/**
 * WORKER WIRE measurement row (cm) — ISO 8559-1 Colab pipeline format.
 * Never displayed directly; converted at ingest (buildDisplayBeforeAfterRows).
 */
export interface WireMeasurementRow {
  metric: string;
  label?: string;
  tape_cm: number;
  before_cm: number;
  before_error_cm: number;
  before_abs_error_cm: number;
  after_cm: number;
  after_error_cm: number;
  after_abs_error_cm: number;
  improvement_cm: number;
}

/**
 * App-internal measurement row — INCHES-NATIVE (J directive 2026-11-29).
 * Worker wire rows are cm; converted once at ingest in buildDisplayBeforeAfterRows.
 */
export interface BeforeAfterMeasurementRow {
  metric: string;
  label?: string;
  tape_in: number;
  before_in: number;
  before_error_in: number;
  before_abs_error_in: number;
  after_in: number;
  after_error_in: number;
  after_abs_error_in: number;
  improvement_in: number;
}

export interface MultiSeedRunResult {
  seed: number;
  mae_cm: number;
  passes_hard_gate_lt_2cm: boolean;
  verdict: HardGateVerdict;
  measurements_after?: Record<string, number>;
  tuning_backend?: string;
}

export interface MultiSeedSummary {
  seeds: number[];
  num_seeds: number;
  best_seed: number;
  best_mae_cm: number;
  mean_mae_cm: number;
  std_mae_cm: number;
  max_mae_cm: number;
  all_seeds_passed: boolean;
  per_seed?: MultiSeedRunResult[];
}

export interface MeasurementsSummary {
  subject_id?: string;
  gate?: string;
  untuned?: Record<string, number>;
  tuned?: Record<string, number> | null;
  targets?: TapeMeasurements | null;
  mae_before_cm?: number | null;
  mae_after_cm?: number | null;
  mae_reduction_cm?: number | null;
  hard_gate_threshold_cm?: number | null;
  passes_m1b_gate?: boolean | null;
  verdict?: HardGateVerdict | null;
  go_no_go?: GoNoGoState | null;
  rows?: MeasurementErrorRow[];
  before_rows?: MeasurementErrorRow[];
  before_after_table?: WireMeasurementRow[];
  multi_seed?: MultiSeedSummary | null;
  tuning_backend?: string | null;
  tuned_npz_generated?: boolean;
  synthetic?: boolean;
}

export interface DeterminismSummary {
  render_1_pixel_sha256?: string;
  render_2_pixel_sha256?: string;
  pixel_hashes_identical?: boolean;
  file_hashes_identical?: boolean;
  max_pixel_diff?: number;
  nonzero_diff_pixels?: number;
  diff_frame_solid_black?: boolean;
  passed_hard_gate?: boolean;
}

export interface TimingsSummary {
  total_elapsed_sec?: number;
  total_estimated_cost_usd?: number;
  stages?: Array<{
    stage?: string;
    elapsed_sec?: number;
    estimated_cost_usd?: number;
  }>;
}

export interface SpikeArtifactUrls {
  primary_glb?: string | null;
  mhr_glb?: string | null;
  anny_glb?: string | null;
  tuned_glb?: string | null;
  drape_glb?: string | null;
  dressed_glb?: string | null;
  thumbnail_url?: string | null;
  tuning_overlay_png?: string | null;
  mae_table_png?: string | null;
  overlays?: OverlayArtifact[];
  measurements_json?: string | null;
  accuracy_report_json?: string | null;
  tuned_params_json?: string | null;
  determinism_json?: string | null;
  measurements_summary?: MeasurementsSummary | null;
  hard_gate_verdict?: HardGateVerdict | null;
  go_no_go?: GoNoGoState | null;
  determinism?: DeterminismSummary | null;
  timings?: TimingsSummary | null;
}

export interface SpikeJobRow {
  id: string;
  subject_id: string;
  gate: SpikeGateId;
  status: SpikeJobStatus;
  photo_url: string | null;
  measurements: TapeMeasurements | null;
  artifact_urls: SpikeArtifactUrls | null;
  progress_message: string | null;
  error: string | null;
  created_at: string;
  updated_at: string;
}

export interface SpikeGateRow {
  gate: SpikeGateId;
  status: SpikeGateStatus;
  latest_job_id: string | null;
  artifact_urls: SpikeArtifactUrls | null;
  metrics: Record<string, unknown> | null;
  summary: string | null;
  confirmed_by: string | null;
  confirmed_at: string | null;
  notes: string | null;
  updated_at: string;
}
