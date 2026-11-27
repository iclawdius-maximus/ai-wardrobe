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

export interface MeasurementErrorRow {
  metric: string;
  predicted_cm: number;
  tape_cm: number;
  signed_error_cm: number;
  abs_error_cm: number;
}

export interface MeasurementsSummary {
  subject_id?: string;
  gate?: string;
  untuned?: Record<string, number>;
  tuned?: Record<string, number> | null;
  targets?: TapeMeasurements | null;
  mae_before_cm?: number | null;
  mae_after_cm?: number | null;
  passes_m1b_gate?: boolean | null;
  rows?: MeasurementErrorRow[];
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
  overlays?: OverlayArtifact[];
  measurements_json?: string | null;
  accuracy_report_json?: string | null;
  determinism_json?: string | null;
  measurements_summary?: MeasurementsSummary | null;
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
