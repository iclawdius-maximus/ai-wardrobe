import type {
  DrapeSummary,
  GoNoGoState,
  MeasurementsSummary,
  SpikeGateId,
  SpikeGateRow,
  SpikeJobRow,
  TapeMeasurements,
} from './types';

export const M1B_HARD_GATE_MAE_CM = 2.0;

// Units layer (J directive 2026-11-29): the app UI is INCHES-NATIVE — inputs,
// gate evaluation, and every display reference inches. The Colab worker wire
// format stays cm (ISO 8559-1 pipeline); conversion happens ONLY at the
// dispatch boundary (submit) and ingest boundary (worker results).
export const CM_PER_IN = 2.54;
/** M1b hard gate in inches (2.0 cm ≈ 0.79 in). */
export const M1B_HARD_GATE_MAE_IN = M1B_HARD_GATE_MAE_CM / CM_PER_IN;

export function cmToIn(cm: number): number {
  return cm / CM_PER_IN;
}

export function inToCm(inches: number): number {
  return inches * CM_PER_IN;
}

export const M1_TEST_SUBJECTS = ['subject_01', 'subject_02', 'subject_03'] as const;

export const DEFAULT_SUBJECT_PRESETS = [
  'public_test',
  ...M1_TEST_SUBJECTS,
] as const;
export const M2_REQUIRED_POSE_COUNT = 4;

export interface M2DrapeCompletionState {
  isM2: boolean;
  completedPoses: number;
  totalPoses: number;
  allPosesComplete: boolean;
  canConfirmPass: boolean;
  drape: DrapeSummary | null;
  reason: string | null;
}

export function isM2Gate(gate: SpikeGateId): boolean {
  return gate === 'M2a' || gate === 'M2b';
}

/**
 * Evaluate whether an M2a/M2b garment drape gate is eligible for Confirm PASS.
 * Confirm PASS is enabled ONLY when all 4 standard poses complete.
 */
export function getM2DrapeCompletion(
  gate: SpikeGateId,
  job?: SpikeJobRow | null,
  gateRow?: SpikeGateRow | null
): M2DrapeCompletionState {
  const isM2 = isM2Gate(gate);
  const drape = job?.artifact_urls?.drape ?? gateRow?.artifact_urls?.drape ?? null;

  if (!isM2) {
    return {
      isM2: false,
      completedPoses: 0,
      totalPoses: 0,
      allPosesComplete: true,
      canConfirmPass: true,
      drape,
      reason: null,
    };
  }

  const totalPoses = Math.max(M2_REQUIRED_POSE_COUNT, drape?.total_poses ?? M2_REQUIRED_POSE_COUNT);
  const completedPoses = Array.isArray(drape?.poses)
    ? drape.poses.filter((p) => p.status === 'complete').length
    : (drape?.completed_poses ?? 0);

  const allPosesComplete =
    Boolean(drape) &&
    completedPoses >= M2_REQUIRED_POSE_COUNT &&
    drape?.all_poses_complete !== false;

  const canConfirmPass = allPosesComplete;
  const reason = canConfirmPass
    ? null
    : drape
      ? `All 4 poses must complete before confirming PASS (${completedPoses}/${totalPoses} complete).`
      : 'Run M2 garment drape across all 4 standard poses before confirming PASS.';

  return {
    isM2: true,
    completedPoses,
    totalPoses,
    allPosesComplete,
    canConfirmPass,
    drape,
    reason,
  };
}
export interface GateDefinition {
  id: SpikeGateId;
  group: 'M0' | 'M1' | 'M2' | 'M3' | 'M4' | 'M5';
  name: string;
  visualCheck: string;
  hardGate?: boolean;
  numericNote?: string;
  requiresPhoto: boolean;
  defaultSubjectId: string;
}

/**
 * Authoritative MVP-PLAN.md sub-gates (M0a through M5).
 */
export const SPIKE_GATES: GateDefinition[] = [
  {
    id: 'M0a',
    group: 'M0',
    name: 'SAM 3D Body Bring-Up',
    visualCheck:
      'Cleanly rendered 3D MHR body mesh from 1 clothed test photo, rotatable in-app.',
    requiresPhoto: true,
    defaultSubjectId: 'public_test',
  },
  {
    id: 'M0b',
    group: 'M0',
    name: 'MHR-to-Anny Conversion',
    visualCheck:
      'Anny-topology mesh side-by-side with M0a MHR mesh matching silhouette (~10mm benchmark).',
    requiresPhoto: false,
    defaultSubjectId: 'public_test',
  },
  {
    id: 'M0c',
    group: 'M0',
    name: 'Clad-Body Measurements',
    visualCheck:
      'Anny mesh with colored ISO 8559-1 circumference bands + chest/waist/hips measurement callouts.',
    requiresPhoto: false,
    defaultSubjectId: 'public_test',
  },
  {
    id: 'M1a',
    group: 'M1',
    name: '3-Subject Capture & Recon',
    visualCheck:
      'Clothed capture of 3 real subjects producing clean, recognizable Anny reconstructions.',
    requiresPhoto: true,
    defaultSubjectId: 'subject_01',
  },
  {
    id: 'M1b',
    group: 'M1',
    name: 'Measurement Tuning vs. Tape',
    visualCheck:
      'Before/after overlay renders showing natural fit correction matching tape measurements.',
    hardGate: true,
    numericNote: 'MAE < 0.79 in vs. tape',
    requiresPhoto: false,
    defaultSubjectId: 'subject_01',
  },
  {
    id: 'M2a',
    group: 'M2',
    name: 'Single-Garment Drape (1 Pose)',
    visualCheck:
      'Stock garment draped cleanly on tuned Anny body with no clipping/floating (<$0.05, <2m).',
    requiresPhoto: false,
    defaultSubjectId: 'subject_01',
  },
  {
    id: 'M2b',
    group: 'M2',
    name: '4-Pose Drape Sweep',
    visualCheck:
      '4-pose contact sheet showing garment following the body naturally across all poses.',
    requiresPhoto: false,
    defaultSubjectId: 'subject_01',
  },
  {
    id: 'M3a',
    group: 'M3',
    name: '2-Garment Layering (Tee + Pants)',
    visualCheck:
      'Clean waist overlap/tuck semantics and seam junctions with zero clipping or bleed.',
    requiresPhoto: false,
    defaultSubjectId: 'subject_01',
  },
  {
    id: 'M3b',
    group: 'M3',
    name: '3-Garment Stack & Determinism',
    visualCheck:
      'Jacket occludes tee+pants AND re-render diff frame is solid black (identical pixel hash).',
    hardGate: true,
    requiresPhoto: false,
    defaultSubjectId: 'subject_01',
  },
  {
    id: 'M4a',
    group: 'M4',
    name: 'Anny Body in expo-gl on Phone',
    visualCheck:
      'Tuned Anny .glb loads and rotates smoothly on a real physical phone via AvatarScene.',
    requiresPhoto: false,
    defaultSubjectId: 'subject_01',
  },
  {
    id: 'M4b',
    group: 'M4',
    name: 'Dressed Avatar on Phone + FPS',
    visualCheck:
      'Fully dressed multi-garment .glb rotates cleanly on mid-range device matching Colab.',
    numericNote: '~30 fps interactive rotation',
    requiresPhoto: false,
    defaultSubjectId: 'subject_01',
  },
  {
    id: 'M5',
    group: 'M5',
    name: 'End-to-End Vertical Slice',
    visualCheck:
      'Full photo -> tuned body -> 2 draped garments -> share artifact + timing/cost (<$0.10/subject).',
    requiresPhoto: true,
    defaultSubjectId: 'subject_01',
  },
];

export const SPIKE_GATE_MAP: Record<SpikeGateId, GateDefinition> = SPIKE_GATES.reduce(
  (acc, item) => {
    acc[item.id] = item;
    return acc;
  },
  {} as Record<SpikeGateId, GateDefinition>
);

/**
 * Dev-only gate for spike dashboard & confirmation UI.
 * INTERNAL BUILD DECISION (2026-11-27): always enabled. Previously gated on
 * __DEV__ / Updates.channel — but Updates.channel is undefined in a fresh
 * release install until the first OTA check completes, which silently hid
 * the dashboard entry on the installed iPhone build.
 * Revisit gating only if/when there is a public store build.
 */
export function isSpikeDevEnabled(): boolean {
  return true;
}

export function sanitizeSpikeSubjectId(raw: string): string {
  return raw
    .trim()
    .toLowerCase()
    .replace(/[^a-z0-9_-]+/g, '_')
    .replace(/^_+|_+$/g, '');
}

export function suggestNextSubjectId(existingSubjects: readonly string[]): string {
  const existing = new Set(existingSubjects.map((s) => s.toLowerCase()));
  for (let i = 1; i <= 99; i++) {
    const candidate = `subject_${String(i).padStart(2, '0')}`;
    if (!existing.has(candidate)) {
      return candidate;
    }
  }
  return `subject_${existingSubjects.length + 1}`;
}

export interface M1bHardGateEvaluation {
  badge: GoNoGoState;
  canConfirmPass: boolean;
  hasReportedMae: boolean;
  /** Worker-reported MAE converted to inches (app displays inches). */
  maeAfterIn: number | null;
  maeBeforeIn: number | null;
  /** Hard-gate threshold in inches (0.79 in = 2.0 cm). */
  thresholdIn: number;
  verdict: 'PASS' | 'FAIL' | 'PENDING';
  reason: string;
}

/**
 * Evaluate the M1b hard GO/NO-GO gate from worker-reported accuracy metrics.
 * Confirm PASS is ONLY allowed when the worker reports a finite MAE < 0.79 in (2.0 cm)
 * and does not mark the verdict as FAIL / NO-GO.
 */
export function evaluateM1bHardGate(params: {
  job?: SpikeJobRow | null;
  gateRow?: SpikeGateRow | null;
  summary?: MeasurementsSummary | null;
}): M1bHardGateEvaluation {
  const { job, gateRow } = params;
  const artifacts = job?.artifact_urls ?? gateRow?.artifact_urls ?? null;
  const summary = params.summary ?? artifacts?.measurements_summary ?? null;
  const thresholdIn = M1B_HARD_GATE_MAE_IN;

  // Worker wire format is cm (ISO 8559-1 Colab pipeline); converted ONCE at
  // ingest — all app-internal processing and display is inches (J 2026-11-29).
  const maeBefore =
    typeof summary?.mae_before_cm === 'number' && Number.isFinite(summary.mae_before_cm)
      ? cmToIn(summary.mae_before_cm)
      : null;
  const maeAfter =
    typeof summary?.mae_after_cm === 'number' && Number.isFinite(summary.mae_after_cm)
      ? cmToIn(summary.mae_after_cm)
      : null;

  if (job && (job.status === 'pending' || job.status === 'running')) {
    return {
      badge: 'NO-GO',
      canConfirmPass: false,
      hasReportedMae: false,
      maeAfterIn: null,
      maeBeforeIn: maeBefore,
      thresholdIn,
      verdict: 'PENDING',
      reason: 'M1b tuning job is still running — awaiting worker MAE < 0.79 in.',
    };
  }

  if (job && job.status === 'failed') {
    return {
      badge: 'NO-GO',
      canConfirmPass: false,
      hasReportedMae: false,
      maeAfterIn: null,
      maeBeforeIn: maeBefore,
      thresholdIn,
      verdict: 'FAIL',
      reason: 'Latest M1b job failed — re-run with valid chest/waist/hips tape measurements.',
    };
  }

  if (maeAfter === null) {
    return {
      badge: 'NO-GO',
      canConfirmPass: false,
      hasReportedMae: false,
      maeAfterIn: null,
      maeBeforeIn: maeBefore,
      thresholdIn,
      verdict: 'PENDING',
      reason: 'No worker-reported tuned MAE yet. Run M1b with tape measurements (< 0.79 in required).',
    };
  }

  const workerRejected =
    summary?.passes_m1b_gate === false ||
    summary?.verdict === 'FAIL' ||
    summary?.go_no_go === 'NO-GO' ||
    artifacts?.hard_gate_verdict === 'FAIL' ||
    artifacts?.go_no_go === 'NO-GO';

  const passesNumeric = maeAfter < thresholdIn && !workerRejected;

  if (passesNumeric) {
    return {
      badge: 'GO',
      canConfirmPass: true,
      hasReportedMae: true,
      maeAfterIn: maeAfter,
      maeBeforeIn: maeBefore,
      thresholdIn,
      verdict: 'PASS',
      reason: `Worker reported tuned MAE ${maeAfter.toFixed(2)} in (< ${thresholdIn.toFixed(2)} in) — GO to Confirm PASS.`,
    };
  }

  return {
    badge: 'NO-GO',
    canConfirmPass: false,
    hasReportedMae: true,
    maeAfterIn: maeAfter,
    maeBeforeIn: maeBefore,
    thresholdIn,
    verdict: 'FAIL',
    reason: `NO-GO: Worker reported tuned MAE ${maeAfter.toFixed(2)} cm (must be < ${thresholdIn.toFixed(2)} in). Confirm PASS is blocked.`,
  };
}

export interface M1SubjectProgress {
  subjectId: string;
  hasCapture: boolean;
  hasTunedResult: boolean;
  latestJob: SpikeJobRow | null;
  latestTunedJob: SpikeJobRow | null;
  maeBeforeIn: number | null;
  maeAfterIn: number | null;
  status: 'GO' | 'NO-GO' | 'CAPTURED' | 'RUNNING' | 'EMPTY';
  latestMeasurements: TapeMeasurements | null;
}

export function summarizeM1Subjects(
  jobs: readonly SpikeJobRow[],
  subjectIds: readonly string[] = M1_TEST_SUBJECTS
): M1SubjectProgress[] {
  return subjectIds.map((subjectId) => {
    const subjectJobs = jobs.filter((j) => j.subject_id === subjectId);
    const latestJob = subjectJobs[0] ?? null;
    const latestTunedJob =
      subjectJobs.find(
        (j) =>
          j.status === 'complete' &&
          typeof j.artifact_urls?.measurements_summary?.mae_after_cm === 'number'
      ) ?? null;
    const latestMeasurements =
      subjectJobs.find(
        (j) =>
          j.measurements &&
          (j.measurements.chest_cm || j.measurements.waist_cm || j.measurements.hips_cm)
      )?.measurements ?? null;

    const hasCapture = subjectJobs.some(
      (j) => j.status === 'complete' && (j.gate === 'M1a' || j.gate === 'M1b' || Boolean(j.photo_url))
    );
    const isRunning = subjectJobs.some((j) => j.status === 'pending' || j.status === 'running');

    if (latestTunedJob) {
      const evalRes = evaluateM1bHardGate({ job: latestTunedJob });
      return {
        subjectId,
        hasCapture: true,
        hasTunedResult: true,
        latestJob,
        latestTunedJob,
        maeBeforeIn: evalRes.maeBeforeIn,
        maeAfterIn: evalRes.maeAfterIn,
        status: evalRes.canConfirmPass ? 'GO' : 'NO-GO',
        latestMeasurements,
      };
    }

    if (isRunning) {
      return {
        subjectId,
        hasCapture,
        hasTunedResult: false,
        latestJob,
        latestTunedJob: null,
        maeBeforeIn: null,
        maeAfterIn: null,
        status: 'RUNNING',
        latestMeasurements,
      };
    }

    return {
      subjectId,
      hasCapture,
      hasTunedResult: false,
      latestJob,
      latestTunedJob: null,
      maeBeforeIn: null,
      maeAfterIn: null,
      status: hasCapture ? 'CAPTURED' : 'EMPTY',
      latestMeasurements,
    };
  });
}
