import * as Updates from 'expo-updates';
import type { DrapeSummary, SpikeGateId, SpikeGateRow, SpikeJobRow } from './types';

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
      'Anny mesh with colored ISO 8559-1 circumference bands + chest/waist/hips cm callouts.',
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
    numericNote: 'MAE < 2.0 cm vs. tape',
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
 * Enabled in local `__DEV__` builds and internal EAS `preview` channel builds,
 * disabled in production store builds.
 */
export function isSpikeDevEnabled(): boolean {
  return (
    __DEV__ ||
    Updates.channel === 'preview' ||
    process.env.EXPO_PUBLIC_SPIKE_DEV === '1'
  );
}
