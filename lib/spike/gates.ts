import * as Updates from 'expo-updates';
import type { SpikeGateId } from './types';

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
 * INTERNAL BUILD DECISION (2026-11-27): always enabled. Previously gated on
 * __DEV__ / Updates.channel — but Updates.channel is undefined in a fresh
 * release install until the first OTA check completes, which silently hid
 * the dashboard entry on the installed iPhone build.
 * Revisit gating only if/when there is a public store build.
 */
export function isSpikeDevEnabled(): boolean {
  return true;
}
