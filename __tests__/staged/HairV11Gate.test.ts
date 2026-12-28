/**
 * Hair v1.1 GATE-PLACEMENT tests (J 2026-12-25 UX bugfix).
 *
 * THE BUG: settings 'Avatar Hair styles' said unavailable / served a retry
 * row because the picker entry was gated behind plate segmentation — but
 * segmentation jobs have NO engine worker yet, so every user was locked
 * out. THE FIX (asserted here):
 *   1. Picker/source code contains NO entry-time segmentation gate —
 *      browsing never calls ensureAvatarSegmented / polling.
 *   2. Picker opens WITHOUT ANY SUPABASE dependency (deck cards render
 *      from the bundled catalog exemplars).
 *   3. Segmentation + head_render enqueue moves to APPLY TIME through the
 *      pipeline infra; when unsegmented, BOTH jobs are queued together.
 *   4. Engine-offline: admission failure keeps the preference saved and
 *      surfaces the inline offline hint (never an alert, never a gate).
 */

import * as fs from 'fs';
import * as path from 'path';

jest.mock('../../lib/supabase', () => ({
  supabase: { from: jest.fn() },
}));

jest.mock('../../lib/approach2/queue', () => ({
  enqueueJob: jest.fn().mockResolvedValue('job-seg-1'),
}));

jest.mock('../../app/staged/services/stagedPipeline', () => ({
  ENGINE_BASE_URL: 'https://engine.test',
  pollEngineOrSupabaseJob: jest.fn(),
}));

jest.mock('@react-native-async-storage/async-storage', () => ({
  getItem: jest.fn().mockResolvedValue(null),
  setItem: jest.fn().mockResolvedValue(undefined),
}));

import { enqueueJob } from '../../lib/approach2/queue';
import { supabase } from '../../lib/supabase';
import {
  enqueueHairApplyJobs,
  HAIR_APPLY_QUEUED_MESSAGE,
  HAIR_APPLY_OFFLINE_MESSAGE,
} from '../../app/staged/services/hairSegmentationGate';
import { applyHairChoice } from '../../app/staged/services/hairPreferences';
import type { AvatarProfile } from '../../app/staged/types';

const repoRoot = path.resolve(__dirname, '..', '..');
const PICKER_PATH = 'app/staged/screens/HairstylePickerScreen.tsx';
const SETTINGS_PATH = 'app/staged/screens/UserSettingsScreen.tsx';
const FLOW_PATH = 'app/staged/StagedFlowScreen.tsx';

const avatar: AvatarProfile = {
  avatarId: 'av-1',
  subjectId: 'subj-1',
  frontImageUrl: 'https://cdn.test/front.jpg',
  avatarUri: 'https://cdn.test/avatar.png',
  pxPerCm: 12,
  createdAt: new Date().toISOString(),
};

describe('Hair v1.1 gate placement (source-level invariants)', () => {
  it('the picker code has NO entry-time segmentation gate', () => {
    const src = fs.readFileSync(path.join(repoRoot, PICKER_PATH), 'utf8');
    expect(src).not.toMatch(/ensureAvatarSegmented/);
    expect(src).not.toMatch(/segment_failed/);
    expect(src).not.toMatch(/segmenting/);
    expect(src).not.toMatch(/runSegmentation/);
    expect(src).not.toMatch(/segmentStage/);
  });

  it('Settings carries NO unavailable/retry row state', () => {
    const settings = fs.readFileSync(path.join(repoRoot, SETTINGS_PATH), 'utf8');
    expect(settings).not.toMatch(/hairUnavailable/);
    expect(settings).not.toMatch(/Temporarily unavailable/);
    const flow = fs.readFileSync(path.join(repoRoot, FLOW_PATH), 'utf8');
    expect(flow).not.toMatch(/hairUnavailable/);
    expect(flow).not.toMatch(/setHairUnavailable/);
  });

  it('the row detail falls back to Not set (never an unavailable hint)', () => {
    const settings = fs.readFileSync(path.join(repoRoot, SETTINGS_PATH), 'utf8');
    expect(settings).toMatch(/'Not set'/);
  });

  it('the picker opens with NO Supabase dependency and ZERO exemplar asset imports', () => {
    const src = fs.readFileSync(path.join(repoRoot, PICKER_PATH), 'utf8');
    expect(src).not.toMatch(/from\s+['"].*lib\/supabase/);
    expect(src).not.toMatch(/from\s+['"].*approach2\/queue/);
    expect(src).toMatch(/enqueueHairApplyJobs/);
    expect(src).not.toMatch(/hairCardAsset/);
    expect(src).not.toMatch(/hairstyleAssetMap/);
  });

  it('apply-time module NEVER enqueues an outfit job type', () => {
    const gate = fs.readFileSync(
      path.join(repoRoot, 'app/staged/services/hairSegmentationGate.ts'),
      'utf8',
    );
    expect(gate).not.toMatch(/enqueueJob\(\s*['"]outfit_render['"]/);
    expect(gate).not.toMatch(/job_type:\s*['"]outfit_render['"]/);
    expect(gate).not.toMatch(/import[^;]*runOutfitRenderStage/);
  });

  it('marker bumped to Hair v1.2 (OTA delivery proof)', () => {
    const src = fs.readFileSync(path.join(repoRoot, PICKER_PATH), 'utf8');
    expect(src).toMatch(/Hair v1\.2 · Avatar Hairstyles/);
    expect(src).toMatch(/'Hair v1\.2'/);
  });
});

describe('Hair v1.1 apply-time enqueue behavior', () => {
  beforeEach(() => {
    (supabase.from as jest.Mock).mockClear();
    (enqueueJob as jest.Mock).mockClear().mockResolvedValue('job-seg-1');
  });

  function supabaseEmpty(): void {
    const maybeSingle = jest.fn().mockResolvedValue({ data: null, error: null });
    (supabase.from as jest.Mock).mockImplementation(() => ({
      select: () => ({ eq: () => ({ maybeSingle }) }),
    }));
  }

  it('unsegmented avatar enqueues segmentation + head_render TOGETHER for auth_<uid>', async () => {
    supabaseEmpty(); // no cached plates
    const result = await enqueueHairApplyJobs(avatar, 'high_and_tight', 'black', 'auth_user-1');
    expect(result.outcome).toBe('queued');
    expect(result.segmentJobId).toBe('job-seg-1');
    expect(result.headJobId).toBe('job-seg-1');
    // Two direct enqueues: one avatar_plate_segmentation + one head_render
    // (engine POST fails in test env → Supabase fallback used for both).
    expect(enqueueJob).toHaveBeenCalledTimes(2);
    const types = (enqueueJob as jest.Mock).mock.calls.map((c) => c[0]);
    expect(types).toEqual(['avatar_plate_segmentation', 'head_render']);
  });

  it('already-segmented avatar enqueues ONLY the head_render job for auth_<uid>', async () => {
    const maybeSingle = jest.fn().mockResolvedValue({
      data: {
        head_plate_uri: 'plates/auth_user-1/head.png',
        body_plate_uri: 'plates/auth_user-1/body.png',
        plates_segmented: true,
      },
      error: null,
    });
    (supabase.from as jest.Mock).mockImplementation(() => ({
      select: () => ({ eq: () => ({ maybeSingle }) }),
    }));
    const result = await enqueueHairApplyJobs(avatar, 'surfer_style', 'gray', 'auth_user-1');
    expect(result.outcome).toBe('queued');
    expect(result.segmentJobId).toBeNull();
    expect(result.headJobId).toBe('job-seg-1');
    expect(enqueueJob).toHaveBeenCalledTimes(1);
    expect((enqueueJob as jest.Mock).mock.calls[0][0]).toBe('head_render');
  });

  it('blocks anonymous/non-auth user_ref from enqueueing apply-time hair jobs', async () => {
    supabaseEmpty();
    await expect(
      enqueueHairApplyJobs(avatar, 'high_and_tight', 'black', 'subj-1'),
    ).rejects.toThrow('AUTH_REQUIRED_FOR_HEAD_RENDER');
    await expect(
      enqueueHairApplyJobs(avatar, 'high_and_tight', 'black', 'anon_abc'),
    ).rejects.toThrow('AUTH_REQUIRED_FOR_HEAD_RENDER');
    expect(enqueueJob).not.toHaveBeenCalled();
  });

  it('offline (both admission endpoints unreachable) → throws; caller keeps the saved preference', async () => {
    supabaseEmpty();
    (enqueueJob as jest.Mock).mockRejectedValue(new Error('network down'));
    await expect(
      enqueueHairApplyJobs(avatar, 'high_and_tight', 'black', 'auth_user-1'),
    ).rejects.toThrow();
    // Preference path stays functional — the choice persists regardless.
    const c = jest.fn().mockResolvedValue({ error: null });
    (supabase.from as jest.Mock).mockImplementation(() => ({
      select: () => ({ eq: () => ({ maybeSingle: jest.fn().mockResolvedValue({ data: null, error: null }) }) }),
      upsert: c,
    }));
    const saved = await applyHairChoice('high_and_tight', 'black', 'auth_user-1');
    expect(saved.hairstyleId).toBe('high_and_tight');
    expect(c).toHaveBeenCalled();
  });

  it('queued/offline user-facing copy matches the spec wording', () => {
    expect(HAIR_APPLY_QUEUED_MESSAGE).toBe(
      "Queued — we'll notify you when your new hair is ready",
    );
    expect(HAIR_APPLY_OFFLINE_MESSAGE).toBe(
      'Render engine offline — your choice is saved and will render when the engine is available',
    );
  });
});
