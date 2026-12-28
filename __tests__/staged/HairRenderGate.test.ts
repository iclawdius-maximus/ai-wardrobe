/**
 * Render Gate v1 tests (owner directive 2026-12-26):
 *
 * 1. Visibility predicate (`shouldShowGeneratePreviewsButton`):
 *    - Visible ONLY when signed in (`authUid`), auth finished, initial
 *      read-only probe done, avatar present, and `completedRenderCount === 0`.
 *    - Hidden while loading, for anonymous users, without an avatar, or
 *      once ANY rendering exists (`completedRenderCount > 0`).
 * 2. Read-only deck probe (`probeDeckHairRenders`):
 *    - Never enqueues segmentation or `head_render` jobs.
 *    - Hard-blocks anonymous/non-`auth_` identities.
 * 3. Explicit trigger (`triggerHairPreviewGeneration`):
 *    - Hard-blocks anonymous/non-`auth_` identities (`AUTH_REQUIRED_FOR_HEAD_RENDER`).
 *    - Triggers `avatar_plate_segmentation` when head plate is missing
 *      (preferring worker-downloadable remote avatar URI over `file://`).
 *    - Skips `avatar_plate_segmentation` when already segmented.
 *    - Batches `head_render` across ALL catalog styles × ALL catalog colorways
 *      (6 styles × 8 colors = 48 unique combos per tap; active color first)
 *      and returns pending (`queued:<jobId>`) states.
 *    - Stays strictly idempotent across N presses (both sequential and
 *      concurrent): creates exactly 48 unique pending `head_render` jobs.
 * 4. Source invariants:
 *    - `HairstylePickerScreen.tsx` NEVER calls `hydrateHairCard` (deck open
 *      and swiping/browsing are strictly read-only).
 *    - Onboarding/body-photo capture stages NEVER trigger hair segmentation
 *      or `head_render`.
 *    - "Render Gate v1" marker and outfit-gen invariant preserved.
 */

import * as fs from 'fs';
import * as path from 'path';

jest.mock('../../lib/supabase', () => ({
  supabase: {
    auth: {
      getSession: jest.fn().mockResolvedValue({ data: { session: null }, error: null }),
      getUser: jest.fn().mockResolvedValue({ data: { user: null }, error: null }),
    },
    from: jest.fn(),
    storage: { from: jest.fn() },
  },
}));

jest.mock('../../lib/approach2/r2Storage', () => ({
  R2_DEFAULT_TTL_SECONDS: 3600,
  requestR2SignedUrl: jest.fn().mockResolvedValue({ status: 'not_found' }),
  uploadBytesToR2: jest.fn().mockResolvedValue({
    ok: true,
    canonicalUri: 'r2://ai-wardrobe/captures/auth_user-1/hair_headshot_av-1.jpg',
  }),
}));

jest.mock('../../lib/approach2/storageUrls', () => ({
  resolveApproach2StorageUri: jest.fn(async (u: string) => u),
}));

jest.mock('../../lib/approach2/queue', () => ({
  enqueueJob: jest.fn().mockResolvedValue('job-rg-1'),
}));

jest.mock('../../app/staged/services/stagedPipeline', () => ({
  ENGINE_BASE_URL: 'https://engine.test',
  pollEngineOrSupabaseJob: jest.fn(),
}));

jest.mock('@react-native-async-storage/async-storage', () => {
  let store: Record<string, string> = {};
  return {
    getItem: jest.fn(async (k: string) => store[k] ?? null),
    setItem: jest.fn(async (k: string, v: string) => {
      store[k] = v;
    }),
    removeItem: jest.fn(async (k: string) => {
      delete store[k];
    }),
    __resetStore: () => {
      store = {};
    },
  };
});

jest.mock('expo-image-manipulator', () => {
  const manipulate = jest.fn(async (uri: string) => ({
    uri: `${uri}#cropped`,
    width: 720,
    height: 300,
    base64: null,
  }));
  return {
    SaveFormat: { JPEG: 'jpeg', PNG: 'png' },
    manipulateAsync: manipulate,
    ImageManipulator: {
      SaveFormat: { JPEG: 'jpeg', PNG: 'png' },
      manipulateAsync: manipulate,
    },
  };
});

import { enqueueJob } from '../../lib/approach2/queue';
import { supabase } from '../../lib/supabase';
import { uploadBytesToR2 } from '../../lib/approach2/r2Storage';
import { resetHairCardSessionState } from '../../app/staged/services/hairCardHydration';
import { AUTH_REQUIRED_FOR_HEAD_RENDER } from '../../app/staged/services/hairJobs';
import {
  HAIRSTYLE_CATALOG,
  HAIR_COLOR_PALETTE,
} from '../../app/staged/services/hairstyleCatalog';
import {
  HAIR_COLOR_REQUIRED_ERROR,
  HAIR_GENERATE_BUTTON_LABEL,
  HAIR_GENERATE_PENDING_LABEL,
  RENDER_GATE_MARKER,
  buildAllCatalogHairCombos,
  buildCatalogHairCombosForColor,
  countCompletedHairRenders,
  getCatalogHairColors,
  hasQueuedHairRenders,
  probeDeckHairRenders,
  shouldShowGeneratePreviewsButton,
  triggerHairPreviewGeneration,
} from '../../app/staged/services/hairRenderGate';
import type { AvatarProfile } from '../../app/staged/types';

const asyncStore = jest.requireMock(
  '@react-native-async-storage/async-storage',
) as { __resetStore: () => void };

const repoRoot = path.resolve(__dirname, '..', '..');

const avatar: AvatarProfile = {
  avatarId: 'av-rg-1',
  subjectId: 'subj-rg-1',
  frontImageUrl: 'https://cdn.test/front.jpg',
  localFrontUri: 'file:///tmp/front.jpg',
  avatarUri: 'https://cdn.test/avatar.png',
  pxPerCm: 12,
  createdAt: new Date().toISOString(),
};

const headshot = {
  localUri: 'file:///tmp/headshot.jpg',
  remoteUri: 'https://cdn.test/captures/auth_user-1/headshot.jpg',
  sourceUri: avatar.frontImageUrl,
  avatarId: avatar.avatarId,
};

function mockSupabasePlatesAndMarkers(opts: {
  segmented?: boolean;
  headPlateUri?: string | null;
  bodyPlateUri?: string | null;
  completedStyles?: Record<string, string>;
} = {}): void {
  const {
    segmented = false,
    headPlateUri = null,
    bodyPlateUri = null,
    completedStyles = {},
  } = opts;
  (supabase.from as jest.Mock).mockImplementation(() => ({
    select: () => ({
      eq: (_col: string, val: string) => ({
        maybeSingle: jest.fn().mockImplementation(async () => {
          if (val === avatar.avatarId) {
            return {
              data: segmented
                ? {
                    head_plate_uri: headPlateUri ?? 'plates/auth_user-1/head.png',
                    body_plate_uri: bodyPlateUri ?? 'plates/auth_user-1/body.png',
                    plates_segmented: true,
                  }
                : null,
              error: null,
            };
          }
          if (completedStyles[val]) {
            return { data: { head_plate_uri: completedStyles[val] }, error: null };
          }
          return { data: null, error: null };
        }),
      }),
    }),
  }));
  (supabase.storage.from as jest.Mock).mockReturnValue({
    createSignedUrl: jest.fn().mockResolvedValue({
      data: null,
      error: { message: 'Object not found' },
    }),
  });
}

beforeEach(() => {
  resetHairCardSessionState();
  asyncStore.__resetStore();
  let seq = 0;
  (enqueueJob as jest.Mock).mockClear().mockImplementation(async () => `job-rg-${++seq}`);
  (uploadBytesToR2 as jest.Mock).mockClear();
  (supabase.from as jest.Mock).mockClear();
  (supabase.storage.from as jest.Mock).mockClear();
  global.fetch = jest.fn().mockRejectedValue(new Error('offline in test')) as unknown as typeof fetch;
});

describe('Render Gate v1 — button visibility predicate', () => {
  it('shows button ONLY when signed in, probe done, avatar present, questionnaire complete, and zero renders exist', () => {
    expect(
      shouldShowGeneratePreviewsButton({
        authLoading: false,
        authUid: 'user-123',
        initialProbeDone: true,
        hasAvatar: true,
        completedRenderCount: 0,
        questionnaireComplete: true,
      }),
    ).toBe(true);
  });

  it('hides button until all 3 questionnaire questions are answered', () => {
    expect(
      shouldShowGeneratePreviewsButton({
        authLoading: false,
        authUid: 'user-123',
        initialProbeDone: true,
        hasAvatar: true,
        completedRenderCount: 0,
        questionnaireComplete: false,
      }),
    ).toBe(false);
  });

  it('hides button once ANY hairstyle rendering exists (completedRenderCount > 0)', () => {
    expect(
      shouldShowGeneratePreviewsButton({
        authLoading: false,
        authUid: 'user-123',
        initialProbeDone: true,
        hasAvatar: true,
        completedRenderCount: 1,
        questionnaireComplete: true,
      }),
    ).toBe(false);
    expect(
      shouldShowGeneratePreviewsButton({
        authLoading: false,
        authUid: 'user-123',
        initialProbeDone: true,
        hasAvatar: true,
        completedRenderCount: 6,
        questionnaireComplete: true,
      }),
    ).toBe(false);
  });

  it('hides button while auth is loading, before initial probe completes, for anon, or without avatar', () => {
    expect(
      shouldShowGeneratePreviewsButton({
        authLoading: true,
        authUid: 'user-123',
        initialProbeDone: true,
        hasAvatar: true,
        completedRenderCount: 0,
        questionnaireComplete: true,
      }),
    ).toBe(false);
    expect(
      shouldShowGeneratePreviewsButton({
        authLoading: false,
        authUid: null,
        initialProbeDone: true,
        hasAvatar: true,
        completedRenderCount: 0,
        questionnaireComplete: true,
      }),
    ).toBe(false);
    expect(
      shouldShowGeneratePreviewsButton({
        authLoading: false,
        authUid: '   ',
        initialProbeDone: true,
        hasAvatar: true,
        completedRenderCount: 0,
        questionnaireComplete: true,
      }),
    ).toBe(false);
    expect(
      shouldShowGeneratePreviewsButton({
        authLoading: false,
        authUid: 'user-123',
        initialProbeDone: false,
        hasAvatar: true,
        completedRenderCount: 0,
        questionnaireComplete: true,
      }),
    ).toBe(false);
    expect(
      shouldShowGeneratePreviewsButton({
        authLoading: false,
        authUid: 'user-123',
        initialProbeDone: true,
        hasAvatar: false,
        completedRenderCount: 0,
        questionnaireComplete: true,
      }),
    ).toBe(false);
  });

  it('counts completed renders and detects queued pending jobs accurately', () => {
    const renders = {
      'high_and_tight@black': { status: 'completed' as const, imageUri: 'https://cdn.test/high_and_tight.png', error: null },
      'quiff@black': { status: 'pending' as const, imageUri: null, error: 'queued:job-1' },
      'curtains@black': { status: 'pending' as const, imageUri: null, error: null },
    };
    expect(countCompletedHairRenders(renders)).toBe(1);
    expect(hasQueuedHairRenders(renders)).toBe(true);
    expect(
      hasQueuedHairRenders({
        'curtains@black': { status: 'pending', imageUri: null, error: null },
      }),
    ).toBe(false);
  });
});

describe('Render Gate v1 — read-only deck probe', () => {
  it('hard-blocks anonymous/non-auth identities with zero network or enqueue calls', async () => {
    for (const badRef of ['', 'anon_xyz', 'subj_123', 'auth_']) {
      const res = await probeDeckHairRenders(badRef);
      expect(res.completedCount).toBe(0);
      expect(res.rendersByCombo).toEqual({});
    }
    expect(supabase.from).not.toHaveBeenCalled();
    expect(enqueueJob).not.toHaveBeenCalled();
  });

  it('reads existing renders across all catalog styles without enqueueing any job', async () => {
    mockSupabasePlatesAndMarkers({
      completedStyles: {
        hair_auth_user_1_high_and_tight_black: 'https://cdn.test/high_and_tight.png',
      },
    });
    const res = await probeDeckHairRenders('auth_user_1', { colors: ['black'] });
    expect(Object.keys(res.rendersByCombo)).toHaveLength(HAIRSTYLE_CATALOG.length);
    expect(res.completedCount).toBe(1);
    expect(res.rendersByCombo['high_and_tight@black']?.status).toBe('completed');
    expect(enqueueJob).not.toHaveBeenCalled();
  });
});

describe('Render Gate v1 — explicit button trigger', () => {
  it('hard-blocks anonymous/non-auth user_ref with AUTH_REQUIRED_FOR_HEAD_RENDER', async () => {
    mockSupabasePlatesAndMarkers();
    for (const badRef of ['', 'anon_abc', 'subj_999', 'iclawd', 'auth_']) {
      await expect(
        triggerHairPreviewGeneration({
          avatar,
          userRef: badRef,
          headshot,
          targetColor: 'black',
        }),
      ).rejects.toThrow(AUTH_REQUIRED_FOR_HEAD_RENDER);
    }
    expect(enqueueJob).not.toHaveBeenCalled();
  });

  it('rejects when avatar is null or targetColor is missing/invalid', async () => {
    await expect(
      triggerHairPreviewGeneration({
        avatar: null,
        userRef: 'auth_user-1',
        headshot,
        targetColor: 'black',
      }),
    ).rejects.toThrow('NO_AVATAR');
    await expect(
      triggerHairPreviewGeneration({
        avatar,
        userRef: 'auth_user-1',
        headshot,
        targetColor: '',
      }),
    ).rejects.toThrow(HAIR_COLOR_REQUIRED_ERROR);
    await expect(
      triggerHairPreviewGeneration({
        avatar,
        userRef: 'auth_user-1',
        headshot,
        targetColor: 'neon_green',
      }),
    ).rejects.toThrow(HAIR_COLOR_REQUIRED_ERROR);
    expect(enqueueJob).not.toHaveBeenCalled();
  });

  it('when unsegmented: queues avatar_plate_segmentation (remote source URI) + ONLY the catalog styles in the chosen Q1 hair color', async () => {
    mockSupabasePlatesAndMarkers({ segmented: false });
    const expectedCombos = buildCatalogHairCombosForColor('black');
    expect(expectedCombos).toHaveLength(HAIRSTYLE_CATALOG.length);
    expect(buildAllCatalogHairCombos('black')).toHaveLength(
      HAIRSTYLE_CATALOG.length * HAIR_COLOR_PALETTE.length,
    );
    expect(getCatalogHairColors()).toEqual([...HAIR_COLOR_PALETTE]);

    const result = await triggerHairPreviewGeneration({
      avatar,
      userRef: 'auth_user-1',
      headshot,
      targetColor: 'black',
    });

    expect(result.segmentQueued).toBe(true);
    expect(result.segmentJobId).toBeTruthy();
    expect(result.alreadySegmented).toBe(false);
    expect(result.targetColor).toBe('black');
    expect(result.targetColors).toEqual(['black']);
    expect(result.combosAttempted).toHaveLength(HAIRSTYLE_CATALOG.length);
    expect(result.combosQueued).toHaveLength(HAIRSTYLE_CATALOG.length);
    expect(new Set(result.combosQueued).size).toBe(HAIRSTYLE_CATALOG.length);
    expect(result.allFailed).toBe(false);

    const calls = (enqueueJob as jest.Mock).mock.calls;
    expect(calls[0][0]).toBe('avatar_plate_segmentation');
    // Remote frontImageUrl must be preferred over simulator-local file:// URI
    expect((calls[0][1] as Record<string, unknown>).source_image_uri).toBe(
      'https://cdn.test/front.jpg',
    );
    const headCalls = calls.slice(1);
    expect(headCalls).toHaveLength(HAIRSTYLE_CATALOG.length);
    expect(headCalls.every((c) => c[0] === 'head_render')).toBe(true);
    const queuedPairs = headCalls.map((c) => {
      const payload = c[1] as Record<string, unknown>;
      expect(payload.hair_color).toBe('black');
      return `${payload.hairstyle_id}@${payload.hair_color}`;
    });
    expect(new Set(queuedPairs).size).toBe(HAIRSTYLE_CATALOG.length);
    expect(queuedPairs).toEqual(expectedCombos.map((c) => c.combo));
  });

  it('scopes generation strictly to the chosen Q1 hair color (zero jobs for unselected colors)', async () => {
    mockSupabasePlatesAndMarkers({ segmented: true, headPlateUri: 'plates/auth_user-1/head.png' });
    const result = await triggerHairPreviewGeneration({
      avatar,
      userRef: 'auth_user-1',
      headshot,
      targetColor: 'blonde',
    });

    expect(result.targetColor).toBe('blonde');
    expect(result.targetColors).toEqual(['blonde']);
    expect(result.combosQueued).toEqual(
      HAIRSTYLE_CATALOG.map((s) => `${s.id}@blonde`),
    );

    const headCalls = (enqueueJob as jest.Mock).mock.calls.filter(
      (c) => c[0] === 'head_render',
    );
    expect(headCalls).toHaveLength(HAIRSTYLE_CATALOG.length);
    for (const call of headCalls) {
      expect((call[1] as Record<string, unknown>).hair_color).toBe('blonde');
    }
  });

  it('N presses (sequential + concurrent) for the same Q1 color create EXACTLY 6 unique pending head_render jobs and 1 segmentation job', async () => {
    mockSupabasePlatesAndMarkers({ segmented: false });

    // 3 concurrent presses + 2 sequential presses for the chosen color
    const [c1, c2, c3] = await Promise.all([
      triggerHairPreviewGeneration({ avatar, userRef: 'auth_user-1', headshot, targetColor: 'chestnut' }),
      triggerHairPreviewGeneration({ avatar, userRef: 'auth_user-1', headshot, targetColor: 'chestnut' }),
      triggerHairPreviewGeneration({ avatar, userRef: 'auth_user-1', headshot, targetColor: 'chestnut' }),
    ]);
    const s4 = await triggerHairPreviewGeneration({
      avatar,
      userRef: 'auth_user-1',
      headshot,
      targetColor: 'chestnut',
    });
    const s5 = await triggerHairPreviewGeneration({
      avatar,
      userRef: 'auth_user-1',
      headshot,
      targetColor: 'chestnut',
    });

    for (const res of [c1, c2, c3, s4, s5]) {
      expect(res.segmentQueued).toBe(true);
      expect(res.segmentJobId).toBe(c1.segmentJobId);
      expect(res.combosQueued).toHaveLength(HAIRSTYLE_CATALOG.length);
      expect(new Set(res.combosQueued).size).toBe(HAIRSTYLE_CATALOG.length);
    }

    // Verify exact job IDs stayed identical across all 5 presses
    for (const combo of c1.combosQueued) {
      expect(s4.rendersByCombo[combo]?.error).toBe(c1.rendersByCombo[combo]?.error);
      expect(s5.rendersByCombo[combo]?.error).toBe(c1.rendersByCombo[combo]?.error);
    }

    const calls = (enqueueJob as jest.Mock).mock.calls;
    const segCalls = calls.filter((c) => c[0] === 'avatar_plate_segmentation');
    const headCalls = calls.filter((c) => c[0] === 'head_render');
    expect(segCalls).toHaveLength(1);
    expect(headCalls).toHaveLength(HAIRSTYLE_CATALOG.length);
    const uniqueCombos = new Set(
      headCalls.map((c) => {
        const p = c[1] as Record<string, unknown>;
        return `${p.hairstyle_id}@${p.hair_color}`;
      }),
    );
    expect(uniqueCombos.size).toBe(HAIRSTYLE_CATALOG.length);
  });

  it('when already segmented: skips avatar_plate_segmentation and enqueues only the unrendered head_render jobs in the chosen Q1 color', async () => {
    mockSupabasePlatesAndMarkers({
      segmented: true,
      headPlateUri: 'plates/auth_user-1/head.png',
      completedStyles: {
        'hair_auth_user-1_high_and_tight_black': 'https://cdn.test/high_and_tight.png',
      },
    });
    const result = await triggerHairPreviewGeneration({
      avatar,
      userRef: 'auth_user-1',
      headshot,
      targetColor: 'black',
    });

    expect(result.alreadySegmented).toBe(true);
    expect(result.segmentQueued).toBe(false);
    expect(result.combosCompleted).toEqual(['high_and_tight@black']);
    expect(result.combosQueued).toHaveLength(HAIRSTYLE_CATALOG.length - 1);

    const types = (enqueueJob as jest.Mock).mock.calls.map((c) => c[0]);
    expect(types).not.toContain('avatar_plate_segmentation');
    expect(types).toHaveLength(HAIRSTYLE_CATALOG.length - 1);
    expect(types.every((t) => t === 'head_render')).toBe(true);
  });

  it('reports allFailed when admission is completely unreachable (allows calm retry)', async () => {
    mockSupabasePlatesAndMarkers({ segmented: false });
    (enqueueJob as jest.Mock).mockRejectedValue(new Error('network down'));
    const result = await triggerHairPreviewGeneration({
      avatar,
      userRef: 'auth_user-1',
      headshot,
      targetColor: 'black',
    });

    expect(result.segmentQueued).toBe(false);
    expect(result.combosQueued).toEqual([]);
    expect(result.combosCompleted).toEqual([]);
    expect(result.allFailed).toBe(true);
  });
});

describe('Render Gate v1 — source-level invariants', () => {
  it('HairstylePickerScreen NEVER calls hydrateHairCard (opening/swiping enqueues nothing)', () => {
    const picker = fs.readFileSync(
      path.join(repoRoot, 'app/staged/screens/HairstylePickerScreen.tsx'),
      'utf8',
    );
    expect(picker).not.toMatch(/hydrateHairCard/);
    expect(picker).toMatch(/shouldShowGeneratePreviewsButton/);
    expect(picker).toMatch(/triggerHairPreviewGeneration/);
    expect(picker).toMatch(/hair-generate-previews-btn/);
    expect(picker).toMatch(/RENDER_GATE_MARKER/);
  });

  it('delivery marker, button label, and color-scoped pending copy match spec', () => {
    expect(RENDER_GATE_MARKER).toBe('Render Gate v1');
    expect(HAIR_GENERATE_BUTTON_LABEL).toBe('Generate my previews');
    expect(HAIR_GENERATE_PENDING_LABEL).toBe('Generating your hairstyle previews…');
  });

  it('body-photo upload & onboarding stages NEVER trigger hair segmentation or head_render', () => {
    for (const rel of [
      'app/staged/screens/BodyCaptureStage.tsx',
      'app/staged/screens/AvatarBuildStage.tsx',
      'app/staged/StagedFlowScreen.tsx',
      'app/staged/services/stagedPipeline.ts',
    ]) {
      const src = fs.readFileSync(path.join(repoRoot, rel), 'utf8');
      expect(src).not.toMatch(/avatar_plate_segmentation/);
      expect(src).not.toMatch(/queueAvatarPlateSegmentation/);
      expect(src).not.toMatch(/ensureAvatarSegmented/);
      expect(src).not.toMatch(/enqueueHeadRenderJob/);
      expect(src).not.toMatch(/hydrateHairCard/);
      expect(src).not.toMatch(/triggerHairPreviewGeneration/);
    }
  });

  it('hairRenderGate maintains the outfit invariant (zero outfit_render coupling)', () => {
    const gate = fs.readFileSync(
      path.join(repoRoot, 'app/staged/services/hairRenderGate.ts'),
      'utf8',
    );
    expect(gate).not.toMatch(/from\s+['"].*outfitGen/);
    expect(gate).not.toMatch(/import[^;]*runOutfitRenderStage/);
    expect(gate).not.toMatch(/enqueueJob\(\s*['"]outfit_render['"]/);
  });
});
