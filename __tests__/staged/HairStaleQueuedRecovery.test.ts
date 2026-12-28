/**
 * Focused tests for app-side stale-queued card recovery (2026-12-27 stale-burst fix):
 *
 * 1. When the engine auto-expires stale pending `head_render` jobs (`status='failed'`,
 *    `error='stale burst expired — re-run Generate to re-queue'`), `probeDeckHairRenders`
 *    and `settleHairCards` clear the in-memory `queued:<jobId>` card states cleanly so
 *    `hasQueuedHairRenders` becomes `false` and the Generate CTA is re-enabled.
 * 2. Locally aged `queued:<jobId>` cards (>= STALE_QUEUED_CARD_MS = 2h) also clear
 *    even when offline / `approach2_jobs` is unreachable.
 * 3. A fresh `queued:<jobId>` job (`status='pending'`, < 2h) stays queued and is NOT
 *    prematurely cleared.
 * 4. A `profiles` marker row holding a bogus `queued:` string is ignored (never treated
 *    as a completed render).
 */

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
  enqueueJob: jest.fn(),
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

import { enqueueJob } from '../../lib/approach2/queue';
import { supabase } from '../../lib/supabase';
import {
  STALE_QUEUED_CARD_MS,
  getHairCardRender,
  hydrateHairCard,
  reconcileQueuedHairCard,
  resetHairCardSessionState,
  settleHairCards,
} from '../../app/staged/services/hairCardHydration';
import {
  hasQueuedHairRenders,
  probeDeckHairRenders,
  shouldShowGeneratePreviewsButton,
  triggerHairPreviewGeneration,
} from '../../app/staged/services/hairRenderGate';
import { HAIRSTYLE_CATALOG } from '../../app/staged/services/hairstyleCatalog';
import type { AvatarProfile } from '../../app/staged/types';

const asyncStore = jest.requireMock(
  '@react-native-async-storage/async-storage',
) as { __resetStore: () => void };

const avatar: AvatarProfile = {
  avatarId: 'av-stale-1',
  subjectId: 'auth_user-1',
  frontImageUrl: 'https://cdn.test/front.jpg',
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

function mockSupabase(opts: {
  jobsById?: Record<
    string,
    { status: string; error?: string | null; updated_at?: string; created_at?: string }
  >;
  markerByAvatarId?: Record<string, string | null>;
} = {}): void {
  const jobsById = opts.jobsById ?? {};
  const markerByAvatarId = opts.markerByAvatarId ?? {};
  (supabase.from as jest.Mock).mockImplementation((table: string) => ({
    select: () => ({
      eq: (_col: string, val: string) => ({
        maybeSingle: jest.fn().mockImplementation(async () => {
          if (table === 'approach2_jobs') {
            const row = jobsById[val] ?? null;
            return { data: row, error: null };
          }
          if (table === 'profiles') {
            if (val in markerByAvatarId) {
              return { data: { head_plate_uri: markerByAvatarId[val] }, error: null };
            }
            return { data: null, error: null };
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
  (enqueueJob as jest.Mock).mockClear().mockImplementation(async () => `job-stale-${++seq}`);
  (supabase.from as jest.Mock).mockClear();
  (supabase.storage.from as jest.Mock).mockClear();
  global.fetch = jest.fn().mockRejectedValue(new Error('offline in test')) as unknown as typeof fetch;
});

describe('Stale-queued hair card recovery', () => {
  it('clears queued:<jobId> cards cleanly once engine expires approach2_jobs to failed, reverting to Generate CTA', async () => {
    const jobsById: Record<
      string,
      { status: string; error?: string | null; updated_at?: string; created_at?: string }
    > = {};
    mockSupabase({ jobsById });

    // 1. User taps "Generate my previews" -> 1 seg + N head_render jobs queued (chosen Q1 color only)
    const triggered = await triggerHairPreviewGeneration({
      avatar,
      userRef: 'auth_user-1',
      headshot,
      targetColor: 'black',
    });
    expect(triggered.combosQueued).toHaveLength(HAIRSTYLE_CATALOG.length);
    expect(hasQueuedHairRenders(triggered.rendersByCombo)).toBe(true);

    // Record jobs as freshly pending in DB -> probe keeps queued states intact
    const freshIso = new Date().toISOString();
    if (triggered.segmentJobId) {
      jobsById[triggered.segmentJobId] = {
        status: 'pending',
        error: null,
        created_at: freshIso,
        updated_at: freshIso,
      };
    }
    for (const render of Object.values(triggered.rendersByCombo)) {
      if (render.error?.startsWith('queued:')) {
        const jid = render.error.slice('queued:'.length);
        jobsById[jid] = {
          status: 'pending',
          error: null,
          created_at: freshIso,
          updated_at: freshIso,
        };
      }
    }
    const freshProbe = await probeDeckHairRenders('auth_user-1', { colors: ['black'] });
    expect(hasQueuedHairRenders(freshProbe.rendersByCombo)).toBe(true);

    // 2. Engine auto-expires the stale burst after 2h -> status='failed'
    for (const jid of Object.keys(jobsById)) {
      jobsById[jid] = {
        status: 'failed',
        error: 'stale burst expired — re-run Generate to re-queue',
        created_at: freshIso,
        updated_at: new Date().toISOString(),
      };
    }

    // Settle + read-only deck probe clears every stale `queued:` state across all 48 combos
    await settleHairCards('auth_user-1', triggered.combosQueued);
    const afterExpiry = await probeDeckHairRenders('auth_user-1', {
      colors: triggered.targetColors,
    });
    expect(afterExpiry.completedCount).toBe(0);
    expect(hasQueuedHairRenders(afterExpiry.rendersByCombo)).toBe(false);
    for (const render of Object.values(afterExpiry.rendersByCombo)) {
      expect(render.status).toBe('pending');
      expect(render.error).toBeNull();
    }
    // Generate CTA is visible & ready to re-trigger
    expect(
      shouldShowGeneratePreviewsButton({
        authLoading: false,
        authUid: 'user-1',
        initialProbeDone: true,
        hasAvatar: true,
        completedRenderCount: afterExpiry.completedCount,
        questionnaireComplete: true,
      }),
    ).toBe(true);

    // 3. Re-pressing Generate after expiry cleanly re-enqueues a fresh 1 seg + N head_render batch
    const callsBeforeRetry = (enqueueJob as jest.Mock).mock.calls.length;
    const retried = await triggerHairPreviewGeneration({
      avatar,
      userRef: 'auth_user-1',
      headshot,
      targetColor: 'black',
    });
    expect(retried.segmentQueued).toBe(true);
    expect(retried.segmentJobId).not.toBe(triggered.segmentJobId);
    expect(retried.combosQueued).toHaveLength(HAIRSTYLE_CATALOG.length);
    expect((enqueueJob as jest.Mock).mock.calls.length - callsBeforeRetry).toBe(
      HAIRSTYLE_CATALOG.length + 1,
    );
  });

  it('clears locally aged queued:<jobId> cards (>= 2h) even when DB is unreachable', async () => {
    mockSupabase();
    await hydrateHairCard(avatar, 'auth_user-1', 'high_and_tight', 'black', headshot);

    const before = await getHairCardRender('auth_user-1', 'high_and_tight', 'black', {
      skipMarkerRow: true,
    });
    expect(before.error).toMatch(/^queued:/);

    // Simulate 2h + 1s elapsed locally while offline
    const cleared = await reconcileQueuedHairCard('auth_user-1', 'high_and_tight', 'black', {
      nowMs: Date.now() + STALE_QUEUED_CARD_MS + 1000,
    });
    expect(cleared).toBe(true);

    const after = await getHairCardRender('auth_user-1', 'high_and_tight', 'black', {
      skipMarkerRow: true,
    });
    expect(after).toEqual({ status: 'pending', imageUri: null, error: null });
  });

  it('ignores bogus queued: values in profiles marker rows rather than treating them as completed renders', async () => {
    mockSupabase({
      markerByAvatarId: {
        'hair_auth_user-1_high_and_tight_black': 'queued:dead-job-123',
      },
    });
    const res = await getHairCardRender('auth_user-1', 'high_and_tight', 'black');
    expect(res.status).toBe('pending');
    expect(res.imageUri).toBeNull();
    expect(res.error).toBeNull();
  });
});
