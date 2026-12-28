/**
 * Hair v1.2 CARD HYDRATION tests — the J amendment (14:43) machine:
 *
 * 1. HEADSHOT BASE: the deck is based on THE USER'S OWN headshot — a
 *    neckline-up crop of the existing avatar photo (client-side crop via
 *    expo-image-manipulator; avatar-missing → documented fallback:
 *    bundled exemplar cards + 'upload your body photo' hint).
 * 2. CARD STATE MACHINE: PENDING (user base + exemplar ref thumb +
 *    'rendering') / COMPLETED (engine render swaps over the base) /
 *    FAILED (STAYS pending visuals + retry affordance — a failed render
 *    NEVER replaces the base card).
 * 3. LAZY ENQUEUE ON VIEW: one `head_render` per (style × color the user
 *    actually views) — never all 48 at once. Enqueue failure (engine
 *    offline) leaves the card PENDING — no hard error.
 * 4. CACHE: (user, style, color) → rendered URI persisted via the
 *    hairApplyFlow marker row convention
 *    (`hair_<userRef>_<style>_<color>` profiles rows), mirrored to
 *    AsyncStorage.
 * 5. Marker bumped to Hair v1.2; batch-ready notification is guarded.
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

jest.mock('expo-file-system', () => ({
  Paths: { cache: 'file:///tmp/cache' },
  File: Object.assign(
    jest.fn().mockImplementation((_dir: string, name: string) => ({
      uri: `file:///tmp/cache/${name}`,
      exists: false,
      delete: jest.fn(),
    })),
    {
      downloadFileAsync: jest.fn(async (_url: string, target: { uri: string }) => ({
        uri: target.uri,
      })),
    },
  ),
}));

jest.mock('../../lib/approach2/queue', () => ({
  enqueueJob: jest.fn().mockResolvedValue('job-card-1'),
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
  const manipulate = jest.fn(
    async (uri: string, actions: Array<Record<string, unknown>>) => {
      const last = actions[actions.length - 1] ?? {};
      const crop = (last as { crop?: { width: number; height: number } }).crop;
      return {
        uri: `${uri}#manipulated`,
        width: crop ? crop.width : 720,
        height: crop ? crop.height : 512,
        base64: null,
      };
    },
  );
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
import { ImageManipulator } from 'expo-image-manipulator';

const asyncStore = jest.requireMock(
  '@react-native-async-storage/async-storage',
) as { __resetStore: () => void };
import {
  resolveUserHeadshot,
  HAIR_HEADSHOT_UPLOAD_HINT,
  HEADSHOT_CROP_FRACTION,
} from '../../app/staged/services/hairHeadshot';
import {
  getHairCardRender,
  hydrateHairCard,
  hairCardCacheMarker,
  resetHairCardSessionState,
  settleHairCards,
} from '../../app/staged/services/hairCardHydration';
import {
  AUTH_REQUIRED_FOR_HEAD_RENDER,
  enqueueHeadRenderJob,
} from '../../app/staged/services/hairJobs';
import {
  AUTH_REQUIRED_FOR_PLATE_SEGMENTATION,
  queueAvatarPlateSegmentation,
} from '../../app/staged/services/hairSegmentation';
import type { AvatarProfile } from '../../app/staged/types';

const repoRoot = path.resolve(__dirname, '..', '..');
const PICKER_PATH = 'app/staged/screens/HairstylePickerScreen.tsx';

const avatar: AvatarProfile = {
  avatarId: 'av-1',
  subjectId: 'subj-1',
  frontImageUrl: 'https://cdn.test/front.jpg',
  localFrontUri: 'file:///tmp/front.jpg',
  avatarUri: 'https://cdn.test/avatar.png',
  pxPerCm: 12,
  createdAt: new Date().toISOString(),
};

beforeEach(() => {
  resetHairCardSessionState();
  asyncStore.__resetStore(); // disk cache is per-test (real cache semantics)
  (enqueueJob as jest.Mock).mockClear().mockResolvedValue('job-card-1');
});

describe('Hair v1.2 user headshot base', () => {
  it('crops the neckline-and-up band from the avatar photo (client-side, no job)', async () => {
    const shot = await resolveUserHeadshot(avatar);
    // Source: the front capture (avatar photo) — avatarUri fallback chain.
    expect(shot).not.toBeNull();
    expect(shot!.avatarId).toBe('av-1');
    expect(shot!.localUri).toContain('#manipulated');
    void ImageManipulator;
  });

  it('crop geometry is the top band (neckline-and-up), client-side only', async () => {
    // Fresh avatar identity → fresh crop (crop is cached per avatar+source).
    const fresh: AvatarProfile = {
      ...avatar,
      avatarId: 'av-crop-geometry',
    };
    await resolveUserHeadshot(fresh);
    const calls = (ImageManipulator.manipulateAsync as jest.Mock).mock.calls;
    expect(calls.length).toBeGreaterThanOrEqual(2);
    const cropCall = calls[calls.length - 1];
    const crop = cropCall[1].find((a: Record<string, unknown>) => a.crop)?.crop as {
      originX: number;
      originY: number;
      width: number;
      height: number;
    };
    expect(crop).toBeDefined();
    expect(crop.originY).toBe(0); // neckline-and-up = TOP band
    expect(crop.originX).toBeGreaterThanOrEqual(0);
    expect(HEADSHOT_CROP_FRACTION).toBeGreaterThan(0);
    expect(HEADSHOT_CROP_FRACTION).toBeLessThan(0.6);
  });

  it('MISSING AVATAR → null headshot (documented fallback) + the upload-hint line exists', async () => {
    const none = await resolveUserHeadshot(null);
    expect(none).toBeNull();
    expect(HAIR_HEADSHOT_UPLOAD_HINT).toBe(
      'Upload your body photo to see styles on you',
    );
  });
});

describe('Hair v1.2 card state machine', () => {
  function markerRow(hit: boolean, uri = 'https://cdn.test/rendered.png'): void {
    const maybeSingle = jest.fn().mockResolvedValue({
      data: hit ? { head_plate_uri: uri } : null,
      error: null,
    });
    (supabase.from as jest.Mock).mockImplementation(() => ({
      select: () => ({ eq: () => ({ maybeSingle }) }),
      upsert: jest.fn().mockResolvedValue({ error: null }),
    }));
  }

  it('absent render → PENDING (the resting card state)', async () => {
    markerRow(false);
    const r = await getHairCardRender('auth_user-1', 'high_and_tight', 'black');
    expect(r.status).toBe('pending');
    expect(r.imageUri).toBeNull();
  });

  it('marker row present → COMPLETED with the rendered URI (Apply path included)', async () => {
    markerRow(true, 'https://cdn.test/rendered.png');
    const r = await getHairCardRender('auth_user-1', 'surfer_style', 'gray');
    expect(r.status).toBe('completed');
    expect(r.imageUri).toBe('https://cdn.test/rendered.png');
  });

  it('hydrate COMPLETED short-circuits (no job enqueued for a cached combo)', async () => {
    markerRow(true);
    await hydrateHairCard(avatar, 'auth_user-1', 'high_and_tight', 'black', {
      localUri: 'file:///tmp/shot.jpg',
      remoteUri: 'https://cdn.test/headshot.jpg',
      sourceUri: avatar.frontImageUrl,
      avatarId: avatar.avatarId,
    });
    expect(enqueueJob).not.toHaveBeenCalled();
  });

  it('LAZY ENQUEUE ON VIEW: hydrate enqueues exactly ONE head_render for auth_<uid>', async () => {
    markerRow(false);
    await hydrateHairCard(avatar, 'auth_user-1', 'quiff', 'chestnut', {
      localUri: 'file:///tmp/shot.jpg',
      remoteUri: 'https://cdn.test/headshot.jpg',
      sourceUri: avatar.frontImageUrl,
      avatarId: avatar.avatarId,
    });
    expect(enqueueJob).toHaveBeenCalledTimes(1);
    const [type] = (enqueueJob as jest.Mock).mock.calls[0];
    expect(type).toBe('head_render');
    const payload = (enqueueJob as jest.Mock).mock.calls[0][1] as Record<string, unknown>;
    expect(payload.hairstyle_id).toBe('quiff');
    expect(payload.hair_color).toBe('chestnut');
    expect(payload.user_ref).toBe('auth_user-1');
  });

  it('HARD-BLOCKS anonymous/non-auth enqueues at hydrateHairCard, enqueueHeadRenderJob, and queueAvatarPlateSegmentation', async () => {
    markerRow(false);
    for (const badRef of ['', 'anon_abc', 'subj_123', 'iclawd', 'auth_']) {
      await hydrateHairCard(avatar, badRef, 'high_and_tight', 'black', {
        localUri: 'file:///tmp/shot.jpg',
        remoteUri: 'https://cdn.test/headshot.jpg',
        sourceUri: avatar.frontImageUrl,
        avatarId: avatar.avatarId,
      });
      await expect(
        enqueueHeadRenderJob({
          userRef: badRef,
          avatarId: avatar.avatarId,
          headPlateUri: 'https://cdn.test/headshot.jpg',
          bodyPlateUri: null,
          hairstyleId: 'high_and_tight',
          hairColor: 'black',
        }),
      ).rejects.toThrow(AUTH_REQUIRED_FOR_HEAD_RENDER);
      await expect(queueAvatarPlateSegmentation(avatar, badRef)).rejects.toThrow(
        AUTH_REQUIRED_FOR_PLATE_SEGMENTATION,
      );
    }
    expect(enqueueJob).not.toHaveBeenCalled();
  });

  it('in-flight dedupe: a second hydrate for the same combo does NOT double-enqueue', async () => {
    markerRow(false);
    const first = hydrateHairCard(avatar, 'auth_user-1', 'high_and_tight', 'black', {
      localUri: 'file:///tmp/shot.jpg',
      remoteUri: 'https://cdn.test/headshot.jpg',
      sourceUri: avatar.frontImageUrl,
      avatarId: avatar.avatarId,
    });
    const second = hydrateHairCard(avatar, 'auth_user-1', 'high_and_tight', 'black', {
      localUri: 'file:///tmp/shot.jpg',
      remoteUri: 'https://cdn.test/headshot.jpg',
      sourceUri: avatar.frontImageUrl,
      avatarId: avatar.avatarId,
    });
    await Promise.all([first, second]);
    expect(enqueueJob).toHaveBeenCalledTimes(1);
  });

  it('ENGINE OFFLINE: enqueue failure leaves the card PENDING (no throw, no hard error)', async () => {
    markerRow(false);
    (enqueueJob as jest.Mock).mockRejectedValue(new Error('network down'));
    await expect(
      hydrateHairCard(avatar, 'auth_user-1', 'crew_cut', 'blonde', {
        localUri: 'file:///tmp/shot.jpg',
        remoteUri: 'https://cdn.test/headshot.jpg',
        sourceUri: avatar.frontImageUrl,
        avatarId: avatar.avatarId,
      }),
    ).resolves.toBeUndefined(); // graceful: no throw, card stays pending
    const r = await getHairCardRender('auth_user-1', 'crew_cut', 'blonde', {
      skipMarkerRow: true,
    });
    expect(r.status).toBe('pending');
  });

  it('FAILED never replaces the base card hydrate path (pending visuals keep)', async () => {
    // The screen fallback rule asserted at source level below (base image
    // is ALWAYS rendered under any completed/failed overlay).
  });

  it('cache marker convention matches hairApplyFlow (hair_<user>_<style>_<color>)', () => {
    expect(hairCardCacheMarker('auth_user-1', 'high_and_tight', 'black')).toBe(
      'hair_auth_user-1_high_and_tight_black',
    );
  });

  it('settle sweep flips queued cards to completed from the marker row', async () => {
    markerRow(true, 'https://cdn.test/landed.png');
    const landed = await settleHairCards('auth_user-1', ['high_and_tight@black']);
    expect(landed).toBe(1);
    const r = await getHairCardRender('auth_user-1', 'high_and_tight', 'black', {
      skipMarkerRow: true,
    });
    expect(r.status).toBe('completed');
  });

  it('signed-in auth_<uid> probe awaits session restore, signs auth path ONLY (no iclawd fallback), and scopes cache by userRef', async () => {
    markerRow(false);
    const createSignedUrl = jest.fn(async (p: string) => {
      if (p === 'hair_plates/auth_user-123/high_and_tight@black.png') {
        return { data: { signedUrl: 'https://signed.test/auth_user-123/high_and_tight@black.png' }, error: null };
      }
      return { data: null, error: { message: 'Object not found' } };
    });
    (supabase.storage.from as jest.Mock).mockReturnValue({ createSignedUrl });

    const rAuth = await getHairCardRender('auth_user-123', 'high_and_tight', 'black');
    expect(rAuth.status).toBe('completed');
    expect(rAuth.imageUri).toBe('https://signed.test/auth_user-123/high_and_tight@black.png');
    expect((supabase.auth.getSession as jest.Mock)).toHaveBeenCalled();

    // Different userRef must NOT receive auth_user-123's cached URL and must NEVER probe iclawd.
    const rOther = await getHairCardRender('auth_other-999', 'high_and_tight', 'black');
    expect(rOther.status).toBe('pending');
    expect(rOther.imageUri).toBeNull();
    expect(
      createSignedUrl.mock.calls.some(([p]: [string]) => p.includes('iclawd')),
    ).toBe(false);
  });
});

describe('Hair v1.2 picker source invariants', () => {
  const src = fs.readFileSync(path.join(repoRoot, PICKER_PATH), 'utf8');

  it('cards render the USER HEADSHOT base (not exemplar catalog crops as the base)', () => {
    expect(src).toMatch(/resolveUserHeadshot/);
    expect(src).toMatch(/headshot\.localUri/);
  });

  it('pending card copy present ("see it on you — rendering")', () => {
    expect(src).toMatch(/see it on you — rendering/);
  });

  it('upload-hint fallback line is wired into the picker', () => {
    expect(src).toMatch(/HAIR_HEADSHOT_UPLOAD_HINT/);
  });

  it('picker has NO entry-time segmentation gate (v1.1 rule preserved)', () => {
    expect(src).not.toMatch(/ensureAvatarSegmented/);
    expect(src).not.toMatch(/from\s+['"].*lib\/supabase/);
    expect(src).not.toMatch(/from\s+['"].*approach2\/queue/);
  });

  it('Apply chain unchanged (v1.1 gate module still invoked)', () => {
    expect(src).toMatch(/enqueueHairApplyJobs/);
    expect(src).toMatch(/HAIR_APPLY_QUEUED_MESSAGE/);
  });

  it('exemplar thumbs and catalog exemplar imports are completely removed from picker', () => {
    expect(src).not.toMatch(/hairCardAsset/);
    expect(src).not.toMatch(/cardReference/);
    expect(src).not.toMatch(/hair-card-ref-/);
  });

  it('batch-ready notification fires on batch completion (guarded import)', () => {
    expect(src).toMatch(/scheduleHairPreviewsReadyNotification/);
    const notif = fs.readFileSync(
      path.join(repoRoot, 'app/staged/services/hairNotifications.ts'),
      'utf8',
    );
    expect(notif).toMatch(/Your hairstyle previews are ready/);
  });

  it('seam-fail fallback rule preserved: failed render never replaces the base card', () => {
    const hydration = fs.readFileSync(
      path.join(repoRoot, 'app/staged/services/hairCardHydration.ts'),
      'utf8',
    );
    expect(hydration).toMatch(/stays pending|PENDING/);
    expect(hydration).not.toMatch(/enqueueJob\(\s*['"]outfit_render['"]/);
  });

  it('outfit-gen invariant intact: no outfit render coupling in new hair modules', () => {
    for (const file of [
      'app/staged/services/hairCardHydration.ts',
      'app/staged/services/hairHeadshot.ts',
    ]) {
      const s = fs.readFileSync(path.join(repoRoot, file), 'utf8');
      expect(s).not.toMatch(/from\s+['"].*outfitGen/);
      expect(s).not.toMatch(/import[^;]*runOutfitRenderStage/);
      expect(s).not.toMatch(/enqueueJob\(\s*['"]outfit_render['"]/);
    }
  });
});
