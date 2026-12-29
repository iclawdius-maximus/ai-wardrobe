/**
 * Regression tests for the 2026-12-28 headshot generation regression
 * (`HEAD_RENDER_BASE_UNREADABLE` on all 25 head_render jobs after storage purge):
 *
 * 1. Stale purged `remoteUri` in AsyncStorage (`@ai_wardrobe_hair_headshot_v1`):
 *    When a cached `r2://ai-wardrobe/captures/auth_<uid>/hair_headshot_*.jpg`
 *    is purged or GC'd from R2 (`r2-signed-url` `checkExists: true` -> 404
 *    `not_found`), `uploadUserHeadshot` MUST clear the stale cache entry and
 *    re-upload `localUri` rather than blindly returning the dead URI.
 * 2. Live R2 plate discovery (`loadAvatarPlates`):
 *    Production `public.profiles` is keyed by `id = auth.uid()` (it has no
 *    `avatar_id` column — querying `avatar_id` returns Postgres 42703).
 *    `loadAvatarPlates` queries `profiles` by `id = uid`, skips the invalid
 *    `avatar_id` query once a row matches, and probes R2 directly for
 *    `plates/auth_<uid>/head.png` via `r2-signed-url` (`checkExists: true`)
 *    so already-segmented users skip redundant segmentation and pass the live
 *    `r2://ai-wardrobe/plates/auth_<uid>/head.png` to `head_render`.
 * 3. `triggerHairPreviewGeneration` verifies cached headshots before enqueueing
 *    and re-uploads purged headshots once per batch rather than skipping upload
 *    when `resolvedHeadshot.remoteUri` is truthy.
 */

jest.mock('../../lib/supabase', () => ({
  supabase: {
    auth: {
      getSession: jest.fn().mockResolvedValue({
        data: { session: { user: { id: '15cea000-58b0-4c1b-b2ee-eb45f5ea9a9d' } } },
        error: null,
      }),
      getUser: jest.fn().mockResolvedValue({ data: { user: null }, error: null }),
    },
    from: jest.fn(),
    storage: { from: jest.fn() },
  },
  waitForAuthSession: jest.fn().mockResolvedValue({
    access_token: 'jwt-test',
    user: { id: '15cea000-58b0-4c1b-b2ee-eb45f5ea9a9d' },
  }),
}));

const mockRequestR2SignedUrl = jest.fn();
const mockUploadBytesToR2 = jest.fn();
jest.mock('../../lib/approach2/r2Storage', () => {
  const actual = jest.requireActual('../../lib/approach2/r2Storage');
  return {
    ...actual,
    requestR2SignedUrl: (...args: unknown[]) => mockRequestR2SignedUrl(...args),
    uploadBytesToR2: (...args: unknown[]) => mockUploadBytesToR2(...args),
  };
});

jest.mock('../../lib/approach2/storageUrls', () => ({
  resolveApproach2StorageUri: jest.fn(async (u: string) => u),
}));

const mockEnqueueJob = jest.fn();
jest.mock('../../lib/approach2/queue', () => ({
  enqueueJob: (...args: unknown[]) => mockEnqueueJob(...args),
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

jest.mock('expo-file-system', () => ({
  Paths: { cache: 'file:///tmp/cache' },
  File: Object.assign(
    jest.fn().mockImplementation((uri: string) => ({
      uri,
      exists: true,
      delete: jest.fn(),
      bytes: jest.fn().mockResolvedValue(new Uint8Array([0xff, 0xd8, 0xff, 0xe0, 0x01, 0x02])),
    })),
    {
      downloadFileAsync: jest.fn(async (_url: string, target: { uri: string }) => ({
        uri: target.uri,
      })),
    },
  ),
}));

jest.mock('expo-image-manipulator', () => ({
  SaveFormat: { JPEG: 'jpeg', PNG: 'png' },
  manipulateAsync: jest.fn(async (uri: string) => ({
    uri: `${uri}#cropped`,
    width: 720,
    height: 300,
    base64: null,
  })),
  ImageManipulator: {
    SaveFormat: { JPEG: 'jpeg', PNG: 'png' },
  },
}));

import AsyncStorage from '@react-native-async-storage/async-storage';
import { supabase } from '../../lib/supabase';
import {
  resetVerifiedHeadshotCache,
  uploadUserHeadshot,
} from '../../app/staged/services/hairHeadshot';
import { loadAvatarPlates } from '../../app/staged/services/hairSegmentation';
import { resetHairCardSessionState } from '../../app/staged/services/hairCardHydration';
import { triggerHairPreviewGeneration } from '../../app/staged/services/hairRenderGate';
import { HAIRSTYLE_CATALOG } from '../../app/staged/services/hairstyleCatalog';
import type { AvatarProfile } from '../../app/staged/types';

const asyncStore = jest.requireMock(
  '@react-native-async-storage/async-storage',
) as { __resetStore: () => void };

const TEST_UID = '15cea000-58b0-4c1b-b2ee-eb45f5ea9a9d';
const TEST_USER_REF = `auth_${TEST_UID}`;
const TEST_AVATAR: AvatarProfile = {
  avatarId: `av_${TEST_USER_REF}`,
  subjectId: TEST_USER_REF,
  frontImageUrl: `r2://ai-wardrobe/captures/${TEST_USER_REF}/avatar_twin.png`,
  avatarUri: `r2://ai-wardrobe/captures/${TEST_USER_REF}/avatar_twin.png`,
  pxPerCm: 4.8,
  createdAt: '2026-12-27T18:56:11Z',
};

beforeEach(() => {
  jest.clearAllMocks();
  resetHairCardSessionState();
  resetVerifiedHeadshotCache();
  asyncStore.__resetStore();
  let seq = 0;
  mockEnqueueJob.mockImplementation(async () => `job-rec-${++seq}`);
  mockUploadBytesToR2.mockResolvedValue({
    ok: true,
    key: `captures/${TEST_USER_REF}/hair_headshot_${TEST_AVATAR.avatarId}.jpg`,
    canonicalUri: `r2://ai-wardrobe/captures/${TEST_USER_REF}/hair_headshot_${TEST_AVATAR.avatarId}.jpg`,
  });
  (supabase.storage.from as jest.Mock).mockReturnValue({
    createSignedUrl: jest.fn().mockResolvedValue({
      data: null,
      error: { message: 'Object not found' },
    }),
  });
});

describe('Headshot generation regression fixes (purged remoteUri + R2 plate discovery)', () => {
  it('re-uploads local headshot when cached R2 remoteUri returns 404 not_found (purged/GC)', async () => {
    const purgedUri = `r2://ai-wardrobe/captures/${TEST_USER_REF}/hair_headshot_${TEST_AVATAR.avatarId}.jpg`;
    const cacheKey = `${TEST_AVATAR.avatarId}|captures/${TEST_USER_REF}/avatar_twin.png`;
    await AsyncStorage.setItem(
      '@ai_wardrobe_hair_headshot_v1',
      JSON.stringify({
        [cacheKey]: {
          localUri: 'file:///tmp/local_crop.jpg',
          remoteUri: purgedUri,
        },
      }),
    );

    // R2 checkExists reports 404 not_found (purged object)
    mockRequestR2SignedUrl.mockResolvedValueOnce({
      status: 'not_found',
      reason: 'object_not_found',
    });

    // Local file fetch returns JPEG bytes
    global.fetch = jest.fn().mockResolvedValue({
      ok: true,
      arrayBuffer: async () => new Uint8Array([0xff, 0xd8, 0xff, 0xe0, 0x11, 0x22]).buffer,
    }) as unknown as typeof fetch;

    const uploaded = await uploadUserHeadshot(TEST_USER_REF, {
      localUri: 'file:///tmp/local_crop.jpg',
      remoteUri: purgedUri,
      sourceUri: TEST_AVATAR.frontImageUrl,
      avatarId: TEST_AVATAR.avatarId,
    });

    expect(mockRequestR2SignedUrl).toHaveBeenCalledWith({
      key: `captures/${TEST_USER_REF}/hair_headshot_${TEST_AVATAR.avatarId}.jpg`,
      method: 'GET',
      checkExists: true,
    });
    expect(mockUploadBytesToR2).toHaveBeenCalledTimes(1);
    expect(uploaded).toBe(purgedUri);

    // Subsequent call in the same session uses the in-memory verified set (zero repeat HEAD/PUT)
    const second = await uploadUserHeadshot(TEST_USER_REF, {
      localUri: 'file:///tmp/local_crop.jpg',
      remoteUri: purgedUri,
      sourceUri: TEST_AVATAR.frontImageUrl,
      avatarId: TEST_AVATAR.avatarId,
    });
    expect(second).toBe(purgedUri);
    expect(mockRequestR2SignedUrl).toHaveBeenCalledTimes(1);
    expect(mockUploadBytesToR2).toHaveBeenCalledTimes(1);
  });

  it('loadAvatarPlates queries profiles by id (not avatar_id) and discovers existing R2 head.png plate', async () => {
    const queriedCols: Array<[string, string]> = [];
    (supabase.from as jest.Mock).mockImplementation((table: string) => ({
      select: () => ({
        eq: (col: string, val: string) => {
          queriedCols.push([`${table}.${col}`, val]);
          return {
            maybeSingle: jest.fn().mockImplementation(async () => {
              if (table === 'profiles' && col === 'id' && val === TEST_UID) {
                return {
                  data: {
                    head_plate_uri: null,
                    body_plate_uri: null,
                    plates_segmented: false,
                  },
                  error: null,
                };
              }
              return {
                data: null,
                error: { code: '42703', message: 'column profiles.avatar_id does not exist' },
              };
            }),
          };
        },
      }),
    }));

    mockRequestR2SignedUrl.mockImplementation(async (params: { key: string }) => {
      if (params.key === `plates/${TEST_USER_REF}/head.png`) {
        return {
          status: 'ok',
          url: 'https://r2.signed.test/plates/head.png',
          key: params.key,
          expiresIn: 900,
          expiresAt: Date.now() + 900_000,
        };
      }
      return { status: 'not_found', reason: 'object_not_found' };
    });

    const plates = await loadAvatarPlates(TEST_AVATAR.avatarId, TEST_USER_REF);

    expect(plates.platesSegmented).toBe(true);
    expect(plates.headPlateUri).toBe(`r2://ai-wardrobe/plates/${TEST_USER_REF}/head.png`);
    expect(plates.bodyPlateUri).toBe(`r2://ai-wardrobe/plates/${TEST_USER_REF}/body.png`);
    // Must query profiles.id and NEVER hit the non-existent profiles.avatar_id column
    expect(queriedCols).toContainEqual(['profiles.id', TEST_UID]);
    expect(queriedCols.some(([c]) => c === 'profiles.avatar_id')).toBe(false);
  });

  it('triggerHairPreviewGeneration re-uploads purged headshot and uses live R2 head.png plate when present', async () => {
    (supabase.from as jest.Mock).mockImplementation((table: string) => ({
      select: () => ({
        eq: (col: string, val: string) => ({
          maybeSingle: jest.fn().mockImplementation(async () => {
            if (table === 'profiles' && col === 'id' && val === TEST_UID) {
              return {
                data: {
                  head_plate_uri: null,
                  body_plate_uri: null,
                  plates_segmented: false,
                },
                error: null,
              };
            }
            return { data: null, error: null };
          }),
        }),
      }),
    }));

    mockRequestR2SignedUrl.mockImplementation(async (params: { key: string }) => {
      if (params.key === `plates/${TEST_USER_REF}/head.png`) {
        return {
          status: 'ok',
          url: 'https://r2.signed.test/plates/head.png',
          key: params.key,
          expiresIn: 900,
          expiresAt: Date.now() + 900_000,
        };
      }
      return { status: 'not_found', reason: 'object_not_found' };
    });

    global.fetch = jest.fn().mockImplementation(async (url: string) => {
      if (String(url).startsWith('file://')) {
        return {
          ok: true,
          arrayBuffer: async () => new Uint8Array([0xff, 0xd8, 0xff, 0xe0, 0xaa, 0xbb]).buffer,
        };
      }
      throw new Error('offline engine in test');
    }) as unknown as typeof fetch;

    const purgedUri = `r2://ai-wardrobe/captures/${TEST_USER_REF}/hair_headshot_${TEST_AVATAR.avatarId}.jpg`;
    const result = await triggerHairPreviewGeneration({
      avatar: TEST_AVATAR,
      userRef: TEST_USER_REF,
      headshot: {
        localUri: 'file:///tmp/local_crop.jpg',
        remoteUri: purgedUri,
        sourceUri: TEST_AVATAR.frontImageUrl,
        avatarId: TEST_AVATAR.avatarId,
      },
      targetColor: 'dark_brown',
    });

    // Existing R2 plate discovered -> skips redundant avatar_plate_segmentation
    expect(result.alreadySegmented).toBe(true);
    expect(result.segmentQueued).toBe(false);
    expect(result.combosQueued).toHaveLength(HAIRSTYLE_CATALOG.length);
    // Purged cached remoteUri was detected and re-uploaded once
    expect(mockUploadBytesToR2).toHaveBeenCalledTimes(1);

    // Every head_render job uses the freshly re-uploaded live headshot crop URI
    const calls = mockEnqueueJob.mock.calls;
    expect(calls).toHaveLength(HAIRSTYLE_CATALOG.length);
    for (const [jobType, payload] of calls) {
      expect(jobType).toBe('head_render');
      expect((payload as Record<string, unknown>).base_head_plate_uri).toBe(purgedUri);
      expect((payload as Record<string, unknown>).hair_color).toBe('dark_brown');
    }
  });
});
