/**
 * Regression tests for the false "Add a body photo in Avatar Upload first"
 * error when pressing "Generate my previews" on Hairstyles:
 *
 * 1. Canonical `r2://ai-wardrobe/...` URIs pass `isValidBodyPhotoUrl` and
 *    `isRemoteBodyPhotoUrl`, while device-local `file://` URIs are excluded
 *    from remote-preferred selection.
 * 2. `selectPreferredAccountSubjectRow` prefers `auth_<uid>` with a remote
 *    `r2://`/`https://` URI over newer `null` or `file:///var/mobile/...` rows.
 * 3. `reconcileRemoteAccountAvatar` supersedes stale cached AsyncStorage
 *    avatars (e.g. deleted `test_avatar_r2_smoke.jpg` or dead legacy `_profile`)
 *    with the authoritative repaired server avatar (`body_front.jpg`).
 * 4. `resolveUserHeadshot` tries all candidate URIs and skips unresolved
 *    `r2://` or failing downloads; `resolveUserHeadshotWithRemoteFallback`
 *    self-heals from Supabase when the cached avatar cannot be cropped.
 */

jest.mock('../../lib/supabase', () => ({
  supabase: {
    auth: {
      getSession: jest.fn().mockResolvedValue({ data: { session: null }, error: null }),
    },
    from: jest.fn(),
    storage: { from: jest.fn() },
  },
  waitForAuthSession: jest.fn().mockResolvedValue(null),
}));

const mockDownloadFileAsync = jest.fn();
jest.mock('expo-file-system', () => ({
  Paths: { cache: 'file:///tmp/cache' },
  File: Object.assign(
    jest.fn().mockImplementation((_dir: string, name: string) => ({
      uri: `file:///tmp/cache/${name}`,
      exists: false,
      delete: jest.fn(),
    })),
    {
      downloadFileAsync: (...args: unknown[]) => mockDownloadFileAsync(...args),
    },
  ),
}));

const mockResolveStorageUri = jest.fn();
jest.mock('../../lib/approach2/storageUrls', () => ({
  resolveApproach2StorageUri: (...args: unknown[]) => mockResolveStorageUri(...args),
}));

const mockManipulateAsync = jest.fn();
jest.mock('expo-image-manipulator', () => ({
  SaveFormat: { JPEG: 'jpeg', PNG: 'png' },
  manipulateAsync: (...args: unknown[]) => mockManipulateAsync(...args),
  ImageManipulator: {
    SaveFormat: { JPEG: 'jpeg', PNG: 'png' },
    manipulateAsync: (...args: unknown[]) => mockManipulateAsync(...args),
  },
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
    __reset: () => {
      store = {};
    },
  };
});

import AsyncStorage from '@react-native-async-storage/async-storage';
import { supabase } from '../../lib/supabase';
import {
  isRemoteBodyPhotoUrl,
  isValidBodyPhotoUrl,
} from '../../app/staged/utils/bodyPhoto';
import { selectPreferredAccountSubjectRow } from '../../app/staged/services/anonDataMigration';
import { reconcileRemoteAccountAvatar } from '../../app/staged/state/wardrobeStore';
import {
  resolveUserHeadshot,
  resolveUserHeadshotWithRemoteFallback,
} from '../../app/staged/services/hairHeadshot';
import type { AvatarProfile } from '../../app/staged/types';

beforeEach(() => {
  jest.clearAllMocks();
  (AsyncStorage as unknown as { __reset: () => void }).__reset();
  mockDownloadFileAsync.mockImplementation(async (_url: string, target: { uri: string }) => ({
    uri: target.uri,
  }));
  mockResolveStorageUri.mockImplementation(async (u: string) =>
    u.startsWith('r2://') ? 'https://r2.signed.test/body_front.jpg?X-Amz-Sig=1' : u,
  );
  mockManipulateAsync.mockImplementation(async (uri: string) => ({
    uri: `${uri}#cropped`,
    width: 720,
    height: 960,
    base64: null,
  }));
});

describe('bodyPhoto URI scheme validation & subject row selection', () => {
  it('accepts canonical r2:// and https:// as remote body photo URIs and excludes file://', () => {
    expect(
      isValidBodyPhotoUrl('r2://ai-wardrobe/captures/auth_15cea000/body_front.jpg'),
    ).toBe(true);
    expect(
      isRemoteBodyPhotoUrl('r2://ai-wardrobe/captures/auth_15cea000/body_front.jpg'),
    ).toBe(true);
    expect(isRemoteBodyPhotoUrl('https://cdn.example.com/front.jpg')).toBe(true);
    expect(
      isValidBodyPhotoUrl('file:///var/mobile/Containers/Data/Caches/ImagePicker/a.jpg'),
    ).toBe(true);
    expect(
      isRemoteBodyPhotoUrl('file:///var/mobile/Containers/Data/Caches/ImagePicker/a.jpg'),
    ).toBe(false);
    expect(isRemoteBodyPhotoUrl('r2://ai-wardrobe/captures/auth_15cea000/scan.mp4')).toBe(
      false,
    );
  });

  it('selectPreferredAccountSubjectRow prefers auth_<uid> r2:// row over null and file:// rows', () => {
    const uid = '15cea000-58b0-4c1b-b2ee-eb45f5ea9a9d';
    const picked = selectPreferredAccountSubjectRow(
      [
        {
          subject_id: 'Jim_01',
          avatar_id: null,
          avatar_preview_uri: null,
        },
        {
          subject_id: 'Jim_04',
          avatar_id: 'av_Jim_04_mode3a',
          avatar_preview_uri: 'file:///var/mobile/Caches/ImagePicker/photo.jpg',
        },
        {
          subject_id: `auth_${uid}`,
          avatar_id: `av_auth_${uid}`,
          avatar_preview_uri: `r2://ai-wardrobe/captures/auth_${uid}/body_front.jpg`,
        },
      ],
      uid,
    );
    expect(picked?.subject_id).toBe(`auth_${uid}`);
  });
});

describe('reconcileRemoteAccountAvatar', () => {
  const remoteRepaired: AvatarProfile = {
    avatarId: 'av_auth_15cea000',
    subjectId: 'auth_15cea000',
    frontImageUrl:
      'https://acct.r2.cloudflarestorage.com/ai-wardrobe/captures/auth_15cea000/body_front.jpg?X-Amz-Signature=new',
    avatarUri:
      'https://acct.r2.cloudflarestorage.com/ai-wardrobe/captures/auth_15cea000/body_front.jpg?X-Amz-Signature=new',
    pxPerCm: 4.8,
    createdAt: '2026-12-27T01:50:18Z',
  };

  it('replaces a stale cached avatar pointing to a deleted R2 placeholder key', () => {
    const staleCached: AvatarProfile = {
      avatarId: 'av_auth_15cea000_mode3a',
      subjectId: 'auth_15cea000',
      frontImageUrl:
        'https://acct.r2.cloudflarestorage.com/ai-wardrobe/captures/auth_15cea000/test_avatar_r2_smoke.jpg?X-Amz-Signature=old',
      avatarUri:
        'https://acct.r2.cloudflarestorage.com/ai-wardrobe/captures/auth_15cea000/test_avatar_r2_smoke.jpg?X-Amz-Signature=old',
      pxPerCm: 4.8,
      createdAt: '2026-12-26T23:51:12Z',
    };

    const reconciled = reconcileRemoteAccountAvatar(staleCached, remoteRepaired);
    expect(reconciled).toEqual(remoteRepaired);
  });

  it('preserves localFrontUri when the underlying remote object key is unchanged', () => {
    const sameKeyPrev: AvatarProfile = {
      ...remoteRepaired,
      frontImageUrl:
        'https://acct.r2.cloudflarestorage.com/ai-wardrobe/captures/auth_15cea000/body_front.jpg?X-Amz-Signature=expired',
      localFrontUri: 'file:///local/front.jpg',
    };

    const reconciled = reconcileRemoteAccountAvatar(sameKeyPrev, remoteRepaired);
    expect(reconciled?.frontImageUrl).toBe(remoteRepaired.frontImageUrl);
    expect(reconciled?.localFrontUri).toBe('file:///local/front.jpg');
  });
});

describe('resolveUserHeadshot resilience & remote fallback', () => {
  it('falls back to avatarUri when frontImageUrl fails download/crop', async () => {
    mockDownloadFileAsync
      .mockRejectedValueOnce(new Error('HTTP 404'))
      .mockResolvedValueOnce({ uri: 'file:///tmp/cache/ok.jpg' });

    const shot = await resolveUserHeadshot({
      avatarId: 'av-fallback',
      subjectId: 'auth_u1',
      frontImageUrl: 'https://r2.test/deleted_smoke.jpg',
      avatarUri: 'r2://ai-wardrobe/captures/auth_u1/body_front.jpg',
      pxPerCm: 4.8,
      createdAt: '2026-12-27T02:00:00Z',
    });

    expect(shot).not.toBeNull();
    expect(shot?.localUri).toContain('#cropped');
  });

  it('self-heals from Supabase approach2_subjects when stale cached avatar fails completely', async () => {
    // First candidate (stale cached avatar) fails download
    mockDownloadFileAsync
      .mockRejectedValueOnce(new Error('HTTP 404'))
      .mockResolvedValueOnce({ uri: 'file:///tmp/cache/repaired.jpg' });

    (supabase.from as jest.Mock).mockImplementation((table: string) => {
      if (table === 'approach2_subjects') {
        return {
          select: () => ({
            eq: () => ({
              order: () => ({
                limit: async () => ({
                  data: [
                    {
                      subject_id: 'auth_uid-heal',
                      avatar_id: 'av_auth_uid-heal',
                      avatar_preview_uri:
                        'r2://ai-wardrobe/captures/auth_uid-heal/body_front.jpg',
                      px_per_cm: 4.8,
                      updated_at: '2026-12-27T02:00:00Z',
                    },
                  ],
                  error: null,
                }),
              }),
            }),
          }),
        };
      }
      return {
        select: () => ({
          eq: () => ({
            order: () => ({
              limit: async () => ({ data: [], error: null }),
            }),
          }),
        }),
      };
    });

    const staleAvatar: AvatarProfile = {
      avatarId: 'av_stale',
      subjectId: 'auth_uid-heal',
      frontImageUrl: 'https://r2.test/deleted.jpg',
      avatarUri: 'https://r2.test/deleted.jpg',
      pxPerCm: 4.8,
      createdAt: '2026-12-26T20:00:00Z',
    };

    const recovered = await resolveUserHeadshotWithRemoteFallback(
      staleAvatar,
      'uid-heal',
    );
    expect(recovered.headshot).not.toBeNull();
    expect(recovered.avatar?.avatarId).toBe('av_auth_uid-heal');
  });
});
