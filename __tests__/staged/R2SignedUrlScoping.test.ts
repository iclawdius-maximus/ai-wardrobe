import {
  authorizeKeyAccess,
  clampExpiresIn,
  normalizeMethod,
  subjectIdFromAvatarId,
  validateObjectKey,
  type OwnershipLookup,
} from '../../supabase/functions/r2-signed-url/scoping';
import { presignR2Url } from '../../supabase/functions/r2-signed-url/sigv4';
import {
  buildCanonicalR2Uri,
  extractR2OrArtifactKey,
} from '../../lib/approach2/r2Storage';
import { supabase } from '../../lib/supabase';
import {
  getHairCardRender,
  resetHairCardSessionState,
} from '../../app/staged/services/hairCardHydration';

function makeLookup(overrides: Partial<OwnershipLookup> = {}): OwnershipLookup {
  return {
    userOwnsSubject: jest.fn(async () => false),
    userOwnsJobOrReference: jest.fn(async () => false),
    userOwnsRender: jest.fn(async () => false),
    ...overrides,
  };
}

describe('r2-signed-url scoping rules', () => {
  const uid = '6ee2c108-1d18-4b95-a1b5-89323407d1a4';
  const otherUid = '15cea000-58b0-4c1b-b2ee-eb45f5ea9a9d';

  test('denies unauthenticated and anonymous callers everywhere', async () => {
    const lookup = makeLookup({ userOwnsSubject: async () => true });
    const noUid = await authorizeKeyAccess({
      uid: '',
      rawKey: `hair_plates/auth_${uid}/buzz@black.png`,
      method: 'GET',
      lookup,
    });
    expect(noUid.allowed).toBe(false);
    expect(noUid.reason).toBe('authentication_required');

    const anon = await authorizeKeyAccess({
      uid,
      isAnonymous: true,
      rawKey: `hair_plates/auth_${uid}/buzz@black.png`,
      method: 'GET',
      lookup,
    });
    expect(anon.allowed).toBe(false);
    expect(anon.reason).toBe('authentication_required');
  });

  test('allows own hair_plates GET and denies cross-user, legacy, and PUT', async () => {
    const lookup = makeLookup();

    const own = await authorizeKeyAccess({
      uid,
      rawKey: `hair_plates/auth_${uid}/buzz@black.png`,
      method: 'GET',
      lookup,
    });
    expect(own.allowed).toBe(true);
    expect(own.normalizedKey).toBe(`hair_plates/auth_${uid}/buzz@black.png`);

    const putOwn = await authorizeKeyAccess({
      uid,
      rawKey: `hair_plates/auth_${uid}/buzz@black.png`,
      method: 'PUT',
      lookup,
    });
    expect(putOwn.allowed).toBe(false);
    expect(putOwn.reason).toBe('hair_plates_read_only');

    const crossUser = await authorizeKeyAccess({
      uid,
      rawKey: `hair_plates/auth_${otherUid}/buzz@black.png`,
      method: 'GET',
      lookup,
    });
    expect(crossUser.allowed).toBe(false);
    expect(crossUser.reason).toBe('hair_plates_uid_mismatch');

    const legacy = await authorizeKeyAccess({
      uid,
      rawKey: 'hair_plates/iclawd/buzz@black.png',
      method: 'GET',
      lookup,
    });
    expect(legacy.allowed).toBe(false);
    expect(legacy.reason).toBe('hair_plates_uid_mismatch');
  });

  test('scopes plates, garments, and outfits strictly to auth_<uid>', async () => {
    const lookup = makeLookup();

    for (const prefix of ['plates', 'garments', 'outfits']) {
      const ok = await authorizeKeyAccess({
        uid,
        rawKey: `${prefix}/auth_${uid}/asset.png`,
        method: 'GET',
        lookup,
      });
      expect(ok.allowed).toBe(true);

      const denied = await authorizeKeyAccess({
        uid,
        rawKey: `${prefix}/auth_${otherUid}/asset.png`,
        method: 'GET',
        lookup,
      });
      expect(denied.allowed).toBe(false);
    }
  });

  test('scopes captures to auth_<uid> or DB-owned approach2_subjects', async () => {
    const lookup = makeLookup({
      userOwnsSubject: jest.fn(async (_u, sid) => sid === 'subj_owned_1'),
    });

    const ownAuthPut = await authorizeKeyAccess({
      uid,
      rawKey: `captures/auth_${uid}/12345_front.jpg`,
      method: 'PUT',
      lookup,
    });
    expect(ownAuthPut.allowed).toBe(true);

    const ownedSubjPut = await authorizeKeyAccess({
      uid,
      rawKey: 'captures/subj_owned_1/12345_garment.jpg',
      method: 'PUT',
      lookup,
    });
    expect(ownedSubjPut.allowed).toBe(true);
    expect(lookup.userOwnsSubject).toHaveBeenCalledWith(uid, 'subj_owned_1');

    const unownedSubj = await authorizeKeyAccess({
      uid,
      rawKey: 'captures/subj_someone_else/12345_garment.jpg',
      method: 'GET',
      lookup,
    });
    expect(unownedSubj.allowed).toBe(false);
    expect(unownedSubj.reason).toBe('captures_subject_not_owned');

    const otherAuth = await authorizeKeyAccess({
      uid,
      rawKey: `captures/auth_${otherUid}/12345_front.jpg`,
      method: 'GET',
      lookup,
    });
    expect(otherAuth.allowed).toBe(false);
    expect(otherAuth.reason).toBe('captures_other_auth_ref_denied');
  });

  test('scopes jobs and renders to GET-only with ownership verification', async () => {
    const lookup = makeLookup({
      userOwnsJobOrReference: jest.fn(async (_u, jobId) => jobId === 'job-owned-1'),
      userOwnsRender: jest.fn(async (_u, key) => key.includes('owned_render')),
    });

    const ownedJobGet = await authorizeKeyAccess({
      uid,
      rawKey: 'jobs/job-owned-1/garment_cutout.png',
      method: 'GET',
      lookup,
    });
    expect(ownedJobGet.allowed).toBe(true);

    const ownedJobPut = await authorizeKeyAccess({
      uid,
      rawKey: 'jobs/job-owned-1/garment_cutout.png',
      method: 'PUT',
      lookup,
    });
    expect(ownedJobPut.allowed).toBe(false);
    expect(ownedJobPut.reason).toBe('jobs_read_only');

    const foreignJobGet = await authorizeKeyAccess({
      uid,
      rawKey: 'jobs/job-foreign-2/garment_cutout.png',
      method: 'GET',
      lookup,
    });
    expect(foreignJobGet.allowed).toBe(false);

    const ownedRenderGet = await authorizeKeyAccess({
      uid,
      rawKey: 'renders/cache/owned_render.png',
      method: 'GET',
      lookup,
    });
    expect(ownedRenderGet.allowed).toBe(true);

    const renderPut = await authorizeKeyAccess({
      uid,
      rawKey: `renders/auth_${uid}/x.png`,
      method: 'PUT',
      lookup,
    });
    expect(renderPut.allowed).toBe(false);
  });

  test('rejects worker/, runpod-logs/, traversal, and malformed keys', async () => {
    const lookup = makeLookup({
      userOwnsSubject: async () => true,
      userOwnsJobOrReference: async () => true,
      userOwnsRender: async () => true,
    });

    const badKeys = [
      'worker/a2_worker_bundle_v106.zip',
      'worker/sub/a2_worker_bundle_v106.zip',
      'runpod-logs/20261226/run.log',
      `hair_plates/auth_${uid}/../auth_${otherUid}/buzz@black.png`,
      `hair_plates/auth_${uid}/%2e%2e/buzz@black.png`,
      `hair_plates/auth_${uid}/buzz@black.png?foo=bar`,
      `/hair_plates/auth_${uid}/buzz@black.png`,
      `hair_plates\\auth_${uid}\\buzz@black.png`,
      'hair_plates/only_two_segments',
      '',
    ];

    for (const badKey of badKeys) {
      const dec = await authorizeKeyAccess({
        uid,
        rawKey: badKey,
        method: 'GET',
        lookup,
      });
      expect(dec.allowed).toBe(false);
    }

    expect(validateObjectKey('worker/a/b.zip').valid).toBe(false);
    expect(clampExpiresIn(10)).toBe(60);
    expect(clampExpiresIn(99999)).toBe(3600);
    expect(clampExpiresIn(undefined)).toBe(900);
    expect(normalizeMethod(undefined)).toBe('GET');
    expect(normalizeMethod('put')).toBe('PUT');
    expect(normalizeMethod('DELETE')).toBeNull();
    expect(subjectIdFromAvatarId('av_subj_abc_123_mode3a')).toBe('subj_abc_123');
  });

  test('presignR2Url produces a valid SigV4 URL with RFC3986 encoding', async () => {
    const url = await presignR2Url({
      accountId: 'testacct123',
      accessKeyId: 'AKIAEXAMPLEKEY',
      secretAccessKey: 'examplesecretkey0000000000',
      bucket: 'ai-wardrobe',
      key: `hair_plates/auth_${uid}/buzz@black.png`,
      method: 'GET',
      expiresIn: 900,
      now: new Date('2026-12-26T23:30:00.000Z'),
    });

    expect(url).toContain(
      `https://testacct123.r2.cloudflarestorage.com/ai-wardrobe/hair_plates/auth_${uid}/buzz%40black.png?`,
    );
    expect(url).toContain('X-Amz-Algorithm=AWS4-HMAC-SHA256');
    expect(url).toContain('X-Amz-Date=20261226T233000Z');
    expect(url).toContain('X-Amz-Expires=900');
    expect(url).toContain('X-Amz-SignedHeaders=host');
    expect(url).toMatch(/X-Amz-Signature=[0-9a-f]{64}$/);
  });

  test('extractR2OrArtifactKey parses r2://, R2 HTTPS, and legacy Supabase URLs', () => {
    const key = `hair_plates/auth_${uid}/buzz@black.png`;
    expect(buildCanonicalR2Uri(key)).toBe(`r2://ai-wardrobe/${key}`);
    expect(extractR2OrArtifactKey(`r2://ai-wardrobe/${key}`)).toBe(key);
    expect(
      extractR2OrArtifactKey(
        `https://acct123.r2.cloudflarestorage.com/ai-wardrobe/hair_plates/auth_${uid}/buzz%40black.png?X-Amz-Signature=abc`,
      ),
    ).toBe(key);
    expect(
      extractR2OrArtifactKey(
        `https://tmcfiscdluwwpkcaeyky.supabase.co/storage/v1/object/public/approach2-artifacts/${key}`,
      ),
    ).toBe(key);
  });
});

describe('hairCardHydration R2-first probe with Supabase fallback', () => {
  const uid = '6ee2c108-1d18-4b95-a1b5-89323407d1a4';
  const userRef = `auth_${uid}`;

  beforeEach(() => {
    resetHairCardSessionState();
    jest.restoreAllMocks();
  });

  test('probes R2 edge function FIRST and skips Supabase storage on hit', async () => {
    const fnProto = Object.getPrototypeOf(supabase.functions);
    const invoke = jest.spyOn(fnProto, 'invoke').mockResolvedValue({
      data: {
        ok: true,
        exists: true,
        url: 'https://acct.r2.cloudflarestorage.com/ai-wardrobe/hair_plates/auth_6ee/buzz%40black.png?X-Amz-Signature=deadbeef',
        key: `hair_plates/${userRef}/buzz@black.png`,
        expiresIn: 900,
        expiresAt: Date.now() + 900_000,
      },
      error: null,
    });
    jest.spyOn(supabase.auth, 'getSession').mockResolvedValue({
      data: { session: { access_token: 'mock-jwt-token', user: { id: uid } } as never },
      error: null,
    });
    const createSignedUrl = jest.fn();
    jest.spyOn(supabase.storage, 'from').mockReturnValue({ createSignedUrl } as never);

    const res = await getHairCardRender(userRef, 'buzz', 'black', { skipMarkerRow: true });
    expect(res.status).toBe('completed');
    expect(res.imageUri).toContain('r2.cloudflarestorage.com');
    expect(invoke).toHaveBeenCalledWith(
      'r2-signed-url',
      expect.objectContaining({
        body: expect.objectContaining({
          key: `hair_plates/${userRef}/buzz@black.png`,
          method: 'GET',
          checkExists: true,
        }),
      }),
    );
    expect(createSignedUrl).not.toHaveBeenCalled();
  });

  test('falls back to Supabase createSignedUrl when R2 probe returns 404 miss', async () => {
    const fnProto = Object.getPrototypeOf(supabase.functions);
    const invoke = jest.spyOn(fnProto, 'invoke').mockResolvedValue({
      data: null,
      error: { message: 'Not Found', context: { status: 404 } } as never,
    });
    jest.spyOn(supabase.auth, 'getSession').mockResolvedValue({
      data: { session: { access_token: 'mock-jwt-token', user: { id: uid } } as never },
      error: null,
    });
    const createSignedUrl = jest.fn(async () => ({
      data: { signedUrl: 'https://tmcfiscdluwwpkcaeyky.supabase.co/storage/v1/object/sign/approach2-artifacts/fallback' },
      error: null,
    }));
    jest.spyOn(supabase.storage, 'from').mockReturnValue({ createSignedUrl } as never);

    const res = await getHairCardRender(userRef, 'waves', 'brown', { skipMarkerRow: true });
    expect(res.status).toBe('completed');
    expect(res.imageUri).toContain('supabase.co/storage/v1/object/sign/');
    expect(invoke).toHaveBeenCalledTimes(1);
    expect(createSignedUrl).toHaveBeenCalledTimes(1);
  });
});
