import React from 'react';
import { fireEvent, render, within } from '@testing-library/react-native';
import AsyncStorage from '@react-native-async-storage/async-storage';
import {
  ANON_RETENTION_DAYS,
  AUTH_GATE_MARKER,
  isAnonRowExpired,
  isTabContentBlockedByAuth,
  resolveAccountOrAnonRef,
  shouldGateGarmentUpload,
  shouldShowTabAuthOverlay,
} from '../../app/staged/services/authGate';
import {
  clearMigratedPairsCache,
  loadAccountWardrobeFromSupabase,
  migrateAnonymousDataToAccount,
} from '../../app/staged/services/anonDataMigration';
import { ClosetStage } from '../../app/staged/screens/ClosetStage';
import { StagedFlowScreen } from '../../app/staged/StagedFlowScreen';
import { useWardrobe, type WardrobeContextValue } from '../../app/staged/state/wardrobeStore';
import { useOptionalAuth } from '../../lib/authContext';
import { supabase } from '../../lib/supabase';
import type { AvatarProfile, DigitizedGarment } from '../../app/staged/types';

jest.mock('expo-camera', () => ({
  CameraView: 'CameraView',
  useCameraPermissions: jest.fn(() => [
    { granted: false },
    jest.fn().mockResolvedValue({ granted: false }),
  ]),
}));

jest.mock('expo-image-picker', () => ({
  launchImageLibraryAsync: jest.fn().mockResolvedValue({ canceled: true, assets: [] }),
}));

jest.mock('../../app/staged/services/stagedPipeline', () => ({
  fetchAvatarLayerAssets: jest.fn().mockResolvedValue([]),
  fetchAvatarPoses: jest.fn().mockResolvedValue([]),
  fetchSubjectJobs: jest.fn().mockResolvedValue([]),
  fetchJobStatus: jest.fn().mockResolvedValue(null),
  runOutfitRenderStage: jest.fn(),
  prewarmOnboardingPod: jest.fn(),
}));

jest.mock('../../app/staged/state/wardrobeStore', () => ({
  useWardrobe: jest.fn(),
}));

jest.mock('../../lib/authContext', () => ({
  useOptionalAuth: jest.fn(),
}));

const mockUseWardrobe = useWardrobe as jest.MockedFunction<typeof useWardrobe>;
const mockUseOptionalAuth = useOptionalAuth as jest.MockedFunction<typeof useOptionalAuth>;

const SAMPLE_AVATAR: AvatarProfile = {
  avatarId: 'av_subj_anon_1_mode3a',
  subjectId: 'subj_anon_1',
  frontImageUrl:
    'https://tmcfiscdluwwpkcaeyky.supabase.co/storage/v1/object/public/approach2-artifacts/captures/subj_anon_1/front.jpg',
  avatarUri:
    'https://tmcfiscdluwwpkcaeyky.supabase.co/storage/v1/object/public/approach2-artifacts/captures/subj_anon_1/twin.png',
  pxPerCm: 4.8,
  createdAt: '2026-12-26T10:00:00Z',
};

const SAMPLE_GARMENT: DigitizedGarment = {
  garmentId: 'g_top_anon_1',
  name: 'Top (M)',
  slot: 'inner_top',
  size: 'M',
  source: 'flat-lay',
  originalImageUri:
    'https://tmcfiscdluwwpkcaeyky.supabase.co/storage/v1/object/public/approach2-artifacts/captures/subj_anon_1/g1.jpg',
  cutoutUri:
    'https://tmcfiscdluwwpkcaeyky.supabase.co/storage/v1/object/public/approach2-artifacts/captures/subj_anon_1/g1_cutout.png',
  createdAt: '2026-12-26T10:05:00Z',
};

function makeAuth(signedIn: boolean) {
  return {
    session: signedIn ? ({ user: { id: 'uid-test-123', email: 'test@example.com' } } as never) : null,
    user: signedIn ? ({ id: 'uid-test-123', email: 'test@example.com' } as never) : null,
    loading: false,
    signIn: jest.fn(),
    signUp: jest.fn(),
    signOut: jest.fn(),
  };
}

function makeStore(overrides: Partial<WardrobeContextValue> = {}): WardrobeContextValue {
  return {
    hydrated: true,
    subjectId: 'subj_anon_1',
    avatar: SAMPLE_AVATAR,
    garments: [SAMPLE_GARMENT],
    activeLayerIds: ['g_top_anon_1'],
    savedOutfits: [],
    graduated: true,
    postGradView: 'closet',
    stageIndex: 4,
    maxUnlockedStage: 4,
    bodyDraft: null,
    garmentDraft: null,
    activeRenderUri: null,
    activeOutfitId: null,
    renderTriggerKey: 0,
    setStageIndex: jest.fn(),
    setBodyDraft: jest.fn(),
    setAvatar: jest.fn(),
    setGarmentDraft: jest.fn(),
    addDigitizedGarment: jest.fn(),
    deleteGarment: jest.fn(),
    deleteSavedOutfit: jest.fn(),
    toggleActiveLayer: jest.fn(),
    setActiveRender: jest.fn(),
    saveCurrentOutfit: jest.fn(),
    startAddAnotherGarment: jest.fn(),
    openComposeReveal: jest.fn(),
    openMirror: jest.fn(),
    returnToCloset: jest.fn(),
    retakeBody: jest.fn(),
    stylePrefs: [],
    onboardingStyleRecord: { selfStyleIds: [], partnerStyleIds: [], onboardCompleted: true },
    setOnboardingStyleRecord: jest.fn(),
    setPostGradView: jest.fn(),
    ...overrides,
  };
}

describe('Auth Gate v1 — pure gate & expiry logic', () => {
  it('requirement 1: first anonymous upload is ungated; second+ anonymous upload is gated; signed-in is always ungated', () => {
    expect(shouldGateGarmentUpload({ isAuthenticated: false, garmentCount: 0 })).toBe(false);
    expect(shouldGateGarmentUpload({ isAuthenticated: false, garmentCount: 1 })).toBe(true);
    expect(shouldGateGarmentUpload({ isAuthenticated: false, garmentCount: 4 })).toBe(true);
    expect(shouldGateGarmentUpload({ isAuthenticated: true, garmentCount: 0 })).toBe(false);
    expect(shouldGateGarmentUpload({ isAuthenticated: true, garmentCount: 1 })).toBe(false);
    expect(shouldGateGarmentUpload({ isAuthenticated: true, garmentCount: 12 })).toBe(false);
  });

  it('requirement 3: tab auth overlays show on Closet and Favorites while signed out, and disappear when signed in', () => {
    expect(shouldShowTabAuthOverlay(false, 'closet')).toBe(true);
    expect(shouldShowTabAuthOverlay(false, 'favorites')).toBe(true);
    expect(shouldShowTabAuthOverlay(false, 'mirror')).toBe(false);

    expect(shouldShowTabAuthOverlay(true, 'closet')).toBe(false);
    expect(shouldShowTabAuthOverlay(true, 'favorites')).toBe(false);
    expect(shouldShowTabAuthOverlay(true, 'mirror')).toBe(false);

    // Closet browsing stays non-blocking; Favorites content is gated behind sign-in
    expect(isTabContentBlockedByAuth(false, 'closet')).toBe(false);
    expect(isTabContentBlockedByAuth(false, 'favorites')).toBe(true);
    expect(isTabContentBlockedByAuth(true, 'favorites')).toBe(false);
  });

  it('identity scoping resolves auth_<uid> first, else anonymous subjectId', () => {
    expect(resolveAccountOrAnonRef('uid-99', 'subj_old')).toBe('auth_uid-99');
    expect(resolveAccountOrAnonRef(null, 'subj_old')).toBe('subj_old');
    expect(resolveAccountOrAnonRef(undefined, '')).toBe('anon_unknown_user');
  });

  it('requirement 4: 7-day anonymous expiry flags >7d anon rows only and never expires owned or fresh rows', () => {
    const now = new Date('2026-12-26T18:00:00Z');
    const eightDaysAgo = new Date(now.getTime() - 8 * 24 * 60 * 60 * 1000).toISOString();
    const sixDaysAgo = new Date(now.getTime() - 6 * 24 * 60 * 60 * 1000).toISOString();

    expect(ANON_RETENTION_DAYS).toBe(7);
    // 8-day-old anonymous row -> EXPIRED
    expect(isAnonRowExpired({ user_id: null, created_at: eightDaysAgo }, now)).toBe(true);
    // 6-day-old anonymous row -> NOT expired
    expect(isAnonRowExpired({ user_id: null, created_at: sixDaysAgo }, now)).toBe(false);
    // 8-day-old claimed/registered row -> NEVER expires
    expect(isAnonRowExpired({ user_id: 'uid-owner', created_at: eightDaysAgo }, now)).toBe(false);
  });
});

describe('Auth Gate v1 — anonymous data migration helper', () => {
  beforeEach(async () => {
    jest.clearAllMocks();
    (AsyncStorage.getItem as jest.Mock).mockResolvedValue(null);
    (AsyncStorage.setItem as jest.Mock).mockResolvedValue(undefined);
    await clearMigratedPairsCache();
  });

  it('migrates anon avatar + garments via migrate-anon-data Edge Function and rewrites URIs to signed auth URLs', async () => {
    jest.spyOn(supabase.auth, 'getSession').mockResolvedValueOnce({
      data: { session: { access_token: 'tok-abc', user: { id: 'uid-new-1' } } as never },
      error: null,
    });
    const invokeSpy = jest.fn().mockResolvedValueOnce({
      data: {
        ok: true,
        storage_copied: 2,
        storage_removed: 2,
        rewritten_uris: {
          [SAMPLE_AVATAR.avatarUri]:
            'https://tmcfiscdluwwpkcaeyky.supabase.co/storage/v1/object/public/approach2-artifacts/plates/auth_uid-new-1/twin.png',
          [SAMPLE_GARMENT.cutoutUri]:
            'https://tmcfiscdluwwpkcaeyky.supabase.co/storage/v1/object/public/approach2-artifacts/garments/auth_uid-new-1/g1_cutout.png',
        },
        signed_uris: {
          [SAMPLE_AVATAR.avatarUri]: 'https://signed.example/plates/auth_uid-new-1/twin.png?token=s1',
          [SAMPLE_GARMENT.cutoutUri]:
            'https://signed.example/garments/auth_uid-new-1/g1_cutout.png?token=s2',
        },
      },
      error: null,
    });
    const fnGetter = jest
      .spyOn(supabase, 'functions', 'get')
      .mockReturnValue({ invoke: invokeSpy } as never);

    const res = await migrateAnonymousDataToAccount({
      userId: 'uid-new-1',
      anonSubjectId: 'subj_anon_1',
      avatar: SAMPLE_AVATAR,
      garments: [SAMPLE_GARMENT],
    });

    expect(res.migrated).toBe(true);
    expect(res.method).toBe('edge_function');
    expect(res.authRef).toBe('auth_uid-new-1');
    expect(res.storageCopied).toBe(2);
    expect(res.storageRemoved).toBe(2);
    expect(res.updatedAvatar?.avatarUri).toBe(
      'https://signed.example/plates/auth_uid-new-1/twin.png?token=s1',
    );
    expect(res.updatedGarments[0].cutoutUri).toBe(
      'https://signed.example/garments/auth_uid-new-1/g1_cutout.png?token=s2',
    );
    expect(invokeSpy).toHaveBeenCalledWith(
      'migrate-anon-data',
      expect.objectContaining({
        body: expect.objectContaining({
          anon_subject_id: 'subj_anon_1',
          garment_ids: ['g_top_anon_1'],
        }),
      }),
    );
    fnGetter.mockRestore();
  });

  it('falls back to claim_anonymous_data RPC if Edge Function fails', async () => {
    jest.spyOn(supabase.auth, 'getSession').mockResolvedValueOnce({
      data: { session: { access_token: 'tok-abc', user: { id: 'uid-new-2' } } as never },
      error: null,
    });
    const fnGetter = jest.spyOn(supabase, 'functions', 'get').mockReturnValue({
      invoke: jest.fn().mockResolvedValueOnce({ data: null, error: { message: 'edge offline' } }),
    } as never);
    const rpcSpy = jest.spyOn(supabase, 'rpc').mockResolvedValueOnce({
      data: { subjects_claimed: 1 },
      error: null,
    } as never);

    const res = await migrateAnonymousDataToAccount({
      userId: 'uid-new-2',
      anonSubjectId: 'subj_anon_1',
      avatar: SAMPLE_AVATAR,
      garments: [SAMPLE_GARMENT],
    });

    expect(res.migrated).toBe(true);
    expect(res.method).toBe('rpc_fallback');
    expect(rpcSpy).toHaveBeenCalledWith(
      'claim_anonymous_data',
      expect.objectContaining({
        p_anon_subject_id: 'subj_anon_1',
        p_garment_ids: ['g_top_anon_1'],
      }),
    );
    fnGetter.mockRestore();
    rpcSpy.mockRestore();
  });

  it('skips migration when subjectId is already auth-scoped', async () => {
    const res = await migrateAnonymousDataToAccount({
      userId: 'uid-new-3',
      anonSubjectId: 'auth_uid-new-3',
      avatar: SAMPLE_AVATAR,
      garments: [SAMPLE_GARMENT],
    });
    expect(res.migrated).toBe(false);
    expect(res.skipped).toBe(true);
    expect(res.method).toBe('skipped');
  });

  it('loadAccountWardrobeFromSupabase queries own approach2_subjects + approach2_garments by user_id', async () => {
    const fromSpy = jest.spyOn(supabase, 'from').mockImplementation((table: string) => {
      if (table === 'approach2_subjects') {
        return {
          select: () => ({
            eq: () => ({
              order: () => ({
                limit: async () => ({
                  data: [
                    {
                      subject_id: 'subj_migrated',
                      avatar_id: 'av_migrated',
                      avatar_preview_uri: 'https://cdn.example.com/avatar.png',
                      px_per_cm: 4.9,
                      updated_at: '2026-12-26T12:00:00Z',
                    },
                  ],
                  error: null,
                }),
              }),
            }),
          }),
        } as never;
      }
      return {
        select: () => ({
          eq: () => ({
            order: () => ({
              limit: async () => ({
                data: [
                  {
                    garment_id: 'g_owned_1',
                    name: 'Blue Shirt (M)',
                    slot: 'inner_top',
                    size_label: 'M',
                    cutout_uri: 'https://cdn.example.com/shirt.png',
                    created_at: '2026-12-26T12:01:00Z',
                  },
                ],
                error: null,
              }),
            }),
          }),
        }),
      } as never;
    });

    const loaded = await loadAccountWardrobeFromSupabase('uid-test-123');
    expect(loaded.avatar?.subjectId).toBe('subj_migrated');
    expect(loaded.garments).toHaveLength(1);
    expect(loaded.garments[0].garmentId).toBe('g_owned_1');
    fromSpy.mockRestore();
  });
});

describe('Auth Gate v1 — UI upload gate & Closet/Favorites CTA overlays', () => {
  beforeEach(() => {
    jest.clearAllMocks();
  });

  it('shows non-blocking CTA banner on Closet + blocking CTA overlay on Favorites while signed out, and hides both when signed in', async () => {
    const onOpenAuth = jest.fn();
    mockUseOptionalAuth.mockReturnValue(makeAuth(false));
    mockUseWardrobe.mockReturnValue(makeStore());

    const screen = await render(<ClosetStage onOpenAuth={onOpenAuth} />);

    // Closet: banner visible with Auth Gate v1 marker AND garment card still browsable
    const closetOverlay = screen.getByTestId('closet-auth-cta-overlay');
    expect(within(closetOverlay).getByText(AUTH_GATE_MARKER)).toBeTruthy();
    expect(screen.getByTestId('garment-card-g_top_anon_1')).toBeTruthy();

    await fireEvent.press(screen.getByTestId('closet-auth-signin-btn'));
    expect(onOpenAuth).toHaveBeenCalledWith('login', 'closet_cta');

    // Switch to Favorites: blocking overlay visible
    await fireEvent.press(screen.getByTestId('tab-favorites'));
    const favOverlay = screen.getByTestId('favorites-auth-cta-overlay');
    expect(within(favOverlay).getByText(AUTH_GATE_MARKER)).toBeTruthy();
    await fireEvent.press(screen.getByTestId('favorites-auth-signup-btn'));
    expect(onOpenAuth).toHaveBeenCalledWith('signup', 'favorites_cta');

    // Now signed in: both overlays dismissed
    mockUseOptionalAuth.mockReturnValue(makeAuth(true));
    await screen.rerender(<ClosetStage onOpenAuth={onOpenAuth} />);
    expect(screen.queryByTestId('favorites-auth-cta-overlay')).toBeNull();
    await fireEvent.press(screen.getByTestId('tab-closet'));
    expect(screen.queryByTestId('closet-auth-cta-overlay')).toBeNull();
  });

  it('redirects 2nd garment upload attempt to LoginScreen when signed out, while allowing 1st upload when 0 garments exist', async () => {
    const setPostGradView = jest.fn();
    const startAddAnotherGarment = jest.fn();
    mockUseOptionalAuth.mockReturnValue(makeAuth(false));

    // With 1 existing garment -> Add garment triggers redirect to account (LoginScreen)
    mockUseWardrobe.mockReturnValue(
      makeStore({ garments: [SAMPLE_GARMENT], setPostGradView, startAddAnotherGarment }),
    );
    const flow1 = await render(<StagedFlowScreen />);
    await fireEvent.press(flow1.getByTestId('closet-add-garment-cta'));
    expect(setPostGradView).toHaveBeenCalledWith('account');
    expect(startAddAnotherGarment).not.toHaveBeenCalled();

    // With 0 garments -> Add garment stays UNGATED
    setPostGradView.mockClear();
    mockUseWardrobe.mockReturnValue(
      makeStore({ garments: [], setPostGradView, startAddAnotherGarment }),
    );
    const flow0 = await render(<StagedFlowScreen />);
    await fireEvent.press(flow0.getByTestId('closet-add-garment-cta'));
    expect(startAddAnotherGarment).toHaveBeenCalledTimes(1);
    expect(setPostGradView).not.toHaveBeenCalledWith('account');

    // Signed in with 1 garment -> Add garment stays UNGATED
    startAddAnotherGarment.mockClear();
    mockUseOptionalAuth.mockReturnValue(makeAuth(true));
    mockUseWardrobe.mockReturnValue(
      makeStore({ garments: [SAMPLE_GARMENT], setPostGradView, startAddAnotherGarment }),
    );
    const flowAuthed = await render(<StagedFlowScreen />);
    await fireEvent.press(flowAuthed.getByTestId('closet-add-garment-cta'));
    expect(startAddAnotherGarment).toHaveBeenCalledTimes(1);
  });
});
