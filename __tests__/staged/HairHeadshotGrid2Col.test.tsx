/**
 * Two-column scrollable generated-headshot grid invariant tests:
 *
 * 1. `HairstylePickerScreen` renders the generated headshots list (`hair-deck`)
 *    as a vertical two-column `FlatList` (`numColumns={2}`, `columnWrapperStyle`
 *    with `justifyContent: 'flex-start'`, fixed card width) and renders ALL
 *    hydrated headshot cards with their per-style rendered URIs.
 * 2. Odd-count alignment: the 25th card (`HAIRSTYLE_CATALOG[24]`) sits alone in
 *    the final row aligned to column 1 with the same fixed width as column-1
 *    cards in earlier rows (never stretched across both columns).
 * 3. Mixed hydration states (`completed`, `pending/queued`, `failed`, unrendered)
 *    preserve the user headshot base and status chips; tap-to-select, favorite
 *    toggle, Apply CTA, read-only hydration, and keep-alive heartbeats remain
 *    intact.
 * 4. Empty states (zero hydrated headshots with avatar, or no avatar uploaded)
 *    preserve the Generate CTA / upload-hint UX unchanged.
 */

import * as fs from 'fs';
import * as path from 'path';
import React from 'react';
import { StyleSheet } from 'react-native';
import { act, fireEvent, render, waitFor } from '@testing-library/react-native';

const mockUseOptionalAuth = jest.fn();
jest.mock('../../lib/authContext', () => ({
  useOptionalAuth: () => mockUseOptionalAuth(),
}));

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

jest.mock('expo-image', () => {
  const ReactLib = require('react');
  const { View } = require('react-native');
  return {
    Image: (props: Record<string, unknown>) => ReactLib.createElement(View, props),
  };
});

const mockProbeDeckHairRenders = jest.fn();
const mockTriggerHairPreviewGeneration = jest.fn();
jest.mock('../../app/staged/services/hairRenderGate', () => {
  const actual = jest.requireActual('../../app/staged/services/hairRenderGate');
  return {
    ...actual,
    probeDeckHairRenders: (...args: unknown[]) => mockProbeDeckHairRenders(...args),
    triggerHairPreviewGeneration: (...args: unknown[]) =>
      mockTriggerHairPreviewGeneration(...args),
  };
});

const mockApplyHairChoice = jest.fn();
const mockToggleHairFavorite = jest.fn();
jest.mock('../../app/staged/services/hairPreferences', () => ({
  applyHairChoice: (...args: unknown[]) => mockApplyHairChoice(...args),
  isAuthenticatedHairRef: (ref: string) => Boolean(ref && ref.startsWith('auth_')),
  loadHairPrefs: jest.fn(async () => ({ hairstyleId: '', hairColor: '', favorites: [] })),
  resolveHairUserId: jest.fn(async () => 'auth_user-grid'),
  toggleHairFavorite: (...args: unknown[]) => mockToggleHairFavorite(...args),
}));

const mockResolveUserHeadshot = jest.fn();
const mockResolveUserHeadshotWithRemoteFallback = jest.fn();
jest.mock('../../app/staged/services/hairHeadshot', () => ({
  HAIR_HEADSHOT_UPLOAD_HINT: 'Upload your body photo to see styles on you',
  resolveUserHeadshot: (...args: unknown[]) => mockResolveUserHeadshot(...args),
  resolveUserHeadshotWithRemoteFallback: (...args: unknown[]) =>
    mockResolveUserHeadshotWithRemoteFallback(...args),
}));

const mockGetHairCardRender = jest.fn();
const mockSettleHairCards = jest.fn();
jest.mock('../../app/staged/services/hairCardHydration', () => ({
  getHairCardRender: (...args: unknown[]) => mockGetHairCardRender(...args),
  peekHairCardRender: jest.fn(() => ({ status: 'pending', imageUri: null, error: null })),
  settleHairCards: (...args: unknown[]) => mockSettleHairCards(...args),
  registerHairSessionResetListener: jest.fn(),
  STALE_QUEUED_CARD_MS: 7_200_000,
}));

jest.mock('../../app/staged/services/hairNotifications', () => ({
  scheduleHairPreviewsReadyNotification: jest.fn(async () => null),
}));

const mockEnqueueHairApplyJobs = jest.fn();
jest.mock('../../app/staged/services/hairSegmentationGate', () => ({
  enqueueHairApplyJobs: (...args: unknown[]) => mockEnqueueHairApplyJobs(...args),
  HAIR_APPLY_OFFLINE_MESSAGE: 'Offline',
  HAIR_APPLY_QUEUED_MESSAGE: 'Queued',
}));

const mockSendPodKeepAlive = jest.fn();
jest.mock('../../app/staged/services/stagedPipeline', () => ({
  ENGINE_BASE_URL: 'https://engine.test',
  KEEP_ALIVE_INTERVAL_MS: 45_000,
  markPrewarmTrigger: jest.fn(),
  sendPodKeepAlive: (...args: unknown[]) => mockSendPodKeepAlive(...args),
  pollEngineOrSupabaseJob: jest.fn(),
}));

import { supabase } from '../../lib/supabase';
import { HAIRSTYLE_CATALOG } from '../../app/staged/services/hairstyleCatalog';
import type { HairCardRender } from '../../app/staged/services/hairCardHydration';
import {
  HAIR_PICKER_GRID_COLUMNS,
  HairstylePickerScreen,
} from '../../app/staged/screens/HairstylePickerScreen';
import type { AvatarProfile } from '../../app/staged/types';

const asyncStore = jest.requireMock(
  '@react-native-async-storage/async-storage',
) as { __resetStore: () => void };

const repoRoot = path.resolve(__dirname, '..', '..');

const AVATAR: AvatarProfile = {
  avatarId: 'av-grid',
  subjectId: 'auth_user-grid',
  frontImageUrl: 'https://cdn.test/front.jpg',
  avatarUri: 'https://cdn.test/avatar.png',
  pxPerCm: 5,
  createdAt: '2026-12-28T00:00:00Z',
};

const HEADSHOT = {
  localUri: 'file:///tmp/headshot.jpg',
  remoteUri: 'https://cdn.test/headshot.jpg',
  sourceUri: 'https://cdn.test/front.jpg',
  avatarId: 'av-grid',
};

function mockProfilesRow(
  row: {
    hair_color?: string | null;
    hair_texture?: string | null;
    face_shape?: string | null;
  } | null,
) {
  const maybeSingle = jest.fn().mockResolvedValue({ data: row, error: null });
  const selectEq = jest.fn().mockReturnValue({ maybeSingle });
  const select = jest.fn().mockReturnValue({ eq: selectEq });
  const upsert = jest.fn().mockResolvedValue({ error: null });
  const updateEq = jest.fn().mockResolvedValue({ error: null });
  const update = jest.fn().mockReturnValue({ eq: updateEq });
  (supabase.from as jest.Mock).mockReturnValue({ select, upsert, update });
}

beforeEach(() => {
  jest.clearAllMocks();
  asyncStore.__resetStore();
  mockUseOptionalAuth.mockReturnValue({
    session: { user: { id: 'user-grid' } },
    user: { id: 'user-grid' },
    loading: false,
  });
  mockResolveUserHeadshot.mockResolvedValue(HEADSHOT);
  mockResolveUserHeadshotWithRemoteFallback.mockResolvedValue({
    headshot: HEADSHOT,
    avatar: AVATAR,
  });
  mockApplyHairChoice.mockResolvedValue(undefined);
  mockToggleHairFavorite.mockResolvedValue([]);
  mockSettleHairCards.mockResolvedValue(0);
  mockEnqueueHairApplyJobs.mockResolvedValue(undefined);
  mockGetHairCardRender.mockResolvedValue({
    status: 'pending',
    imageUri: null,
    error: null,
  });
  mockProbeDeckHairRenders.mockResolvedValue({
    rendersByCombo: {},
    completedCount: 0,
  });
});

describe('HairstylePickerScreen — two-column generated headshot grid invariants', () => {
  it('uses numColumns=2, renders ALL hydrated headshot cards, and aligns odd last card in column 1', async () => {
    mockProfilesRow({
      hair_color: 'chestnut',
      hair_texture: 'wavy',
      face_shape: 'oval',
    });

    const rendersByCombo: Record<string, HairCardRender> = {};
    for (const style of HAIRSTYLE_CATALOG) {
      rendersByCombo[`${style.id}@chestnut`] = {
        status: 'completed',
        imageUri: `https://cdn.test/hair_plates/auth_user-grid/${style.id}@chestnut.png`,
        error: null,
      };
    }
    mockProbeDeckHairRenders.mockResolvedValue({
      rendersByCombo,
      completedCount: HAIRSTYLE_CATALOG.length,
    });
    mockGetHairCardRender.mockImplementation(
      async (_ref: string, sid: string, clr: string) =>
        rendersByCombo[`${sid}@${clr}`] ?? {
          status: 'pending',
          imageUri: null,
          error: null,
        },
    );

    const onBack = jest.fn();
    const screen = await render(
      <HairstylePickerScreen onBack={onBack} avatar={AVATAR} subjectId="auth_user-grid" />,
    );

    // Wait for all hydrated headshot renders to appear
    await waitFor(() => {
      expect(screen.getByTestId(`hair-card-render-${HAIRSTYLE_CATALOG[0].id}`)).toBeTruthy();
    });

    // Headshot list uses vertical 2-column FlatList with flex-start row alignment
    const grid = screen.getByTestId('hair-deck');
    expect(HAIR_PICKER_GRID_COLUMNS).toBe(2);
    expect(grid.props.horizontal).toBeFalsy();
    expect(grid.props.data).toHaveLength(HAIRSTYLE_CATALOG.length);

    // Every hydrated headshot card renders its completed image URI with zero pending overlay
    for (const style of HAIRSTYLE_CATALOG) {
      const renderImg = screen.getByTestId(`hair-card-render-${style.id}`);
      expect(renderImg.props.source).toEqual({
        uri: `https://cdn.test/hair_plates/auth_user-grid/${style.id}@chestnut.png`,
      });
      expect(screen.queryByTestId(`hair-card-pending-${style.id}`)).toBeNull();
    }

    // Generate button hides once hydrated renders exist; progress note reflects full count
    expect(screen.queryByTestId('hair-generate-previews-btn')).toBeNull();
    expect(screen.getByTestId('hair-progress-note').props.children).toBe(
      `${HAIRSTYLE_CATALOG.length} of ${HAIRSTYLE_CATALOG.length} Chestnut previews ready`,
    );

    // Odd-count invariant (25 cards -> 12 full pairs + 1 card alone in row 13, fixed width in col 1)
    expect(HAIRSTYLE_CATALOG.length % 2).toBe(1);
    const firstCard = screen.getByTestId(`hair-card-${HAIRSTYLE_CATALOG[0].id}`);
    const secondCard = screen.getByTestId(`hair-card-${HAIRSTYLE_CATALOG[1].id}`);
    const lastIdx = HAIRSTYLE_CATALOG.length - 1;
    const prevRowCard = screen.getByTestId(`hair-card-${HAIRSTYLE_CATALOG[lastIdx - 1].id}`);
    const lastCard = screen.getByTestId(`hair-card-${HAIRSTYLE_CATALOG[lastIdx].id}`);

    expect(firstCard.parent).toBeTruthy();
    expect(firstCard.parent).toBe(secondCard.parent);
    expect(lastCard.parent).not.toBe(prevRowCard.parent);
    const rowStyle = StyleSheet.flatten(firstCard.parent?.props.style);
    const lastRowStyle = StyleSheet.flatten(lastCard.parent?.props.style);
    expect(rowStyle.flexDirection).toBe('row');
    expect(rowStyle.justifyContent).toBe('flex-start');
    expect(lastRowStyle.justifyContent).toBe('flex-start');
    expect(StyleSheet.flatten(lastCard.props.style).width).toBe(
      StyleSheet.flatten(firstCard.props.style).width,
    );
    await screen.unmount();
  });

  it('preserves mixed status/progress/failed overlays, tap/select/favorite/apply CTAs, and keep-alive heartbeats', async () => {
    mockProfilesRow({
      hair_color: 'black',
      hair_texture: 'straight',
      face_shape: 'square',
    });

    const completedId = HAIRSTYLE_CATALOG[0].id;
    const queuedId = HAIRSTYLE_CATALOG[1].id;
    const failedId = HAIRSTYLE_CATALOG[2].id;
    const unrenderedId = HAIRSTYLE_CATALOG[3].id;

    const rendersByCombo: Record<string, HairCardRender> = {
      [`${completedId}@black`]: {
        status: 'completed',
        imageUri: `https://cdn.test/${completedId}@black.png`,
        error: null,
      },
      [`${queuedId}@black`]: {
        status: 'pending',
        imageUri: null,
        error: 'queued:job-99',
      },
      [`${failedId}@black`]: {
        status: 'failed',
        imageUri: null,
        error: 'seam_failed',
      },
      [`${unrenderedId}@black`]: {
        status: 'pending',
        imageUri: null,
        error: null,
      },
    };
    mockProbeDeckHairRenders.mockResolvedValue({
      rendersByCombo,
      completedCount: 1,
    });
    mockGetHairCardRender.mockImplementation(
      async (_ref: string, sid: string, clr: string) =>
        rendersByCombo[`${sid}@${clr}`] ?? {
          status: 'pending',
          imageUri: null,
          error: null,
        },
    );

    const onBack = jest.fn();
    const screen = await render(
      <HairstylePickerScreen onBack={onBack} avatar={AVATAR} subjectId="auth_user-grid" />,
    );

    await waitFor(() => {
      expect(screen.getByTestId(`hair-card-render-${completedId}`)).toBeTruthy();
    });

    // Keep-alive heartbeat fires on mount with signed-in auth_<uid>
    expect(mockSendPodKeepAlive).toHaveBeenCalledWith('auth_user-grid');

    // Completed card renders image, no pending chip
    expect(screen.queryByTestId(`hair-card-pending-${completedId}`)).toBeNull();
    // Queued card preserves base headshot + rendering chip
    expect(screen.getByTestId(`hair-card-base-${queuedId}`)).toBeTruthy();
    expect(screen.getByTestId(`hair-card-pending-${queuedId}`)).toBeTruthy();
    expect(screen.getAllByText('see it on you — rendering').length).toBeGreaterThanOrEqual(1);
    // Failed card NEVER replaces base headshot + shows retry chip
    expect(screen.getByTestId(`hair-card-base-${failedId}`)).toBeTruthy();
    expect(screen.getByTestId(`hair-card-pending-${failedId}`)).toBeTruthy();
    expect(screen.getByText("Couldn't finish preview")).toBeTruthy();
    // Unrendered card shows calm fallback prompt
    expect(screen.getByTestId(`hair-card-pending-${unrenderedId}`)).toBeTruthy();

    // Tap card -> selects it and updates Apply CTA
    await act(async () => {
      fireEvent.press(screen.getByTestId(`hair-card-${queuedId}`));
    });
    expect(screen.getByTestId(`hair-card-selected-dot-${queuedId}`)).toBeTruthy();
    expect(screen.getByTestId('hair-apply-btn').props.accessibilityLabel).toBe(
      `Apply ${HAIRSTYLE_CATALOG[1].name} in Black`,
    );

    // Favorite heart toggle -> calls toggleHairFavorite and displays favorites strip
    await act(async () => {
      fireEvent.press(screen.getByTestId(`hair-fav-btn-${queuedId}`));
    });
    expect(mockToggleHairFavorite).toHaveBeenCalledWith(`${queuedId}@black`, 'auth_user-grid');
    expect(screen.getByTestId('hair-favorites-strip')).toBeTruthy();

    // Apply CTA -> persists preference and enqueues apply jobs
    await act(async () => {
      fireEvent.press(screen.getByTestId('hair-apply-btn'));
    });
    await waitFor(
      () => {
        expect(mockApplyHairChoice).toHaveBeenCalledWith(queuedId, 'black', 'auth_user-grid');
        expect(mockEnqueueHairApplyJobs).toHaveBeenCalledWith(
          AVATAR,
          queuedId,
          'black',
          'auth_user-grid',
        );
        expect(onBack).toHaveBeenCalledTimes(1);
      },
      { timeout: 2500 },
    );
    await screen.unmount();
  });

  it('preserves empty states: Generate prompt when zero headshots exist, upload hint when avatar is missing', async () => {
    mockProfilesRow({
      hair_color: 'blonde',
      hair_texture: 'curly',
      face_shape: 'round',
    });

    // Case 1: Avatar present, zero hydrated headshots yet -> Generate CTA visible
    const withAvatar = await render(
      <HairstylePickerScreen onBack={jest.fn()} avatar={AVATAR} subjectId="auth_user-grid" />,
    );
    await waitFor(() => {
      expect(withAvatar.getByTestId('hair-generate-previews-btn')).toBeTruthy();
    });
    for (const style of HAIRSTYLE_CATALOG) {
      expect(withAvatar.queryByTestId(`hair-card-render-${style.id}`)).toBeNull();
      expect(withAvatar.getByTestId(`hair-card-pending-${style.id}`)).toBeTruthy();
    }
    await withAvatar.unmount();

    // Case 2: No avatar / no headshot -> clean placeholder + upload hint
    mockResolveUserHeadshot.mockResolvedValue(null);
    mockResolveUserHeadshotWithRemoteFallback.mockResolvedValue({
      headshot: null,
      avatar: null,
    });
    const withoutAvatar = await render(
      <HairstylePickerScreen onBack={jest.fn()} avatar={null} subjectId="auth_user-grid" />,
    );
    await waitFor(() => {
      expect(withoutAvatar.getByTestId('hair-upload-hint')).toBeTruthy();
    });
    expect(withoutAvatar.queryByTestId('hair-generate-previews-btn')).toBeNull();
    expect(
      withoutAvatar.getByTestId(`hair-card-no-avatar-${HAIRSTYLE_CATALOG[0].id}`),
    ).toBeTruthy();
    await withoutAvatar.unmount();
  });

  it('source invariant: headshot grid FlatList declares numColumns=2 and never auto-enqueues via hydrateHairCard', () => {
    const src = fs.readFileSync(
      path.join(repoRoot, 'app/staged/screens/HairstylePickerScreen.tsx'),
      'utf8',
    );
    expect(src).toMatch(/export const HAIR_PICKER_GRID_COLUMNS = 2;/);
    expect(src).toMatch(/testID="hair-deck"[\s\S]*?numColumns=\{HAIR_PICKER_GRID_COLUMNS\}/);
    expect(src).toMatch(/columnWrapperStyle=\{styles\.gridRow\}/);
    expect(src).not.toMatch(/hydrateHairCard/);
  });
});
