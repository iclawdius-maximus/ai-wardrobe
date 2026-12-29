/**
 * Hairstyle face-shape recommendation map + two-column grid UI tests:
 *
 * 1. Recommendation map integrity:
 *    - Covers all 7 face shapes (`FACE_SHAPE_OPTIONS`) with exact ordered, deduped lists.
 *    - Every recommended hairstyle id exists in `features/hairstyles/hairstyle_catalog.json`,
 *      `assets/catalog/hairstyle_catalog.json`, and `HAIRSTYLE_CATALOG`.
 *    - Pure app-side metadata (zero outfitGen / outfit_render / DB writes).
 * 2. Two-column scrollable grid invariants:
 *    - `HairstylePickerScreen` renders a vertical `FlatList` with `numColumns={2}`
 *      displaying ALL 25 catalog styles.
 *    - Styles matching `profiles.face_shape` display a visible "Recommended" badge
 *      at the top of the card; non-matching styles do not.
 *    - When no `face_shape` is set, zero badges render and the grid remains fully usable.
 *    - Tapping a card selects that style for Apply / color selection while preserving
 *      questionnaire gating and Q1 color-scoped preview generation.
 */

import * as fs from 'fs';
import * as path from 'path';
import React from 'react';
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

jest.mock('../../app/staged/services/hairPreferences', () => ({
  applyHairChoice: jest.fn(async () => undefined),
  isAuthenticatedHairRef: (ref: string) => Boolean(ref && ref.startsWith('auth_')),
  loadHairPrefs: jest.fn(async () => ({ hairstyleId: '', hairColor: '', favorites: [] })),
  resolveHairUserId: jest.fn(async () => 'auth_user-rec'),
  toggleHairFavorite: jest.fn(async () => []),
}));

jest.mock('../../app/staged/services/hairHeadshot', () => ({
  HAIR_HEADSHOT_UPLOAD_HINT: 'Upload a photo',
  resolveUserHeadshot: jest.fn(async () => ({
    localUri: 'file:///tmp/headshot.jpg',
    remoteUri: 'https://cdn.test/headshot.jpg',
    sourceUri: 'https://cdn.test/front.jpg',
    avatarId: 'av-rec',
  })),
  resolveUserHeadshotWithRemoteFallback: jest.fn(async () => ({
    headshot: {
      localUri: 'file:///tmp/headshot.jpg',
      remoteUri: 'https://cdn.test/headshot.jpg',
      sourceUri: 'https://cdn.test/front.jpg',
      avatarId: 'av-rec',
    },
    avatar: null,
  })),
}));

jest.mock('../../app/staged/services/hairCardHydration', () => ({
  getHairCardRender: jest.fn(async () => ({ status: 'pending', imageUri: null, error: null })),
  peekHairCardRender: jest.fn(() => ({ status: 'pending', imageUri: null, error: null })),
  settleHairCards: jest.fn(async () => 0),
  registerHairSessionResetListener: jest.fn(),
  STALE_QUEUED_CARD_MS: 7_200_000,
}));

jest.mock('../../app/staged/services/hairNotifications', () => ({
  scheduleHairPreviewsReadyNotification: jest.fn(async () => null),
}));

jest.mock('../../app/staged/services/hairSegmentationGate', () => ({
  enqueueHairApplyJobs: jest.fn(async () => undefined),
  HAIR_APPLY_OFFLINE_MESSAGE: 'Offline',
  HAIR_APPLY_QUEUED_MESSAGE: 'Queued',
}));

jest.mock('../../app/staged/services/stagedPipeline', () => ({
  ENGINE_BASE_URL: 'https://engine.test',
  KEEP_ALIVE_INTERVAL_MS: 45_000,
  markPrewarmTrigger: jest.fn(),
  sendPodKeepAlive: jest.fn(),
  pollEngineOrSupabaseJob: jest.fn(),
}));

import { supabase } from '../../lib/supabase';
import { HAIRSTYLE_CATALOG } from '../../app/staged/services/hairstyleCatalog';
import { FACE_SHAPE_OPTIONS, type FaceShape } from '../../app/staged/services/hairQuestionnaire';
import {
  FACE_SHAPE_RECOMMENDATIONS,
  RECOMMENDED_BADGE_LABEL,
  getRecommendedHairstyleSet,
  getRecommendedHairstylesForFaceShape,
  isHairstyleRecommendedForFaceShape,
} from '../../app/staged/services/hairRecommendations';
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
  avatarId: 'av-rec',
  subjectId: 'auth_user-rec',
  frontImageUrl: 'https://cdn.test/front.jpg',
  avatarUri: 'https://cdn.test/avatar.png',
  pxPerCm: 5,
  createdAt: '2026-12-28T00:00:00Z',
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
    session: { user: { id: 'user-rec' } },
    user: { id: 'user-rec' },
    loading: false,
  });
  mockProbeDeckHairRenders.mockResolvedValue({ rendersByCombo: {}, completedCount: 0 });
  mockTriggerHairPreviewGeneration.mockResolvedValue({
    segmentQueued: true,
    segmentJobId: 'seg-rec-1',
    alreadySegmented: false,
    targetColor: 'chestnut',
    targetColors: ['chestnut'],
    combosAttempted: [],
    combosQueued: [],
    combosCompleted: [],
    rendersByCombo: {},
    allFailed: false,
  });
});

describe('FACE_SHAPE_RECOMMENDATIONS catalog integrity', () => {
  it('defines exact deduped recommendation lists for all 7 face shapes', () => {
    expect(Object.keys(FACE_SHAPE_RECOMMENDATIONS).sort()).toEqual(
      [...FACE_SHAPE_OPTIONS].sort(),
    );
    expect(FACE_SHAPE_RECOMMENDATIONS).toEqual({
      oval: ['bro_flow', 'side_part', 'under_cut', 'fringe'],
      square: ['crew_cut', 'under_cut', 'faux_hawk', 'slicked_back'],
      oblong: ['side_part', 'crew_cut', 'fringe', 'curtains'],
      triangular: ['fringe', 'side_part', 'curtains'],
      round: ['faux_hawk', 'fringe', 'under_cut', 'quiff'],
      diamond: ['quiff', 'bro_flow', 'faux_hawk', 'curtains'],
      heart: ['curtains', 'bro_flow', 'under_cut'],
    });
    for (const shape of FACE_SHAPE_OPTIONS) {
      const list = FACE_SHAPE_RECOMMENDATIONS[shape];
      expect(new Set(list).size).toBe(list.length);
    }
  });

  it('every recommended hairstyle id exists in features & assets catalog JSON and HAIRSTYLE_CATALOG', () => {
    const featureCatalog = JSON.parse(
      fs.readFileSync(
        path.join(repoRoot, 'features', 'hairstyles', 'hairstyle_catalog.json'),
        'utf8',
      ),
    ) as { styles: Array<{ id: string }> };
    const assetCatalog = JSON.parse(
      fs.readFileSync(
        path.join(repoRoot, 'assets', 'catalog', 'hairstyle_catalog.json'),
        'utf8',
      ),
    ) as { styles: Array<{ id: string }> };

    const featureIds = new Set(featureCatalog.styles.map((s) => s.id));
    const assetIds = new Set(assetCatalog.styles.map((s) => s.id));
    const runtimeIds = new Set(HAIRSTYLE_CATALOG.map((s) => s.id));

    for (const shape of FACE_SHAPE_OPTIONS) {
      for (const styleId of FACE_SHAPE_RECOMMENDATIONS[shape]) {
        expect(featureIds.has(styleId)).toBe(true);
        expect(assetIds.has(styleId)).toBe(true);
        expect(runtimeIds.has(styleId)).toBe(true);
      }
    }
  });

  it('helpers return empty results for unset or invalid face shapes and match valid shapes', () => {
    expect(getRecommendedHairstylesForFaceShape(null)).toEqual([]);
    expect(getRecommendedHairstylesForFaceShape(undefined)).toEqual([]);
    expect(getRecommendedHairstylesForFaceShape('')).toEqual([]);
    expect(getRecommendedHairstylesForFaceShape('hexagon')).toEqual([]);
    expect(getRecommendedHairstyleSet(null).size).toBe(0);
    expect(isHairstyleRecommendedForFaceShape('bro_flow', null)).toBe(false);
    expect(isHairstyleRecommendedForFaceShape('', 'oval')).toBe(false);

    expect(getRecommendedHairstylesForFaceShape('oval')).toEqual([
      'bro_flow',
      'side_part',
      'under_cut',
      'fringe',
    ]);
    expect(isHairstyleRecommendedForFaceShape('bro_flow', 'oval')).toBe(true);
    expect(isHairstyleRecommendedForFaceShape('caesar', 'oval')).toBe(false);
  });

  it('recommendation module preserves app-only & outfit-gen invariants', () => {
    const src = fs.readFileSync(
      path.join(repoRoot, 'app/staged/services/hairRecommendations.ts'),
      'utf8',
    );
    expect(src).not.toMatch(/from\s+['"].*outfitGen/);
    expect(src).not.toMatch(/enqueueJob\(\s*['"]outfit_render['"]/);
    expect(src).not.toMatch(/from\s+['"].*lib\/supabase/);
  });
});

describe('HairstylePickerScreen — two-column grid + Recommended badges', () => {
  it('renders a two-column scrollable FlatList showing all 25 styles and badges matching profiles.face_shape', async () => {
    mockProfilesRow({
      hair_color: 'chestnut',
      hair_texture: 'wavy',
      face_shape: 'oval',
    });

    const screen = await render(
      <HairstylePickerScreen onBack={jest.fn()} avatar={AVATAR} subjectId="auth_user-rec" />,
    );

    const grid = screen.getByTestId('hair-deck');
    expect(HAIR_PICKER_GRID_COLUMNS).toBe(2);
    expect(grid.props.horizontal).toBeFalsy();
    expect(grid.props.data).toHaveLength(25);

    // Verify rendered 2-column row structure: first two styles share a row wrapper,
    // third style starts row 2, and all 25 catalog styles render.
    const card0 = screen.getByTestId(`hair-card-${HAIRSTYLE_CATALOG[0].id}`);
    const card1 = screen.getByTestId(`hair-card-${HAIRSTYLE_CATALOG[1].id}`);
    const card2 = screen.getByTestId(`hair-card-${HAIRSTYLE_CATALOG[2].id}`);
    expect(card0.parent).toBeTruthy();
    expect(card0.parent).toBe(card1.parent);
    expect(card2.parent).not.toBe(card0.parent);

    // Every single one of the 25 catalog styles renders in the grid
    for (const style of HAIRSTYLE_CATALOG) {
      expect(screen.getByTestId(`hair-card-${style.id}`)).toBeTruthy();
    }

    // Wait for profiles.face_shape='oval' to hydrate badges
    await waitFor(() => {
      expect(screen.getByTestId('hair-recommended-badge-bro_flow')).toBeTruthy();
    });

    const expectedOval = new Set(FACE_SHAPE_RECOMMENDATIONS.oval);
    for (const style of HAIRSTYLE_CATALOG) {
      const badge = screen.queryByTestId(`hair-recommended-badge-${style.id}`);
      if (expectedOval.has(style.id)) {
        expect(badge).toBeTruthy();
      } else {
        expect(badge).toBeNull();
      }
    }
    expect(screen.getAllByText(RECOMMENDED_BADGE_LABEL)).toHaveLength(
      FACE_SHAPE_RECOMMENDATIONS.oval.length,
    );

    // Tapping a card selects it and updates the Apply CTA
    await act(async () => {
      fireEvent.press(screen.getByTestId('hair-card-faux_hawk'));
    });
    expect(screen.getByTestId('hair-apply-btn').props.accessibilityLabel).toBe(
      'Apply Faux Hawk in Chestnut',
    );
    expect(screen.getByTestId('hair-card-selected-dot-faux_hawk')).toBeTruthy();

    // Tapping Generate still triggers Q1 color-scoped generation
    const generateBtn = screen.getByTestId('hair-generate-previews-btn');
    await act(async () => {
      fireEvent.press(generateBtn);
    });
    await waitFor(() => {
      expect(mockTriggerHairPreviewGeneration).toHaveBeenCalledWith(
        expect.objectContaining({
          userRef: 'auth_user-rec',
          targetColor: 'chestnut',
        }),
      );
    });
  });

  it('shows exact recommended badges for square face shape', async () => {
    const faceShape: FaceShape = 'square';
    mockProfilesRow({
      hair_color: 'black',
      hair_texture: 'straight',
      face_shape: faceShape,
    });

    const screen = await render(
      <HairstylePickerScreen onBack={jest.fn()} avatar={AVATAR} subjectId="auth_user-rec" />,
    );

    await waitFor(() => {
      expect(screen.getByTestId('hair-recommended-badge-crew_cut')).toBeTruthy();
    });

    const expectedSquare = new Set(FACE_SHAPE_RECOMMENDATIONS.square);
    for (const style of HAIRSTYLE_CATALOG) {
      const badge = screen.queryByTestId(`hair-recommended-badge-${style.id}`);
      if (expectedSquare.has(style.id)) {
        expect(badge).toBeTruthy();
      } else {
        expect(badge).toBeNull();
      }
    }
  });

  it('renders zero Recommended badges when no face_shape is set while keeping the 2-column grid fully usable', async () => {
    mockProfilesRow({
      hair_color: 'blonde',
      hair_texture: 'curly',
      face_shape: null,
    });

    const screen = await render(
      <HairstylePickerScreen onBack={jest.fn()} avatar={AVATAR} subjectId="auth_user-rec" />,
    );

    await waitFor(() => {
      expect(screen.getByTestId('hair-questionnaire-modal')).toBeTruthy();
    });

    // Zero badges when face_shape is unset
    expect(screen.queryAllByText(RECOMMENDED_BADGE_LABEL)).toHaveLength(0);
    for (const style of HAIRSTYLE_CATALOG) {
      expect(screen.queryByTestId(`hair-recommended-badge-${style.id}`)).toBeNull();
    }

    // All 25 cards are still present in 2-column rows and selectable
    const grid = screen.getByTestId('hair-deck');
    expect(grid.props.horizontal).toBeFalsy();
    expect(grid.props.data).toHaveLength(25);
    expect(screen.getByTestId(`hair-card-${HAIRSTYLE_CATALOG[0].id}`).parent).toBe(
      screen.getByTestId(`hair-card-${HAIRSTYLE_CATALOG[1].id}`).parent,
    );
    for (const style of HAIRSTYLE_CATALOG) {
      expect(screen.getByTestId(`hair-card-${style.id}`)).toBeTruthy();
    }
    await act(async () => {
      fireEvent.press(screen.getByTestId('hair-card-curtains'));
    });
    expect(screen.getByTestId('hair-apply-btn').props.accessibilityLabel).toBe(
      'Apply Curtains in Blonde',
    );
  });

  it('picker source configures FlatList with numColumns=2, column key, and columnWrapperStyle gutter', () => {
    const src = fs.readFileSync(
      path.join(repoRoot, 'app/staged/screens/HairstylePickerScreen.tsx'),
      'utf8',
    );
    expect(src).toMatch(/HAIR_PICKER_GRID_COLUMNS\s*=\s*2/);
    expect(src).toMatch(/numColumns=\{HAIR_PICKER_GRID_COLUMNS\}/);
    expect(src).toMatch(/key="hair-grid-2col"/);
    expect(src).toMatch(/columnWrapperStyle=\{styles\.gridRow\}/);
    expect(src).not.toMatch(/pagingEnabled/);
  });
});
