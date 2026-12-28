/**
 * Hairstyle Intro Questionnaire tests:
 *
 * 1. Q1 (Hair color): shows ALL hair colors from the existing hair catalog as
 *    selectable circles and persists `hair_color` to `public.profiles`.
 * 2. Q2 (Hair texture): straight / wavy / curly, persists `hair_texture` to `public.profiles`.
 * 3. Q3 (Face shape): oval, square, oblong, triangular, round, diamond, heart +
 *    placeholder explanatory graphic (`assets/face-shapes/face-shapes-guide.png`),
 *    persists `face_shape` to `public.profiles`.
 * 4. Gating: Generate CTA is hidden/disabled until ALL three questions are answered
 *    (verified in both HairQuestionnaireModal and HairstylePickerScreen).
 * 5. Generation color scoping: triggering generation passes ONLY the hair color
 *    selected in Q1 through `triggerHairPreviewGeneration`.
 * 6. Migration & invariants: SQL migration file defines `hair_color`, `hair_texture`,
 *    `face_shape` with own-row RLS (`auth.uid() = id`); zero outfit_render coupling.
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

const mockTriggerHairPreviewGeneration = jest.fn();
const mockProbeDeckHairRenders = jest.fn();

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
  resolveHairUserId: jest.fn(async () => 'auth_user-q1'),
  toggleHairFavorite: jest.fn(async () => []),
}));

jest.mock('../../app/staged/services/hairHeadshot', () => ({
  HAIR_HEADSHOT_UPLOAD_HINT: 'Upload a photo',
  resolveUserHeadshot: jest.fn(async () => ({
    localUri: 'file:///tmp/headshot.jpg',
    remoteUri: 'https://cdn.test/headshot.jpg',
    sourceUri: 'https://cdn.test/front.jpg',
    avatarId: 'av-q1',
  })),
  resolveUserHeadshotWithRemoteFallback: jest.fn(async () => ({
    headshot: {
      localUri: 'file:///tmp/headshot.jpg',
      remoteUri: 'https://cdn.test/headshot.jpg',
      sourceUri: 'https://cdn.test/front.jpg',
      avatarId: 'av-q1',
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
import { HAIR_COLOR_PALETTE } from '../../app/staged/services/hairstyleCatalog';
import {
  EMPTY_HAIR_PROFILE,
  FACE_SHAPE_OPTIONS,
  HAIR_TEXTURE_OPTIONS,
  countAnsweredHairQuestions,
  getQuestionnaireHairColors,
  isHairQuestionnaireComplete,
  loadHairProfile,
  saveHairProfileFields,
} from '../../app/staged/services/hairQuestionnaire';
import {
  FACE_SHAPES_GUIDE_ASSET_PATH,
  FACE_SHAPES_GUIDE_IMAGE,
} from '../../app/staged/services/hairQuestionnaireAssets';
import { HairQuestionnaireModal } from '../../app/staged/components/HairQuestionnaireModal';
import { HairstylePickerScreen } from '../../app/staged/screens/HairstylePickerScreen';
import type { AvatarProfile } from '../../app/staged/types';

const asyncStore = jest.requireMock(
  '@react-native-async-storage/async-storage',
) as { __resetStore: () => void };

const repoRoot = path.resolve(__dirname, '..', '..');

const AVATAR: AvatarProfile = {
  avatarId: 'av-q1',
  subjectId: 'auth_user-q1',
  frontImageUrl: 'https://cdn.test/front.jpg',
  avatarUri: 'https://cdn.test/avatar.png',
  pxPerCm: 5,
  createdAt: '2026-12-28T00:00:00Z',
};

function mockProfilesTable(opts: {
  row?: {
    hair_color?: string | null;
    hair_texture?: string | null;
    face_shape?: string | null;
  } | null;
  upsertError?: { message: string } | null;
} = {}) {
  const maybeSingle = jest.fn().mockResolvedValue({ data: opts.row ?? null, error: null });
  const selectEq = jest.fn().mockReturnValue({ maybeSingle });
  const select = jest.fn().mockReturnValue({ eq: selectEq });
  const upsert = jest.fn().mockResolvedValue({ error: opts.upsertError ?? null });
  const updateEq = jest.fn().mockResolvedValue({ error: null });
  const update = jest.fn().mockReturnValue({ eq: updateEq });

  (supabase.from as jest.Mock).mockReturnValue({
    select,
    upsert,
    update,
  });

  return { select, selectEq, maybeSingle, upsert, update, updateEq };
}

beforeEach(() => {
  jest.clearAllMocks();
  asyncStore.__resetStore();
  mockUseOptionalAuth.mockReturnValue({
    session: { user: { id: 'user-q1' } },
    user: { id: 'user-q1' },
    loading: false,
  });
  mockProbeDeckHairRenders.mockResolvedValue({ rendersByCombo: {}, completedCount: 0 });
  mockTriggerHairPreviewGeneration.mockResolvedValue({
    segmentQueued: true,
    segmentJobId: 'seg-1',
    alreadySegmented: false,
    targetColor: 'auburn',
    targetColors: ['auburn'],
    combosAttempted: [],
    combosQueued: [],
    combosCompleted: [],
    rendersByCombo: {},
    allFailed: false,
  });
});

describe('Hair questionnaire model & Supabase profiles persistence', () => {
  it('derives ALL catalog hair colors for Q1 and exposes exact Q2/Q3 option sets', () => {
    const colors = getQuestionnaireHairColors();
    expect(colors.map((c) => c.id)).toEqual([...HAIR_COLOR_PALETTE]);
    expect(colors.every((c) => /^#[0-9a-fA-F]{6}$/.test(c.swatchHex))).toBe(true);

    expect([...HAIR_TEXTURE_OPTIONS]).toEqual(['straight', 'wavy', 'curly']);
    expect([...FACE_SHAPE_OPTIONS]).toEqual([
      'oval',
      'square',
      'oblong',
      'triangular',
      'round',
      'diamond',
      'heart',
    ]);
  });

  it('completeness predicate is true ONLY when all three questions are validly answered', () => {
    expect(isHairQuestionnaireComplete(EMPTY_HAIR_PROFILE)).toBe(false);
    expect(countAnsweredHairQuestions(EMPTY_HAIR_PROFILE)).toBe(0);

    expect(
      isHairQuestionnaireComplete({
        hairColor: 'chestnut',
        hairTexture: null,
        faceShape: null,
      }),
    ).toBe(false);
    expect(
      isHairQuestionnaireComplete({
        hairColor: 'chestnut',
        hairTexture: 'wavy',
        faceShape: null,
      }),
    ).toBe(false);
    expect(
      isHairQuestionnaireComplete({
        hairColor: null,
        hairTexture: 'wavy',
        faceShape: 'oval',
      }),
    ).toBe(false);

    const complete = {
      hairColor: 'chestnut',
      hairTexture: 'wavy' as const,
      faceShape: 'oval' as const,
    };
    expect(isHairQuestionnaireComplete(complete)).toBe(true);
    expect(countAnsweredHairQuestions(complete)).toBe(3);
  });

  it('persists hair_color, hair_texture, and face_shape to public.profiles for own row (id = authUid)', async () => {
    const mocks = mockProfilesTable();

    await saveHairProfileFields({ hairColor: 'auburn' }, { authUid: 'user-q1' });
    expect(supabase.from).toHaveBeenCalledWith('profiles');
    expect(mocks.upsert).toHaveBeenCalledWith(
      { id: 'user-q1', hair_color: 'auburn' },
      { onConflict: 'id' },
    );

    await saveHairProfileFields({ hairTexture: 'curly' }, { authUid: 'user-q1' });
    expect(mocks.upsert).toHaveBeenCalledWith(
      { id: 'user-q1', hair_texture: 'curly' },
      { onConflict: 'id' },
    );

    await saveHairProfileFields({ faceShape: 'diamond' }, { authUid: 'user-q1' });
    expect(mocks.upsert).toHaveBeenCalledWith(
      { id: 'user-q1', face_shape: 'diamond' },
      { onConflict: 'id' },
    );

    // Falls back to own-row UPDATE if INSERT/upsert RLS is rejected
    const fallbackMocks = mockProfilesTable({
      upsertError: { message: 'new row violates row-level security policy' },
    });
    await saveHairProfileFields({ hairColor: 'blonde' }, { authUid: 'user-q1' });
    expect(fallbackMocks.update).toHaveBeenCalledWith({ hair_color: 'blonde' });
    expect(fallbackMocks.updateEq).toHaveBeenCalledWith('id', 'user-q1');
  });

  it('loads saved hair_color, hair_texture, and face_shape from public.profiles for own row', async () => {
    const mocks = mockProfilesTable({
      row: {
        hair_color: 'silver',
        hair_texture: 'straight',
        face_shape: 'heart',
      },
    });
    const loaded = await loadHairProfile({ authUid: 'user-q1' });
    expect(mocks.select).toHaveBeenCalledWith('hair_color, hair_texture, face_shape');
    expect(mocks.selectEq).toHaveBeenCalledWith('id', 'user-q1');
    expect(loaded).toEqual({
      hairColor: 'silver',
      hairTexture: 'straight',
      faceShape: 'heart',
    });
  });

  it('placeholder face-shape diagram asset exists at the declared swappable path', () => {
    expect(FACE_SHAPES_GUIDE_ASSET_PATH).toBe('assets/face-shapes/face-shapes-guide.png');
    expect(FACE_SHAPES_GUIDE_IMAGE).toBeDefined();
    expect(fs.existsSync(path.join(repoRoot, FACE_SHAPES_GUIDE_ASSET_PATH))).toBe(true);
  });

  it('migration adds hair_color, hair_texture, face_shape on public.profiles with own-row RLS', () => {
    const migrationPath = path.join(
      repoRoot,
      'supabase/migrations/20261228140000_profile_hair_questionnaire_fields.sql',
    );
    expect(fs.existsSync(migrationPath)).toBe(true);
    const sql = fs.readFileSync(migrationPath, 'utf8');
    expect(sql).toMatch(/alter table public\.profiles[\s\S]*add column if not exists hair_color text/i);
    expect(sql).toMatch(/add column if not exists hair_texture text/i);
    expect(sql).toMatch(/add column if not exists face_shape text/i);
    expect(sql).toMatch(/auth\.uid\(\)\s*=\s*id/i);
  });

  it('new questionnaire modules preserve the outfit-gen invariant (zero outfit_render coupling)', () => {
    for (const rel of [
      'app/staged/services/hairQuestionnaire.ts',
      'app/staged/components/HairQuestionnaireModal.tsx',
    ]) {
      const src = fs.readFileSync(path.join(repoRoot, rel), 'utf8');
      expect(src).not.toMatch(/from\s+['"].*outfitGen/);
      expect(src).not.toMatch(/enqueueJob\(\s*['"]outfit_render['"]/);
    }
  });
});

describe('HairQuestionnaireModal UI & CTA gating', () => {
  const baseProps = {
    visible: true,
    canGenerate: true,
    onSelectHairColor: jest.fn(),
    onSelectHairTexture: jest.fn(),
    onSelectFaceShape: jest.fn(),
    onGenerate: jest.fn(),
    onClose: jest.fn(),
  };

  it('renders all 8 catalog hair color circles (Q1), 3 texture options (Q2), 7 face shapes + diagram (Q3)', async () => {
    const { getByTestId, queryByTestId } = await render(
      <HairQuestionnaireModal {...baseProps} profile={EMPTY_HAIR_PROFILE} />,
    );

    // All catalog colors rendered as selectable circles
    for (const color of HAIR_COLOR_PALETTE) {
      expect(getByTestId(`hair-q1-color-${color}`)).toBeTruthy();
    }
    // All 3 texture options rendered
    for (const texture of HAIR_TEXTURE_OPTIONS) {
      expect(getByTestId(`hair-q2-texture-${texture}`)).toBeTruthy();
    }
    // Explanatory graphic + all 7 face shape options rendered
    expect(getByTestId('hair-q3-face-shapes-guide')).toBeTruthy();
    for (const shape of FACE_SHAPE_OPTIONS) {
      expect(getByTestId(`hair-q3-face-shape-${shape}`)).toBeTruthy();
    }

    // Generate CTA MUST be hidden while unanswered
    expect(queryByTestId('hair-questionnaire-generate-btn')).toBeNull();
  });

  it('keeps Generate CTA hidden when only 1 or 2 questions are answered, and reveals it once all 3 are answered', async () => {
    const partial1 = await render(
      <HairQuestionnaireModal
        {...baseProps}
        profile={{ hairColor: 'blonde', hairTexture: null, faceShape: null }}
      />,
    );
    expect(partial1.queryByTestId('hair-questionnaire-generate-btn')).toBeNull();

    const partial2 = await render(
      <HairQuestionnaireModal
        {...baseProps}
        profile={{ hairColor: 'blonde', hairTexture: 'wavy', faceShape: null }}
        initialStep={2}
      />,
    );
    expect(partial2.queryByTestId('hair-questionnaire-generate-btn')).toBeNull();
    expect(partial2.getByTestId('hair-q-incomplete-hint')).toBeTruthy();

    const onGenerate = jest.fn();
    const complete = await render(
      <HairQuestionnaireModal
        {...baseProps}
        onGenerate={onGenerate}
        profile={{ hairColor: 'blonde', hairTexture: 'wavy', faceShape: 'oval' }}
        initialStep={2}
      />,
    );
    const generateBtn = complete.getByTestId('hair-questionnaire-generate-btn');
    expect(generateBtn).toBeTruthy();
    await act(async () => {
      fireEvent.press(generateBtn);
    });
    expect(onGenerate).toHaveBeenCalledTimes(1);
  });
});

describe('HairstylePickerScreen — questionnaire gating + Q1 color-scoped generation', () => {
  it('hides Generate CTA until all 3 questions are answered, then generates headshots ONLY in the Q1 hair color', async () => {
    mockProfilesTable({ row: null });

    const screen = await render(
      <HairstylePickerScreen onBack={jest.fn()} avatar={AVATAR} subjectId="auth_user-q1" />,
    );

    // Wait for profile load + initial probe -> modal opens automatically & Generate CTA is hidden
    await waitFor(() => {
      expect(screen.getByTestId('hair-questionnaire-modal')).toBeTruthy();
    });
    expect(screen.queryByTestId('hair-generate-previews-btn')).toBeNull();
    expect(screen.queryByTestId('hair-questionnaire-generate-btn')).toBeNull();

    // Answer Q1 (hair color = auburn)
    await act(async () => {
      fireEvent.press(screen.getByTestId('hair-q1-color-auburn'));
    });
    expect(screen.queryByTestId('hair-generate-previews-btn')).toBeNull();
    expect(screen.queryByTestId('hair-questionnaire-generate-btn')).toBeNull();

    // Answer Q2 (hair texture = wavy)
    await act(async () => {
      fireEvent.press(screen.getByTestId('hair-q2-texture-wavy'));
    });
    expect(screen.queryByTestId('hair-generate-previews-btn')).toBeNull();
    expect(screen.queryByTestId('hair-questionnaire-generate-btn')).toBeNull();

    // Answer Q3 (face shape = oval) -> ALL 3 answered -> Generate CTA unlocks!
    await act(async () => {
      fireEvent.press(screen.getByTestId('hair-q3-face-shape-oval'));
    });

    const modalGenerateBtn = screen.getByTestId('hair-questionnaire-generate-btn');
    expect(modalGenerateBtn).toBeTruthy();
    expect(screen.getByTestId('hair-generate-previews-btn')).toBeTruthy();

    // Tap Generate -> triggers generation scoped strictly to Q1 color ('auburn')
    await act(async () => {
      fireEvent.press(modalGenerateBtn);
    });

    await waitFor(() => {
      expect(mockTriggerHairPreviewGeneration).toHaveBeenCalledTimes(1);
    });
    expect(mockTriggerHairPreviewGeneration).toHaveBeenCalledWith(
      expect.objectContaining({
        userRef: 'auth_user-q1',
        targetColor: 'auburn',
      }),
    );
  });
});
