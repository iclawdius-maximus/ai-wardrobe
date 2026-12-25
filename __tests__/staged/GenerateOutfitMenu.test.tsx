import React from 'react';
import { fireEvent, render, within } from '@testing-library/react-native';
import { CLOSET_FILTER_SLOTS, ClosetStage } from '../../app/staged/screens/ClosetStage';
import { useWardrobe, type WardrobeContextValue } from '../../app/staged/state/wardrobeStore';
import type { DigitizedGarment } from '../../app/staged/types';

// Mirrors __tests__/staged/ClosetBodyMirrorNav.test.tsx mock strategy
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
  runOutfitRenderStage: jest.fn(),
  prewarmOnboardingPod: jest.fn(),
  fetchJobStatus: jest.fn().mockResolvedValue(null),
}));

jest.mock('../../app/staged/state/wardrobeStore', () => ({
  useWardrobe: jest.fn(),
}));

const mockUseWardrobe = useWardrobe as jest.MockedFunction<typeof useWardrobe>;

const GARMENTS: DigitizedGarment[] = [
  {
    garmentId: 'g_tee',
    name: 'White Tee',
    slot: 'inner_top',
    size: 'M',
    source: 'flat-lay',
    originalImageUri: 'https://cdn.example.com/t.jpg',
    cutoutUri: 'https://cdn.example.com/t.png',
    createdAt: '2026-12-24T00:01:00Z',
  },
];

function makeStore(overrides: Partial<WardrobeContextValue> = {}): WardrobeContextValue {
  return {
    hydrated: true,
    subjectId: 'subj_ui',
    avatar: {
      avatarId: 'av_ui',
      subjectId: 'subj_ui',
      frontImageUrl: 'https://cdn.example.com/front.jpg',
      avatarUri: 'https://cdn.example.com/twin.png',
      pxPerCm: 4.8,
      createdAt: '2026-12-24T00:00:00Z',
    },
    garments: GARMENTS,
    activeLayerIds: [],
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
    onboardingStyleRecord: { selfStyleIds: [], partnerStyleIds: [], onboardCompleted: false },
    setOnboardingStyleRecord: jest.fn(),
    setPostGradView: jest.fn(),
    ...overrides,
  } as unknown as WardrobeContextValue;
}

describe('Generate Outfit by Garment (v1)', () => {
  beforeEach(() => {
    jest.clearAllMocks();
  });

  it('closet ellipsis menu shows "Generate outfit from this garment" item', async () => {
    mockUseWardrobe.mockReturnValue(makeStore());
    const { getByTestId } = await render(<ClosetStage />);
    await fireEvent.press(getByTestId('garment-menu-btn-g_tee'));
    const menu = getByTestId('garment-menu-g_tee');
    const menuApi = within(menu);
    expect(menuApi.getByTestId('garment-menu-generate-g_tee')).toBeTruthy();
    expect(menuApi.getByText(/Generate outfit from this garment/i)).toBeTruthy();
  });

  it('selecting the menu item opens the GeneratedOutfitScreen', async () => {
    mockUseWardrobe.mockReturnValue(makeStore());
    const { getByTestId } = await render(<ClosetStage />);
    await fireEvent.press(getByTestId('garment-menu-btn-g_tee'));
    await fireEvent.press(getByTestId('garment-menu-generate-g_tee'));
    // Screen swaps to the generator (processing/reveal chrome)
    expect(getByTestId('generated-outfit-screen')).toBeTruthy();
  });
});
