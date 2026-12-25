import React from 'react';
import { Alert } from 'react-native';
import { fireEvent, render, within } from '@testing-library/react-native';
import { StagedFlowScreen } from '../../app/staged/StagedFlowScreen';
import { BodyCaptureStage } from '../../app/staged/screens/BodyCaptureStage';
import { CLOSET_FILTER_SLOTS, ClosetStage } from '../../app/staged/screens/ClosetStage';
import { useWardrobe, type WardrobeContextValue } from '../../app/staged/state/wardrobeStore';
import { SLOT_DISPLAY_LABEL, type DigitizedGarment } from '../../app/staged/types';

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
}));

jest.mock('../../app/staged/state/wardrobeStore', () => ({
  useWardrobe: jest.fn(),
}));

const mockUseWardrobe = useWardrobe as jest.MockedFunction<typeof useWardrobe>;

const SAMPLE_GARMENTS: DigitizedGarment[] = [
  {
    garmentId: 'g_top',
    name: 'White Tee',
    slot: 'inner_top',
    size: 'M',
    source: 'flat-lay',
    originalImageUri: 'https://cdn.example.com/top_orig.jpg',
    cutoutUri: 'https://cdn.example.com/top.png',
    createdAt: '2026-12-03T00:01:00Z',
  },
  {
    garmentId: 'g_bot',
    name: 'Black Jeans',
    slot: 'bottom',
    size: '32',
    source: 'flat-lay',
    originalImageUri: 'https://cdn.example.com/bot_orig.jpg',
    cutoutUri: 'https://cdn.example.com/bot.png',
    createdAt: '2026-12-03T00:02:00Z',
  },
  {
    garmentId: 'g_shoes',
    name: 'Leather Boots',
    slot: 'shoes',
    size: '10',
    source: 'flat-lay',
    originalImageUri: 'https://cdn.example.com/shoes_orig.jpg',
    cutoutUri: 'https://cdn.example.com/shoes.png',
    createdAt: '2026-12-03T00:03:00Z',
  },
  {
    garmentId: 'g_outer',
    name: 'Trench Coat',
    slot: 'outerwear',
    size: 'L',
    source: 'flat-lay',
    originalImageUri: 'https://cdn.example.com/outer_orig.jpg',
    cutoutUri: 'https://cdn.example.com/outer.png',
    createdAt: '2026-12-03T00:04:00Z',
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
      createdAt: '2026-12-03T00:00:00Z',
    },
    garments: SAMPLE_GARMENTS,
    activeLayerIds: [],
    savedOutfits: [
      {
        outfitId: 'out_1',
        avatarUri: 'https://cdn.example.com/twin.png',
        renderUri: 'https://cdn.example.com/out1.png',
        layerIds: ['g_top', 'g_bot'],
        createdAt: '2026-12-03T12:00:00Z',
      },
    ],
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
  };
}

describe('Closet redesign, BodyCapture back chevron, and Mirror persistent tab navigation', () => {
  beforeEach(() => {
    jest.clearAllMocks();
  });

  it('1a & 1d: Closet primary CTA is "Add garment", "Try on" is removed, and tabs are retitled Closet / Favorites / Mirror', async () => {
    const startAddAnotherGarment = jest.fn();
    mockUseWardrobe.mockReturnValue(makeStore({ startAddAnotherGarment }));

    const { getByTestId, getByText, queryByText } = await render(<ClosetStage />);

    // Primary CTA is "Add garment"; no "Try on" CTA exists
    const cta = getByTestId('closet-add-garment-cta');
    expect(within(cta).getByText('Add garment')).toBeTruthy();
    expect(queryByText(/Try on/i)).toBeNull();
    expect(queryByText(/Tap garments to try on/i)).toBeNull();

    await fireEvent.press(cta);
    expect(startAddAnotherGarment).toHaveBeenCalledTimes(1);

    // Tab labels retitled: Closet & Favorites (no Garments or Saved outfits)
    expect(getByText('Closet (4)')).toBeTruthy();
    expect(getByText('Favorites (1)')).toBeTruthy();
    expect(getByText('Mirror')).toBeTruthy();
    expect(queryByText(/Garments/i)).toBeNull();
    expect(queryByText(/Saved outfits/i)).toBeNull();

    // Switching to Favorites updates header title to Favorites
    await fireEvent.press(getByTestId('tab-favorites'));
    expect(getByText('Favorites')).toBeTruthy();
  });

  it('1b: Garment cards are not selectable/tappable in normal Closet browsing', async () => {
    const toggleActiveLayer = jest.fn();
    mockUseWardrobe.mockReturnValue(makeStore({ toggleActiveLayer }));

    const { getByTestId } = await render(<ClosetStage />);
    const card = getByTestId('garment-card-g_top');
    expect(card.props.onPress).toBeUndefined();
    expect(card.props.onLongPress).toBeUndefined();
    await fireEvent.press(card);
    expect(toggleActiveLayer).not.toHaveBeenCalled();
  });

  it('1c: Ellipsis button expands inline menu with "Select items" and "Delete" wired to store actions', async () => {
    const deleteGarment = jest.fn();
    const alertSpy = jest.spyOn(Alert, 'alert').mockImplementation((_title, _msg, buttons) => {
      const delBtn = buttons?.find((b) => b.style === 'destructive');
      delBtn?.onPress?.();
    });
    mockUseWardrobe.mockReturnValue(makeStore({ deleteGarment }));

    const { getByTestId, queryByTestId } = await render(<ClosetStage />);

    expect(queryByTestId('garment-menu-g_top')).toBeNull();
    await fireEvent.press(getByTestId('garment-menu-btn-g_top'));

    const menu = getByTestId('garment-menu-g_top');
    expect(within(menu).getByText('Select items')).toBeTruthy();
    expect(within(menu).getByText('Delete')).toBeTruthy();

    // Delete via inline menu triggers confirm alert + deleteGarment
    await fireEvent.press(getByTestId('garment-menu-delete-g_top'));
    expect(alertSpy).toHaveBeenCalledTimes(1);
    expect(deleteGarment).toHaveBeenCalledWith('g_top');
    expect(queryByTestId('garment-menu-g_top')).toBeNull();

    // Open menu on another item and choose "Select items"
    await fireEvent.press(getByTestId('garment-menu-btn-g_bot'));
    await fireEvent.press(getByTestId('garment-menu-select-g_bot'));

    // Selection mode active with g_bot pre-selected; tapping g_shoes adds it
    expect(getByTestId('closet-bulk-delete-cta')).toBeTruthy();
    await fireEvent.press(getByTestId('garment-card-g_shoes'));
    await fireEvent.press(getByTestId('closet-bulk-delete-cta'));

    expect(deleteGarment).toHaveBeenCalledWith('g_bot');
    expect(deleteGarment).toHaveBeenCalledWith('g_shoes');

    alertSpy.mockRestore();
  });

  it('1e: Horizontal multi-select slot filter bar combines chips as union and empty state shows all', async () => {
    mockUseWardrobe.mockReturnValue(makeStore());

    const { getByTestId, queryByTestId, getByText } = await render(<ClosetStage />);

    const filterScroll = getByTestId('closet-filter-scroll');
    expect(filterScroll.props.horizontal).toBe(true);

    // All 6 UiGarmentSlot chips are rendered with display labels
    for (const slot of CLOSET_FILTER_SLOTS) {
      const chip = getByTestId(`closet-filter-chip-${slot}`);
      expect(within(chip).getByText(SLOT_DISPLAY_LABEL[slot])).toBeTruthy();
    }

    // Empty filter state shows all 4 garments
    expect(getByTestId('garment-card-g_top')).toBeTruthy();
    expect(getByTestId('garment-card-g_bot')).toBeTruthy();
    expect(getByTestId('garment-card-g_shoes')).toBeTruthy();
    expect(getByTestId('garment-card-g_outer')).toBeTruthy();

    // Select Top -> only White Tee
    await fireEvent.press(getByTestId('closet-filter-chip-inner_top'));
    expect(getByTestId('garment-card-g_top')).toBeTruthy();
    expect(queryByTestId('garment-card-g_bot')).toBeNull();
    expect(queryByTestId('garment-card-g_shoes')).toBeNull();

    // Multi-select Shoes -> union of Top + Shoes
    await fireEvent.press(getByTestId('closet-filter-chip-shoes'));
    expect(getByTestId('garment-card-g_top')).toBeTruthy();
    expect(getByTestId('garment-card-g_shoes')).toBeTruthy();
    expect(queryByTestId('garment-card-g_bot')).toBeNull();
    expect(queryByTestId('garment-card-g_outer')).toBeNull();

    // Clear restores all garments
    await fireEvent.press(getByTestId('closet-filter-clear'));
    expect(getByTestId('garment-card-g_top')).toBeTruthy();
    expect(getByTestId('garment-card-g_bot')).toBeTruthy();
    expect(getByTestId('garment-card-g_shoes')).toBeTruthy();
    expect(getByTestId('garment-card-g_outer')).toBeTruthy();

    // Filtering by slot with no garments shows empty-filter state
    await fireEvent.press(getByTestId('closet-filter-chip-legwear'));
    expect(getByText('No matching garments')).toBeTruthy();
    await fireEvent.press(getByTestId('closet-filter-empty-clear'));
    expect(getByTestId('garment-card-g_top')).toBeTruthy();
  });

  it('2: BodyCaptureStage wires real back chevron from Closet retake entry and hides it when root onboarding cannot go back', async () => {
    const returnToCloset = jest.fn();
    mockUseWardrobe.mockReturnValue(
      makeStore({
        graduated: true,
        postGradView: 'retake_body',
        stageIndex: 0,
        returnToCloset,
      }),
    );

    const retakeRender = await render(<StagedFlowScreen />);
    const backBtn = retakeRender.getByTestId('body-capture-back');
    await fireEvent.press(backBtn);
    expect(returnToCloset).toHaveBeenCalledTimes(1);

    // First-run onboarding root with no prior navigation screen -> back chevron hidden
    mockUseWardrobe.mockReturnValue(
      makeStore({
        graduated: false,
        avatar: null,
        garments: [],
        stageIndex: 0,
        maxUnlockedStage: 0,
      }),
    );
    const onboardingRoot = await render(<StagedFlowScreen />);
    expect(onboardingRoot.queryByTestId('body-capture-back')).toBeNull();

    // Onboarding S1 when stack can go back -> chevron shown and calls navigation.goBack
    const goBack = jest.fn();
    const onboardingWithBack = await render(
      <StagedFlowScreen navigation={{ canGoBack: () => true, goBack }} />,
    );
    await fireEvent.press(onboardingWithBack.getByTestId('body-capture-back'));
    expect(goBack).toHaveBeenCalledTimes(1);

    // Standalone BodyCaptureStage without onBack hides chevron
    const standalone = await render(
      <BodyCaptureStage isActive onCaptureReady={jest.fn()} />,
    );
    expect(standalone.queryByTestId('body-capture-back')).toBeNull();
  });

  it('3: StagedFlowScreen keeps the 3-tab bar visible when postGradView is mirror and omits Closet back button', async () => {
    const returnToCloset = jest.fn();
    mockUseWardrobe.mockReturnValue(
      makeStore({
        graduated: true,
        postGradView: 'mirror',
        returnToCloset,
      }),
    );

    const { getByTestId, queryByTestId, queryByText } = await render(<StagedFlowScreen />);

    // Mirror content is rendered inside tab shell with persistent tab bar
    expect(getByTestId('mirror-stage-image')).toBeTruthy();
    expect(getByTestId('staged-tab-bar')).toBeTruthy();
    expect(getByTestId('tab-mirror').props.accessibilityState).toEqual({ selected: true });
    expect(queryByTestId('mirror-back-closet')).toBeNull();
    expect(queryByText(/‹ Closet/i)).toBeNull();

    // Tapping Closet tab navigates back cleanly
    await fireEvent.press(getByTestId('tab-closet'));
    expect(returnToCloset).toHaveBeenCalledTimes(1);
    expect(getByTestId('closet-add-garment-cta')).toBeTruthy();
  });
});
