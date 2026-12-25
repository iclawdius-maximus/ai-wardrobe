import React from 'react';
import { fireEvent, render } from '@testing-library/react-native';
import { GarmentSnapStage } from '../../app/staged/screens/GarmentSnapStage';
import {
  mergeLayerAssetsIntoVariantMap,
  selectCompositeLayerStack,
} from '../../app/staged/screens/MirrorStage';
import { useWardrobe, type WardrobeContextValue } from '../../app/staged/state/wardrobeStore';
import {
  SLOT_DISPLAY_LABEL,
  SLOT_Z_INDEX,
  type DigitizedGarment,
  type SavedOutfit,
} from '../../app/staged/types';
import { parseAvatarLayersPayload } from '../../lib/approach2/pipeline';

jest.mock('expo-camera', () => ({
  CameraView: 'CameraView',
  useCameraPermissions: jest.fn(() => [{ granted: false }, jest.fn().mockResolvedValue({ granted: false })]),
}));

jest.mock('expo-image-picker', () => ({
  launchImageLibraryAsync: jest.fn().mockResolvedValue({ canceled: true, assets: [] }),
}));

jest.mock('../../app/staged/state/wardrobeStore', () => ({
  useWardrobe: jest.fn(),
}));

const mockUseWardrobe = useWardrobe as jest.MockedFunction<typeof useWardrobe>;

function makeStoreMock(): WardrobeContextValue {
  return {
    hydrated: true,
    subjectId: 'subj_exp',
    avatar: null,
    garments: [],
    activeLayerIds: [],
    savedOutfits: [],
    graduated: false,
    postGradView: 'closet',
    stageIndex: 2,
    maxUnlockedStage: 2,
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
  };
}

describe('Layer expansion (P1-P4) UI & data contracts', () => {
  beforeEach(() => {
    jest.clearAllMocks();
    mockUseWardrobe.mockReturnValue(makeStoreMock());
  });

  it('GarmentSnapStage renders scrollable 6-slot chips row with per-slot copy & size placeholders (no accessories chip)', async () => {
    const { getByTestId, getByPlaceholderText, getByText, queryByText } = await render(
      <GarmentSnapStage isActive onGarmentConfirmed={jest.fn()} />,
    );

    const scroll = getByTestId('garment-cam-slot-scroll');
    expect(scroll.props.horizontal).toBe(true);

    // All 6 S3 chips present; accessories intentionally omitted from S3
    for (const key of ['inner_top', 'bottom', 'outerwear', 'shoes', 'legwear', 'base_layer'] as const) {
      expect(getByTestId(`garment-cam-slot-${key}`)).toBeTruthy();
      expect(getByText(SLOT_DISPLAY_LABEL[key])).toBeTruthy();
    }
    expect(queryByText(/Accessories/i)).toBeNull();

    // P1 shoes slot -> size placeholder "9.5" and footwear framing copy
    await fireEvent.press(getByTestId('garment-cam-slot-shoes'));
    expect(getByPlaceholderText('9.5')).toBeTruthy();
    expect(getByText(/soles flat/i)).toBeTruthy();

    // P2 legwear slot -> size placeholder "M/L" and legwear framing copy
    await fireEvent.press(getByTestId('garment-cam-slot-legwear'));
    expect(getByPlaceholderText('M/L')).toBeTruthy();
    expect(getByText(/tights, leggings, or socks/i)).toBeTruthy();

    // P2 base_layer slot -> size placeholder "S" and base layer framing copy
    await fireEvent.press(getByTestId('garment-cam-slot-base_layer'));
    expect(getByPlaceholderText('S')).toBeTruthy();
    expect(getByText(/slip, camisole, or bodysuit/i)).toBeTruthy();
  });

  it('Mirror composite stack sorts shoes, bottom, legwear, base_layer, inner_top, and outerwear by SLOT_Z_INDEX', () => {
    const mk = (garmentId: string, slot: DigitizedGarment['slot']): DigitizedGarment => ({
      garmentId,
      name: garmentId,
      slot,
      size: 'M',
      source: 'flat-lay',
      originalImageUri: `https://cdn.example/${garmentId}_orig.png`,
      cutoutUri: `https://cdn.example/${garmentId}_cut.png`,
      createdAt: '2026-12-05T00:00:00Z',
    });

    // Intentionally scrambled input order
    const garments = [
      mk('g_coat', 'outerwear'),
      mk('g_slip', 'base_layer'),
      mk('g_shoes', 'shoes'),
      mk('g_tee', 'inner_top'),
      mk('g_tights', 'legwear'),
      mk('g_skirt', 'bottom'),
    ];

    const parsedAssets = parseAvatarLayersPayload(
      garments.map((g) => ({
        garment_id: g.garmentId,
        slot: g.slot,
        z_index: SLOT_Z_INDEX[g.slot],
        uri: `https://cdn.example/layer_${g.garmentId}.png`,
      })),
    );
    const variants = mergeLayerAssetsIntoVariantMap({}, parsedAssets);
    const stack = selectCompositeLayerStack(garments, variants);

    expect(stack.map((e) => e.garment.slot)).toEqual([
      'shoes',
      'bottom',
      'legwear',
      'base_layer',
      'inner_top',
      'outerwear',
    ]);
    expect(stack.map((e) => e.zIndex)).toEqual([5, 10, 12, 15, 20, 30]);
  });

  it('SavedOutfit preserves backwards compatibility and accepts optional P4 accessories payload', () => {
    const legacyOutfit: SavedOutfit = {
      outfitId: 'out_legacy_1',
      avatarUri: 'https://cdn.example/av.png',
      renderUri: 'https://cdn.example/r.png',
      layerIds: ['g_bot_1', 'g_top_1'],
      createdAt: '2026-12-01T00:00:00Z',
    };
    expect(legacyOutfit.accessories).toBeUndefined();
    expect(legacyOutfit.layerIds).toEqual(['g_bot_1', 'g_top_1']);

    const outfitWithAccessories: SavedOutfit = {
      ...legacyOutfit,
      outfitId: 'out_p4_1',
      accessories: [
        { garmentId: 'acc_scarf', slot: 'accessories', category: 'scarf', name: 'Silk Scarf' },
        { garmentId: 'acc_belt', slot: 'accessories', category: 'belt', name: 'Leather Belt' },
      ],
    };
    expect(outfitWithAccessories.accessories).toHaveLength(2);
    expect(outfitWithAccessories.accessories?.[0].slot).toBe('accessories');
    // Accessories never pollute layerIds
    expect(outfitWithAccessories.layerIds).not.toContain('acc_scarf');
  });
});
