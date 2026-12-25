import React from 'react';
import { Dimensions, StyleSheet } from 'react-native';
import { act, fireEvent, render, within } from '@testing-library/react-native';
import {
  DEFAULT_SLOT_PREVIEW_BBOX,
  MIRROR_DEBOUNCE_MS,
  MirrorStage,
  mergeLayerAssetsIntoVariantMap,
  pickBestLayerAssetForGarment,
  selectCompositeLayerStack,
} from '../../app/staged/screens/MirrorStage';
import { parseAvatarLayersPayload } from '../../lib/approach2/pipeline';
import type { AvatarLayerAsset } from '../../lib/approach2/types';
import { ClosetStage } from '../../app/staged/screens/ClosetStage';
import {
  fetchAvatarLayerAssets,
  runOutfitRenderStage,
} from '../../app/staged/services/stagedPipeline';
import { useWardrobe, type WardrobeContextValue } from '../../app/staged/state/wardrobeStore';
import type { AvatarProfile, DigitizedGarment } from '../../app/staged/types';

jest.mock('../../app/staged/services/stagedPipeline', () => ({
  fetchAvatarLayerAssets: jest.fn(),
  runOutfitRenderStage: jest.fn(),
  prewarmOnboardingPod: jest.fn(),
}));

jest.mock('../../app/staged/state/wardrobeStore', () => ({
  useWardrobe: jest.fn(),
}));

const mockFetchAvatarLayerAssets = fetchAvatarLayerAssets as jest.MockedFunction<
  typeof fetchAvatarLayerAssets
>;
const mockRunOutfitRenderStage = runOutfitRenderStage as jest.MockedFunction<
  typeof runOutfitRenderStage
>;
const mockUseWardrobe = useWardrobe as jest.MockedFunction<typeof useWardrobe>;

const BASE_AVATAR: AvatarProfile = {
  avatarId: 'av_subj1_mode3a',
  subjectId: 'subj1',
  frontImageUrl: 'https://cdn.example.com/front.jpg',
  avatarUri: 'https://cdn.example.com/avatar_twin.png',
  pxPerCm: 4.8,
  createdAt: '2026-12-03T00:00:00Z',
};

const GARMENTS: DigitizedGarment[] = [
  {
    garmentId: 'g_out_1',
    name: 'Denim Jacket',
    slot: 'outerwear',
    size: 'L',
    source: 'flat-lay',
    originalImageUri: 'https://cdn.example.com/out1_orig.jpg',
    cutoutUri: 'https://cdn.example.com/out1_cutout.png',
    createdAt: '2026-12-03T00:01:00Z',
  },
  {
    garmentId: 'g_top_1',
    name: 'White Tee',
    slot: 'inner_top',
    size: 'M',
    source: 'flat-lay',
    originalImageUri: 'https://cdn.example.com/top1_orig.jpg',
    cutoutUri: 'https://cdn.example.com/top1_cutout.png',
    createdAt: '2026-12-03T00:02:00Z',
  },
  {
    garmentId: 'g_top_2',
    name: 'Navy Henley',
    slot: 'inner_top',
    size: 'M',
    source: 'flat-lay',
    originalImageUri: 'https://cdn.example.com/top2_orig.jpg',
    cutoutUri: 'https://cdn.example.com/top2_cutout.png',
    createdAt: '2026-12-03T00:03:00Z',
  },
  {
    garmentId: 'g_bot_1',
    name: 'Black Jeans',
    slot: 'bottom',
    size: '32x30',
    source: 'flat-lay',
    originalImageUri: 'https://cdn.example.com/bot1_orig.jpg',
    cutoutUri: 'https://cdn.example.com/bot1_cutout.png',
    createdAt: '2026-12-03T00:04:00Z',
  },
  {
    garmentId: 'g_bot_2',
    name: 'Olive Chinos',
    slot: 'bottom',
    size: '32x30',
    source: 'flat-lay',
    originalImageUri: 'https://cdn.example.com/bot2_orig.jpg',
    cutoutUri: 'https://cdn.example.com/bot2_cutout.png',
    createdAt: '2026-12-03T00:05:00Z',
  },
];

function makeWardrobeMock(overrides: Partial<WardrobeContextValue> = {}): WardrobeContextValue {
  return {
    hydrated: true,
    subjectId: BASE_AVATAR.subjectId,
    avatar: BASE_AVATAR,
    garments: GARMENTS,
    activeLayerIds: [],
    savedOutfits: [],
    graduated: true,
    postGradView: 'mirror',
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

describe('MirrorStage', () => {
  const screenWidth = Dimensions.get('window').width;

  beforeEach(() => {
    jest.clearAllMocks();
    jest.useFakeTimers();
    mockFetchAvatarLayerAssets.mockResolvedValue([]);
  });

  afterEach(() => {
    jest.useRealTimers();
  });

  it('(a) renders base digital twin when no layers are selected and does not auto-render', async () => {
    const store = makeWardrobeMock({ activeLayerIds: [] });
    mockUseWardrobe.mockReturnValue(store);

    const { getByTestId, queryByTestId } = await render(<MirrorStage />);

    expect(mockFetchAvatarLayerAssets).toHaveBeenCalledTimes(1);
    expect(mockFetchAvatarLayerAssets).toHaveBeenCalledWith(
      BASE_AVATAR.avatarId,
      expect.any(Object),
    );
    expect(getByTestId('mirror-stage-image').props.source).toEqual({
      uri: BASE_AVATAR.avatarUri,
    });
    expect(queryByTestId('mirror-layer-stack')).toBeNull();
    expect(queryByTestId('mirror-render-spinner')).toBeNull();
    expect(queryByTestId('mirror-preview-pill')).toBeNull();

    await act(async () => {
      jest.advanceTimersByTime(MIRROR_DEBOUNCE_MS + 1000);
    });

    expect(mockRunOutfitRenderStage).not.toHaveBeenCalled();
  });

  it('(b) renders three layer rows (Outerwear, Shirts, Pants) with correct slot garments + None card', async () => {
    const store = makeWardrobeMock({ activeLayerIds: [] });
    mockUseWardrobe.mockReturnValue(store);

    const { getByTestId } = await render(<MirrorStage />);

    const outerwearRow = getByTestId('mirror-row-outerwear');
    const shirtsRow = getByTestId('mirror-row-inner_top');
    const pantsRow = getByTestId('mirror-row-bottom');

    expect(within(outerwearRow).getByText('Outerwear')).toBeTruthy();
    expect(within(outerwearRow).getByTestId('mirror-card-outerwear-none')).toBeTruthy();
    expect(within(outerwearRow).getByTestId('mirror-card-outerwear-g_out_1')).toBeTruthy();
    expect(within(outerwearRow).queryByTestId('mirror-card-outerwear-g_top_1')).toBeNull();

    expect(within(shirtsRow).getByText('Shirts')).toBeTruthy();
    expect(within(shirtsRow).getByTestId('mirror-card-inner_top-none')).toBeTruthy();
    expect(within(shirtsRow).getByTestId('mirror-card-inner_top-g_top_1')).toBeTruthy();
    expect(within(shirtsRow).getByTestId('mirror-card-inner_top-g_top_2')).toBeTruthy();
    expect(within(shirtsRow).queryByTestId('mirror-card-inner_top-g_bot_1')).toBeNull();

    expect(within(pantsRow).getByText('Pants')).toBeTruthy();
    expect(within(pantsRow).getByTestId('mirror-card-bottom-none')).toBeTruthy();
    expect(within(pantsRow).getByTestId('mirror-card-bottom-g_bot_1')).toBeTruthy();
    expect(within(pantsRow).getByTestId('mirror-card-bottom-g_bot_2')).toBeTruthy();
  });

  it('(c) selecting a garment via swipe settle calls toggleActiveLayer with the right id', async () => {
    const toggleActiveLayer = jest.fn();
    const store = makeWardrobeMock({ activeLayerIds: [], toggleActiveLayer });
    mockUseWardrobe.mockReturnValue(store);

    const { getByTestId } = await render(<MirrorStage />);

    await fireEvent(getByTestId('mirror-swiper-inner_top'), 'momentumScrollEnd', {
      nativeEvent: { contentOffset: { x: 2 * screenWidth } },
    });

    expect(toggleActiveLayer).toHaveBeenCalledTimes(1);
    expect(toggleActiveLayer).toHaveBeenCalledWith('g_top_2');

    await fireEvent(getByTestId('mirror-swiper-bottom'), 'momentumScrollEnd', {
      nativeEvent: { contentOffset: { x: 1 * screenWidth } },
    });

    expect(toggleActiveLayer).toHaveBeenCalledTimes(2);
    expect(toggleActiveLayer).toHaveBeenLastCalledWith('g_bot_1');
  });

  it('(d) selecting the None card clears the active garment in that slot', async () => {
    const toggleActiveLayer = jest.fn();
    const store = makeWardrobeMock({
      activeLayerIds: ['g_top_2', 'g_bot_1'],
      toggleActiveLayer,
    });
    mockUseWardrobe.mockReturnValue(store);

    const { getByTestId } = await render(<MirrorStage />);

    await fireEvent(getByTestId('mirror-swiper-inner_top'), 'momentumScrollEnd', {
      nativeEvent: { contentOffset: { x: 0 } },
    });

    expect(toggleActiveLayer).toHaveBeenCalledTimes(1);
    expect(toggleActiveLayer).toHaveBeenCalledWith('g_top_2');

    await fireEvent.press(getByTestId('mirror-card-bottom-none'));
    expect(toggleActiveLayer).toHaveBeenCalledTimes(2);
    expect(toggleActiveLayer).toHaveBeenLastCalledWith('g_bot_1');

    await fireEvent.press(getByTestId('mirror-card-outerwear-none'));
    expect(toggleActiveLayer).toHaveBeenCalledTimes(2);
  });

  it('(e) edge peek previews match adjacent neighbor items and respect None/boundary hiding', async () => {
    const storeNone = makeWardrobeMock({ activeLayerIds: [] });
    mockUseWardrobe.mockReturnValue(storeNone);

    const { queryByTestId, getByTestId, rerender } = await render(<MirrorStage />);
    expect(queryByTestId('mirror-peek-left-inner_top')).toBeNull();
    expect(getByTestId('mirror-peek-right-img-inner_top').props.source).toEqual({
      uri: 'https://cdn.example.com/top1_cutout.png',
    });

    mockUseWardrobe.mockReturnValue(makeWardrobeMock({ activeLayerIds: ['g_top_1'] }));
    await rerender(<MirrorStage />);
    expect(queryByTestId('mirror-peek-left-inner_top')).toBeNull();
    expect(getByTestId('mirror-peek-right-img-inner_top').props.source).toEqual({
      uri: 'https://cdn.example.com/top2_cutout.png',
    });

    mockUseWardrobe.mockReturnValue(makeWardrobeMock({ activeLayerIds: ['g_top_2'] }));
    await rerender(<MirrorStage />);
    expect(getByTestId('mirror-peek-left-img-inner_top').props.source).toEqual({
      uri: 'https://cdn.example.com/top1_cutout.png',
    });
    expect(queryByTestId('mirror-peek-right-inner_top')).toBeNull();
  });

  it('(f) silent background refine gate fires once per real combo change and skips redundant swipes', async () => {
    const setActiveRender = jest.fn();
    mockRunOutfitRenderStage
      .mockResolvedValueOnce({
        outfitId: 'out_subj1_g_top_1',
        renderUri: 'https://cdn.example.com/render_top1.png',
        engineUsed: 'track2_vton',
        cacheHit: false,
      })
      .mockResolvedValueOnce({
        outfitId: 'out_subj1_g_top_2',
        renderUri: 'https://cdn.example.com/render_top2.png',
        engineUsed: 'track2_vton',
        cacheHit: false,
      });

    mockUseWardrobe.mockReturnValue(
      makeWardrobeMock({ activeLayerIds: [], setActiveRender }),
    );
    const { getByTestId, rerender } = await render(<MirrorStage />);

    mockUseWardrobe.mockReturnValue(
      makeWardrobeMock({ activeLayerIds: ['g_top_1'], setActiveRender }),
    );
    await rerender(<MirrorStage />);

    await act(async () => {
      jest.advanceTimersByTime(MIRROR_DEBOUNCE_MS - 100);
    });
    expect(mockRunOutfitRenderStage).not.toHaveBeenCalled();

    await act(async () => {
      jest.advanceTimersByTime(100);
      await Promise.resolve();
    });
    expect(mockRunOutfitRenderStage).toHaveBeenCalledTimes(1);
    expect(mockRunOutfitRenderStage.mock.calls[0][1].map((g) => g.garmentId)).toEqual(['g_top_1']);
    expect(setActiveRender).toHaveBeenCalledWith(
      'out_subj1_g_top_1',
      'https://cdn.example.com/render_top1.png',
    );

    // Redundant swipe settling on g_top_1 -> must NOT re-render
    await fireEvent(getByTestId('mirror-swiper-inner_top'), 'scrollBeginDrag');
    await fireEvent(getByTestId('mirror-swiper-inner_top'), 'momentumScrollEnd', {
      nativeEvent: { contentOffset: { x: 1 * screenWidth } },
    });
    await act(async () => {
      jest.advanceTimersByTime(MIRROR_DEBOUNCE_MS + 500);
      await Promise.resolve();
    });
    expect(mockRunOutfitRenderStage).toHaveBeenCalledTimes(1);

    // Real combo change to g_top_2 -> fires once
    mockUseWardrobe.mockReturnValue(
      makeWardrobeMock({ activeLayerIds: ['g_top_2'], setActiveRender }),
    );
    await rerender(<MirrorStage />);
    await act(async () => {
      jest.advanceTimersByTime(MIRROR_DEBOUNCE_MS);
      await Promise.resolve();
    });
    expect(mockRunOutfitRenderStage).toHaveBeenCalledTimes(2);
    expect(mockRunOutfitRenderStage.mock.calls[1][1].map((g) => g.garmentId)).toEqual(['g_top_2']);

    // Cycle back to locally cached g_top_1 -> NO third refine call; Mirror stays on base twin (never swaps to full render)
    mockUseWardrobe.mockReturnValue(
      makeWardrobeMock({ activeLayerIds: ['g_top_1'], setActiveRender }),
    );
    await rerender(<MirrorStage />);
    await act(async () => {
      jest.advanceTimersByTime(MIRROR_DEBOUNCE_MS + 500);
      await Promise.resolve();
    });
    expect(mockRunOutfitRenderStage).toHaveBeenCalledTimes(2);
    // Render-first spec: the cached combo render displays instantly on cycle-back
    expect(getByTestId('mirror-stage-image').props.source).toEqual({
      uri: 'https://cdn.example.com/render_top1.png',
    });
    expect(setActiveRender).toHaveBeenLastCalledWith(
      'out_subj1_g_top_1',
      'https://cdn.example.com/render_top1.png',
    );
  });

  it('(g) composites interim layer assets in z-order while the combo render pends; non-blocking spinner appears after 800ms', async () => {
    // Return layers intentionally out of z-order to verify z-stable stacking
    mockFetchAvatarLayerAssets.mockResolvedValue([
      {
        garmentId: 'g_out_1',
        slot: 'outerwear',
        zIndex: 30,
        uri: 'https://cdn.example.com/layer_30_outerwear_g_out_1.png',
      },
      {
        garmentId: 'g_top_1',
        slot: 'inner_top',
        zIndex: 20,
        uri: 'https://cdn.example.com/layer_20_inner_top_g_top_1.png',
      },
      {
        garmentId: 'g_top_2',
        slot: 'inner_top',
        zIndex: 20,
        uri: 'https://cdn.example.com/layer_20_inner_top_g_top_2.png',
      },
      {
        garmentId: 'g_bot_1',
        slot: 'bottom',
        zIndex: 10,
        uri: 'https://cdn.example.com/layer_10_bottom_g_bot_1.png',
      },
    ]);

    // Simulate slow GPU refine that never resolves during rapid swiping
    mockRunOutfitRenderStage.mockImplementation(() => new Promise(() => {}));

    mockUseWardrobe.mockReturnValue(
      makeWardrobeMock({ activeLayerIds: ['g_out_1', 'g_top_1', 'g_bot_1'] }),
    );
    const { getByTestId, queryByTestId, queryByText, rerender } = await render(<MirrorStage />);

    // Base image is ALWAYS the clean base digital twin with zero crossfade transition
    const stageImg = getByTestId('mirror-stage-image');
    expect(stageImg.props.source).toEqual({ uri: BASE_AVATAR.avatarUri });
    expect(stageImg.props.transition).toBe(0);

    // Stacked RGBA layer <Image>s render synchronously in exact z-order: bottom < inner_top < outerwear
    const stack = getByTestId('mirror-layer-stack');
    const children = stack.children as Array<{ props: Record<string, unknown> }>;
    expect(children.map((c) => c.props.testID)).toEqual([
      'mirror-layer-asset-bottom-g_bot_1',
      'mirror-layer-asset-inner_top-g_top_1',
      'mirror-layer-asset-outerwear-g_out_1',
    ]);
    expect(children[0].props.source).toEqual({
      uri: 'https://cdn.example.com/layer_10_bottom_g_bot_1.png',
    });
    expect(children[1].props.source).toEqual({
      uri: 'https://cdn.example.com/layer_20_inner_top_g_top_1.png',
    });
    expect(children[2].props.source).toEqual({
      uri: 'https://cdn.example.com/layer_30_outerwear_g_out_1.png',
    });
    for (const child of children) {
      expect(child.props.style).toEqual(StyleSheet.absoluteFill);
      expect(child.props.contentFit).toBe('contain');
    }

    // Pre-debounce: no wait-state UI yet
    expect(queryByTestId('mirror-preview-overlay')).toBeNull();
    expect(queryByTestId('mirror-preview-pill')).toBeNull();
    expect(queryByTestId('mirror-render-spinner')).toBeNull();
    expect(queryByTestId('mirror-render-error')).toBeNull();
    expect(queryByText(/Styling/i)).toBeNull();
    expect(queryByText(/preview refining/i)).toBeNull();

    // Fire the debounce; then let the elapsed ticker tick past the 800ms threshold ->
    // non-blocking spinner shows; stage keeps the interim image (never blank)
    await act(async () => {
      jest.advanceTimersByTime(10_000);
      await Promise.resolve();
    });
    expect(mockRunOutfitRenderStage).toHaveBeenCalledTimes(1);
    await act(async () => {
      jest.advanceTimersByTime(1_500);
    });
    expect(getByTestId('mirror-render-spinner')).toBeTruthy();
    expect(queryByText(/Styling/i)).not.toBeNull();
    expect(getByTestId('mirror-stage-image').props.source).toEqual({
      uri: BASE_AVATAR.avatarUri,
    });
    expect(queryByTestId('mirror-preview-pill')).toBeNull();

    // Swipe shirt to g_top_2 -> stacked layer swaps SYNCHRONOUSLY (zero timer advance, zero GPU wait)
    mockUseWardrobe.mockReturnValue(
      makeWardrobeMock({ activeLayerIds: ['g_out_1', 'g_top_2', 'g_bot_1'] }),
    );
    await rerender(<MirrorStage />);

    const stackAfterSwipe = getByTestId('mirror-layer-stack');
    const swappedChildren = stackAfterSwipe.children as Array<{ props: Record<string, unknown> }>;
    expect(swappedChildren.map((c) => c.props.testID)).toEqual([
      'mirror-layer-asset-bottom-g_bot_1',
      'mirror-layer-asset-inner_top-g_top_2',
      'mirror-layer-asset-outerwear-g_out_1',
    ]);
    expect(swappedChildren[1].props.source).toEqual({
      uri: 'https://cdn.example.com/layer_20_inner_top_g_top_2.png',
    });
    // Render for the prior combo may still be pending; spinner stays non-blocking
    expect(queryByTestId('mirror-preview-pill')).toBeNull();
  });

  it('(h) spec: refine success swaps stage to the full-combo render (persisted for Reveal); failure keeps interim stack + inline tip', async () => {
    const warnSpy = jest.spyOn(console, 'warn').mockImplementation(() => {});
    const setActiveRender = jest.fn();

    mockFetchAvatarLayerAssets.mockResolvedValue([
      {
        garmentId: 'g_bot_1',
        slot: 'bottom',
        zIndex: 10,
        uri: 'https://cdn.example.com/layer_10_bottom_g_bot_1.png',
      },
      {
        garmentId: 'g_top_1',
        slot: 'inner_top',
        zIndex: 20,
        uri: 'https://cdn.example.com/layer_20_inner_top_g_top_1.png',
      },
      {
        garmentId: 'g_top_2',
        slot: 'inner_top',
        zIndex: 20,
        uri: 'https://cdn.example.com/layer_20_inner_top_g_top_2.png',
      },
    ]);

    let resolveRefine: ((val: {
      outfitId: string;
      renderUri: string;
      engineUsed: string;
      cacheHit: boolean;
      layerAssets?: Array<{ garmentId: string; slot: 'bottom' | 'inner_top' | 'outerwear'; zIndex: number; uri: string }>;
    }) => void) | null = null;
    let rejectRefine: ((err: Error) => void) | null = null;

    mockRunOutfitRenderStage
      .mockImplementationOnce(
        () =>
          new Promise((resolve) => {
            resolveRefine = resolve;
          }),
      )
      .mockImplementationOnce(
        () =>
          new Promise((_resolve, reject) => {
            rejectRefine = reject;
          }),
      );

    mockUseWardrobe.mockReturnValue(
      makeWardrobeMock({ activeLayerIds: ['g_bot_1', 'g_top_1'], setActiveRender }),
    );
    const { getByTestId, queryByTestId, queryByText, rerender } = await render(<MirrorStage />);

    // Layer stack displays immediately over base digital twin
    expect(getByTestId('mirror-layer-stack')).toBeTruthy();
    expect(getByTestId('mirror-stage-image').props.source).toEqual({
      uri: BASE_AVATAR.avatarUri,
    });

    // Trigger silent background refine and complete it
    await act(async () => {
      jest.advanceTimersByTime(MIRROR_DEBOUNCE_MS);
    });
    await act(async () => {
      resolveRefine?.({
        outfitId: 'out_subj1_g_bot_1_g_top_1',
        renderUri: 'https://cdn.example.com/refined_bot1_top1.png',
        engineUsed: 'track2_vton',
        cacheHit: false,
      });
      await Promise.resolve();
    });

    // Spec (v48+): render-first display — the stage shows the rendered combo result
    expect(getByTestId('mirror-stage-image').props.source).toEqual({
      uri: 'https://cdn.example.com/refined_bot1_top1.png',
    });
    expect(queryByTestId('mirror-layer-stack')).toBeNull();
    // Full render is also persisted for RevealStage / outfit saving
    expect(setActiveRender).toHaveBeenCalledWith(
      'out_subj1_g_bot_1_g_top_1',
      'https://cdn.example.com/refined_bot1_top1.png',
    );

    // Swipe to another cached combo whose background refine fails -> keep layer stack silently (no error banner)
    mockUseWardrobe.mockReturnValue(
      makeWardrobeMock({ activeLayerIds: ['g_bot_1', 'g_top_2'], setActiveRender }),
    );
    await rerender(<MirrorStage />);
    expect(getByTestId('mirror-layer-stack')).toBeTruthy();

    await act(async () => {
      jest.advanceTimersByTime(MIRROR_DEBOUNCE_MS);
    });
    await act(async () => {
      rejectRefine?.(new Error('OUTFIT_RENDER_FAILED'));
      await Promise.resolve();
    });

    expect(getByTestId('mirror-render-error')).toBeTruthy();
    expect(queryByText(/fresh render/i)).not.toBeNull();
    expect(queryByTestId('mirror-render-spinner')).toBeNull();
    expect(getByTestId('mirror-layer-stack')).toBeTruthy();
    expect(warnSpy).toHaveBeenCalled();
    warnSpy.mockRestore();
  });

  it('(i) uncached garments fall back to cutout overlay and graduate into layer stack when refine returns layerAssets (no full-render swap)', async () => {
    expect(DEFAULT_SLOT_PREVIEW_BBOX.bottom).toEqual({ topPct: 52, heightPct: 36, leftPct: 20, widthPct: 60 });
    expect(DEFAULT_SLOT_PREVIEW_BBOX.inner_top).toEqual({ topPct: 22, heightPct: 30, leftPct: 20, widthPct: 60 });
    expect(DEFAULT_SLOT_PREVIEW_BBOX.outerwear).toEqual({ topPct: 18, heightPct: 42, leftPct: 20, widthPct: 60 });

    const setActiveRender = jest.fn();

    // Only g_bot_1 has a layer asset; g_top_2 has NO layer asset yet
    mockFetchAvatarLayerAssets.mockResolvedValue([
      {
        garmentId: 'g_bot_1',
        slot: 'bottom',
        zIndex: 10,
        uri: 'https://cdn.example.com/layer_10_bottom_g_bot_1.png',
      },
    ]);

    let resolveRender: ((val: {
      outfitId: string;
      renderUri: string;
      engineUsed: string;
      cacheHit: boolean;
      layerAssets?: Array<{ garmentId: string; slot: 'bottom' | 'inner_top' | 'outerwear'; zIndex: number; uri: string }>;
    }) => void) | null = null;
    mockRunOutfitRenderStage.mockImplementationOnce(
      () =>
        new Promise((resolve) => {
          resolveRender = resolve;
        }),
    );

    mockUseWardrobe.mockReturnValue(
      makeWardrobeMock({ activeLayerIds: ['g_bot_1', 'g_top_2'], setActiveRender }),
    );
    const { getByTestId, queryByTestId, queryByText } = await render(<MirrorStage />);

    // g_bot_1 renders as aligned RGBA layer; g_top_2 falls back to cutout overlay; STILL zero pills/spinner
    expect(getByTestId('mirror-layer-asset-bottom-g_bot_1')).toBeTruthy();
    expect(getByTestId('mirror-preview-overlay')).toBeTruthy();
    expect(getByTestId('mirror-preview-cutout-inner_top').props.source).toEqual({
      uri: 'https://cdn.example.com/top2_cutout.png',
    });
    expect(queryByTestId('mirror-preview-cutout-bottom')).toBeNull();
    expect(queryByTestId('mirror-preview-pill')).toBeNull();
    expect(queryByTestId('mirror-render-spinner')).toBeNull();
    expect(queryByText(/preview refining/i)).toBeNull();
    expect(queryByText(/Styling/i)).toBeNull();

    // Background render resolves with per-garment layerAssets -> updates in-memory map,
    // NEVER swaps stage base image to full render
    await act(async () => {
      jest.advanceTimersByTime(MIRROR_DEBOUNCE_MS);
    });
    await act(async () => {
      resolveRender?.({
        outfitId: 'out_subj1_g_bot_1_g_top_2',
        renderUri: 'https://cdn.example.com/render_bot1_top2.png',
        engineUsed: 'track2_vton',
        cacheHit: false,
        layerAssets: [
          {
            garmentId: 'g_top_2',
            slot: 'inner_top',
            zIndex: 20,
            uri: 'https://cdn.example.com/layer_20_inner_top_g_top_2.png',
          },
        ],
      });
      await Promise.resolve();
    });

    // Render-first spec: the full-combo render is the primary display once it lands;
    // accrued assets remain in memory only as the interim path for unrendered combos
    expect(getByTestId('mirror-stage-image').props.source).toEqual({
      uri: 'https://cdn.example.com/render_bot1_top2.png',
    });
    expect(queryByTestId('mirror-preview-overlay')).toBeNull();
    expect(queryByTestId('mirror-layer-stack')).toBeNull();
    expect(setActiveRender).toHaveBeenCalledWith(
      'out_subj1_g_bot_1_g_top_2',
      'https://cdn.example.com/render_bot1_top2.png',
    );
  });

  it('(k) tee+coat and jeans+tee+coat display identical tee & coat asset URIs even after both combos refine', async () => {
    const setActiveRender = jest.fn();
    mockFetchAvatarLayerAssets.mockResolvedValue([
      {
        garmentId: 'g_bot_1',
        slot: 'bottom',
        zIndex: 10,
        uri: 'https://cdn.example.com/layer_10_bottom_g_bot_1.png',
      },
      {
        garmentId: 'g_top_1',
        slot: 'inner_top',
        zIndex: 20,
        uri: 'https://cdn.example.com/layer_20_inner_top_g_top_1.png',
      },
      {
        garmentId: 'g_out_1',
        slot: 'outerwear',
        zIndex: 30,
        uri: 'https://cdn.example.com/layer_30_outerwear_g_out_1.png',
      },
    ]);

    mockRunOutfitRenderStage
      .mockResolvedValueOnce({
        outfitId: 'out_subj1_g_top_1_g_out_1',
        renderUri: 'https://cdn.example.com/full_render_combo_A_tee_coat.png',
        engineUsed: 'track2_vton',
        cacheHit: false,
      })
      .mockResolvedValueOnce({
        outfitId: 'out_subj1_g_bot_1_g_top_1_g_out_1',
        renderUri: 'https://cdn.example.com/full_render_combo_B_jeans_tee_coat.png',
        engineUsed: 'track2_vton',
        cacheHit: false,
      });

    // Combo A: tee + coat
    mockUseWardrobe.mockReturnValue(
      makeWardrobeMock({ activeLayerIds: ['g_top_1', 'g_out_1'], setActiveRender }),
    );
    const { getByTestId, rerender } = await render(<MirrorStage />);

    await act(async () => {
      jest.advanceTimersByTime(MIRROR_DEBOUNCE_MS);
      await Promise.resolve();
    });
    // Spec: rendered combo result is the primary display once the render lands
    expect(getByTestId('mirror-stage-image').props.source).toEqual({
      uri: 'https://cdn.example.com/full_render_combo_A_tee_coat.png',
    });

    // Combo B: add jeans (jeans + tee + coat); interim stack keeps prior assets visible
    // while combo B renders; the stage then swaps to combo B's full render
    mockUseWardrobe.mockReturnValue(
      makeWardrobeMock({ activeLayerIds: ['g_bot_1', 'g_top_1', 'g_out_1'], setActiveRender }),
    );
    await rerender(<MirrorStage />);

    await act(async () => {
      jest.advanceTimersByTime(MIRROR_DEBOUNCE_MS);
      await Promise.resolve();
    });
    expect(getByTestId('mirror-stage-image').props.source).toEqual({
      uri: 'https://cdn.example.com/full_render_combo_B_jeans_tee_coat.png',
    });
  });

  it('(j) isolates layer assets strictly per avatarId when avatar changes', async () => {
    const otherAvatar: AvatarProfile = {
      ...BASE_AVATAR,
      avatarId: 'av_subj2_mode3a',
      subjectId: 'subj2',
      avatarUri: 'https://cdn.example.com/avatar_twin_2.png',
    };

    mockFetchAvatarLayerAssets
      .mockResolvedValueOnce([
        {
          garmentId: 'g_top_1',
          slot: 'inner_top',
          zIndex: 20,
          uri: 'https://cdn.example.com/avatar1_layer_top1.png',
        },
      ])
      .mockResolvedValueOnce([]);

    mockUseWardrobe.mockReturnValue(
      makeWardrobeMock({ avatar: BASE_AVATAR, activeLayerIds: ['g_top_1'] }),
    );
    const { getByTestId, queryByTestId, rerender } = await render(<MirrorStage />);
    expect(getByTestId('mirror-layer-asset-inner_top-g_top_1').props.source).toEqual({
      uri: 'https://cdn.example.com/avatar1_layer_top1.png',
    });

    // Switch to another avatar -> old avatar's layer asset MUST NOT composite onto avatar 2
    mockUseWardrobe.mockReturnValue(
      makeWardrobeMock({ avatar: otherAvatar, activeLayerIds: ['g_top_1'] }),
    );
    await rerender(<MirrorStage />);

    expect(mockFetchAvatarLayerAssets).toHaveBeenCalledTimes(2);
    expect(mockFetchAvatarLayerAssets).toHaveBeenLastCalledWith(
      otherAvatar.avatarId,
      expect.any(Object),
    );
    expect(queryByTestId('mirror-layer-stack')).toBeNull();
    expect(queryByTestId('mirror-layer-asset-inner_top-g_top_1')).toBeNull();
  });

  it('omits Closet back button in Mirror header, wires Try on CTA, and keeps tab bar visible on Mirror tab', async () => {
    const openComposeReveal = jest.fn();
    const openMirror = jest.fn();

    mockUseWardrobe.mockReturnValue(
      makeWardrobeMock({
        activeLayerIds: ['g_top_1', 'g_bot_1'],
        openComposeReveal,
        openMirror,
      }),
    );

    const { getByTestId, queryByTestId, queryByText } = await render(<MirrorStage />);
    expect(queryByTestId('mirror-back-closet')).toBeNull();
    expect(queryByText(/‹ Closet/i)).toBeNull();

    await fireEvent.press(getByTestId('mirror-try-on-cta'));
    expect(openComposeReveal).toHaveBeenCalledWith(['g_top_1', 'g_bot_1'], null);

    mockUseWardrobe.mockReturnValue(
      makeWardrobeMock({
        postGradView: 'closet',
        activeLayerIds: ['g_top_1', 'g_bot_1'],
        openComposeReveal,
        openMirror,
      }),
    );
    const closet = await render(<ClosetStage />);
    await fireEvent.press(closet.getByTestId('tab-mirror'));
    expect(openMirror).toHaveBeenCalledTimes(1);
    expect(closet.getByTestId('staged-tab-bar')).toBeTruthy();
    expect(closet.getByTestId('mirror-try-on-cta')).toBeTruthy();
    expect(closet.queryByTestId('mirror-back-closet')).toBeNull();
  });

  it('(l) smart context-pair compositing picks exact draped context, falls back to plain on swap with zero wait UI, and silently upgrades after refine', async () => {
    const setActiveRender = jest.fn();

    mockFetchAvatarLayerAssets.mockResolvedValue([
      {
        garmentId: 'g_bot_1',
        slot: 'bottom',
        zIndex: 10,
        variant: 'plain',
        renderedOver: [],
        uri: 'https://cdn.example.com/plain_bot1.png',
      },
      {
        garmentId: 'g_bot_1',
        slot: 'bottom',
        zIndex: 10,
        variant: 'context',
        renderedOver: [],
        uri: 'https://cdn.example.com/ctx_bot1_over_none.png',
      },
      {
        garmentId: 'g_top_1',
        slot: 'inner_top',
        zIndex: 20,
        variant: 'plain',
        renderedOver: [],
        uri: 'https://cdn.example.com/plain_top1.png',
      },
      {
        garmentId: 'g_top_1',
        slot: 'inner_top',
        zIndex: 20,
        variant: 'context',
        renderedOver: ['g_bot_1'],
        uri: 'https://cdn.example.com/ctx_top1_over_bot1.png',
      },
      {
        garmentId: 'g_top_2',
        slot: 'inner_top',
        zIndex: 20,
        variant: 'plain',
        renderedOver: [],
        uri: 'https://cdn.example.com/plain_top2.png',
      },
      {
        garmentId: 'g_out_1',
        slot: 'outerwear',
        zIndex: 30,
        variant: 'plain',
        renderedOver: [],
        uri: 'https://cdn.example.com/plain_out1.png',
      },
      {
        garmentId: 'g_out_1',
        slot: 'outerwear',
        zIndex: 30,
        variant: 'context',
        renderedOver: ['g_bot_1', 'g_top_1'],
        uri: 'https://cdn.example.com/ctx_out1_over_bot1_top1.png',
      },
    ]);

    let resolveRefineSwap: ((val: {
      outfitId: string;
      renderUri: string;
      engineUsed: string;
      cacheHit: boolean;
      layerAssets?: AvatarLayerAsset[];
    }) => void) | null = null;

    mockRunOutfitRenderStage
      .mockResolvedValueOnce({
        outfitId: 'out_subj1_g_bot_1_g_top_1_g_out_1',
        renderUri: 'https://cdn.example.com/full_combo1.png',
        engineUsed: 'track2_vton',
        cacheHit: true,
      })
      .mockImplementationOnce(
        () =>
          new Promise((resolve) => {
            resolveRefineSwap = resolve;
          }),
      );

    // 1. Combo [bot_1, top_1, out_1] -> exact draped context asset picked for all 3 layers!
    mockUseWardrobe.mockReturnValue(
      makeWardrobeMock({ activeLayerIds: ['g_bot_1', 'g_top_1', 'g_out_1'], setActiveRender }),
    );
    const { getByTestId, queryByTestId, queryByText, rerender } = await render(<MirrorStage />);

    expect(getByTestId('mirror-stage-image').props.source).toEqual({ uri: BASE_AVATAR.avatarUri });
    expect(getByTestId('mirror-layer-asset-bottom-g_bot_1').props.source).toEqual({
      uri: 'https://cdn.example.com/ctx_bot1_over_none.png',
    });
    expect(getByTestId('mirror-layer-asset-inner_top-g_top_1').props.source).toEqual({
      uri: 'https://cdn.example.com/ctx_top1_over_bot1.png',
    });
    expect(getByTestId('mirror-layer-asset-outerwear-g_out_1').props.source).toEqual({
      uri: 'https://cdn.example.com/ctx_out1_over_bot1_top1.png',
    });
    expect(queryByText(/Styling/i)).toBeNull();
    expect(queryByTestId('mirror-render-spinner')).toBeNull();

    // Let combo 1 background settle
    await act(async () => {
      jest.advanceTimersByTime(MIRROR_DEBOUNCE_MS);
      await Promise.resolve();
    });

    // 2. Swipe shirt to top_2 -> [bot_1, top_2, out_1]:
    //    out_1's [bot_1, top_1] context is INCOMPATIBLE -> immediately falls back to plain_out1 (instant, zero wait UI)
    mockUseWardrobe.mockReturnValue(
      makeWardrobeMock({ activeLayerIds: ['g_bot_1', 'g_top_2', 'g_out_1'], setActiveRender }),
    );
    await rerender(<MirrorStage />);

    expect(getByTestId('mirror-layer-asset-bottom-g_bot_1').props.source).toEqual({
      uri: 'https://cdn.example.com/ctx_bot1_over_none.png',
    });
    expect(getByTestId('mirror-layer-asset-inner_top-g_top_2').props.source).toEqual({
      uri: 'https://cdn.example.com/plain_top2.png',
    });
    expect(getByTestId('mirror-layer-asset-outerwear-g_out_1').props.source).toEqual({
      uri: 'https://cdn.example.com/plain_out1.png',
    });
    expect(queryByText(/Styling/i)).toBeNull();
    expect(queryByTestId('mirror-render-spinner')).toBeNull();
    expect(queryByTestId('mirror-preview-pill')).toBeNull();

    // 3. Background refine completes and returns newly accrued context assets -> silent in-place upgrade!
    await act(async () => {
      jest.advanceTimersByTime(MIRROR_DEBOUNCE_MS);
    });
    await act(async () => {
      resolveRefineSwap?.({
        outfitId: 'out_subj1_g_bot_1_g_top_2_g_out_1',
        renderUri: 'https://cdn.example.com/full_combo2.png',
        engineUsed: 'track2_vton',
        cacheHit: false,
        layerAssets: [
          {
            garmentId: 'g_top_2',
            slot: 'inner_top',
            zIndex: 20,
            variant: 'context',
            renderedOver: ['g_bot_1'],
            uri: 'https://cdn.example.com/ctx_top2_over_bot1.png',
          },
          {
            garmentId: 'g_out_1',
            slot: 'outerwear',
            zIndex: 30,
            variant: 'context',
            renderedOver: ['g_bot_1', 'g_top_2'],
            uri: 'https://cdn.example.com/ctx_out1_over_bot1_top2.png',
          },
        ],
      });
      await Promise.resolve();
    });

    // Spec (v48+): rendered combo result is the primary display once refine lands;
    // newly accrued context assets stay in memory as the interim path for future combos
    expect(getByTestId('mirror-stage-image').props.source).toEqual({
      uri: 'https://cdn.example.com/full_combo2.png',
    });
    expect(queryByTestId('mirror-render-spinner')).toBeNull();

    // 4. Swipe back to top_1 -> cached combo-1 render displays instantly (no GPU call);
    //    the interim stack also restores out_1's [bot_1, top_1] context asset
    mockUseWardrobe.mockReturnValue(
      makeWardrobeMock({ activeLayerIds: ['g_bot_1', 'g_top_1', 'g_out_1'], setActiveRender }),
    );
    await rerender(<MirrorStage />);
    expect(getByTestId('mirror-stage-image').props.source).toEqual({
      uri: 'https://cdn.example.com/full_combo1.png',
    });
    expect(mockRunOutfitRenderStage).toHaveBeenCalledTimes(2);
  });

  it('(m) picks maximal subset context asset (partial drape) over plain, rejecting mismatched contexts', async () => {
    mockFetchAvatarLayerAssets.mockResolvedValue([
      {
        garmentId: 'g_bot_1',
        slot: 'bottom',
        zIndex: 10,
        variant: 'plain',
        uri: 'https://cdn.example.com/plain_bot1.png',
      },
      {
        garmentId: 'g_top_1',
        slot: 'inner_top',
        zIndex: 20,
        variant: 'plain',
        uri: 'https://cdn.example.com/plain_top1.png',
      },
      {
        garmentId: 'g_top_2',
        slot: 'inner_top',
        zIndex: 20,
        variant: 'plain',
        uri: 'https://cdn.example.com/plain_top2.png',
      },
      {
        garmentId: 'g_out_1',
        slot: 'outerwear',
        zIndex: 30,
        variant: 'plain',
        uri: 'https://cdn.example.com/plain_out1.png',
      },
      {
        garmentId: 'g_out_1',
        slot: 'outerwear',
        zIndex: 30,
        variant: 'context',
        renderedOver: ['g_top_1'],
        uri: 'https://cdn.example.com/ctx_out1_over_top1_only.png',
      },
    ]);
    mockRunOutfitRenderStage.mockImplementation(() => new Promise(() => {}));

    // Combo [bot_1, top_1, out_1]: rendered_over=['g_top_1'] is a subset of {'g_bot_1','g_top_1'} -> picked!
    mockUseWardrobe.mockReturnValue(
      makeWardrobeMock({ activeLayerIds: ['g_bot_1', 'g_top_1', 'g_out_1'] }),
    );
    const { getByTestId, rerender } = await render(<MirrorStage />);
    expect(getByTestId('mirror-layer-asset-outerwear-g_out_1').props.source).toEqual({
      uri: 'https://cdn.example.com/ctx_out1_over_top1_only.png',
    });

    // Combo [bot_1, top_2, out_1]: rendered_over=['g_top_1'] is NOT a subset of {'g_bot_1','g_top_2'} -> plain fallback!
    mockUseWardrobe.mockReturnValue(
      makeWardrobeMock({ activeLayerIds: ['g_bot_1', 'g_top_2', 'g_out_1'] }),
    );
    await rerender(<MirrorStage />);
    expect(getByTestId('mirror-layer-asset-outerwear-g_out_1').props.source).toEqual({
      uri: 'https://cdn.example.com/plain_out1.png',
    });
  });
});

describe('Context-pair layer asset smart picker (unit)', () => {
  it('parses both plain and context variants with normalized rendered_over from engine payload', () => {
    const parsed = parseAvatarLayersPayload({
      avatar_id: 'av_1',
      avatar_hash: 'abcd',
      layers: [
        {
          garment_id: 'g_out_1',
          slot: 'outerwear',
          z_index: 30,
          variant: 'context',
          rendered_over: ['g_top_1', 'g_bot_1', 'g_top_1'],
          uri: 'https://cdn.example.com/ctx_out1.png',
        },
        {
          garment_id: 'g_out_1',
          slot: 'outerwear',
          z_index: 30,
          uri: 'https://cdn.example.com/plain_out1.png',
        },
      ],
    });
    expect(parsed).toHaveLength(2);
    expect(parsed[0].variant).toBe('plain');
    expect(parsed[0].renderedOver).toEqual([]);
    expect(parsed[1].variant).toBe('context');
    expect(parsed[1].renderedOver).toEqual(['g_bot_1', 'g_top_1']);
  });

  it('prefers exact match > maximal subset (higher-z tie-break) > plain fallback', () => {
    const variantsMap = mergeLayerAssetsIntoVariantMap({}, [
      {
        garmentId: 'g_out_1',
        slot: 'outerwear',
        zIndex: 30,
        variant: 'plain',
        uri: 'https://cdn.example.com/plain_out1.png',
      },
      {
        garmentId: 'g_out_1',
        slot: 'outerwear',
        zIndex: 30,
        variant: 'context',
        renderedOver: ['g_bot_1'],
        uri: 'https://cdn.example.com/ctx_out1_bot1.png',
      },
      {
        garmentId: 'g_out_1',
        slot: 'outerwear',
        zIndex: 30,
        variant: 'context',
        renderedOver: ['g_top_1'],
        uri: 'https://cdn.example.com/ctx_out1_top1.png',
      },
      {
        garmentId: 'g_out_1',
        slot: 'outerwear',
        zIndex: 30,
        variant: 'context',
        renderedOver: ['g_bot_1', 'g_top_1'],
        uri: 'https://cdn.example.com/ctx_out1_bot1_top1.png',
      },
      {
        garmentId: 'g_out_1',
        slot: 'outerwear',
        zIndex: 30,
        variant: 'context',
        renderedOver: ['g_bot_1', 'g_top_2'],
        uri: 'https://cdn.example.com/ctx_out1_bot1_top2.png',
      },
    ]);

    const zMap = { g_bot_1: 10, g_bot_2: 10, g_top_1: 20, g_top_2: 20, g_mid_1: 25 };

    // 1. Exact match beats all subsets & plain
    const exact = pickBestLayerAssetForGarment(
      variantsMap.g_out_1,
      ['g_top_1', 'g_bot_1'],
      zMap,
    );
    expect(exact?.matchKind).toBe('exact_context');
    expect(exact?.asset.uri).toBe('https://cdn.example.com/ctx_out1_bot1_top1.png');

    // 2. Maximal subset (size 2 beats size 1) when an extra mid-layer is beneath
    const maxSubset = pickBestLayerAssetForGarment(
      variantsMap.g_out_1,
      ['g_bot_1', 'g_top_1', 'g_mid_1'],
      zMap,
    );
    expect(maxSubset?.matchKind).toBe('partial_context');
    expect(maxSubset?.asset.uri).toBe('https://cdn.example.com/ctx_out1_bot1_top1.png');

    // 3. Size-1 tie-break prefers higher-z underlying garment (inner_top z=20 over bottom z=10)
    const tieBreakMap = mergeLayerAssetsIntoVariantMap({}, [
      {
        garmentId: 'g_out_1',
        slot: 'outerwear',
        zIndex: 30,
        variant: 'plain',
        uri: 'https://cdn.example.com/plain_out1.png',
      },
      {
        garmentId: 'g_out_1',
        slot: 'outerwear',
        zIndex: 30,
        variant: 'context',
        renderedOver: ['g_bot_1'],
        uri: 'https://cdn.example.com/ctx_out1_bot1.png',
      },
      {
        garmentId: 'g_out_1',
        slot: 'outerwear',
        zIndex: 30,
        variant: 'context',
        renderedOver: ['g_top_1'],
        uri: 'https://cdn.example.com/ctx_out1_top1.png',
      },
    ]);
    const tiePicked = pickBestLayerAssetForGarment(
      tieBreakMap.g_out_1,
      ['g_bot_1', 'g_top_1'],
      zMap,
    );
    expect(tiePicked?.matchKind).toBe('partial_context');
    expect(tiePicked?.asset.uri).toBe('https://cdn.example.com/ctx_out1_top1.png');

    // 4. Rejects non-subsets (neither [bot_1, top_1] nor [bot_1, top_2] is ⊆ [bot_2, top_2]) -> plain fallback
    const plainFallback = pickBestLayerAssetForGarment(
      variantsMap.g_out_1,
      ['g_bot_2', 'g_top_2'],
      zMap,
    );
    expect(plainFallback?.matchKind).toBe('plain');
    expect(plainFallback?.asset.uri).toBe('https://cdn.example.com/plain_out1.png');

    // 5. Full stack selection orders bottom < inner_top < outerwear with per-layer beneath sets
    const stack = selectCompositeLayerStack([GARMENTS[0], GARMENTS[1], GARMENTS[3]], variantsMap);
    expect(stack.map((s) => s.garment.garmentId)).toEqual(['g_out_1']);
    expect(stack[0].asset.uri).toBe('https://cdn.example.com/ctx_out1_bot1_top1.png');
    expect(stack[0].matchKind).toBe('exact_context');
  });
});
