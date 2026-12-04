import React from 'react';
import { Dimensions } from 'react-native';
import { act, fireEvent, render, within } from '@testing-library/react-native';
import {
  DEFAULT_SLOT_PREVIEW_BBOX,
  MIRROR_DEBOUNCE_MS,
  MIRROR_SPINNER_DELAY_MS,
  MirrorStage,
} from '../../app/staged/screens/MirrorStage';
import { ClosetStage } from '../../app/staged/screens/ClosetStage';
import { runOutfitRenderStage } from '../../app/staged/services/stagedPipeline';
import { useWardrobe, type WardrobeContextValue } from '../../app/staged/state/wardrobeStore';
import type { AvatarProfile, DigitizedGarment } from '../../app/staged/types';

jest.mock('../../app/staged/services/stagedPipeline', () => ({
  runOutfitRenderStage: jest.fn(),
  prewarmOnboardingPod: jest.fn(),
}));

jest.mock('../../app/staged/state/wardrobeStore', () => ({
  useWardrobe: jest.fn(),
}));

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
    ...overrides,
  };
}

describe('MirrorStage', () => {
  const screenWidth = Dimensions.get('window').width;

  beforeEach(() => {
    jest.clearAllMocks();
    jest.useFakeTimers();
  });

  afterEach(() => {
    jest.useRealTimers();
  });

  it('(a) renders base digital twin when no layers are selected and does not auto-render', async () => {
    const store = makeWardrobeMock({ activeLayerIds: [] });
    mockUseWardrobe.mockReturnValue(store);

    const { getByTestId, queryByTestId } = await render(<MirrorStage />);

    expect(getByTestId('mirror-stage-image').props.source).toEqual({
      uri: BASE_AVATAR.avatarUri,
    });
    expect(queryByTestId('mirror-render-spinner')).toBeNull();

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

    // Outerwear row: None + g_out_1 only
    expect(within(outerwearRow).getByText('Outerwear')).toBeTruthy();
    expect(within(outerwearRow).getByTestId('mirror-card-outerwear-none')).toBeTruthy();
    expect(within(outerwearRow).getByTestId('mirror-card-outerwear-g_out_1')).toBeTruthy();
    expect(within(outerwearRow).queryByTestId('mirror-card-outerwear-g_top_1')).toBeNull();

    // Shirts row: None + g_top_1 + g_top_2
    expect(within(shirtsRow).getByText('Shirts')).toBeTruthy();
    expect(within(shirtsRow).getByTestId('mirror-card-inner_top-none')).toBeTruthy();
    expect(within(shirtsRow).getByTestId('mirror-card-inner_top-g_top_1')).toBeTruthy();
    expect(within(shirtsRow).getByTestId('mirror-card-inner_top-g_top_2')).toBeTruthy();
    expect(within(shirtsRow).queryByTestId('mirror-card-inner_top-g_bot_1')).toBeNull();

    // Pants row: None + g_bot_1 + g_bot_2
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

    // Swipe Shirts swiper to index 2 (None=0, g_top_1=1, g_top_2=2)
    await fireEvent(getByTestId('mirror-swiper-inner_top'), 'momentumScrollEnd', {
      nativeEvent: { contentOffset: { x: 2 * screenWidth } },
    });

    expect(toggleActiveLayer).toHaveBeenCalledTimes(1);
    expect(toggleActiveLayer).toHaveBeenCalledWith('g_top_2');

    // Swipe Pants swiper to index 1 (g_bot_1)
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

    // Swipe Shirts swiper back to index 0 (None)
    await fireEvent(getByTestId('mirror-swiper-inner_top'), 'momentumScrollEnd', {
      nativeEvent: { contentOffset: { x: 0 } },
    });

    expect(toggleActiveLayer).toHaveBeenCalledTimes(1);
    expect(toggleActiveLayer).toHaveBeenCalledWith('g_top_2');

    // Tapping None card on Pants clears g_bot_1
    await fireEvent.press(getByTestId('mirror-card-bottom-none'));
    expect(toggleActiveLayer).toHaveBeenCalledTimes(2);
    expect(toggleActiveLayer).toHaveBeenLastCalledWith('g_bot_1');

    // Tapping None card on Outerwear (already None) does NOT call toggleActiveLayer
    await fireEvent.press(getByTestId('mirror-card-outerwear-none'));
    expect(toggleActiveLayer).toHaveBeenCalledTimes(2);
  });

  it('(e) edge peek previews match adjacent neighbor items and respect None/boundary hiding', async () => {
    // At index 0 (None): left hidden, right shows first garment (g_top_1)
    const storeNone = makeWardrobeMock({ activeLayerIds: [] });
    mockUseWardrobe.mockReturnValue(storeNone);

    const { queryByTestId, getByTestId, rerender } = await render(<MirrorStage />);
    expect(queryByTestId('mirror-peek-left-inner_top')).toBeNull();
    expect(getByTestId('mirror-peek-right-img-inner_top').props.source).toEqual({
      uri: 'https://cdn.example.com/top1_cutout.png',
    });

    // At index 1 (g_top_1): index-1 is None -> left hidden; index+1 is g_top_2 -> right shows g_top_2
    mockUseWardrobe.mockReturnValue(makeWardrobeMock({ activeLayerIds: ['g_top_1'] }));
    await rerender(<MirrorStage />);
    expect(queryByTestId('mirror-peek-left-inner_top')).toBeNull();
    expect(getByTestId('mirror-peek-right-img-inner_top').props.source).toEqual({
      uri: 'https://cdn.example.com/top2_cutout.png',
    });

    // At index 2 (g_top_2): index-1 is g_top_1 -> left shows g_top_1; index+1 out of bounds -> right hidden
    mockUseWardrobe.mockReturnValue(makeWardrobeMock({ activeLayerIds: ['g_top_2'] }));
    await rerender(<MirrorStage />);
    expect(getByTestId('mirror-peek-left-img-inner_top').props.source).toEqual({
      uri: 'https://cdn.example.com/top1_cutout.png',
    });
    expect(queryByTestId('mirror-peek-right-inner_top')).toBeNull();
  });

  it('(f) auto-render gate triggers runOutfitRenderStage once per real combo change and skips redundant swipes', async () => {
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

    // Start at base twin (no layers)
    mockUseWardrobe.mockReturnValue(
      makeWardrobeMock({ activeLayerIds: [], setActiveRender }),
    );
    const { getByTestId, rerender } = await render(<MirrorStage />);

    // Select g_top_1
    mockUseWardrobe.mockReturnValue(
      makeWardrobeMock({ activeLayerIds: ['g_top_1'], setActiveRender }),
    );
    await rerender(<MirrorStage />);

    // Before debounce threshold (600ms), render must NOT have fired yet
    await act(async () => {
      jest.advanceTimersByTime(MIRROR_DEBOUNCE_MS - 100);
    });
    expect(mockRunOutfitRenderStage).not.toHaveBeenCalled();

    // Cross debounce threshold -> fires once for g_top_1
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

    // Redundant swipe settling back on the exact same garment (g_top_1) -> must NOT re-render
    await fireEvent(getByTestId('mirror-swiper-inner_top'), 'scrollBeginDrag');
    await fireEvent(getByTestId('mirror-swiper-inner_top'), 'momentumScrollEnd', {
      nativeEvent: { contentOffset: { x: 1 * screenWidth } },
    });
    await act(async () => {
      jest.advanceTimersByTime(MIRROR_DEBOUNCE_MS + 500);
      await Promise.resolve();
    });
    expect(mockRunOutfitRenderStage).toHaveBeenCalledTimes(1);

    // Real combo change to g_top_2 -> fires once for g_top_2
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

    // Cycle back to already-rendered g_top_1 -> instant swap, NO third render call
    mockUseWardrobe.mockReturnValue(
      makeWardrobeMock({ activeLayerIds: ['g_top_1'], setActiveRender }),
    );
    await rerender(<MirrorStage />);
    await act(async () => {
      jest.advanceTimersByTime(MIRROR_DEBOUNCE_MS + 500);
      await Promise.resolve();
    });
    expect(mockRunOutfitRenderStage).toHaveBeenCalledTimes(2);
    expect(getByTestId('mirror-stage-image').props.source).toEqual({
      uri: 'https://cdn.example.com/render_top1.png',
    });
  });

  it('(g) cached fast-path swaps image immediately without showing spinner state', async () => {
    const setActiveRender = jest.fn();
    mockRunOutfitRenderStage.mockResolvedValueOnce({
      outfitId: 'out_subj1_g_bot_1',
      renderUri: 'https://cdn.example.com/cached_bot1.png',
      engineUsed: 'track2_vton',
      cacheHit: true,
    });

    mockUseWardrobe.mockReturnValue(
      makeWardrobeMock({ activeLayerIds: ['g_bot_1'], setActiveRender }),
    );

    const { getByTestId, queryByTestId } = await render(<MirrorStage />);

    // Initially shows base twin (never blank) and no spinner
    expect(getByTestId('mirror-stage-image').props.source).toEqual({
      uri: BASE_AVATAR.avatarUri,
    });
    expect(queryByTestId('mirror-render-spinner')).toBeNull();

    // Advance past 600ms debounce so fast cache-hit resolves immediately (<800ms spinner delay)
    await act(async () => {
      jest.advanceTimersByTime(MIRROR_DEBOUNCE_MS);
      await Promise.resolve();
    });

    expect(mockRunOutfitRenderStage).toHaveBeenCalledTimes(1);
    expect(queryByTestId('mirror-render-spinner')).toBeNull();
    expect(getByTestId('mirror-stage-image').props.source).toEqual({
      uri: 'https://cdn.example.com/cached_bot1.png',
    });
    expect(setActiveRender).toHaveBeenCalledWith(
      'out_subj1_g_bot_1',
      'https://cdn.example.com/cached_bot1.png',
    );

    // Even after spinner delay window elapses, spinner must remain hidden
    await act(async () => {
      jest.advanceTimersByTime(MIRROR_SPINNER_DELAY_MS + 500);
    });
    expect(queryByTestId('mirror-render-spinner')).toBeNull();
  });

  it('shows non-blocking spinner after >800ms on slow renders and preserves image on error', async () => {
    let rejectRender: ((err: Error) => void) | null = null;
    mockRunOutfitRenderStage.mockImplementationOnce(
      () =>
        new Promise((_resolve, reject) => {
          rejectRender = reject;
        }),
    );

    mockUseWardrobe.mockReturnValue(makeWardrobeMock({ activeLayerIds: ['g_out_1'] }));
    const { getByTestId, queryByTestId } = await render(<MirrorStage />);

    // Trigger render after debounce
    await act(async () => {
      jest.advanceTimersByTime(MIRROR_DEBOUNCE_MS);
    });
    expect(queryByTestId('mirror-render-spinner')).toBeNull();

    // After >800ms spinner delay, spinner appears while base image stays visible
    await act(async () => {
      jest.advanceTimersByTime(MIRROR_SPINNER_DELAY_MS);
    });
    expect(getByTestId('mirror-render-spinner')).toBeTruthy();
    expect(getByTestId('mirror-stage-image').props.source).toEqual({
      uri: BASE_AVATAR.avatarUri,
    });

    // Reject render -> inline error tip shown, image NOT cleared
    await act(async () => {
      rejectRender?.(new Error('OUTFIT_RENDER_FAILED'));
      await Promise.resolve();
    });
    expect(queryByTestId('mirror-render-spinner')).toBeNull();
    expect(getByTestId('mirror-render-error')).toBeTruthy();
    expect(getByTestId('mirror-stage-image').props.source).toEqual({
      uri: BASE_AVATAR.avatarUri,
    });
  });

  it('wires Closet back button, Try on CTA, and ClosetStage Mirror tab switch', async () => {
    const openComposeReveal = jest.fn();
    const onBackToCloset = jest.fn();
    const openMirror = jest.fn();

    mockUseWardrobe.mockReturnValue(
      makeWardrobeMock({
        activeLayerIds: ['g_top_1', 'g_bot_1'],
        openComposeReveal,
        openMirror,
      }),
    );

    const { getByTestId } = await render(<MirrorStage onBackToCloset={onBackToCloset} />);
    await fireEvent.press(getByTestId('mirror-back-closet'));
    expect(onBackToCloset).toHaveBeenCalledTimes(1);

    await fireEvent.press(getByTestId('mirror-try-on-cta'));
    expect(openComposeReveal).toHaveBeenCalledWith(['g_top_1', 'g_bot_1'], null);

    // Verify ClosetStage renders third "Mirror" tab calling openMirror()
    const closet = await render(<ClosetStage />);
    await fireEvent.press(closet.getByText('Mirror'));
    expect(openMirror).toHaveBeenCalledTimes(1);
  });

  it('(h) renders instant cutout preview overlay + "preview refining…" pill when combo is uncached, then hides on completion', async () => {
    const setActiveRender = jest.fn();
    let resolveSwap: ((val: {
      outfitId: string;
      renderUri: string;
      engineUsed: string;
      cacheHit: boolean;
    }) => void) | null = null;

    mockRunOutfitRenderStage
      .mockResolvedValueOnce({
        outfitId: 'out_subj1_g_bot_1_g_top_1',
        renderUri: 'https://cdn.example.com/render_bot1_top1.png',
        engineUsed: 'track2_vton',
        cacheHit: false,
      })
      .mockImplementationOnce(
        () =>
          new Promise((resolve) => {
            resolveSwap = resolve;
          }),
      );

    // 1) Initial combo [g_bot_1, g_top_1] completes and populates last render
    mockUseWardrobe.mockReturnValue(
      makeWardrobeMock({ activeLayerIds: ['g_bot_1', 'g_top_1'], setActiveRender }),
    );
    const { getByTestId, queryByTestId, getByText, rerender } = await render(<MirrorStage />);

    // Before first render finishes, preview overlay & refining pill are visible immediately
    expect(getByTestId('mirror-preview-overlay')).toBeTruthy();
    expect(getByTestId('mirror-preview-pill')).toBeTruthy();
    expect(getByText('preview refining…')).toBeTruthy();

    await act(async () => {
      jest.advanceTimersByTime(MIRROR_DEBOUNCE_MS);
      await Promise.resolve();
    });

    // Once resolved, preview overlay and pill disappear
    expect(queryByTestId('mirror-preview-overlay')).toBeNull();
    expect(queryByTestId('mirror-preview-pill')).toBeNull();
    expect(getByTestId('mirror-stage-image').props.source).toEqual({
      uri: 'https://cdn.example.com/render_bot1_top1.png',
    });

    // 2) Swipe shirt to uncached g_top_2 -> base stays previous combo render, ONLY g_top_2 cutout overlays at inner_top bbox
    mockUseWardrobe.mockReturnValue(
      makeWardrobeMock({ activeLayerIds: ['g_bot_1', 'g_top_2'], setActiveRender }),
    );
    await rerender(<MirrorStage />);

    expect(getByTestId('mirror-stage-image').props.source).toEqual({
      uri: 'https://cdn.example.com/render_bot1_top1.png',
    });
    expect(getByTestId('mirror-preview-overlay')).toBeTruthy();
    expect(getByTestId('mirror-preview-pill')).toBeTruthy();
    expect(getByText('preview refining…')).toBeTruthy();
    expect(queryByTestId('mirror-preview-cutout-bottom')).toBeNull();
    const shirtOverlay = getByTestId('mirror-preview-cutout-inner_top');
    expect(shirtOverlay.props.source).toEqual({
      uri: 'https://cdn.example.com/top2_cutout.png',
    });
    expect(shirtOverlay.props.style).toEqual(
      expect.arrayContaining([
        expect.objectContaining({
          top: '22%',
          height: '30%',
          left: '20%',
          width: '60%',
        }),
      ]),
    );

    // Trigger debounced render and resolve -> real render swaps in and preview hides
    await act(async () => {
      jest.advanceTimersByTime(MIRROR_DEBOUNCE_MS);
    });
    expect(getByTestId('mirror-preview-overlay')).toBeTruthy();

    await act(async () => {
      resolveSwap?.({
        outfitId: 'out_subj1_g_bot_1_g_top_2',
        renderUri: 'https://cdn.example.com/render_bot1_top2.png',
        engineUsed: 'track2_vton',
        cacheHit: false,
      });
      await Promise.resolve();
    });

    expect(queryByTestId('mirror-preview-overlay')).toBeNull();
    expect(queryByTestId('mirror-preview-pill')).toBeNull();
    expect(getByTestId('mirror-stage-image').props.source).toEqual({
      uri: 'https://cdn.example.com/render_bot1_top2.png',
    });
  });

  it('(i) hides preview overlay on cached fast-path (store hit + local/server cache hit) and uses exact static slot bboxes', async () => {
    // Verify dossier v1 static slot bboxes: pants y:52-88%, shirt y:22-52%, outerwear y:18-60%, x:20-80%
    expect(DEFAULT_SLOT_PREVIEW_BBOX.bottom).toEqual({ topPct: 52, heightPct: 36, leftPct: 20, widthPct: 60 });
    expect(DEFAULT_SLOT_PREVIEW_BBOX.inner_top).toEqual({ topPct: 22, heightPct: 30, leftPct: 20, widthPct: 60 });
    expect(DEFAULT_SLOT_PREVIEW_BBOX.outerwear).toEqual({ topPct: 18, heightPct: 42, leftPct: 20, widthPct: 60 });

    // 1) Store already holds cached render for this exact combo -> preview overlay NEVER renders
    mockUseWardrobe.mockReturnValue(
      makeWardrobeMock({
        activeLayerIds: ['g_bot_1'],
        activeOutfitId: 'out_subj1_g_bot_1',
        activeRenderUri: 'https://cdn.example.com/cached_bot1.png',
      }),
    );
    const { getByTestId, queryByTestId, rerender } = await render(<MirrorStage />);
    expect(queryByTestId('mirror-preview-overlay')).toBeNull();
    expect(queryByTestId('mirror-preview-pill')).toBeNull();
    expect(getByTestId('mirror-stage-image').props.source).toEqual({
      uri: 'https://cdn.example.com/cached_bot1.png',
    });

    // 2) Server cached fast-path resolves cleanly and hides preview; cycling back keeps preview hidden
    mockRunOutfitRenderStage.mockResolvedValueOnce({
      outfitId: 'out_subj1_g_bot_2',
      renderUri: 'https://cdn.example.com/cached_bot2.png',
      engineUsed: 'track2_vton',
      cacheHit: true,
    });
    mockUseWardrobe.mockReturnValue(makeWardrobeMock({ activeLayerIds: ['g_bot_2'] }));
    await rerender(<MirrorStage />);
    await act(async () => {
      jest.advanceTimersByTime(MIRROR_DEBOUNCE_MS);
      await Promise.resolve();
    });
    expect(queryByTestId('mirror-preview-overlay')).toBeNull();
    expect(queryByTestId('mirror-preview-pill')).toBeNull();

    // Cycle back to locally cached g_bot_1 -> instant swap, preview hidden
    mockUseWardrobe.mockReturnValue(makeWardrobeMock({ activeLayerIds: ['g_bot_1'] }));
    await rerender(<MirrorStage />);
    expect(queryByTestId('mirror-preview-overlay')).toBeNull();
    expect(queryByTestId('mirror-preview-pill')).toBeNull();
    expect(getByTestId('mirror-stage-image').props.source).toEqual({
      uri: 'https://cdn.example.com/cached_bot1.png',
    });
  });
});
