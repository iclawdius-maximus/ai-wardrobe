import React from 'react';
import { fireEvent, render } from '@testing-library/react-native';
import {
  BODY_OUTLINE_ERROR_SVG_URI,
  BODY_OUTLINE_SVG_URI,
  GARMENT_BOTTOM_OUTLINE_SVG_URI,
  GARMENT_OUTERWEAR_OUTLINE_SVG_URI,
  GARMENT_SHOES_OUTLINE_SVG_URI,
  GARMENT_TOP_OUTLINE_SVG_URI,
} from '../../app/staged/components/CameraOverlaySvg';
import { ReticleOverlay } from '../../app/staged/components/ReticleOverlay';
import { StageDots } from '../../app/staged/components/StageDots';
import { TelemetryChip } from '../../app/staged/components/TelemetryChip';
import { ClosetStage } from '../../app/staged/screens/ClosetStage';
import { useWardrobe, type WardrobeContextValue } from '../../app/staged/state/wardrobeStore';
import { FONT_FAMILIES, STUDIO, STUDIO_DARK } from '../../app/staged/theme';

jest.mock('../../app/staged/state/wardrobeStore', () => ({
  useWardrobe: jest.fn(),
}));

const mockUseWardrobe = useWardrobe as jest.MockedFunction<typeof useWardrobe>;

function decodeSvg(uri: string): string {
  return decodeURIComponent(uri.replace(/^data:image\/svg\+xml;utf8,/, ''));
}

function makeClosetMock(overrides: Partial<WardrobeContextValue> = {}): WardrobeContextValue {
  return {
    hydrated: true,
    subjectId: 'subj1',
    avatar: {
      avatarId: 'av1',
      subjectId: 'subj1',
      frontImageUrl: 'https://cdn.example.com/front.jpg',
      avatarUri: 'https://cdn.example.com/twin.png',
      pxPerCm: 4.8,
      createdAt: '2026-12-03T00:00:00Z',
    },
    garments: [
      {
        garmentId: 'g1',
        name: 'Smiley Graphic Tee',
        slot: 'inner_top',
        size: 'L',
        source: 'flat-lay',
        originalImageUri: 'https://cdn.example.com/g1_orig.jpg',
        cutoutUri: 'https://cdn.example.com/g1_cutout.png',
        createdAt: '2026-12-03T00:01:00Z',
      },
    ],
    activeLayerIds: [],
    savedOutfits: [
      {
        outfitId: 'out1',
        avatarUri: 'https://cdn.example.com/twin.png',
        renderUri: 'https://cdn.example.com/render1.png',
        layerIds: ['g1'],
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

describe('Monolith Studio theme & pure-presentational components', () => {
  it('exposes Studio Plaster light tokens, Safety Lime accent, scaffolded Studio Graphite dark tokens, and mono font family', () => {
    expect(STUDIO.bg).toBe('#EEF0F3');
    expect(STUDIO.accentLime).toBe('#C8FF2E');
    expect(STUDIO.accentContrastOnLime).toBe('#0F120A');
    expect(STUDIO.ctaBg).toBe('#C8FF2E');
    expect(STUDIO.ctaText).toBe('#0F120A');
    expect(STUDIO.reticleDefault).toBe('#C8FF2E');
    expect(STUDIO.reticleError).toBe('#F87171');
    expect(STUDIO_DARK.bg).toBe('#101216');
    expect(STUDIO_DARK.backdropGraphiteTop).toBe('#1D2129');
    expect(STUDIO.graphiteDark.bg).toBe('#101216');
    expect(FONT_FAMILIES.mono).toBeTruthy();
  });

  it('renders precision L-bracket camera reticles with HEAD/FEET datum lines and crimson error state (replacing dashed box)', async () => {
    const bodySvg = decodeSvg(BODY_OUTLINE_SVG_URI);
    const bodyErrSvg = decodeSvg(BODY_OUTLINE_ERROR_SVG_URI);
    expect(bodySvg).toContain(STUDIO.reticleDefault);
    expect(bodySvg).toContain('HEAD');
    expect(bodySvg).toContain('FEET');
    expect(bodySvg).not.toContain('stroke-dasharray="10 10"');
    expect(bodyErrSvg).toContain(STUDIO.reticleError);

    expect(decodeSvg(GARMENT_TOP_OUTLINE_SVG_URI)).toContain(STUDIO.reticleDefault);
    expect(decodeSvg(GARMENT_BOTTOM_OUTLINE_SVG_URI)).toContain(STUDIO.reticleDefault);
    expect(decodeSvg(GARMENT_OUTERWEAR_OUTLINE_SVG_URI)).toContain(STUDIO.reticleDefault);
    expect(decodeSvg(GARMENT_SHOES_OUTLINE_SVG_URI)).toContain(STUDIO.reticleDefault);
    expect(GARMENT_OUTERWEAR_OUTLINE_SVG_URI).not.toBe(GARMENT_TOP_OUTLINE_SVG_URI);
    expect(GARMENT_SHOES_OUTLINE_SVG_URI).not.toBe(GARMENT_BOTTOM_OUTLINE_SVG_URI);

    const { getByTestId, rerender } = await render(
      <ReticleOverlay variant="body" testID="reticle-test" />,
    );
    expect(getByTestId('reticle-test')).toBeTruthy();

    await rerender(<ReticleOverlay variant="shoes" testID="reticle-test" />);
    expect(getByTestId('reticle-test')).toBeTruthy();

    await rerender(<ReticleOverlay variant="outerwear" isError testID="reticle-test" />);
    expect(getByTestId('reticle-test')).toBeTruthy();
  });

  it('renders TelemetryChip and StageDots with progressbar semantics', async () => {
    const chip = await render(
      <TelemetryChip label="Step 1 of 5 · Body" tone="step" showDot uppercase testID="chip-1" />,
    );
    expect(chip.getByText('Step 1 of 5 · Body')).toBeTruthy();

    const onSelectStage = jest.fn();
    const dots = await render(
      <StageDots currentStage={2} maxUnlockedStage={3} onSelectStage={onSelectStage} />,
    );
    const tree = dots.toJSON();
    expect(tree?.props.accessibilityRole).toBe('progressbar');
    expect(tree?.props.accessibilityValue).toEqual({ min: 1, max: 5, now: 3 });
    await fireEvent.press(dots.getByLabelText('Go to step 1'));
    expect(onSelectStage).toHaveBeenCalledWith(0);
  });

  it('opens SavedOutfitDetailModal from Favorites card and wires Remix in Mirror', async () => {
    const openMirror = jest.fn();
    mockUseWardrobe.mockReturnValue(makeClosetMock({ openMirror }));

    const { getByText, queryByText } = await render(<ClosetStage />);
    await fireEvent.press(getByText('Favorites (1)'));

    expect(queryByText('Remix in Mirror')).toBeNull();
    await fireEvent.press(getByText('Smiley Graphic Tee'));
    expect(getByText('Remix in Mirror')).toBeTruthy();
    expect(getByText('‹ Favorites')).toBeTruthy();

    await fireEvent.press(getByText('Remix in Mirror'));
    expect(openMirror).toHaveBeenCalledTimes(1);
  });
});
