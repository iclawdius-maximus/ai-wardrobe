import fs from 'fs';
import path from 'path';
import React from 'react';
import AsyncStorage from '@react-native-async-storage/async-storage';
import { fireEvent, render, waitFor } from '@testing-library/react-native';
import * as Camera from 'expo-camera';
import * as ImageManipulator from 'expo-image-manipulator';
import * as ImagePicker from 'expo-image-picker';
import {
  GARMENT_BOTTOM_OUTLINE_SVG_URI,
  GARMENT_SHOES_OUTLINE_ERROR_SVG_URI,
  GARMENT_SHOES_OUTLINE_SVG_URI,
} from '../../app/staged/components/CameraOverlaySvg';
import {
  ICON_CHEVRON_DOWN_INK,
  ICON_CHEVRON_UP_INK,
} from '../../app/staged/components/StudioIcons';
import {
  GarmentSnapStage,
  SHOES_CHECKLIST_COLLAPSED_KEY,
} from '../../app/staged/screens/GarmentSnapStage';
import { runGarmentDigitizeStage } from '../../app/staged/services/stagedPipeline';
import { useWardrobe, type WardrobeContextValue } from '../../app/staged/state/wardrobeStore';
import { STUDIO } from '../../app/staged/theme';
import type { UiGarmentSlot } from '../../app/staged/types';
import {
  MIN_DARK_FRAME_B64_LEN,
  checkGarmentCaptureFrame,
} from '../../app/staged/utils/frameCoverage';
import * as approach2Queue from '../../lib/approach2/queue';

let mockCameraTakePicture = jest.fn();

jest.mock('expo-camera', () => {
  const ReactActual = jest.requireActual<typeof import('react')>('react');
  const CameraView = ReactActual.forwardRef(function MockCameraView(
    _props: unknown,
    ref: React.Ref<unknown>,
  ) {
    ReactActual.useImperativeHandle(ref, () => ({
      takePictureAsync: (...args: unknown[]) => mockCameraTakePicture(...args),
    }));
    return null;
  });
  return {
    CameraView,
    useCameraPermissions: jest.fn(() => [
      { granted: false },
      jest.fn().mockResolvedValue({ granted: false }),
    ]),
  };
});

jest.mock('expo-image-picker', () => ({
  launchImageLibraryAsync: jest.fn().mockResolvedValue({ canceled: true, assets: [] }),
}));

jest.mock('../../app/staged/state/wardrobeStore', () => ({
  useWardrobe: jest.fn(),
}));

jest.mock('../../lib/approach2/queue', () => ({
  uploadCaptureImage: jest.fn().mockResolvedValue('https://cdn.example.com/shoe_upload.jpg'),
  enqueueJob: jest.fn().mockResolvedValue('job_supa_shoe_1'),
  pollJobUntilDone: jest.fn(),
}));

const mockUseWardrobe = useWardrobe as jest.MockedFunction<typeof useWardrobe>;
const mockManipulateAsync = ImageManipulator.manipulateAsync as jest.MockedFunction<
  typeof ImageManipulator.manipulateAsync
>;

function makeStoreMock(): WardrobeContextValue {
  return {
    hydrated: true,
    subjectId: 'subj_shoes',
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

describe('Shoe layer P0: capture checklist card & advisory frame coverage', () => {
  beforeEach(() => {
    jest.clearAllMocks();
    (AsyncStorage.getItem as jest.Mock).mockResolvedValue(null);
    mockUseWardrobe.mockReturnValue(makeStoreMock());
    (Camera.useCameraPermissions as jest.Mock).mockReturnValue([
      { granted: false },
      jest.fn().mockResolvedValue({ granted: false }),
    ]);
  });

  it('renders the flat-lay checklist card only for the shoes slot and switches to worn copy when Worn / model is selected', async () => {
    const screen = await render(
      <GarmentSnapStage isActive onGarmentConfirmed={jest.fn()} />,
    );

    // Default slot (inner_top) does not show the shoes checklist card
    expect(screen.queryByTestId('garment-shoes-checklist-card')).toBeNull();

    // Switch to shoes slot -> flat-lay checklist card renders with all spec bullets
    await fireEvent.press(screen.getByTestId('garment-cam-slot-shoes'));
    expect(screen.getByTestId('garment-shoes-checklist-card')).toBeTruthy();
    expect(screen.getByText('For best results:')).toBeTruthy();
    expect(screen.getByText('Place the pair side by side, toes pointing up')).toBeTruthy();
    expect(
      screen.getByText('Shoot from directly above (top-down), soles flat on a plain surface'),
    ).toBeTruthy();
    expect(
      screen.getByText('Use a plain, light background (floor or table — no clutter)'),
    ).toBeTruthy();
    expect(
      screen.getByText('Fill the frame: shoes should span most of the outline'),
    ).toBeTruthy();
    expect(screen.getByText('Even lighting, no harsh shadows')).toBeTruthy();
    expect(screen.getByText('One pair per photo — do not stack or overlap')).toBeTruthy();
    expect(
      screen.getByText('Whole shoes visible: crop nothing, include heels fully'),
    ).toBeTruthy();

    // Switch source to Worn / model -> alternate card copy renders instead of flat-lay checklist
    await fireEvent.press(screen.getByText('Worn / model'));
    expect(screen.getByTestId('garment-shoes-checklist-worn')).toBeTruthy();
    expect(
      screen.getByText(
        'Shoot the shoe from the side at foot height, plain background, full shoe visible.',
      ),
    ).toBeTruthy();
    expect(screen.queryByText('For best results:')).toBeNull();

    // Switching back to another slot hides the shoes card
    await fireEvent.press(screen.getByTestId('garment-cam-slot-bottom'));
    expect(screen.queryByTestId('garment-shoes-checklist-card')).toBeNull();
  });

  it('checkGarmentCaptureFrame returns soft advisory for sparse shoes frames, hard fail below 600, hard fail for other slots, and skips gallery picks', async () => {
    // 1. Shoes sparse frame (600 <= b64Len < 1300) -> advisory soft warning
    mockManipulateAsync.mockResolvedValueOnce({
      uri: 'file:///thumb_shoes_sparse.jpg',
      width: 96,
      height: 128,
      base64: 'S'.repeat(900),
    });
    const shoesSparse = await checkGarmentCaptureFrame('file:///shoes_sparse.jpg', 'shoes', 1080, 1920, {
      source: 'camera',
    });
    expect(shoesSparse.ok).toBe(true);
    expect(shoesSparse.advisory).toBe(true);
    expect(shoesSparse.suggestedSlot).toBe('shoes');
    expect(shoesSparse.tip).toMatch(/mostly empty/i);

    // 2. Shoes true dark frame (b64Len < MIN_DARK_FRAME_B64_LEN) -> hard fail
    mockManipulateAsync.mockResolvedValueOnce({
      uri: 'file:///thumb_shoes_dark.jpg',
      width: 96,
      height: 128,
      base64: 'D'.repeat(MIN_DARK_FRAME_B64_LEN - 100),
    });
    const shoesDark = await checkGarmentCaptureFrame('file:///shoes_dark.jpg', 'shoes', 1080, 1920, {
      source: 'camera',
    });
    expect(shoesDark.ok).toBe(false);
    expect(shoesDark.advisory).toBe(false);

    // 3. Other slots (e.g. inner_top, bottom) keep hard reject below 1300 unchanged
    mockManipulateAsync.mockResolvedValueOnce({
      uri: 'file:///thumb_top_sparse.jpg',
      width: 96,
      height: 128,
      base64: 'T'.repeat(900),
    });
    const topSparse = await checkGarmentCaptureFrame('file:///top_sparse.jpg', 'inner_top', 1080, 1920, {
      source: 'camera',
    });
    expect(topSparse.ok).toBe(false);
    expect(topSparse.advisory).toBe(false);

    // 4. Gallery pick bypasses manipulator heuristics completely
    mockManipulateAsync.mockClear();
    const galleryRes = await checkGarmentCaptureFrame('content://gallery/shoes.jpg', 'shoes', 1080, 1920, {
      source: 'gallery',
    });
    expect(galleryRes.ok).toBe(true);
    expect(galleryRes.advisory).toBe(false);
    expect(galleryRes.suggestedSlot).toBe('shoes');
    expect(mockManipulateAsync).not.toHaveBeenCalled();
  });

  it('GarmentSnapStage offers "Use photo anyway" for sparse shoes captures and proceeds to confirm view', async () => {
    (Camera.useCameraPermissions as jest.Mock).mockReturnValue([
      { granted: true },
      jest.fn().mockResolvedValue({ granted: true }),
    ]);
    mockCameraTakePicture = jest.fn().mockResolvedValueOnce({
      uri: 'file:///shoes_sparse_cam.jpg',
      width: 1080,
      height: 1920,
    });
    mockManipulateAsync.mockResolvedValueOnce({
      uri: 'file:///thumb_shoes_sparse.jpg',
      width: 96,
      height: 128,
      base64: 'S'.repeat(950),
    });

    const onGarmentConfirmed = jest.fn();
    const screen = await render(
      <GarmentSnapStage isActive onGarmentConfirmed={onGarmentConfirmed} />,
    );

    await fireEvent.press(screen.getByTestId('garment-cam-slot-shoes'));
    await fireEvent.press(screen.getByLabelText('Snap garment photo'));

    await waitFor(() => {
      expect(screen.getByTestId('garment-capture-tip-banner')).toBeTruthy();
      expect(screen.getByTestId('garment-capture-use-anyway')).toBeTruthy();
    });
    expect(screen.queryByText('Continue')).toBeNull();

    // Tapping "Use photo anyway" moves to the post-snap confirm view
    await fireEvent.press(screen.getByTestId('garment-capture-use-anyway'));
    await waitFor(() => {
      expect(screen.getByText('Continue')).toBeTruthy();
    });

    await fireEvent.press(screen.getByText('Continue'));
    expect(onGarmentConfirmed).toHaveBeenCalledTimes(1);
  });

  it('GarmentSnapStage hard-rejects true dark shoes frames without Use photo anyway, and gallery picks bypass heuristics', async () => {
    (Camera.useCameraPermissions as jest.Mock).mockReturnValue([
      { granted: true },
      jest.fn().mockResolvedValue({ granted: true }),
    ]);
    mockCameraTakePicture = jest.fn().mockResolvedValueOnce({
      uri: 'file:///shoes_black_cam.jpg',
      width: 1080,
      height: 1920,
    });
    mockManipulateAsync.mockResolvedValueOnce({
      uri: 'file:///thumb_shoes_black.jpg',
      width: 96,
      height: 128,
      base64: 'B'.repeat(300),
    });

    const screen = await render(
      <GarmentSnapStage isActive onGarmentConfirmed={jest.fn()} />,
    );

    await fireEvent.press(screen.getByTestId('garment-cam-slot-shoes'));
    await fireEvent.press(screen.getByLabelText('Snap garment photo'));

    await waitFor(() => {
      expect(screen.getByTestId('garment-capture-tip-banner')).toBeTruthy();
    });
    expect(screen.queryByTestId('garment-capture-use-anyway')).toBeNull();

    // Gallery pick skips heuristics entirely and advances straight to confirm view
    mockManipulateAsync.mockClear();
    (ImagePicker.launchImageLibraryAsync as jest.Mock).mockResolvedValueOnce({
      canceled: false,
      assets: [{ uri: 'content://media/shoes_pick.jpg', width: 1080, height: 1920 }],
    });

    await fireEvent.press(screen.getByText('Use photo from library'));
    await waitFor(() => {
      expect(screen.getByText('Continue')).toBeTruthy();
    });
    expect(mockManipulateAsync).not.toHaveBeenCalled();
  });

  it('contains zero hardcoded hex colors in modified shoe capture modules', () => {
    const repoRoot = path.resolve(__dirname, '..', '..');
    const files = [
      'app/staged/screens/GarmentSnapStage.tsx',
      'app/staged/utils/frameCoverage.ts',
      'app/staged/components/ReticleOverlay.tsx',
      'app/staged/components/CameraOverlaySvg.ts',
      'app/staged/components/StudioIcons.ts',
    ];
    const hexPattern = /#[0-9A-Fa-f]{3,8}\b/g;
    for (const rel of files) {
      const src = fs.readFileSync(path.join(repoRoot, rel), 'utf8');
      const codeOnly = src.replace(/\/\*[\s\S]*?\*\//g, '').replace(/\/\/.*$/gm, '');
      const matches = codeOnly.match(hexPattern) ?? [];
      expect({ file: rel, matches }).toEqual({ file: rel, matches: [] });
    }
  });
});

describe('Shoe layer capture UX: shoe-pair reticle outline & collapsible info panel', () => {
  const originalLocalStorageDesc = Object.getOwnPropertyDescriptor(globalThis, 'localStorage');

  beforeEach(() => {
    jest.clearAllMocks();
    (AsyncStorage.getItem as jest.Mock).mockResolvedValue(null);
    mockUseWardrobe.mockReturnValue(makeStoreMock());
    (Camera.useCameraPermissions as jest.Mock).mockReturnValue([
      { granted: false },
      jest.fn().mockResolvedValue({ granted: false }),
    ]);
  });

  afterEach(() => {
    if (originalLocalStorageDesc) {
      Object.defineProperty(globalThis, 'localStorage', originalLocalStorageDesc);
    } else {
      delete (globalThis as { localStorage?: unknown }).localStorage;
    }
  });

  it('switches the reticle overlay to the dedicated shoes pair silhouette (two shoes side by side, toes up) and error variant on framing tip', async () => {
    const svg = decodeURIComponent(
      GARMENT_SHOES_OUTLINE_SVG_URI.replace(/^data:image\/svg\+xml;utf8,/, ''),
    );
    const errSvg = decodeURIComponent(
      GARMENT_SHOES_OUTLINE_ERROR_SVG_URI.replace(/^data:image\/svg\+xml;utf8,/, ''),
    );
    expect(GARMENT_SHOES_OUTLINE_SVG_URI).not.toBe(GARMENT_BOTTOM_OUTLINE_SVG_URI);
    expect(svg).toContain('data-shoe="left"');
    expect(svg).toContain('data-shoe="right"');
    expect(svg).toContain('TOES UP');
    expect(svg).toContain('HEELS');
    expect(svg).toContain(STUDIO.reticleDefault);
    expect(errSvg).toContain(STUDIO.reticleError);

    (Camera.useCameraPermissions as jest.Mock).mockReturnValue([
      { granted: true },
      jest.fn().mockResolvedValue({ granted: true }),
    ]);
    mockCameraTakePicture = jest.fn().mockResolvedValueOnce({
      uri: 'file:///shoes_dark.jpg',
      width: 1080,
      height: 1920,
    });
    mockManipulateAsync.mockResolvedValueOnce({
      uri: 'file:///thumb_dark.jpg',
      width: 96,
      height: 128,
      base64: 'B'.repeat(250),
    });

    const screen = await render(
      <GarmentSnapStage isActive onGarmentConfirmed={jest.fn()} />,
    );

    // Bottom slot uses bottom reticle
    await fireEvent.press(screen.getByTestId('garment-cam-slot-bottom'));
    expect(screen.getByTestId('garment-reticle-overlay-image').props.source).toEqual({
      uri: GARMENT_BOTTOM_OUTLINE_SVG_URI,
    });

    // Shoes slot switches to the shoe-pair reticle
    await fireEvent.press(screen.getByTestId('garment-cam-slot-shoes'));
    expect(screen.getByTestId('garment-reticle-overlay-image').props.source).toEqual({
      uri: GARMENT_SHOES_OUTLINE_SVG_URI,
    });

    // Framing error turns the shoe-pair reticle crimson
    await fireEvent.press(screen.getByLabelText('Snap garment photo'));
    await waitFor(() => {
      expect(screen.getByTestId('garment-reticle-overlay-image').props.source).toEqual({
        uri: GARMENT_SHOES_OUTLINE_ERROR_SVG_URI,
      });
    });
  });

  it('toggles the shoes checklist panel between expanded and compact collapsed states for both flat-lay and worn/model variants', async () => {
    const screen = await render(
      <GarmentSnapStage isActive onGarmentConfirmed={jest.fn()} />,
    );

    await fireEvent.press(screen.getByTestId('garment-cam-slot-shoes'));

    // Default expanded on first entry
    const toggle = screen.getByTestId('garment-shoes-checklist-toggle');
    expect(toggle.props.accessibilityState).toEqual({ expanded: true });
    expect(screen.getByTestId('garment-shoes-checklist-body')).toBeTruthy();
    expect(screen.getByTestId('garment-shoes-checklist-chevron').props.source).toEqual({
      uri: ICON_CHEVRON_UP_INK,
    });

    // Collapse -> compact title row only, bullets hidden, state persisted
    await fireEvent.press(toggle);
    expect(screen.getByTestId('garment-shoes-checklist-card')).toBeTruthy();
    expect(screen.getByText('For best results:')).toBeTruthy();
    expect(screen.queryByTestId('garment-shoes-checklist-body')).toBeNull();
    expect(
      screen.queryByText('Place the pair side by side, toes pointing up'),
    ).toBeNull();
    expect(screen.getByTestId('garment-shoes-checklist-chevron').props.source).toEqual({
      uri: ICON_CHEVRON_DOWN_INK,
    });
    expect(AsyncStorage.setItem).toHaveBeenCalledWith(
      SHOES_CHECKLIST_COLLAPSED_KEY,
      'true',
    );

    // Switch to Worn / model while collapsed -> worn title shown, body stays collapsed
    await fireEvent.press(screen.getByText('Worn / model'));
    expect(screen.getByText('Worn shoe tips')).toBeTruthy();
    expect(screen.queryByTestId('garment-shoes-checklist-worn')).toBeNull();

    // Expand in Worn / model -> worn guidance copy appears and persists 'false'
    await fireEvent.press(screen.getByTestId('garment-shoes-checklist-toggle'));
    expect(screen.getByTestId('garment-shoes-checklist-worn')).toBeTruthy();
    expect(AsyncStorage.setItem).toHaveBeenLastCalledWith(
      SHOES_CHECKLIST_COLLAPSED_KEY,
      'false',
    );
  });

  it('hydrates persisted collapsed state on repeat visits from both AsyncStorage and localStorage', async () => {
    // 1) Native AsyncStorage persistence -> starts collapsed on repeat visit
    (AsyncStorage.getItem as jest.Mock).mockResolvedValueOnce('true');

    const nativeScreen = await render(
      <GarmentSnapStage isActive onGarmentConfirmed={jest.fn()} />,
    );
    await fireEvent.press(nativeScreen.getByTestId('garment-cam-slot-shoes'));

    await waitFor(() => {
      expect(nativeScreen.queryByTestId('garment-shoes-checklist-body')).toBeNull();
    });
    expect(nativeScreen.getByTestId('garment-shoes-checklist-card')).toBeTruthy();
    expect(nativeScreen.getByText('For best results:')).toBeTruthy();
    await nativeScreen.unmount();

    // 2) Web localStorage persistence -> starts collapsed synchronously on repeat visit
    const store = new Map<string, string>();
    Object.defineProperty(globalThis, 'localStorage', {
      configurable: true,
      writable: true,
      value: {
        getItem: (k: string) => store.get(k) ?? null,
        setItem: (k: string, v: string) => {
          store.set(k, v);
        },
      },
    });

    const firstVisit = await render(
      <GarmentSnapStage isActive onGarmentConfirmed={jest.fn()} />,
    );
    await fireEvent.press(firstVisit.getByTestId('garment-cam-slot-shoes'));
    expect(firstVisit.getByTestId('garment-shoes-checklist-body')).toBeTruthy();

    await fireEvent.press(firstVisit.getByTestId('garment-shoes-checklist-toggle'));
    expect(store.get(SHOES_CHECKLIST_COLLAPSED_KEY)).toBe('true');
    await firstVisit.unmount();

    // Second mount starts collapsed immediately from localStorage
    const repeatVisit = await render(
      <GarmentSnapStage isActive onGarmentConfirmed={jest.fn()} />,
    );
    await fireEvent.press(repeatVisit.getByTestId('garment-cam-slot-shoes'));
    expect(repeatVisit.queryByTestId('garment-shoes-checklist-body')).toBeNull();
    expect(repeatVisit.getByTestId('garment-shoes-checklist-card')).toBeTruthy();
  });

  it('wires user-selected shoe category (e.g. boots) from GarmentSnapStage into setGarmentDraft', async () => {
    const storeMock = makeStoreMock();
    mockUseWardrobe.mockReturnValue(storeMock);
    (ImagePicker.launchImageLibraryAsync as jest.Mock).mockResolvedValueOnce({
      canceled: false,
      assets: [{ uri: 'content://media/wheat_boots.jpg', width: 1080, height: 1440 }],
    });

    const onGarmentConfirmed = jest.fn();
    const screen = await render(
      <GarmentSnapStage isActive onGarmentConfirmed={onGarmentConfirmed} />,
    );

    // Non-shoes slot does not render shoe category selector
    expect(screen.queryByTestId('garment-shoes-category-row')).toBeNull();

    // Select shoes slot + pick "Boots" subtype
    await fireEvent.press(screen.getByTestId('garment-cam-slot-shoes'));
    expect(screen.getByTestId('garment-shoes-category-row')).toBeTruthy();
    await fireEvent.press(screen.getByTestId('garment-shoes-category-boots'));

    // Pick photo from gallery -> confirm -> draft carries category: 'boots' and source: 'flat-lay'
    await fireEvent.press(screen.getByText('Use photo from library'));
    await waitFor(() => {
      expect(screen.getByText('Continue')).toBeTruthy();
    });
    await fireEvent.press(screen.getByText('Continue'));

    expect(storeMock.setGarmentDraft).toHaveBeenCalledWith(
      expect.objectContaining({
        localUri: 'content://media/wheat_boots.jpg',
        slot: 'shoes',
        source: 'flat-lay',
        category: 'boots',
      }),
    );
    expect(onGarmentConfirmed).toHaveBeenCalledTimes(1);
  });
});

describe('Shoe layer P1: stagedPipeline normalize_flatlay payload flag', () => {
  const originalFetch = global.fetch;

  beforeEach(() => {
    jest.clearAllMocks();
    global.fetch = jest.fn();
  });

  afterEach(() => {
    global.fetch = originalFetch;
  });

  it.each<[UiGarmentSlot, boolean]>([
    ['shoes', true],
    ['inner_top', false],
    ['bottom', false],
    ['outerwear', false],
    ['legwear', false],
    ['base_layer', false],
  ])(
    'POST /v2/garments/digitize sends normalize_flatlay=%s for slot=%s',
    async (slot, expectedNormalizeFlatlay) => {
      const mockFetch = global.fetch as jest.Mock;
      mockFetch
        .mockResolvedValueOnce({
          ok: true,
          status: 200,
          json: async () => ({
            job_id: `job_${slot}`,
            garment_id: `g_${slot}`,
          }),
        })
        .mockResolvedValueOnce({
          ok: true,
          status: 200,
          json: async () => ({
            job_id: `job_${slot}`,
            status: 'complete',
            stage: 'complete',
            render_uri: `https://cdn.example.com/${slot}_cutout.png`,
            result: { cutout_uri: `https://cdn.example.com/${slot}_cutout.png` },
          }),
        });

      await runGarmentDigitizeStage('subj_p1', {
        localUri: `file:///${slot}.jpg`,
        slot,
        size: slot === 'shoes' ? '9.5' : 'M',
        source: 'flat-lay',
      });

      const [, postInit] = mockFetch.mock.calls[0];
      const submittedBody = JSON.parse(String(postInit.body));
      expect(submittedBody.slot).toBe(slot);
      expect(submittedBody.normalize_flatlay).toBe(expectedNormalizeFlatlay);
      expect(submittedBody.garment_photo_type).toBe('flat-lay');
    },
  );

  it('POST /v2/garments/digitize passes garment_photo_type="flat-lay" and user category hint (e.g. "boots") and preserves category on DigitizedGarment', async () => {
    const mockFetch = global.fetch as jest.Mock;
    mockFetch
      .mockResolvedValueOnce({
        ok: true,
        status: 200,
        json: async () => ({
          job_id: 'job_boots_1',
          garment_id: 'g_boots_1',
          category: 'boots',
        }),
      })
      .mockResolvedValueOnce({
        ok: true,
        status: 200,
        json: async () => ({
          job_id: 'job_boots_1',
          status: 'complete',
          stage: 'complete',
          render_uri: 'https://cdn.example.com/boots_cutout.png',
          result: {
            cutout_uri: 'https://cdn.example.com/boots_cutout.png',
            garment_photo_type: 'flat-lay',
          },
        }),
      });

    const digitized = await runGarmentDigitizeStage('subj_p1', {
      localUri: 'file:///wheat_boots.jpg',
      slot: 'shoes',
      size: '9.5',
      source: 'flat-lay',
      category: 'Boots',
    });

    const [, postInit] = mockFetch.mock.calls[0];
    const submittedBody = JSON.parse(String(postInit.body));
    expect(submittedBody.slot).toBe('shoes');
    expect(submittedBody.normalize_flatlay).toBe(true);
    expect(submittedBody.garment_photo_type).toBe('flat-lay');
    expect(submittedBody.source).toBe('flat-lay');
    expect(submittedBody.category).toBe('boots');

    expect(digitized.category).toBe('boots');
    expect(digitized.garmentPhotoType).toBe('flat-lay');
  });

  it('Supabase garment_digitize fallback enqueue sends normalize_flatlay=true, garment_photo_type="flat-lay", and category for shoes', async () => {
    const mockFetch = global.fetch as jest.Mock;
    const enqueueSpy = approach2Queue.enqueueJob as jest.Mock;

    // Force Fly Engine POST to fail with 503 so fallback enqueueJob runs, then poll returns complete
    mockFetch
      .mockResolvedValueOnce({ ok: false, status: 503, json: async () => ({}) })
      .mockResolvedValueOnce({
        ok: true,
        status: 200,
        json: async () => ({
          job_id: 'job_supa_shoe_1',
          status: 'complete',
          stage: 'complete',
          render_uri: 'https://cdn.example.com/shoe_cutout.png',
        }),
      });

    const fallbackBoots = await runGarmentDigitizeStage('subj_p1', {
      localUri: 'file:///shoes.jpg',
      slot: 'shoes',
      size: '9.5',
      source: 'flat-lay',
      category: 'boots',
    });

    expect(enqueueSpy).toHaveBeenCalledWith(
      'garment_digitize',
      expect.objectContaining({
        slot: 'shoes',
        normalize_flatlay: true,
        garment_photo_type: 'flat-lay',
        category: 'boots',
      }),
    );
    expect(fallbackBoots.category).toBe('boots');

    enqueueSpy.mockClear();
    mockFetch
      .mockResolvedValueOnce({ ok: false, status: 503, json: async () => ({}) })
      .mockResolvedValueOnce({
        ok: true,
        status: 200,
        json: async () => ({
          job_id: 'job_supa_shoe_1',
          status: 'complete',
          stage: 'complete',
          render_uri: 'https://cdn.example.com/top_cutout.png',
        }),
      });

    await runGarmentDigitizeStage('subj_p1', {
      localUri: 'file:///top.jpg',
      slot: 'inner_top',
      size: 'M',
      source: 'flat-lay',
    });

    expect(enqueueSpy).toHaveBeenCalledWith(
      'garment_digitize',
      expect.objectContaining({
        slot: 'inner_top',
        normalize_flatlay: false,
      }),
    );
  });
});
