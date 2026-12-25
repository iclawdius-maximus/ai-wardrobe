import React from 'react';
import { act, fireEvent, render, within } from '@testing-library/react-native';
import { StagedFlowScreen } from '../../app/staged/StagedFlowScreen';
import { ClosetStage } from '../../app/staged/screens/ClosetStage';
import {
  GarmentQueueScreen,
  QUEUE_POLL_INTERVAL_MS,
} from '../../app/staged/screens/GarmentQueueScreen';
import { MirrorStage } from '../../app/staged/screens/MirrorStage';
import { UserSettingsScreen } from '../../app/staged/screens/UserSettingsScreen';
import {
  fetchAvatarLayerAssets,
  fetchAvatarPoses,
  fetchSubjectJobs,
} from '../../app/staged/services/stagedPipeline';
import { useWardrobe, type WardrobeContextValue } from '../../app/staged/state/wardrobeStore';
import type { DigitizedGarment, QueueJobItem } from '../../app/staged/types';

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
  POLL_INTERVAL_MS: 5_000,
  fetchAvatarLayerAssets: jest.fn().mockResolvedValue([]),
  fetchAvatarPoses: jest.fn().mockResolvedValue([]),
  fetchSubjectJobs: jest.fn().mockResolvedValue([]),
  requestAvatarPose: jest.fn().mockResolvedValue({
    status: 'pending',
    cacheHit: false,
    imageUri: null,
    jobId: null,
  }),
  runOutfitRenderStage: jest.fn().mockResolvedValue({
    outfitId: 'out_1',
    renderUri: 'https://cdn.example.com/render.png',
    engineUsed: 'track2_vton',
    cacheHit: true,
  }),
  prewarmOnboardingPod: jest.fn(),
}));

jest.mock('../../app/staged/state/wardrobeStore', () => ({
  useWardrobe: jest.fn(),
}));

// Style Prefs v1: the screen loads device-scoped prefs from Supabase on
// mount; unit tests render it offline, so stub the persistence service.
jest.mock('../../app/staged/services/stylePreferences', () => ({
  loadStylePrefs: jest.fn(async () => []),
  toggleStylePref: jest.fn(async (_styleId: string, _enabled: boolean, subjectId?: string | null) => []),
  resolveDeviceId: jest.fn(async (subjectId?: string | null) => subjectId ?? 'anon_test_device'),
  readLocalStylePrefs: jest.fn(async () => []),
}));

const mockUseWardrobe = useWardrobe as jest.MockedFunction<typeof useWardrobe>;
const mockFetchSubjectJobs = fetchSubjectJobs as jest.MockedFunction<typeof fetchSubjectJobs>;
const mockFetchAvatarPoses = fetchAvatarPoses as jest.MockedFunction<typeof fetchAvatarPoses>;
const mockFetchAvatarLayerAssets = fetchAvatarLayerAssets as jest.MockedFunction<
  typeof fetchAvatarLayerAssets
>;

const SAMPLE_GARMENT: DigitizedGarment = {
  garmentId: 'g_top_1',
  name: 'White Tee',
  slot: 'inner_top',
  size: 'M',
  source: 'flat-lay',
  originalImageUri: 'https://cdn.example.com/top_orig.jpg',
  cutoutUri: 'https://cdn.example.com/top_cutout.png',
  createdAt: '2026-12-05T10:00:00Z',
};

function makeStore(overrides: Partial<WardrobeContextValue> = {}): WardrobeContextValue {
  return {
    hydrated: true,
    subjectId: 'subj_q1',
    avatar: {
      avatarId: 'av_subj_q1_mode3a',
      subjectId: 'subj_q1',
      frontImageUrl: 'https://cdn.example.com/front.jpg',
      avatarUri: 'https://cdn.example.com/neutral_twin.png',
      pxPerCm: 4.8,
      createdAt: '2026-12-05T09:00:00Z',
    },
    garments: [SAMPLE_GARMENT],
    activeLayerIds: ['g_top_1'],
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
    openSettings: jest.fn(),
    openGarmentQueue: jest.fn(),
    ...overrides,
  };
}

describe('Addendum A — UserSettings navigation, GarmentQueue rendering, and Mirror pose pill', () => {
  beforeEach(() => {
    jest.clearAllMocks();
    mockFetchSubjectJobs.mockResolvedValue([]);
    mockFetchAvatarPoses.mockResolvedValue([]);
    mockFetchAvatarLayerAssets.mockResolvedValue([]);
  });

  afterEach(() => {
    jest.useRealTimers();
  });

  it('exposes gear icon button on Closet and Mirror headers and wires UserSettings actions + disabled placeholders', async () => {
    const openSettings = jest.fn();
    mockUseWardrobe.mockReturnValue(makeStore({ openSettings }));

    const closet = await render(<ClosetStage />);
    await fireEvent.press(closet.getByTestId('header-settings-btn'));
    expect(openSettings).toHaveBeenCalledTimes(1);

    const mirror = await render(<MirrorStage />);
    await fireEvent.press(mirror.getByTestId('header-settings-btn'));
    expect(openSettings).toHaveBeenCalledTimes(2);

    // Render UserSettingsScreen directly via StagedFlowScreen when postGradView === 'settings'
    const retakeBody = jest.fn();
    const openGarmentQueue = jest.fn();
    const returnToCloset = jest.fn();
    mockUseWardrobe.mockReturnValue(
      makeStore({
        postGradView: 'settings',
        retakeBody,
        openGarmentQueue,
        returnToCloset,
      }),
    );

    const flow = await render(<StagedFlowScreen />);
    expect(flow.getByTestId('user-settings-screen')).toBeTruthy();

    // Avatar Upload launches existing retake_body graduated re-capture flow
    const avatarUploadBtn = flow.getByTestId('settings-avatar-upload-btn');
    expect(within(avatarUploadBtn).getByText('Avatar Upload')).toBeTruthy();
    await fireEvent.press(avatarUploadBtn);
    expect(retakeBody).toHaveBeenCalledTimes(1);

    // Garment Queue row navigates to Garment Queue screen
    const queueRow = flow.getByTestId('settings-garment-queue-row');
    expect(within(queueRow).getByText('Garment Queue')).toBeTruthy();
    await fireEvent.press(queueRow);
    expect(openGarmentQueue).toHaveBeenCalledTimes(1);

    // Style preferences row is LIVE as of Style Prefs v1 — it opens the
    // StylePreferencesScreen; Appearance remains a disabled SOON placeholder.
    const stylePrefsRow = flow.getByTestId('settings-style-prefs-row');
    const appearanceRow = flow.getByTestId('settings-appearance-row');
    expect(within(stylePrefsRow).getByText('Style preferences')).toBeTruthy();
    expect(within(appearanceRow).getByText('Appearance')).toBeTruthy();
    expect(stylePrefsRow.props.accessibilityState).toEqual({ disabled: false });
    expect(appearanceRow.props.accessibilityState).toEqual({ disabled: true });

    // Style preferences row navigates to the StylePreferencesScreen.
    // J mock convention: setPostGradView mutates the mocked store, so we
    // verify the press fires, then swap the mocked return to the
    // style_preferences view and rerender to exercise that render branch
    // (exactly how the garment_queue branch is exercised below).
    await act(async () => {
      fireEvent.press(stylePrefsRow);
      await Promise.resolve();
    });
    mockUseWardrobe.mockReturnValue(
      makeStore({
        postGradView: 'style_preferences',
        retakeBody,
        openGarmentQueue,
        returnToCloset,
      }),
    );
    await act(async () => {
      flow.rerender(<StagedFlowScreen />);
      await Promise.resolve();
    });
    expect(flow.getByTestId('style-preferences-screen')).toBeTruthy();
    expect(flow.getByTestId('style-tab-men')).toBeTruthy();
    expect(flow.getByTestId('style-tab-women')).toBeTruthy();
    expect(within(flow.getByTestId('style-preferences-screen')).getByText('Men')).toBeTruthy();
    expect(within(flow.getByTestId('style-preferences-screen')).getByText('Women')).toBeTruthy();

    // Style screen back chevron returns to Settings (mock-store swap again —
    // the real store's onBack sets postGradView back to 'settings').
    mockUseWardrobe.mockReturnValue(
      makeStore({
        postGradView: 'settings',
        retakeBody,
        openGarmentQueue,
        returnToCloset,
      }),
    );
    await act(async () => {
      flow.rerender(<StagedFlowScreen />);
      await Promise.resolve();
    });

    // Back chevron returns to Closet
    await fireEvent.press(flow.getByTestId('settings-back-btn'));
    expect(returnToCloset).toHaveBeenCalledTimes(1);
  });

  it('renders GarmentQueue empty state when no jobs exist', async () => {
    mockUseWardrobe.mockReturnValue(makeStore({ postGradView: 'garment_queue' }));
    mockFetchSubjectJobs.mockResolvedValue([]);

    const screen = await render(<StagedFlowScreen />);
    await act(async () => {
      await Promise.resolve();
    });

    expect(screen.getByTestId('garment-queue-screen')).toBeTruthy();
    expect(screen.getByTestId('queue-empty-state')).toBeTruthy();
    expect(
      screen.getByText('No jobs yet — add a garment to get started'),
    ).toBeTruthy();
  });

  it('renders all job types, status chips, expandable failed error details, and auto-refreshes every 5s', async () => {
    jest.useFakeTimers();
    const nowIso = new Date().toISOString();
    const sampleJobs: QueueJobItem[] = [
      {
        id: 'j_avatar',
        jobType: 'avatar',
        title: 'Avatar twin',
        status: 'complete',
        stage: 'complete',
        updatedAt: nowIso,
      },
      {
        id: 'j_dig',
        jobType: 'garment_digitize',
        title: 'Digitize · White Tee',
        status: 'complete',
        stage: 'complete',
        garmentId: 'g_top_1',
        updatedAt: nowIso,
      },
      {
        id: 'j_pose',
        jobType: 'avatar_pose',
        title: 'Pose twin · 3/4 Turn',
        status: 'running',
        stage: 'claimed_by_colab_l4',
        poseId: 'three_quarter_turn',
        updatedAt: nowIso,
      },
      {
        id: 'j_gpr_wait',
        jobType: 'garment_pose_render',
        title: 'White Tee · Hand on Hip',
        status: 'pending',
        stage: 'waiting_slot',
        poseId: 'hand_on_hip',
        garmentId: 'g_top_1',
        updatedAt: nowIso,
      },
      {
        id: 'j_render_fail',
        jobType: 'outfit_render',
        title: 'Outfit render (1 layer)',
        status: 'failed',
        stage: 'failed_qa',
        updatedAt: nowIso,
        error: 'Pose QA gate failed (arcface=0.410 < 0.65)',
      },
    ];

    mockUseWardrobe.mockReturnValue(makeStore({ postGradView: 'garment_queue' }));
    mockFetchSubjectJobs.mockResolvedValue(sampleJobs);

    const onBack = jest.fn();
    const screen = await render(<GarmentQueueScreen onBack={onBack} />);
    await act(async () => {
      await Promise.resolve();
    });

    // All 5 job rows & status chips render
    expect(screen.getByText('Avatar twin')).toBeTruthy();
    expect(screen.getByText('Digitize · White Tee')).toBeTruthy();
    expect(screen.getByText('Pose twin · 3/4 Turn')).toBeTruthy();
    expect(screen.getByText('White Tee · Hand on Hip')).toBeTruthy();
    expect(screen.getByText('Outfit render (1 layer)')).toBeTruthy();

    expect(within(screen.getByTestId('queue-job-status-j_avatar')).getByText('Complete')).toBeTruthy();
    expect(within(screen.getByTestId('queue-job-status-j_pose')).getByText('Running')).toBeTruthy();
    expect(within(screen.getByTestId('queue-job-status-j_gpr_wait')).getByText('Pending')).toBeTruthy();
    expect(within(screen.getByTestId('queue-job-status-j_render_fail')).getByText('Failed')).toBeTruthy();

    // Failed row error detail is collapsed initially, then expands on press
    expect(screen.queryByTestId('queue-job-error-j_render_fail')).toBeNull();
    await fireEvent.press(screen.getByTestId('queue-job-row-j_render_fail'));
    const errBox = screen.getByTestId('queue-job-error-j_render_fail');
    expect(within(errBox).getByText('Pose QA gate failed (arcface=0.410 < 0.65)')).toBeTruthy();

    // Tapping again collapses it
    await fireEvent.press(screen.getByTestId('queue-job-row-j_render_fail'));
    expect(screen.queryByTestId('queue-job-error-j_render_fail')).toBeNull();

    // Auto-refresh polls every ~5s while visible
    expect(mockFetchSubjectJobs).toHaveBeenCalledTimes(1);
    await act(async () => {
      jest.advanceTimersByTime(QUEUE_POLL_INTERVAL_MS);
      await Promise.resolve();
    });
    expect(mockFetchSubjectJobs).toHaveBeenCalledTimes(2);

    // Back navigation works
    await fireEvent.press(screen.getByTestId('queue-back-btn'));
    expect(onBack).toHaveBeenCalledTimes(1);

    // Unmounting stops the interval cleanly
    await screen.unmount();
    await act(async () => {
      jest.advanceTimersByTime(QUEUE_POLL_INTERVAL_MS * 3);
      await Promise.resolve();
    });
    expect(mockFetchSubjectJobs).toHaveBeenCalledTimes(2);
  });

  it('Mirror pose pill defaults to Neutral, falls back gracefully when pose assets are absent, and switches when ready', async () => {
    mockUseWardrobe.mockReturnValue(makeStore({ postGradView: 'mirror' }));

    // Initially no pose assets exist for three_quarter_turn
    mockFetchAvatarPoses.mockResolvedValue([
      {
        avatarId: 'av_subj_q1_mode3a',
        poseId: 'neutral_standing',
        label: 'Neutral',
        status: 'complete',
        imageUri: 'https://cdn.example.com/neutral_twin.png',
      },
      {
        avatarId: 'av_subj_q1_mode3a',
        poseId: 'three_quarter_turn',
        label: '3/4 Turn',
        status: 'pending',
        imageUri: null,
      },
    ]);
    mockFetchAvatarLayerAssets.mockResolvedValue([]);

    const mirror = await render(<MirrorStage />);
    await act(async () => {
      await Promise.resolve();
    });

    // Neutral renders first with zero processing hint
    const pill = mirror.getByTestId('mirror-pose-pill');
    expect(within(pill).getByText(/Neutral/)).toBeTruthy();
    expect(mirror.queryByTestId('mirror-pose-processing-hint')).toBeNull();
    expect(mirror.getByTestId('mirror-stage-image').props.source).toEqual({
      uri: 'https://cdn.example.com/neutral_twin.png',
    });

    // Tap pose pill -> shows Neutral, 3/4 Turn, Hand on Hip
    await fireEvent.press(pill);
    expect(mirror.getByTestId('mirror-pose-strip')).toBeTruthy();
    expect(mirror.getByTestId('mirror-pose-option-neutral_standing')).toBeTruthy();
    expect(mirror.getByTestId('mirror-pose-option-three_quarter_turn')).toBeTruthy();
    expect(mirror.getByTestId('mirror-pose-option-hand_on_hip')).toBeTruthy();

    // Select 3/4 Turn while pose asset is pending -> gracefully falls back to Neutral twin + subtle hint
    await fireEvent.press(mirror.getByTestId('mirror-pose-option-three_quarter_turn'));
    await act(async () => {
      await Promise.resolve();
    });
    expect(mirror.getByTestId('mirror-pose-processing-hint')).toBeTruthy();
    expect(mirror.getByTestId('mirror-stage-image').props.source).toEqual({
      uri: 'https://cdn.example.com/neutral_twin.png',
    });

    // Now simulate hand_on_hip pose twin + pose-scoped layer asset ready
    mockFetchAvatarPoses.mockResolvedValue([
      {
        avatarId: 'av_subj_q1_mode3a',
        poseId: 'hand_on_hip',
        label: 'Hand on Hip',
        status: 'complete',
        imageUri: 'https://cdn.example.com/poses/hand_on_hip/avatar_pose.png',
      },
    ]);
    mockFetchAvatarLayerAssets.mockResolvedValue([
      {
        garmentId: 'g_top_1',
        slot: 'inner_top',
        zIndex: 20,
        poseId: 'hand_on_hip',
        variant: 'plain',
        uri: 'https://cdn.example.com/poses/hand_on_hip/layer_20_inner_top_g_top_1.png',
      },
    ]);

    await fireEvent.press(mirror.getByTestId('mirror-pose-pill'));
    await fireEvent.press(mirror.getByTestId('mirror-pose-option-hand_on_hip'));
    await act(async () => {
      await Promise.resolve();
    });

    // Posed twin + pose-scoped layer asset render directly; processing hint disappears
    expect(mirror.queryByTestId('mirror-pose-processing-hint')).toBeNull();
    expect(mirror.getByTestId('mirror-stage-image').props.source).toEqual({
      uri: 'https://cdn.example.com/poses/hand_on_hip/avatar_pose.png',
    });
    expect(
      mirror.getByTestId('mirror-layer-asset-inner_top-g_top_1').props.source,
    ).toEqual({
      uri: 'https://cdn.example.com/poses/hand_on_hip/layer_20_inner_top_g_top_1.png',
    });
  });

  it('UserSettingsScreen renders standalone cleanly with back button', async () => {
    const onBack = jest.fn();
    const onAvatarUpload = jest.fn();
    const onOpenGarmentQueue = jest.fn();
    const screen = await render(
      <UserSettingsScreen
        onBack={onBack}
        onAvatarUpload={onAvatarUpload}
        onOpenGarmentQueue={onOpenGarmentQueue}
      />,
    );
    expect(screen.getByText('Settings')).toBeTruthy();
    await fireEvent.press(screen.getByTestId('settings-back-btn'));
    expect(onBack).toHaveBeenCalledTimes(1);
  });
});
