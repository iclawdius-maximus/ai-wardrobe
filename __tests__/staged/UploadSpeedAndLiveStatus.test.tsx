import fs from 'fs';
import path from 'path';
import React from 'react';
import { AppState } from 'react-native';
import { act, fireEvent, render, within } from '@testing-library/react-native';
import { JobProgressBar } from '../../app/staged/components/JobProgressBar';
import { AvatarBuildStage } from '../../app/staged/screens/AvatarBuildStage';
import { ClosetStage } from '../../app/staged/screens/ClosetStage';
import { DigitizeStage } from '../../app/staged/screens/DigitizeStage';
import { GarmentQueueScreen } from '../../app/staged/screens/GarmentQueueScreen';
import * as stagedPipeline from '../../app/staged/services/stagedPipeline';
import { useWardrobe, type WardrobeContextValue } from '../../app/staged/state/wardrobeStore';
import type { DigitizedGarment, LiveJobProgress, QueueJobItem } from '../../app/staged/types';
import {
  AVATAR_STAGE_ORDER,
  DIGITIZE_STAGE_ORDER,
  computeWeightedJobProgress,
  formatQueueStageLabel,
} from '../../app/staged/utils/jobStages';

jest.mock('../../lib/approach2/queue', () => ({
  uploadCaptureImage: jest.fn().mockResolvedValue('https://cdn.example.com/uploaded.jpg'),
  enqueueJob: jest.fn().mockResolvedValue('job_supa_fallback'),
  pollJobUntilDone: jest.fn(),
}));

jest.mock('../../app/staged/state/wardrobeStore', () => ({
  useWardrobe: jest.fn(),
  WardrobeProvider: ({ children }: { children: React.ReactNode }) => children,
}));

const mockUseWardrobe = useWardrobe as jest.MockedFunction<typeof useWardrobe>;

function makeStore(overrides: Partial<WardrobeContextValue> = {}): WardrobeContextValue {
  return {
    hydrated: true,
    subjectId: 'subj_u1',
    avatar: {
      avatarId: 'av_subj_u1_mode3a',
      subjectId: 'subj_u1',
      frontImageUrl: 'https://cdn.example.com/front.jpg',
      avatarUri: 'https://cdn.example.com/twin.png',
      pxPerCm: 4.8,
      createdAt: '2026-12-05T10:00:00Z',
    },
    garments: [],
    activeLayerIds: [],
    savedOutfits: [],
    graduated: true,
    postGradView: 'closet',
    stageIndex: 3,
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
    updateGarment: jest.fn(),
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

describe('Upload Speed-Up, Live Job Status, Always-Warm Pod, and JobProgressBar', () => {
  const originalFetch = global.fetch;

  beforeEach(() => {
    jest.clearAllMocks();
    jest.useRealTimers();
    global.fetch = jest.fn();
  });

  afterEach(() => {
    jest.restoreAllMocks();
    global.fetch = originalFetch;
    jest.useRealTimers();
  });

  it('computes honest weighted progress, shimmers only pre-first-poll or pod_boot, never goes backwards, and shows retry text', async () => {
    const estimates = { upload_ack: 0, pod_boot: 0, cutout: 20, measure: 15, normalize: 0, enrich: 3 };

    // Pre-first-poll -> indeterminate shimmer
    const prePoll = computeWeightedJobProgress({
      stage: 'queued',
      stageOrder: DIGITIZE_STAGE_ORDER,
      stageEstimates: estimates,
      elapsedSec: 2,
      hasPolled: false,
    });
    expect(prePoll.indeterminate).toBe(true);

    // pod_boot -> indeterminate shimmer
    const booting = computeWeightedJobProgress({
      stage: 'pod_boot',
      stageOrder: DIGITIZE_STAGE_ORDER,
      stageEstimates: { ...estimates, pod_boot: 90 },
      elapsedSec: 12,
      hasPolled: true,
    });
    expect(booting.indeterminate).toBe(true);
    expect(booting.etaText).toBe('Booting GPU…');

    // cutout -> determinate progress, ~Ns left
    const cutout = computeWeightedJobProgress({
      stage: 'cutout',
      stageOrder: DIGITIZE_STAGE_ORDER,
      stageEstimates: estimates,
      elapsedSec: 10,
      hasPolled: true,
    });
    expect(cutout.indeterminate).toBe(false);
    expect(cutout.pct).toBeGreaterThan(10);
    expect(cutout.etaText).toMatch(/^≈\d+s left$/);

    // measure after fast cutout -> self-correcting remaining ETA, strictly higher pct
    const measure = computeWeightedJobProgress({
      stage: 'measure',
      stageOrder: DIGITIZE_STAGE_ORDER,
      stageEstimates: estimates,
      stageHistory: [{ stage: 'cutout', seconds: 10 }],
      elapsedSec: 12,
      hasPolled: true,
      previousPct: cutout.pct,
    });
    expect(measure.pct).toBeGreaterThan(cutout.pct);
    expect(measure.indeterminate).toBe(false);

    // Monotonic guard: retry stage holds pct and emits retry text (never goes backwards!)
    const retry = computeWeightedJobProgress({
      stage: 'retrying_cutout',
      stageOrder: DIGITIZE_STAGE_ORDER,
      stageEstimates: estimates,
      elapsedSec: 14,
      hasPolled: true,
      previousPct: measure.pct,
    });
    expect(retry.pct).toBe(measure.pct);
    expect(retry.retrying).toBe(true);
    expect(retry.retryText).toBe('Retrying cutout…');

    // Render JobProgressBar across shimmer -> determinate -> retry transitions
    const view = await render(
      <JobProgressBar
        stage="pod_boot"
        stageOrder={DIGITIZE_STAGE_ORDER}
        stageEstimates={estimates}
        elapsedSec={3}
        hasPolled={true}
        jobId="j1"
      />,
    );
    expect(view.getByTestId('job-progress-bar-shimmer')).toBeTruthy();

    await view.rerender(
      <JobProgressBar
        stage="measure"
        stageOrder={DIGITIZE_STAGE_ORDER}
        stageEstimates={estimates}
        elapsedSec={22}
        hasPolled={true}
        jobId="j1"
      />,
    );
    expect(view.queryByTestId('job-progress-bar-shimmer')).toBeNull();
    expect(view.getByTestId('job-progress-bar-fill')).toBeTruthy();

    await view.rerender(
      <JobProgressBar
        stage="retrying_cutout"
        stageOrder={DIGITIZE_STAGE_ORDER}
        stageEstimates={estimates}
        elapsedSec={24}
        hasPolled={true}
        jobId="j1"
      />,
    );
    expect(view.getByTestId('job-progress-bar-retry-label')).toBeTruthy();
    expect(view.getByText('Retrying cutout…')).toBeTruthy();
  });

  it('maps fine worker stages to friendly labels in GarmentQueueScreen', async () => {
    expect(formatQueueStageLabel('pod_boot')).toBe('Booting GPU…');
    expect(formatQueueStageLabel('cutout')).toBe('Removing background…');
    expect(formatQueueStageLabel('measure')).toBe('Measure & normalize…');
    expect(formatQueueStageLabel('normalize')).toBe('Measure & normalize…');
    expect(formatQueueStageLabel('usable')).toBe('Enhancing…');
    expect(formatQueueStageLabel('enrich')).toBe('Enhancing…');

    const nowIso = new Date().toISOString();
    const queueJobs: QueueJobItem[] = [
      { id: 'q1', jobType: 'garment_digitize', title: 'Digitize · Tee', status: 'running', stage: 'pod_boot', updatedAt: nowIso },
      { id: 'q2', jobType: 'garment_digitize', title: 'Digitize · Jeans', status: 'running', stage: 'cutout', updatedAt: nowIso },
      { id: 'q3', jobType: 'garment_digitize', title: 'Digitize · Jacket', status: 'running', stage: 'measure', updatedAt: nowIso },
      { id: 'q4', jobType: 'garment_digitize', title: 'Digitize · Boots', status: 'running', stage: 'enrich', updatedAt: nowIso },
    ];
    mockUseWardrobe.mockReturnValue(makeStore());
    jest.spyOn(stagedPipeline, 'fetchSubjectJobs').mockResolvedValue(queueJobs);

    const screen = await render(<GarmentQueueScreen onBack={jest.fn()} />);
    await act(async () => {
      await Promise.resolve();
    });

    expect(screen.getByText('Booting GPU…')).toBeTruthy();
    expect(screen.getByText('Removing background…')).toBeTruthy();
    expect(screen.getByText('Measure & normalize…')).toBeTruthy();
    expect(screen.getByText('Enhancing…')).toBeTruthy();
  });

  it('runGarmentDigitizeStage performs async POST admission, polls every 2s, emits live updates, and handles failures + abort', async () => {
    jest.useFakeTimers();
    const mockFetch = global.fetch as jest.Mock;

    // 1) Happy path: POST admission -> poll cutout -> poll usable (with cutout_uri) -> poll complete
    mockFetch
      .mockResolvedValueOnce({
        ok: true,
        status: 200,
        json: async () => ({
          job_id: 'job_dig_async_1',
          garment_id: 'g_async_1',
          estimated_sec: 38,
          stage_estimates: { upload_ack: 0, pod_boot: 0, cutout: 20, measure: 15, normalize: 0, enrich: 3 },
          specs_cm: { chest_cm: 104 },
        }),
      })
      .mockResolvedValueOnce({
        ok: true,
        status: 200,
        json: async () => ({
          job_id: 'job_dig_async_1',
          status: 'running',
          stage: 'cutout',
          stage_estimates: { upload_ack: 0, pod_boot: 0, cutout: 20, measure: 15, normalize: 0, enrich: 3 },
          stage_history: [],
        }),
      })
      .mockResolvedValueOnce({
        ok: true,
        status: 200,
        json: async () => ({
          job_id: 'job_dig_async_1',
          status: 'running',
          stage: 'usable',
          cutout_uri: 'https://cdn.example.com/g_async_1_cutout.png',
          stage_history: [{ stage: 'cutout', seconds: 16 }],
        }),
      })
      .mockResolvedValueOnce({
        ok: true,
        status: 200,
        json: async () => ({
          job_id: 'job_dig_async_1',
          status: 'complete',
          stage: 'complete',
          render_uri: 'https://cdn.example.com/g_async_1_cutout.png',
          result: {
            cutout_uri: 'https://cdn.example.com/g_async_1_cutout.png',
            garment_photo_type: 'flat-lay',
            original_image_uri: 'https://cdn.example.com/uploaded.jpg',
          },
        }),
      });

    const updates: LiveJobProgress[] = [];
    const runPromise = stagedPipeline.runGarmentDigitizeStage(
      'subj_u1',
      { localUri: 'file:///local_tee.jpg', slot: 'inner_top', size: 'M', source: 'flat-lay' },
      { onJobUpdate: (u) => updates.push(u) },
    );

    // Advance through the 2s polls
    await act(async () => {
      await Promise.resolve();
      await Promise.resolve();
    });
    await act(async () => {
      jest.advanceTimersByTime(stagedPipeline.DIGITIZE_POLL_INTERVAL_MS);
      await Promise.resolve();
    });
    await act(async () => {
      jest.advanceTimersByTime(stagedPipeline.DIGITIZE_POLL_INTERVAL_MS);
      await Promise.resolve();
    });
    await act(async () => {
      jest.advanceTimersByTime(stagedPipeline.DIGITIZE_POLL_INTERVAL_MS);
      await Promise.resolve();
    });

    const result = await runPromise;
    expect(result.garmentId).toBe('g_async_1');
    expect(result.cutoutUri).toBe('https://cdn.example.com/g_async_1_cutout.png');
    expect(result.specsCm).toEqual({ chest_cm: 104 });
    expect(result.enhancing).toBe(false);
    expect(updates.some((u) => u.stage === 'cutout' && u.hasPolled)).toBe(true);
    expect(updates.some((u) => u.stage === 'usable' && u.cutoutUri === 'https://cdn.example.com/g_async_1_cutout.png')).toBe(true);

    // 2) Admission 4xx failure surfaces immediately
    mockFetch.mockResolvedValueOnce({ ok: false, status: 422, json: async () => ({}) });
    await expect(
      stagedPipeline.runGarmentDigitizeStage('subj_u1', {
        localUri: 'file:///bad.jpg',
        slot: 'inner_top',
        size: 'M',
        source: 'flat-lay',
      }),
    ).rejects.toThrow('DIGITIZE_ADMISSION_FAILED_422');

    // 3) Client abort throws CANCELLED
    const ac = new AbortController();
    ac.abort();
    await expect(
      stagedPipeline.runGarmentDigitizeStage(
        'subj_u1',
        { localUri: 'file:///abort.jpg', slot: 'inner_top', size: 'M', source: 'flat-lay' },
        { signal: ac.signal },
      ),
    ).rejects.toThrow('CANCELLED');
  });

  it('DigitizeStage shows optimistic local thumbnail, reveals cutout progressively, allows leaving to Closet, and shows error copy on failure', async () => {
    let capturedOnUpdate: ((u: LiveJobProgress) => void) | undefined;
    let rejectRun: ((err: Error) => void) | undefined;

    jest.spyOn(stagedPipeline, 'runGarmentDigitizeStage').mockImplementation(
      (_sid, _draft, callbacks) => {
        capturedOnUpdate = callbacks?.onJobUpdate;
        return new Promise((_resolve, reject) => {
          rejectRun = reject;
        });
      },
    );

    const addDigitizedGarment = jest.fn();
    const setGarmentDraft = jest.fn();
    const onLeaveToCloset = jest.fn();
    mockUseWardrobe.mockReturnValue(
      makeStore({
        garmentDraft: {
          localUri: 'file:///snap_shirt.jpg',
          slot: 'inner_top',
          size: 'L',
          source: 'flat-lay',
        },
        addDigitizedGarment,
        setGarmentDraft,
      }),
    );

    const screen = await render(
      <DigitizeStage
        isActive
        onDigitized={jest.fn()}
        onCancelToSnap={jest.fn()}
        onLeaveToCloset={onLeaveToCloset}
      />,
    );

    // Optimistic local thumbnail renders immediately with "Removing background…" overlay
    expect(screen.getByTestId('processing-optimistic-thumb').props.source).toEqual({
      uri: 'file:///snap_shirt.jpg',
    });
    expect(screen.getByTestId('processing-optimistic-overlay')).toBeTruthy();
    expect(screen.getByText('Removing background…')).toBeTruthy();

    // Poll delivers cutout_uri at usable stage -> progressive reveal!
    await act(async () => {
      capturedOnUpdate?.({
        jobId: 'job_prog_1',
        status: 'running',
        stage: 'usable',
        elapsedSec: 22,
        cutoutUri: 'https://cdn.example.com/real_cutout.png',
        hasPolled: true,
      });
    });

    expect(screen.getByTestId('processing-revealed-image').props.source).toEqual({
      uri: 'https://cdn.example.com/real_cutout.png',
    });
    expect(screen.getByText('Enhancing details… ok to leave this screen')).toBeTruthy();

    // Tapping "Go to Closet" commits enhancing garment and leaves screen cleanly
    await fireEvent.press(screen.getByTestId('digitize-leave-to-closet-btn'));
    expect(addDigitizedGarment).toHaveBeenCalledWith(
      expect.objectContaining({
        cutoutUri: 'https://cdn.example.com/real_cutout.png',
        enhancing: true,
        digitizeJobId: 'job_prog_1',
      }),
    );
    expect(onLeaveToCloset).toHaveBeenCalledTimes(1);

    // Separate mount: unclassified admission error shows neutral retry copy (never framing coach copy)
    const errScreen = await render(
      <DigitizeStage isActive onDigitized={jest.fn()} onCancelToSnap={jest.fn()} />,
    );
    await act(async () => {
      rejectRun?.(new Error('DIGITIZE_ADMISSION_FAILED_422'));
      await Promise.resolve();
    });
    expect(
      errScreen.getByText('Something went wrong — please try again.'),
    ).toBeTruthy();
    expect(
      errScreen.queryByText(
        "Let's try that again — lay the garment flat on a plain surface with even light.",
      ),
    ).toBeNull();
  });

  it('ClosetStage renders enhancing chip and clears it when background job completes', async () => {
    const updateGarment = jest.fn();
    const enhancingGarment: DigitizedGarment = {
      garmentId: 'g_enh_1',
      name: 'Top (M)',
      slot: 'inner_top',
      size: 'M',
      source: 'flat-lay',
      originalImageUri: 'https://cdn.example.com/orig.jpg',
      cutoutUri: 'https://cdn.example.com/cutout.png',
      enhancing: true,
      digitizeJobId: 'job_enh_1',
      createdAt: '2026-12-05T14:00:00Z',
    };
    mockUseWardrobe.mockReturnValue(
      makeStore({
        garments: [enhancingGarment],
        updateGarment,
      }),
    );
    jest.spyOn(stagedPipeline, 'fetchJobStatus').mockResolvedValue({
      job_id: 'job_enh_1',
      status: 'complete',
      stage: 'complete',
      render_uri: 'https://cdn.example.com/cutout_final.png',
    });

    const screen = await render(<ClosetStage />);
    expect(screen.getByTestId('garment-enhancing-chip-g_enh_1')).toBeTruthy();
    expect(within(screen.getByTestId('garment-enhancing-chip-g_enh_1')).getByText('Enhancing…')).toBeTruthy();

    await act(async () => {
      await Promise.resolve();
    });
    expect(updateGarment).toHaveBeenCalledWith('g_enh_1', {
      enhancing: false,
      cutoutUri: 'https://cdn.example.com/cutout_final.png',
    });
  });

  it('AvatarBuildStage (S2) adopts shared JobProgressBar driven by live stage updates', async () => {
    let capturedOnUpdate: ((u: LiveJobProgress) => void) | undefined;
    jest.spyOn(stagedPipeline, 'runAvatarBuildStage').mockImplementation(
      (_sid, _uri, callbacks) => {
        capturedOnUpdate = callbacks?.onJobUpdate;
        return new Promise(() => {});
      },
    );
    mockUseWardrobe.mockReturnValue(
      makeStore({
        graduated: false,
        avatar: null,
        bodyDraft: { localUri: 'file:///body_front.jpg' },
      }),
    );

    const screen = await render(
      <AvatarBuildStage isActive onApproved={jest.fn()} onCancelToCapture={jest.fn()} />,
    );
    expect(screen.getByTestId('job-progress-bar')).toBeTruthy();

    await act(async () => {
      capturedOnUpdate?.({
        jobId: 'job_av_1',
        status: 'running',
        stage: 'cutout',
        elapsedSec: 9,
        stageEstimates: { upload_ack: 0, pod_boot: 0, cutout: 18, measure: 12, normalize: 0, enrich: 3 },
        hasPolled: true,
      });
    });

    expect(screen.getByTestId('job-progress-bar-fill')).toBeTruthy();
    expect(AVATAR_STAGE_ORDER).toContain('cutout');
  });

  it('always-warm AppState keep-alive pings every 60s while active and releases on background', async () => {
    jest.useFakeTimers();
    const mockFetch = global.fetch as jest.Mock;
    mockFetch.mockResolvedValue({ ok: true, json: async () => ({ ok: true }) });

    let appStateHandler: ((state: string) => void) | null = null;
    const removeMock = jest.fn();
    jest.spyOn(AppState, 'addEventListener').mockImplementation((_type, cb) => {
      appStateHandler = cb as (state: string) => void;
      return { remove: removeMock } as ReturnType<typeof AppState.addEventListener>;
    });

    const keepAliveSpy = jest.spyOn(stagedPipeline, 'sendPodKeepAlive');
    const releaseSpy = jest.spyOn(stagedPipeline, 'releasePodKeepAlive');

    // Render RootLayout with lightweight navigation mocks
    jest.doMock('@react-navigation/native', () => ({
      NavigationContainer: ({ children }: { children: React.ReactNode }) => children,
    }));
    jest.doMock('@react-navigation/native-stack', () => ({
      createNativeStackNavigator: () => ({
        Navigator: ({ children }: { children: React.ReactNode }) => children,
        Screen: () => null,
      }),
    }));
    jest.doMock('react-native-safe-area-context', () => ({
      SafeAreaProvider: ({ children }: { children: React.ReactNode }) => children,
    }));
    jest.doMock('../../lib/ota/AutoUpdateOverlay', () => () => null);
    jest.doMock('../../app/staged/StagedFlowScreen', () => ({ StagedFlowScreen: () => null }));

    mockUseWardrobe.mockReturnValue(makeStore({ subjectId: 'subj_alive' }));
    // eslint-disable-next-line @typescript-eslint/no-require-imports
    const RootLayout = require('../../app/_layout').default;

    const tree = await render(<RootLayout />);
    expect(keepAliveSpy).toHaveBeenCalledTimes(1);
    expect(keepAliveSpy).toHaveBeenCalledWith('subj_alive');

    // Repeats every 60s while active
    await act(async () => {
      jest.advanceTimersByTime(stagedPipeline.KEEP_ALIVE_INTERVAL_MS);
    });
    expect(keepAliveSpy).toHaveBeenCalledTimes(2);

    // Transient iOS 'inactive' must NOT release pod
    await act(async () => {
      appStateHandler?.('inactive');
    });
    expect(releaseSpy).not.toHaveBeenCalled();

    // AppState -> background clears interval and fires releasePodKeepAlive
    await act(async () => {
      appStateHandler?.('background');
    });
    expect(releaseSpy).toHaveBeenCalledTimes(1);
    expect(releaseSpy).toHaveBeenCalledWith('subj_alive');

    // No further keep-alive pings while backgrounded
    await act(async () => {
      jest.advanceTimersByTime(stagedPipeline.KEEP_ALIVE_INTERVAL_MS * 3);
    });
    expect(keepAliveSpy).toHaveBeenCalledTimes(2);

    // Returning to active resumes keep-alive ping + single 60s interval
    await act(async () => {
      appStateHandler?.('active');
    });
    expect(keepAliveSpy).toHaveBeenCalledTimes(3);

    await tree.unmount();
    expect(removeMock).toHaveBeenCalledTimes(1);
  });

  it('contains zero hardcoded hex colors in new and updated Monolith UI files', () => {
    const repoRoot = path.resolve(__dirname, '..', '..');
    const filesToCheck = [
      'app/staged/components/JobProgressBar.tsx',
      'app/staged/screens/DigitizeStage.tsx',
      'app/staged/screens/GarmentQueueScreen.tsx',
      'app/staged/components/ProcessingStage.tsx',
    ];
    const hexPattern = /#[0-9A-Fa-f]{3,8}\b/g;
    for (const rel of filesToCheck) {
      const src = fs.readFileSync(path.join(repoRoot, rel), 'utf8');
      const matches = src.match(hexPattern) ?? [];
      expect({ file: rel, matches }).toEqual({ file: rel, matches: [] });
    }
  });
});
