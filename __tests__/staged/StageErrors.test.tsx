import fs from 'fs';
import path from 'path';
import React from 'react';
import { act, fireEvent, render } from '@testing-library/react-native';
import { AvatarBuildStage } from '../../app/staged/screens/AvatarBuildStage';
import { DigitizeStage } from '../../app/staged/screens/DigitizeStage';
import { RevealStage } from '../../app/staged/screens/RevealStage';
import * as stagedPipeline from '../../app/staged/services/stagedPipeline';
import { NonRetryableStageError } from '../../app/staged/services/stagedPipeline';
import { useWardrobe, type WardrobeContextValue } from '../../app/staged/state/wardrobeStore';
import {
  AVATAR_COACH_BODY,
  AVATAR_COACH_TITLE,
  CONNECTION_HICCUP_BODY,
  CONNECTION_HICCUP_TITLE,
  DIGITIZE_COACH_BODY,
  DIGITIZE_COACH_TITLE,
  MAX_SERVER_ERROR_CHARS,
  classifyStageError,
} from '../../app/staged/utils/stageErrors';

jest.mock('../../app/staged/state/wardrobeStore', () => ({
  useWardrobe: jest.fn(),
  WardrobeProvider: ({ children }: { children: React.ReactNode }) => children,
}));

const mockUseWardrobe = useWardrobe as jest.MockedFunction<typeof useWardrobe>;

function makeStore(overrides: Partial<WardrobeContextValue> = {}): WardrobeContextValue {
  return {
    hydrated: true,
    subjectId: 'subj_err_test',
    avatar: null,
    garments: [],
    activeLayerIds: [],
    savedOutfits: [],
    graduated: false,
    postGradView: 'closet',
    stageIndex: 1,
    maxUnlockedStage: 1,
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

describe('classifyStageError unit rules', () => {
  it('classifies AbortError, TimeoutError DOMException, and poll TIMEOUT as timeout', () => {
    const domTimeout = new DOMException('Engine POST timeout', 'TimeoutError');
    expect(classifyStageError(domTimeout)).toEqual({
      kind: 'timeout',
      userMessage: CONNECTION_HICCUP_BODY,
    });

    const domAbort = new DOMException('The operation was aborted', 'AbortError');
    expect(classifyStageError(domAbort)).toEqual({
      kind: 'timeout',
      userMessage: CONNECTION_HICCUP_BODY,
    });

    const pollTimeout = new NonRetryableStageError('TIMEOUT');
    expect(classifyStageError(pollTimeout)).toEqual({
      kind: 'timeout',
      userMessage: CONNECTION_HICCUP_BODY,
    });
  });

  it('classifies fetch TypeError and wrapped network outages as network', () => {
    expect(classifyStageError(new TypeError('Network request failed'))).toEqual({
      kind: 'network',
      userMessage: CONNECTION_HICCUP_BODY,
    });

    expect(classifyStageError(new TypeError('Failed to fetch'))).toEqual({
      kind: 'network',
      userMessage: CONNECTION_HICCUP_BODY,
    });

    const undiciErr = Object.assign(new TypeError('fetch failed'), {
      cause: Object.assign(new Error('connect ECONNREFUSED'), { code: 'ECONNREFUSED' }),
    });
    expect(classifyStageError(undiciErr)).toEqual({
      kind: 'network',
      userMessage: CONNECTION_HICCUP_BODY,
    });

    expect(
      classifyStageError(new Error('Storage upload failed (front): Network request failed')),
    ).toEqual({
      kind: 'network',
      userMessage: CONNECTION_HICCUP_BODY,
    });
  });

  it('classifies NonRetryableStageError with engine detail as server and truncates long payloads', () => {
    const shortErr = new NonRetryableStageError('DISK QUOTA: os error 122 on worker pod');
    expect(classifyStageError(shortErr)).toEqual({
      kind: 'server',
      userMessage: 'DISK QUOTA: os error 122 on worker pod',
    });

    const longDetail = `RuntimeError: ${'A'.repeat(240)}`;
    const classified = classifyStageError(new NonRetryableStageError(longDetail));
    expect(classified.kind).toBe('server');
    expect(classified.userMessage.length).toBeLessThanOrEqual(MAX_SERVER_ERROR_CHARS);
    expect(classified.userMessage.endsWith('…')).toBe(true);
  });

  it('preserves explicit CANCELLED as cancelled and unrelated TypeErrors as unknown', () => {
    expect(classifyStageError(new Error('CANCELLED'))).toEqual({
      kind: 'cancelled',
      userMessage: '',
    });

    const codeBug = new TypeError("Cannot read properties of undefined (reading 'foo')");
    expect(classifyStageError(codeBug).kind).toBe('unknown');
  });
});

describe('Staged screens error classification & retry affordance', () => {
  beforeEach(() => {
    jest.clearAllMocks();
  });

  afterEach(() => {
    jest.restoreAllMocks();
  });

  it('AvatarBuildStage shows Connection hiccup + Try again on network failure and re-runs on tap', async () => {
    const runSpy = jest
      .spyOn(stagedPipeline, 'runAvatarBuildStage')
      .mockRejectedValueOnce(new TypeError('Network request failed'))
      .mockImplementationOnce(() => new Promise(() => {}));

    const setBodyDraft = jest.fn();
    mockUseWardrobe.mockReturnValue(
      makeStore({
        bodyDraft: { localUri: 'file:///body_front.jpg' },
        setBodyDraft,
      }),
    );

    const screen = await render(
      <AvatarBuildStage isActive onApproved={jest.fn()} onCancelToCapture={jest.fn()} />,
    );
    await act(async () => {
      await Promise.resolve();
    });

    expect(runSpy).toHaveBeenCalledTimes(1);
    expect(screen.getByText(CONNECTION_HICCUP_TITLE)).toBeTruthy();
    expect(screen.getByText(CONNECTION_HICCUP_BODY)).toBeTruthy();
    expect(screen.queryByText(AVATAR_COACH_BODY)).toBeNull();
    expect(screen.getByText('Try again')).toBeTruthy();
    expect(setBodyDraft).not.toHaveBeenCalled();

    await fireEvent.press(screen.getByTestId('processing-retry-btn'));
    await act(async () => {
      await Promise.resolve();
    });

    expect(runSpy).toHaveBeenCalledTimes(2);
    expect(runSpy).toHaveBeenLastCalledWith(
      'subj_err_test',
      'file:///body_front.jpg',
      expect.any(Object),
    );
  });

  it('AvatarBuildStage shows Connection hiccup on TimeoutError DOMException', async () => {
    jest
      .spyOn(stagedPipeline, 'runAvatarBuildStage')
      .mockRejectedValueOnce(new DOMException('Engine POST timeout', 'TimeoutError'));

    mockUseWardrobe.mockReturnValue(
      makeStore({ bodyDraft: { localUri: 'file:///body_timeout.jpg' } }),
    );

    const screen = await render(
      <AvatarBuildStage isActive onApproved={jest.fn()} onCancelToCapture={jest.fn()} />,
    );
    await act(async () => {
      await Promise.resolve();
    });

    expect(screen.getByText(CONNECTION_HICCUP_TITLE)).toBeTruthy();
    expect(screen.getByText(CONNECTION_HICCUP_BODY)).toBeTruthy();
    expect(screen.getByText('Try again')).toBeTruthy();
  });

  it('AvatarBuildStage retains framing coach copy on engine QA/frame failure and shows truncated detail on non-framing server error', async () => {
    jest
      .spyOn(stagedPipeline, 'runAvatarBuildStage')
      .mockRejectedValueOnce(
        new NonRetryableStageError(
          'QA gate failed: face/head missing (ip1_arcface=0.120 < 0.65, ip4_head_height_px=0.0 <= 2.0)',
        ),
      );

    mockUseWardrobe.mockReturnValue(
      makeStore({ bodyDraft: { localUri: 'file:///body_qa.jpg' } }),
    );

    const qaScreen = await render(
      <AvatarBuildStage isActive onApproved={jest.fn()} onCancelToCapture={jest.fn()} />,
    );
    await act(async () => {
      await Promise.resolve();
    });

    expect(qaScreen.getByText(AVATAR_COACH_TITLE)).toBeTruthy();
    expect(qaScreen.getByText(AVATAR_COACH_BODY)).toBeTruthy();
    expect(qaScreen.queryByText(CONNECTION_HICCUP_TITLE)).toBeNull();
    expect(qaScreen.getByText('Try again')).toBeTruthy();

    jest
      .spyOn(stagedPipeline, 'runAvatarBuildStage')
      .mockRejectedValueOnce(
        new NonRetryableStageError('DISK QUOTA: os error 122 — worker storage full'),
      );

    const srvScreen = await render(
      <AvatarBuildStage isActive onApproved={jest.fn()} onCancelToCapture={jest.fn()} />,
    );
    await act(async () => {
      await Promise.resolve();
    });

    expect(srvScreen.getByText(AVATAR_COACH_TITLE)).toBeTruthy();
    expect(srvScreen.getByText('DISK QUOTA: os error 122 — worker storage full')).toBeTruthy();
    expect(srvScreen.queryByText(AVATAR_COACH_BODY)).toBeNull();
    expect(srvScreen.getByText('Try again')).toBeTruthy();
  });

  it('AvatarBuildStage silently ignores explicit CANCELLED errors', async () => {
    jest
      .spyOn(stagedPipeline, 'runAvatarBuildStage')
      .mockRejectedValueOnce(new Error('CANCELLED'));

    mockUseWardrobe.mockReturnValue(
      makeStore({ bodyDraft: { localUri: 'file:///body_cancel.jpg' } }),
    );

    const screen = await render(
      <AvatarBuildStage isActive onApproved={jest.fn()} onCancelToCapture={jest.fn()} />,
    );
    await act(async () => {
      await Promise.resolve();
    });

    expect(screen.queryByTestId('processing-error-message')).toBeNull();
    expect(screen.queryByText(CONNECTION_HICCUP_TITLE)).toBeNull();
  });

  it('DigitizeStage shows Connection hiccup + Try again on network/timeout, retains coach copy on cutout QA, and re-runs on tap', async () => {
    const draft = {
      localUri: 'file:///garment_tee.jpg',
      slot: 'inner_top' as const,
      size: 'M',
      source: 'flat-lay' as const,
    };
    const runSpy = jest
      .spyOn(stagedPipeline, 'runGarmentDigitizeStage')
      .mockRejectedValueOnce(new TypeError('Failed to fetch'))
      .mockRejectedValueOnce(new DOMException('The operation was aborted', 'AbortError'))
      .mockRejectedValueOnce(
        new NonRetryableStageError('garment-class cutout failed: empty_garment_fg'),
      )
      .mockRejectedValueOnce(new NonRetryableStageError('RuntimeError: CUDA out of memory'));

    const setGarmentDraft = jest.fn();
    mockUseWardrobe.mockReturnValue(
      makeStore({
        stageIndex: 3,
        garmentDraft: draft,
        setGarmentDraft,
      }),
    );

    const screen = await render(
      <DigitizeStage isActive onDigitized={jest.fn()} onCancelToSnap={jest.fn()} />,
    );
    await act(async () => {
      await Promise.resolve();
    });

    // 1. Network failure -> Connection hiccup + Try again
    expect(runSpy).toHaveBeenCalledTimes(1);
    expect(screen.getByText(CONNECTION_HICCUP_TITLE)).toBeTruthy();
    expect(screen.getByText(CONNECTION_HICCUP_BODY)).toBeTruthy();
    expect(screen.queryByText(DIGITIZE_COACH_BODY)).toBeNull();
    expect(setGarmentDraft).not.toHaveBeenCalled();

    // 2. Tap Try again -> re-runs stage -> hits AbortError timeout -> Connection hiccup
    await fireEvent.press(screen.getByTestId('processing-retry-btn'));
    await act(async () => {
      await Promise.resolve();
    });
    expect(runSpy).toHaveBeenCalledTimes(2);
    expect(runSpy).toHaveBeenLastCalledWith('subj_err_test', draft, expect.any(Object));
    expect(screen.getByText(CONNECTION_HICCUP_TITLE)).toBeTruthy();
    expect(screen.getByText(CONNECTION_HICCUP_BODY)).toBeTruthy();

    // 3. Tap Try again -> hits engine cutout QA failure -> garment coach copy retained
    await fireEvent.press(screen.getByTestId('processing-retry-btn'));
    await act(async () => {
      await Promise.resolve();
    });
    expect(runSpy).toHaveBeenCalledTimes(3);
    expect(screen.getByText(DIGITIZE_COACH_TITLE)).toBeTruthy();
    expect(screen.getByText(DIGITIZE_COACH_BODY)).toBeTruthy();

    // 4. Tap Try again -> hits non-framing server failure -> truncated engine error shown
    await fireEvent.press(screen.getByTestId('processing-retry-btn'));
    await act(async () => {
      await Promise.resolve();
    });
    expect(runSpy).toHaveBeenCalledTimes(4);
    expect(screen.getByText(DIGITIZE_COACH_TITLE)).toBeTruthy();
    expect(screen.getByText('RuntimeError: CUDA out of memory')).toBeTruthy();
    expect(screen.queryByText(DIGITIZE_COACH_BODY)).toBeNull();
  });

  it('RevealStage shows Connection hiccup + Try again on network outage and re-runs render', async () => {
    const runSpy = jest
      .spyOn(stagedPipeline, 'runOutfitRenderStage')
      .mockRejectedValueOnce(new TypeError('Network request failed'))
      .mockImplementationOnce(() => new Promise(() => {}));

    mockUseWardrobe.mockReturnValue(
      makeStore({
        stageIndex: 4,
        avatar: {
          avatarId: 'av_1',
          subjectId: 'subj_err_test',
          frontImageUrl: 'https://cdn.example.com/front.jpg',
          avatarUri: 'https://cdn.example.com/twin.png',
          pxPerCm: 4.8,
          createdAt: '2026-12-05T10:00:00Z',
        },
        garments: [
          {
            garmentId: 'g1',
            name: 'Top (M)',
            slot: 'inner_top',
            size: 'M',
            source: 'flat-lay',
            originalImageUri: 'https://cdn.example.com/orig.jpg',
            cutoutUri: 'https://cdn.example.com/cutout.png',
            createdAt: '2026-12-05T10:01:00Z',
          },
        ],
        activeLayerIds: ['g1'],
      }),
    );

    const screen = await render(
      <RevealStage isActive onAddAnotherGarment={jest.fn()} />,
    );
    await act(async () => {
      await Promise.resolve();
    });

    expect(runSpy).toHaveBeenCalledTimes(1);
    expect(screen.getByText(CONNECTION_HICCUP_TITLE)).toBeTruthy();
    expect(screen.getByText(CONNECTION_HICCUP_BODY)).toBeTruthy();

    await fireEvent.press(screen.getByTestId('processing-retry-btn'));
    await act(async () => {
      await Promise.resolve();
    });

    expect(runSpy).toHaveBeenCalledTimes(2);
  });

  it('contains zero hardcoded hex colors in stage error utility and ProcessingStage', () => {
    const repoRoot = path.resolve(__dirname, '..', '..');
    const files = [
      'app/staged/utils/stageErrors.ts',
      'app/staged/components/ProcessingStage.tsx',
      'app/staged/screens/DigitizeStage.tsx',
    ];
    const hexPattern = /#[0-9A-Fa-f]{3,8}\b/g;
    for (const rel of files) {
      const src = fs.readFileSync(path.join(repoRoot, rel), 'utf8');
      const matches = src.match(hexPattern) ?? [];
      expect({ file: rel, matches }).toEqual({ file: rel, matches: [] });
    }
  });
});
