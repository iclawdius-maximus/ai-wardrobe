import fs from 'fs';
import path from 'path';
import React from 'react';
import { Text } from 'react-native';
import { act, fireEvent, render, waitFor } from '@testing-library/react-native';
import AsyncStorage from '@react-native-async-storage/async-storage';
import * as Camera from 'expo-camera';
import * as ImageManipulator from 'expo-image-manipulator';
import * as ImagePicker from 'expo-image-picker';
import { supabase } from '../../lib/supabase';
import { AvatarBuildStage } from '../../app/staged/screens/AvatarBuildStage';
import { BodyCaptureStage } from '../../app/staged/screens/BodyCaptureStage';
import * as stagedPipeline from '../../app/staged/services/stagedPipeline';
import { NonRetryableStageError } from '../../app/staged/services/stagedPipeline';
import { WardrobeProvider, useWardrobe } from '../../app/staged/state/wardrobeStore';
import {
  isValidBodyPhotoUrl,
  resolveExistingBodyPhoto,
} from '../../app/staged/utils/bodyPhoto';
import * as bodyPhotoUtil from '../../app/staged/utils/bodyPhoto';
import {
  MAX_PORTRAIT_ASPECT_RATIO,
  MIN_DARK_FRAME_B64_LEN,
  checkBodyCaptureFrame,
} from '../../app/staged/utils/frameCoverage';
import {
  AVATAR_COACH_BODY,
  UNKNOWN_STAGE_ERROR_MESSAGE,
  UNKNOWN_STAGE_ERROR_TITLE,
  isFramingOrQaEngineError,
  isNondeterministicAvatarQaError,
  resolveStageErrorPresentation,
} from '../../app/staged/utils/stageErrors';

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

const mockManipulateAsync = ImageManipulator.manipulateAsync as jest.MockedFunction<
  typeof ImageManipulator.manipulateAsync
>;

describe('Task A: EXIF-safe, fail-open body frame coverage checks', () => {
  beforeEach(() => {
    jest.clearAllMocks();
  });

  it('uses post-EXIF thumbnail dimensions instead of raw pre-rotation sensor width/height', async () => {
    // Raw camera sensor reports 4032x3024 (landscape 1.33) with EXIF Orientation 6,
    // while manipulator output thumb is upright 96x128 (aspect 0.75).
    mockManipulateAsync.mockResolvedValueOnce({
      uri: 'file:///thumb.jpg',
      width: 96,
      height: 128,
      base64: 'A'.repeat(1800),
    });

    const result = await checkBodyCaptureFrame('file:///portrait_exif6.jpg', 4032, 3024, {
      source: 'camera',
    });

    expect(result.ok).toBe(true);
    expect(result.advisory).toBe(false);
    expect(result.tip).toBeUndefined();
    expect(result.aspectRatio).toBeCloseTo(96 / 128, 3);
  });

  it('accepts clean plain-wall photos whose 96px JPEG compresses to 800-1300 bytes', async () => {
    mockManipulateAsync.mockResolvedValueOnce({
      uri: 'file:///thumb.jpg',
      width: 96,
      height: 128,
      base64: 'B'.repeat(950),
    });

    const result = await checkBodyCaptureFrame('file:///plain_wall.jpg', 1080, 1920, {
      source: 'camera',
    });

    expect(MIN_DARK_FRAME_B64_LEN).toBe(600);
    expect(result.ok).toBe(true);
    expect(result.advisory).toBe(false);
    expect(result.tip).toBeUndefined();
  });

  it('treats very dark or horizontal camera frames as advisory soft warnings, never hard rejections', async () => {
    mockManipulateAsync.mockResolvedValueOnce({
      uri: 'file:///thumb_dark.jpg',
      width: 96,
      height: 128,
      base64: 'C'.repeat(400),
    });

    const darkRes = await checkBodyCaptureFrame('file:///dark.jpg', 1080, 1920, {
      source: 'camera',
    });
    expect(darkRes.ok).toBe(true);
    expect(darkRes.advisory).toBe(true);
    expect(darkRes.tip).toContain('Use photo anyway');
    expect(darkRes.tip?.toLowerCase()).not.toContain('step back');

    mockManipulateAsync.mockResolvedValueOnce({
      uri: 'file:///thumb_wide.jpg',
      width: 160,
      height: 96,
      base64: 'D'.repeat(2400),
    });

    const wideRes = await checkBodyCaptureFrame('file:///wide.jpg', 1600, 960, {
      source: 'camera',
    });
    expect(MAX_PORTRAIT_ASPECT_RATIO).toBe(1.35);
    expect(wideRes.ok).toBe(true);
    expect(wideRes.advisory).toBe(true);
    expect(wideRes.tip).toContain('Use photo anyway');
  });

  it('never runs heuristic checks or rejects gallery-picked photos', async () => {
    const result = await checkBodyCaptureFrame('content://media/picker/1', 4032, 3024, {
      source: 'gallery',
    });

    expect(result.ok).toBe(true);
    expect(result.advisory).toBe(false);
    expect(result.tip).toBeUndefined();
    expect(mockManipulateAsync).not.toHaveBeenCalled();
  });

  it('BodyCaptureStage surfaces soft advisory with "Use photo anyway" override that proceeds to Stage 2', async () => {
    jest.spyOn(bodyPhotoUtil, 'fetchExistingBodyPhotoFromSupabase').mockResolvedValueOnce(null);
    mockManipulateAsync.mockResolvedValueOnce({
      uri: 'file:///thumb_dark.jpg',
      width: 96,
      height: 128,
      base64: 'X'.repeat(300),
    });
    mockCameraTakePicture = jest.fn().mockResolvedValueOnce({
      uri: 'file:///dark_camera.jpg',
      width: 1080,
      height: 1920,
    });

    const mockUseCameraPermissions = Camera.useCameraPermissions as jest.Mock;
    mockUseCameraPermissions.mockReturnValue([
      { granted: true },
      jest.fn().mockResolvedValue({ granted: true }),
    ]);

    const onCaptureReady = jest.fn();
    const screen = await render(
      <WardrobeProvider>
        <BodyCaptureStage isActive onCaptureReady={onCaptureReady} />
      </WardrobeProvider>,
    );

    await waitFor(() => {
      expect(screen.getByLabelText('Capture full body photo')).toBeTruthy();
    });

    await fireEvent.press(screen.getByLabelText('Capture full body photo'));

    await waitFor(() => {
      expect(screen.getByTestId('body-capture-use-anyway')).toBeTruthy();
    });
    expect(onCaptureReady).not.toHaveBeenCalled();

    await fireEvent.press(screen.getByTestId('body-capture-use-anyway'));
    expect(onCaptureReady).toHaveBeenCalledTimes(1);

    mockUseCameraPermissions.mockReturnValue([
      { granted: false },
      jest.fn().mockResolvedValue({ granted: false }),
    ]);
  });
});

describe('Task B: stageErrors neutral unknown errors and tightened avatar framing patterns', () => {
  it('never maps unknown/unclassified errors to framing-coach copy and always sets preferRetry:true', () => {
    const unknownErrors = [
      new Error('Storage upload failed (front): 502 Bad Gateway'),
      new Error('HTTP 502'),
      new TypeError("Cannot read properties of undefined (reading 'avatar_id')"),
      new Error('STAGE_FAILED'),
    ];

    for (const err of unknownErrors) {
      const pres = resolveStageErrorPresentation('avatar', err);
      expect(pres).toEqual({
        kind: 'unknown',
        title: UNKNOWN_STAGE_ERROR_TITLE,
        body: UNKNOWN_STAGE_ERROR_MESSAGE,
        preferRetry: true,
      });
      expect(pres?.body).not.toBe(AVATAR_COACH_BODY);
    }
  });

  it('does NOT map worker/VLM nondeterminism to framing coach copy; surfaces neutral retry copy', () => {
    const nondeterministicErrors = [
      'QA gate failed',
      'VLM audit_capture rejected: full_body_visible=false',
      'camera_tilt warning triggered',
      'IP-4 failed: head ratio drift',
      'AVATAR_BUILD_FAILED',
      'Failed to crop full body tensor',
    ];

    for (const msg of nondeterministicErrors) {
      expect(isFramingOrQaEngineError('avatar', msg)).toBe(false);
      const pres = resolveStageErrorPresentation('avatar', new NonRetryableStageError(msg));
      expect(pres?.body).not.toBe(AVATAR_COACH_BODY);
      expect(pres?.preferRetry).toBe(true);
    }

    expect(isNondeterministicAvatarQaError('QA gate failed')).toBe(true);
    expect(isNondeterministicAvatarQaError('VLM audit_capture: full_body_visible=false')).toBe(true);

    const vlmPres = resolveStageErrorPresentation(
      'avatar',
      new NonRetryableStageError('VLM audit_capture: full_body_visible=false'),
    );
    expect(vlmPres).toEqual({
      kind: 'server',
      title: UNKNOWN_STAGE_ERROR_TITLE,
      body: UNKNOWN_STAGE_ERROR_MESSAGE,
      preferRetry: true,
    });
  });

  it('retains avatar framing coach copy for genuine deterministic pose/face QA gate failures', () => {
    const genuineFramingErrors = [
      'QA gate failed: face/head missing (ip1_arcface=0.12 < 0.65)',
      'Pose QA gate failed: missing anatomy joints',
      'Unable to detect pose in image',
      'Head not detected',
      'Person not detected',
    ];

    for (const msg of genuineFramingErrors) {
      expect(isFramingOrQaEngineError('avatar', msg)).toBe(true);
      const pres = resolveStageErrorPresentation('avatar', new NonRetryableStageError(msg));
      expect(pres?.body).toBe(AVATAR_COACH_BODY);
    }
  });
});

describe('Task C: Supabase hydration and visible escape hatches', () => {
  beforeEach(() => {
    jest.clearAllMocks();
    (AsyncStorage.getItem as jest.Mock).mockResolvedValue(null);
  });

  afterEach(() => {
    jest.restoreAllMocks();
  });

  it('isValidBodyPhotoUrl & resolveExistingBodyPhoto prefer model_photo_url and skip video files', () => {
    expect(isValidBodyPhotoUrl('https://cdn.example.com/body.jpg')).toBe(true);
    expect(isValidBodyPhotoUrl('https://cdn.example.com/scan.mp4?token=1')).toBe(false);
    expect(isValidBodyPhotoUrl('  ')).toBe(false);

    expect(
      resolveExistingBodyPhoto({
        model_photo_url: 'https://cdn.example.com/model.jpg',
        body_scan_photos: ['https://cdn.example.com/scan.png'],
        body_scan_status: 'complete',
      }),
    ).toEqual({
      hasExistingPhoto: true,
      existingPhotoUrl: 'https://cdn.example.com/model.jpg',
      source: 'model_photo_url',
      hasCompletedScan: true,
    });

    expect(
      resolveExistingBodyPhoto({
        model_photo_url: 'https://cdn.example.com/scan.mov',
        body_scan_photos: [
          'https://cdn.example.com/turnaround.mp4',
          'https://cdn.example.com/front.png',
        ],
        body_scan_status: 'complete',
      }),
    ).toEqual({
      hasExistingPhoto: true,
      existingPhotoUrl: 'https://cdn.example.com/front.png',
      source: 'body_scan_photos',
      hasCompletedScan: true,
    });
  });

  it('WardrobeProvider hydrates existing body photo from Supabase when AsyncStorage is empty and skips to Stage 3', async () => {
    jest.spyOn(bodyPhotoUtil, 'fetchExistingBodyPhotoFromSupabase').mockResolvedValueOnce({
      avatarId: 'av_remote_1',
      subjectId: 'subj_remote_1',
      frontImageUrl: 'https://cdn.example.com/remote_front.jpg',
      avatarUri: 'https://cdn.example.com/remote_twin.png',
      pxPerCm: 4.8,
      createdAt: '2026-12-19T00:00:00Z',
    });

    function Probe() {
      const { hydrated, stageIndex, avatar, subjectId } = useWardrobe();
      return (
        <>
          <Text testID="probe-hydrated">{String(hydrated)}</Text>
          <Text testID="probe-stage">{String(stageIndex)}</Text>
          <Text testID="probe-avatar">{avatar?.avatarUri ?? 'none'}</Text>
          <Text testID="probe-subject">{subjectId}</Text>
        </>
      );
    }

    const screen = await render(
      <WardrobeProvider>
        <Probe />
      </WardrobeProvider>,
    );

    await waitFor(() => {
      expect(screen.getByTestId('probe-hydrated').props.children).toBe('true');
    });

    expect(screen.getByTestId('probe-stage').props.children).toBe('2');
    expect(screen.getByTestId('probe-avatar').props.children).toBe(
      'https://cdn.example.com/remote_twin.png',
    );
    expect(screen.getByTestId('probe-subject').props.children).toBe('subj_remote_1');
  });

  it('BodyCaptureStage shows "Body photo already on file / Keep existing photo" escape hatch when avatar exists', async () => {
    jest.spyOn(bodyPhotoUtil, 'fetchExistingBodyPhotoFromSupabase').mockResolvedValueOnce({
      avatarId: 'av_remote_2',
      subjectId: 'subj_remote_2',
      frontImageUrl: 'https://cdn.example.com/existing.jpg',
      avatarUri: 'https://cdn.example.com/existing_twin.png',
      pxPerCm: 4.8,
      createdAt: '2026-12-19T00:00:00Z',
    });

    const onKeepExistingPhoto = jest.fn();
    const onCaptureReady = jest.fn();

    const screen = await render(
      <WardrobeProvider>
        <BodyCaptureStage
          isActive
          onCaptureReady={onCaptureReady}
          onKeepExistingPhoto={onKeepExistingPhoto}
        />
      </WardrobeProvider>,
    );

    await waitFor(() => {
      expect(screen.getByTestId('body-capture-existing-card')).toBeTruthy();
    });

    expect(screen.getByText('Body photo already on file')).toBeTruthy();
    expect(screen.getByText('Keep existing photo')).toBeTruthy();

    await fireEvent.press(screen.getByTestId('body-capture-keep-existing'));
    expect(onKeepExistingPhoto).toHaveBeenCalledTimes(1);
    expect(onCaptureReady).not.toHaveBeenCalled();
  });

  it('BodyCaptureStage allows gallery pick without heuristic rejection even when manipulator would flag dark', async () => {
    jest.spyOn(bodyPhotoUtil, 'fetchExistingBodyPhotoFromSupabase').mockResolvedValueOnce(null);
    (ImagePicker.launchImageLibraryAsync as jest.Mock).mockResolvedValueOnce({
      canceled: false,
      assets: [
        {
          uri: 'content://media/external/images/42',
          width: 4032,
          height: 3024,
        },
      ],
    });

    const onCaptureReady = jest.fn();
    const screen = await render(
      <WardrobeProvider>
        <BodyCaptureStage isActive onCaptureReady={onCaptureReady} />
      </WardrobeProvider>,
    );

    await waitFor(() => {
      expect(screen.getByText('Use photo from library')).toBeTruthy();
    });

    await fireEvent.press(screen.getByText('Use photo from library'));
    await waitFor(() => {
      expect(onCaptureReady).toHaveBeenCalledTimes(1);
    });
    expect(mockManipulateAsync).not.toHaveBeenCalled();
  });

  it('AvatarBuildStage shows neutral error + Try again + Keep existing photo escape when replacement build fails with HTTP 502', async () => {
    jest.spyOn(bodyPhotoUtil, 'fetchExistingBodyPhotoFromSupabase').mockResolvedValueOnce({
      avatarId: 'av_existing',
      subjectId: 'subj_existing',
      frontImageUrl: 'https://cdn.example.com/existing.jpg',
      avatarUri: 'https://cdn.example.com/existing_twin.png',
      pxPerCm: 4.8,
      createdAt: '2026-12-19T00:00:00Z',
    });

    jest
      .spyOn(stagedPipeline, 'runAvatarBuildStage')
      .mockRejectedValueOnce(new Error('Storage upload failed (front): 502 Bad Gateway'));

    const onKeepExistingPhoto = jest.fn();

    function Harness() {
      const { hydrated, bodyDraft, setBodyDraft } = useWardrobe();
      React.useEffect(() => {
        if (hydrated && !bodyDraft) {
          setBodyDraft({ localUri: 'file:///new_body_attempt.jpg' });
        }
      }, [hydrated, bodyDraft, setBodyDraft]);

      if (!hydrated) return null;
      return (
        <AvatarBuildStage
          isActive
          onApproved={jest.fn()}
          onCancelToCapture={jest.fn()}
          onKeepExistingPhoto={onKeepExistingPhoto}
        />
      );
    }

    const screen = await render(
      <WardrobeProvider>
        <Harness />
      </WardrobeProvider>,
    );

    await waitFor(() => {
      expect(screen.getByText(UNKNOWN_STAGE_ERROR_MESSAGE)).toBeTruthy();
    });

    expect(screen.queryByText(AVATAR_COACH_BODY)).toBeNull();
    expect(screen.getByTestId('processing-retry-btn')).toBeTruthy();
    expect(screen.getByTestId('avatar-build-keep-existing')).toBeTruthy();

    await fireEvent.press(screen.getByTestId('avatar-build-keep-existing'));
    expect(onKeepExistingPhoto).toHaveBeenCalledTimes(1);
  });

  it('fetchExistingBodyPhotoFromSupabase hydrates from profiles.model_photo_url and falls back to approach2_subjects', async () => {
    const getSessionSpy = jest.spyOn(supabase.auth, 'getSession').mockResolvedValueOnce({
      data: { session: { user: { id: 'user_abc' } } as never },
      error: null,
    });
    const fromSpy = jest.spyOn(supabase, 'from').mockReturnValueOnce({
      select: jest.fn().mockReturnValue({
        eq: jest.fn().mockReturnValue({
          maybeSingle: jest.fn().mockResolvedValue({
            data: {
              model_photo_url: 'https://cdn.example.com/profiles/user_abc_body.jpg',
              body_scan_photos: [],
              body_scan_status: 'complete',
            },
            error: null,
          }),
        }),
      }),
    } as never);

    const fromProfile = await bodyPhotoUtil.fetchExistingBodyPhotoFromSupabase();
    expect(fromProfile).toEqual(
      expect.objectContaining({
        avatarUri: 'https://cdn.example.com/profiles/user_abc_body.jpg',
        frontImageUrl: 'https://cdn.example.com/profiles/user_abc_body.jpg',
        subjectId: 'user_abc',
      }),
    );

    // Second call: no auth session -> falls back to approach2_subjects
    getSessionSpy.mockResolvedValueOnce({ data: { session: null }, error: null });
    fromSpy.mockReturnValueOnce({
      select: jest.fn().mockReturnValue({
        not: jest.fn().mockReturnValue({
          order: jest.fn().mockReturnValue({
            limit: jest.fn().mockResolvedValue({
              data: [
                {
                  subject_id: 'subj_db_42',
                  avatar_id: 'av_db_42',
                  avatar_preview_uri: 'https://cdn.example.com/subjects/subj_db_42_twin.png',
                  px_per_cm: 5.1,
                  updated_at: '2026-12-19T00:00:00Z',
                },
              ],
              error: null,
            }),
          }),
        }),
      }),
    } as never);

    const fromSubject = await bodyPhotoUtil.fetchExistingBodyPhotoFromSupabase();
    expect(fromSubject).toEqual(
      expect.objectContaining({
        avatarId: 'av_db_42',
        subjectId: 'subj_db_42',
        avatarUri: 'https://cdn.example.com/subjects/subj_db_42_twin.png',
        pxPerCm: 5.1,
      }),
    );
  });

  it('contains zero hardcoded hex colors in code of modified staged modules', () => {
    const repoRoot = path.resolve(__dirname, '..', '..');
    const files = [
      'app/staged/utils/bodyPhoto.ts',
      'app/staged/utils/frameCoverage.ts',
      'app/staged/utils/stageErrors.ts',
      'app/staged/state/wardrobeStore.tsx',
      'app/staged/screens/BodyCaptureStage.tsx',
      'app/staged/screens/AvatarBuildStage.tsx',
      'app/staged/components/ProcessingStage.tsx',
      'app/staged/StagedFlowScreen.tsx',
    ];
    const hexPattern = /#[0-9A-Fa-f]{3,8}\b/g;
    for (const rel of files) {
      const src = fs.readFileSync(path.join(repoRoot, rel), 'utf8');
      // Strip single-line and block comments so pre-existing design doc comments don't trigger false positives
      const codeOnly = src.replace(/\/\*[\s\S]*?\*\//g, '').replace(/\/\/.*$/gm, '');
      const matches = codeOnly.match(hexPattern) ?? [];
      expect({ file: rel, matches }).toEqual({ file: rel, matches: [] });
    }
  });
});
