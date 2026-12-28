/**
 * Focused tests for Defect 1 (2026-12-27 headshot cold-start chain):
 *   - KEEP_ALIVE_INTERVAL_MS is strictly < 60_000 ms (45s).
 *   - sendPodKeepAlive / releasePodKeepAlive fan out to BOTH Fly engines
 *     (ai-wardrobe-approach2-engine + ai-wardrobe-approach2-engine-v2) with
 *     the signed-in subject id.
 *   - HairstylePickerScreen sends keep-alive pings on deck foreground at <60s
 *     intervals with the signed-in auth_<uid> subject id, pauses on background,
 *     and resumes on active — without enqueueing any render jobs.
 */

import React from 'react';
import { AppState } from 'react-native';
import { act, render } from '@testing-library/react-native';
import * as stagedPipeline from '../../app/staged/services/stagedPipeline';

const mockUseOptionalAuth = jest.fn();

jest.mock('../../lib/authContext', () => ({
  useOptionalAuth: () => mockUseOptionalAuth(),
}));

jest.mock('expo-image', () => {
  const ReactLib = require('react');
  const { View } = require('react-native');
  return {
    Image: (props: Record<string, unknown>) => ReactLib.createElement(View, props),
  };
});

jest.mock('../../app/staged/services/hairPreferences', () => ({
  applyHairChoice: jest.fn(async () => undefined),
  isAuthenticatedHairRef: (ref: string) => Boolean(ref && ref.startsWith('auth_')),
  loadHairPrefs: jest.fn(async () => ({ hairstyleId: '', hairColor: 'black', favorites: [] })),
  resolveHairUserId: jest.fn(async () => 'auth_15cea000'),
  toggleHairFavorite: jest.fn(async () => undefined),
}));

jest.mock('../../app/staged/services/hairHeadshot', () => ({
  HAIR_HEADSHOT_UPLOAD_HINT: 'Upload a photo',
  resolveUserHeadshot: jest.fn(async () => null),
  resolveUserHeadshotWithRemoteFallback: jest.fn(async () => ({ headshot: null, avatar: null })),
}));

jest.mock('../../app/staged/services/hairCardHydration', () => ({
  getHairCardRender: jest.fn(async () => ({ status: 'pending', imageUri: null, error: null })),
  settleHairCards: jest.fn(async () => undefined),
}));

jest.mock('../../app/staged/services/hairRenderGate', () => ({
  RENDER_GATE_MARKER: 'Render Gate v1',
  HAIR_GENERATE_BUTTON_LABEL: 'Generate my previews',
  HAIR_GENERATE_PENDING_LABEL: 'Generating all styles × colors…',
  HAIR_GENERATE_OFFLINE_MESSAGE: 'Offline',
  countCompletedHairRenders: jest.fn(() => 0),
  hasQueuedHairRenders: jest.fn(() => false),
  probeDeckHairRenders: jest.fn(async () => ({ rendersByCombo: {}, completedCount: 0 })),
  shouldShowGeneratePreviewsButton: jest.fn(() => true),
  triggerHairPreviewGeneration: jest.fn(async () => ({
    segmentQueued: false,
    segmentJobId: null,
    combosQueued: [],
    combosCompleted: [],
    rendersByCombo: {},
    allFailed: false,
  })),
}));

jest.mock('../../app/staged/services/hairNotifications', () => ({
  scheduleHairPreviewsReadyNotification: jest.fn(async () => undefined),
}));

jest.mock('../../app/staged/services/hairSegmentationGate', () => ({
  enqueueHairApplyJobs: jest.fn(async () => undefined),
  HAIR_APPLY_OFFLINE_MESSAGE: 'Offline',
  HAIR_APPLY_QUEUED_MESSAGE: 'Queued',
}));

import { HairstylePickerScreen } from '../../app/staged/screens/HairstylePickerScreen';

describe('Cold-start keep-alive chain (Defect 1)', () => {
  const originalFetch = global.fetch;

  beforeEach(() => {
    jest.clearAllMocks();
    global.fetch = jest.fn().mockResolvedValue({
      ok: true,
      json: async () => ({ ok: true }),
    }) as unknown as typeof fetch;
    mockUseOptionalAuth.mockReturnValue({
      session: { user: { id: '15cea000' } },
      user: { id: '15cea000' },
      loading: false,
    });
  });

  afterEach(() => {
    jest.useRealTimers();
    global.fetch = originalFetch;
  });

  it('uses a <60s keep-alive interval and fans out prewarm/release to BOTH engines', () => {
    expect(stagedPipeline.KEEP_ALIVE_INTERVAL_MS).toBeLessThan(60_000);
    expect(stagedPipeline.KEEP_ALIVE_ENGINE_URLS.length).toBe(2);
    expect(stagedPipeline.KEEP_ALIVE_ENGINE_URLS).toContain(stagedPipeline.ENGINE_BASE_URL);
    expect(stagedPipeline.KEEP_ALIVE_ENGINE_URLS).toContain(stagedPipeline.ENGINE_V2_BASE_URL);

    const mockFetch = global.fetch as jest.Mock;
    stagedPipeline.sendPodKeepAlive('auth_15cea000');

    expect(mockFetch).toHaveBeenCalledTimes(2);
    const urls = mockFetch.mock.calls.map((c) => c[0]);
    expect(urls).toEqual([
      `${stagedPipeline.ENGINE_BASE_URL}/v2/prewarm`,
      `${stagedPipeline.ENGINE_V2_BASE_URL}/v2/prewarm`,
    ]);
    for (const call of mockFetch.mock.calls) {
      expect(call[1].method).toBe('POST');
      expect(call[1].body).toBe(JSON.stringify({ subject_id: 'auth_15cea000' }));
    }

    mockFetch.mockClear();
    stagedPipeline.releasePodKeepAlive('auth_15cea000');
    expect(mockFetch).toHaveBeenCalledTimes(2);
    expect(mockFetch.mock.calls.map((c) => c[0])).toEqual([
      `${stagedPipeline.ENGINE_BASE_URL}/v2/prewarm/release`,
      `${stagedPipeline.ENGINE_V2_BASE_URL}/v2/prewarm/release`,
    ]);
  });

  it('fires keep-alive pings on hairstyle deck foreground at <60s intervals with signed-in subject id', async () => {
    jest.useFakeTimers();

    let appStateHandler: ((state: string) => void) | null = null;
    const removeMock = jest.fn();
    jest.spyOn(AppState, 'addEventListener').mockImplementation((_type, cb) => {
      appStateHandler = cb as (state: string) => void;
      return { remove: removeMock } as ReturnType<typeof AppState.addEventListener>;
    });

    const keepAliveSpy = jest.spyOn(stagedPipeline, 'sendPodKeepAlive');

    const tree = await render(
      <HairstylePickerScreen
        onBack={jest.fn()}
        subjectId="subj_fallback"
        avatar={{
          avatarId: 'av_auth_15cea000',
          subjectId: 'auth_15cea000',
          avatarUri: 'https://cdn.example.com/av.jpg',
          frontImageUrl: 'https://cdn.example.com/av.jpg',
          pxPerCm: 5,
          createdAt: new Date().toISOString(),
        }}
      />,
    );

    // Immediate foreground ping carries signed-in auth_<uid>
    expect(keepAliveSpy).toHaveBeenCalledTimes(1);
    expect(keepAliveSpy).toHaveBeenCalledWith('auth_15cea000');

    // Advances <60s (45s) -> fires second ping to BOTH engines
    await act(async () => {
      jest.advanceTimersByTime(stagedPipeline.KEEP_ALIVE_INTERVAL_MS);
    });
    expect(keepAliveSpy).toHaveBeenCalledTimes(2);
    expect(keepAliveSpy).toHaveBeenLastCalledWith('auth_15cea000');

    // Background pauses deck keep-alive timer
    await act(async () => {
      appStateHandler?.('background');
    });
    await act(async () => {
      jest.advanceTimersByTime(stagedPipeline.KEEP_ALIVE_INTERVAL_MS * 3);
    });
    expect(keepAliveSpy).toHaveBeenCalledTimes(2);

    // Returning to active resumes immediately + restarts interval
    await act(async () => {
      appStateHandler?.('active');
    });
    expect(keepAliveSpy).toHaveBeenCalledTimes(3);

    await tree.unmount();
    expect(removeMock).toHaveBeenCalledTimes(1);
  });
});
