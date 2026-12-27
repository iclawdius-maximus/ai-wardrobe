/**
 * Focused tests for D1 (2026-12-27 premature keep-alive release fix):
 *   - No release within PREWARM_RELEASE_GUARD_MS (15s) of a foreground/Generate
 *     prewarm trigger when AppState briefly bounces to 'background' and returns
 *     to 'active'.
 *   - Sustained genuine 'background' past the guard window fires
 *     releasePodKeepAlive once.
 *   - Unmount / re-render NEVER fires releasePodKeepAlive.
 */

import React from 'react';
import { AppState } from 'react-native';
import { act, render } from '@testing-library/react-native';
import * as stagedPipeline from '../../app/staged/services/stagedPipeline';

jest.mock('@react-navigation/native', () => ({
  NavigationContainer: ({ children }: { children: React.ReactNode }) => children,
}));

jest.mock('@react-navigation/native-stack', () => ({
  createNativeStackNavigator: () => ({
    Navigator: ({ children }: { children: React.ReactNode }) => children,
    Screen: () => null,
  }),
}));

jest.mock('react-native-safe-area-context', () => ({
  SafeAreaProvider: ({ children }: { children: React.ReactNode }) => children,
}));

jest.mock('../../lib/ota/AutoUpdateOverlay', () => () => null);
jest.mock('../../app/staged/StagedFlowScreen', () => ({ StagedFlowScreen: () => null }));
jest.mock('../../lib/approach2/trace', () => ({ traceEvent: jest.fn(async () => undefined) }));
jest.mock('../../lib/supabase', () => ({ waitForAuthSession: jest.fn(async () => null) }));
jest.mock('../../lib/authContext', () => ({
  AuthProvider: ({ children }: { children: React.ReactNode }) => children,
  useOptionalAuth: () => ({ user: { id: '15cea000' }, session: { user: { id: '15cea000' } }, loading: false }),
}));
jest.mock('../../app/staged/state/wardrobeStore', () => ({
  WardrobeProvider: ({ children }: { children: React.ReactNode }) => children,
  useWardrobe: () => ({ subjectId: 'subj_local' }),
}));

import RootLayout from '../../app/_layout';

describe('D1 keep-alive release guard', () => {
  const originalFetch = global.fetch;

  beforeEach(() => {
    jest.clearAllMocks();
    stagedPipeline.resetPrewarmTriggerTimestampForTests();
    global.fetch = jest.fn().mockResolvedValue({
      ok: true,
      json: async () => ({ ok: true }),
    }) as unknown as typeof fetch;
  });

  afterEach(() => {
    jest.useRealTimers();
    global.fetch = originalFetch;
  });

  it('suppresses premature release within guard window on transient background bounce, and releases only on sustained background', async () => {
    jest.useFakeTimers();
    let appStateHandler: ((state: string) => void) | null = null;
    jest.spyOn(AppState, 'addEventListener').mockImplementation((_type, cb) => {
      appStateHandler = cb as (state: string) => void;
      return { remove: jest.fn() } as ReturnType<typeof AppState.addEventListener>;
    });
    const releaseSpy = jest.spyOn(stagedPipeline, 'releasePodKeepAlive');

    const tree = await render(<RootLayout />);

    // 2s after initial prewarm trigger, AppState briefly hits 'background'
    await act(async () => {
      jest.advanceTimersByTime(2_000);
      (AppState as { currentState: string }).currentState = 'background';
      appStateHandler?.('background');
    });
    // Must NOT release immediately within the 15s guard window
    expect(releaseSpy).not.toHaveBeenCalled();

    // App returns to 'active' 3s later -> pending release cancelled completely
    await act(async () => {
      jest.advanceTimersByTime(3_000);
      (AppState as { currentState: string }).currentState = 'active';
      appStateHandler?.('active');
    });
    await act(async () => {
      jest.advanceTimersByTime(stagedPipeline.PREWARM_RELEASE_GUARD_MS + 1_000);
    });
    expect(releaseSpy).not.toHaveBeenCalled();

    // Genuine sustained background (stays in 'background' past guard) -> releases ONCE
    await act(async () => {
      (AppState as { currentState: string }).currentState = 'background';
      appStateHandler?.('background');
    });
    expect(releaseSpy).toHaveBeenCalledTimes(1);
    expect(releaseSpy).toHaveBeenCalledWith('auth_15cea000');

    // Unmount cleanup MUST NEVER fire another release
    await tree.unmount();
    expect(releaseSpy).toHaveBeenCalledTimes(1);
  });
});
