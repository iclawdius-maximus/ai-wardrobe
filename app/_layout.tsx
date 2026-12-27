// TODO:
// AUTH FLOW PARKED 2026-12-02 (J directive): login disabled, straight to staged onboarding. Re-enable by uncommenting the auth block.

import React, { useEffect, useRef } from 'react';
import { AppState, StyleSheet, View } from 'react-native';
import { StatusBar } from 'expo-status-bar';
import { SafeAreaProvider } from 'react-native-safe-area-context';
import { NavigationContainer } from '@react-navigation/native';
import { createNativeStackNavigator } from '@react-navigation/native-stack';
import { StagedFlowScreen } from './staged/StagedFlowScreen';
import { WardrobeProvider, useWardrobe } from './staged/state/wardrobeStore';
import { STUDIO } from './staged/theme';
import AutoUpdateOverlay from '../lib/ota/AutoUpdateOverlay';
import { traceEvent } from '../lib/approach2/trace';
import {
  ENGINE_BASE_URL,
  KEEP_ALIVE_INTERVAL_MS,
  PREWARM_RELEASE_GUARD_MS,
  getLastPrewarmTriggerAtMs,
  markPrewarmTrigger,
  releasePodKeepAlive,
  sendPodKeepAlive,
} from './staged/services/stagedPipeline';

import { AuthProvider, useOptionalAuth } from '../lib/authContext';
import { waitForAuthSession } from '../lib/supabase';
// --- PARKED BOOT AUTH GATE IMPORTS (LoginScreen/SignUpScreen are wired inside Settings -> Account) ---
// import LoginScreen from './auth/LoginScreen';
// import SignUpScreen from './auth/SignUpScreen';

const Stack = createNativeStackNavigator();

// --- PARKED AUTH STACK (uncomment to re-enable login/signup flow) ---
// function AuthStack() {
//   return (
//     <Stack.Navigator>
//       <Stack.Screen name="Login" component={LoginScreen} />
//       <Stack.Screen name="SignUp" component={SignUpScreen} />
//     </Stack.Navigator>
//   );
// }

function RootNavigator() {
  const { subjectId } = useWardrobe();
  const { user: authUser } = useOptionalAuth();
  const effectiveSubjectId = authUser?.id ? `auth_${authUser.id}` : subjectId;
  const subjectIdRef = useRef(effectiveSubjectId);
  subjectIdRef.current = effectiveSubjectId;
  const lastKeepAliveSubjectRef = useRef(effectiveSubjectId);

  // Always-warm pod keep-alive (J directive 2026-12-05, Spec §2; 2026-12-27 dual-engine + D1 fix):
  // - Ping POST /v2/prewarm (both engines) on launch, foreground-refocus, and every <60s
  //   (45s) while AppState !== 'background' (single interval, cleared immediately on background).
  // - On AppState -> background, withdraw keep-alive protection ONLY on genuine background:
  //   if a foreground/Generate prewarm trigger fired within PREWARM_RELEASE_GUARD_MS (15s),
  //   defer release until the guard expires and re-verify AppState is still 'background'.
  //   Effect cleanup/unmount NEVER fires release.
  useEffect(() => {
    let intervalId: ReturnType<typeof setInterval> | null = null;
    let pendingReleaseTimer: ReturnType<typeof setTimeout> | null = null;
    let lastObservedState: string = AppState.currentState || 'active';

    const clearKeepAliveTimer = () => {
      if (intervalId !== null) {
        clearInterval(intervalId);
        intervalId = null;
      }
    };

    const clearPendingReleaseTimer = () => {
      if (pendingReleaseTimer !== null) {
        clearTimeout(pendingReleaseTimer);
        pendingReleaseTimer = null;
      }
    };

    const startKeepAliveTimer = () => {
      clearKeepAliveTimer();
      intervalId = setInterval(() => {
        sendPodKeepAlive(subjectIdRef.current);
      }, KEEP_ALIVE_INTERVAL_MS);
    };

    if (AppState.currentState !== 'background') {
      markPrewarmTrigger();
      sendPodKeepAlive(subjectIdRef.current);
      startKeepAliveTimer();
    }

    const sub = AppState.addEventListener('change', (nextState) => {
      lastObservedState = nextState;
      if (nextState === 'active') {
        clearPendingReleaseTimer();
        markPrewarmTrigger();
        sendPodKeepAlive(subjectIdRef.current);
        startKeepAliveTimer();
      } else if (nextState === 'background') {
        clearKeepAliveTimer();
        clearPendingReleaseTimer();
        const elapsedSinceTrigger = Date.now() - getLastPrewarmTriggerAtMs();
        const remainingGuardMs = PREWARM_RELEASE_GUARD_MS - elapsedSinceTrigger;
        if (remainingGuardMs > 0 && getLastPrewarmTriggerAtMs() > 0) {
          pendingReleaseTimer = setTimeout(() => {
            pendingReleaseTimer = null;
            if (lastObservedState === 'background' && AppState.currentState !== 'active') {
              releasePodKeepAlive(subjectIdRef.current);
            }
          }, remainingGuardMs);
        } else {
          releasePodKeepAlive(subjectIdRef.current);
        }
      }
    });

    return () => {
      clearKeepAliveTimer();
      clearPendingReleaseTimer();
      sub.remove();
    };
  }, []);

  // Re-ping immediately when the signed-in subject id (`auth_<uid>`) resolves
  // post-mount while foreground so both engines record the authenticated subject.
  useEffect(() => {
    if (
      effectiveSubjectId &&
      effectiveSubjectId !== lastKeepAliveSubjectRef.current &&
      AppState.currentState !== 'background'
    ) {
      lastKeepAliveSubjectRef.current = effectiveSubjectId;
      markPrewarmTrigger();
      sendPodKeepAlive(effectiveSubjectId);
    } else {
      lastKeepAliveSubjectRef.current = effectiveSubjectId;
    }
  }, [effectiveSubjectId]);

  // Boot trace: proves the traced bundle actually runs on-device (OTA delivery
  // verification — J incident 2026-12-24: two OTA publishes silently missed the
  // phone because channel routing was wrong; zero trace events made that provable).
  useEffect(() => {
    void (async () => {
      const session = await waitForAuthSession();
      let updateId = 'embedded';
      let channel = __DEV__ ? 'dev' : 'embedded-or-ota';
      let runtimeVersion: string | null = null;
      let isEmbeddedLaunch: boolean | null = null;
      try {
        // eslint-disable-next-line @typescript-eslint/no-var-requires
        const Updates = require('expo-updates') as {
          updateId?: string | null;
          channel?: string | null;
          runtimeVersion?: string | null;
          isEmbeddedLaunch?: boolean;
        };
        if (Updates?.updateId) updateId = Updates.updateId;
        if (Updates?.channel) channel = Updates.channel;
        if (Updates?.runtimeVersion) runtimeVersion = Updates.runtimeVersion;
        if (typeof Updates?.isEmbeddedLaunch === 'boolean') {
          isEmbeddedLaunch = Updates.isEmbeddedLaunch;
        }
      } catch {
        // expo-updates unavailable in Jest/dev
      }
      void traceEvent(subjectIdRef.current || 'unknown', 'app_boot', {
        engine_url: ENGINE_BASE_URL,
        ota_channel: channel,
        update_id: updateId,
        runtime_version: runtimeVersion,
        is_embedded_launch: isEmbeddedLaunch,
        has_auth_session: Boolean(session?.user?.id),
      });
    })();
  }, []);

  // --- PARKED AUTH GATE (uncomment to re-enable session check) ---
  // const { session, loading } = useAuth();
  // if (loading) return null;
  // if (!session) {
  //   return (
  //     <NavigationContainer>
  //       <AuthStack />
  //     </NavigationContainer>
  //   );
  // }

  return (
    <View style={styles.root}>
      <StatusBar style="dark" />
      <NavigationContainer>
        <Stack.Navigator screenOptions={{ headerShown: false }}>
          <Stack.Screen name="StagedFlow" component={StagedFlowScreen} />
        </Stack.Navigator>
      </NavigationContainer>
      <AutoUpdateOverlay />
    </View>
  );
}

export default function RootLayout() {
  return (
    <SafeAreaProvider>
      <AuthProvider>
        <WardrobeProvider>
          <RootNavigator />
        </WardrobeProvider>
      </AuthProvider>
    </SafeAreaProvider>
  );
}

const styles = StyleSheet.create({
  root: {
    flex: 1,
    backgroundColor: STUDIO.bg,
  },
});
