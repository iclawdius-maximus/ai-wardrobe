import React, { useEffect, useRef, useState } from 'react';
import {
  AppState,
  ActivityIndicator,
  StyleSheet,
  Text,
  View,
} from 'react-native';
import * as Updates from 'expo-updates';

type Phase = 'idle' | 'checking' | 'downloading' | 'installing' | 'error';

const RECHECK_COOLDOWN_MS = 30_000;

/**
 * Auto-update overlay.
 *
 * Directive (J, 2026-11-27): every time the app is focused (returns to
 * foreground), automatically check for an OTA update; if available,
 * download, install, and restart automatically — while showing a
 * UI-BLOCKING visual message so the user knows what is happening.
 *
 * Safety rules learned tonight (2026-11-27 incident):
 * - The NATIVE launch check stays disabled (app.json checkAutomatically:
 *   NEVER). All checks run from JS on focus. The native errorRecoveryQueue
 *   launch path was the SIGABRT crasher.
 * - An update failure NEVER blocks the app: the overlay shows the error
 *   briefly, then releases and the app continues on the current bundle.
 * - Cooldown between checks to avoid thrash on rapid app switching.
 * - Inert in __DEV__ (Metro).
 */
export default function AutoUpdateOverlay() {
  const [phase, setPhase] = useState<Phase>('idle');
  const [errorDetail, setErrorDetail] = useState('');
  const busy = useRef(false);
  const lastCheck = useRef(0);
  const appState = useRef(AppState.currentState);

  useEffect(() => {
    if (__DEV__) {
      return;
    }
    const sub = AppState.addEventListener('change', async (next) => {
      const prev = appState.current;
      appState.current = next;
      const wentForeground =
        next === 'active' && prev !== 'active';
      if (!wentForeground || busy.current) {
        return;
      }
      if (Date.now() - lastCheck.current < RECHECK_COOLDOWN_MS) {
        return;
      }
      lastCheck.current = Date.now();
      busy.current = true;
      try {
        setPhase('checking');
        const check = await Updates.checkForUpdateAsync();
        if (!check.isAvailable) {
          setPhase('idle');
          return;
        }
        setPhase('downloading');
        await Updates.fetchUpdateAsync();
        setPhase('installing');
        await Updates.reloadAsync();
        // reloadAsync replaces the JS context; nothing after runs.
      } catch (e) {
        setErrorDetail(e instanceof Error ? e.message : String(e));
        setPhase('error');
        setTimeout(() => setPhase('idle'), 2500);
      } finally {
        busy.current = false;
      }
    });
    return () => sub.remove();
  }, []);

  if (phase === 'idle') {
    return null;
  }

  const label =
    phase === 'checking'
      ? 'Checking for updates…'
      : phase === 'downloading'
        ? 'Downloading update…'
        : phase === 'installing'
          ? 'Installing update — restarting…'
          : 'Update check failed — continuing';

  return (
    <View style={styles.blocker} pointerEvents="none">
      <View style={styles.card}>
        {phase === 'error' ? (
          <>
            <Text style={styles.icon}>⚠️</Text>
            <Text style={styles.label}>{label}</Text>
            <Text style={styles.detail} numberOfLines={2}>
              {errorDetail}
            </Text>
          </>
        ) : (
          <>
            <ActivityIndicator size="large" color="#007aff" />
            <Text style={styles.label}>{label}</Text>
          </>
        )}
      </View>
    </View>
  );
}

const styles = StyleSheet.create({
  blocker: {
    ...StyleSheet.absoluteFillObject,
    backgroundColor: 'rgba(0,0,0,0.45)',
    justifyContent: 'center',
    alignItems: 'center',
    zIndex: 9999,
  },
  card: {
    backgroundColor: 'white',
    borderRadius: 16,
    paddingVertical: 24,
    paddingHorizontal: 32,
    alignItems: 'center',
    minWidth: 260,
    shadowColor: '#000',
    shadowOpacity: 0.3,
    shadowRadius: 12,
    shadowOffset: { width: 0, height: 4 },
    elevation: 8,
  },
  icon: {
    fontSize: 32,
    marginBottom: 8,
  },
  label: {
    marginTop: 12,
    fontSize: 15,
    fontWeight: '600',
    color: '#222',
    textAlign: 'center',
  },
  detail: {
    marginTop: 6,
    fontSize: 12,
    color: '#888',
    textAlign: 'center',
  },
});
