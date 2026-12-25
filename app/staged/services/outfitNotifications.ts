/**
 * Local notification helper — "Generate outfit by garment".
 *
 * Fires a local notification ("Your outfit is ready to view") when the
 * generated outfit finishes rendering, so the user can leave the app while
 * the engine works. Tapping it opens the generated-outfit screen for THAT
 * outfit (in-JS navigation via a registered ref — no OS deep link needed,
 * which keeps this OTA-safe).
 *
 * Native-module reality: expo-notifications' native module is NOT part of
 * currently installed builds (verified against the shipped APK), so every
 * call here is guarded — on builds without the module (or simulator/web)
 * the helpers resolve to null/false and the app continues normally. The
 * next native build (EAS build with expo-notifications in package.json)
 * activates the flow.
 */

import { Platform } from 'react-native';

let NotificationsMod: typeof import('expo-notifications') | null = null;
let moduleProbeDone = false;

async function getNotifications(): Promise<typeof import('expo-notifications') | null> {
  if (moduleProbeDone) return NotificationsMod;
  moduleProbeDone = true;
  try {
    const mod = await import('expo-notifications');
    // Touch a native-backed API to prove the module is actually present;
    // pure-JS resolution succeeds even when the native side is missing.
    if (mod && typeof mod.setNotificationHandler === 'function') {
      NotificationsMod = mod;
    }
  } catch {
    NotificationsMod = null;
  }
  return NotificationsMod;
}

export interface OutfitNotificationData {
  kind: 'generated-outfit';
  outfitId: string;
}

/** Ensure (and request on first use) notification permission. True when granted. */
export async function ensureOutfitNotificationPermission(): Promise<boolean> {
  const Notifications = await getNotifications();
  if (!Notifications || Platform.OS === 'web') return false;
  try {
    const existing = await Notifications.getPermissionsAsync();
    let status = existing.status;
    if (status !== 'granted') {
      const requested = await Notifications.requestPermissionsAsync();
      status = requested.status;
    }
    return status === 'granted';
  } catch {
    return false;
  }
}

/**
 * Schedule the "outfit ready" local notification. Returns its id or null
 * (no permission / no native module / scheduling failed).
 */
export async function scheduleOutfitReadyNotification(
  outfitId: string,
): Promise<string | null> {
  const Notifications = await getNotifications();
  if (!Notifications || Platform.OS === 'web') return null;
  try {
    const granted = await ensureOutfitNotificationPermission();
    if (!granted) return null;

    if (Platform.OS === 'android') {
      await Notifications.setNotificationChannelAsync('outfit-ready', {
        name: 'Outfit ready',
        importance: Notifications.AndroidImportance.HIGH,
      });
    }

    const data: OutfitNotificationData = { kind: 'generated-outfit', outfitId };
    return await Notifications.scheduleNotificationAsync({
      content: {
        title: 'AI Wardrobe',
        body: 'Your outfit is ready to view',
        data: (data as unknown) as Record<string, unknown>,
      },
      trigger: null, // fire immediately
    });
  } catch {
    return null;
  }
}

/** True when the notification payload is a generated-outfit tap. */
export function getOutfitNotificationTarget(
  data: Record<string, unknown> | null | undefined,
): OutfitNotificationData | null {
  if (!data || data.kind !== 'generated-outfit') return null;
  const outfitId = typeof data.outfitId === 'string' ? data.outfitId : null;
  if (!outfitId) return null;
  return { kind: 'generated-outfit', outfitId };
}
