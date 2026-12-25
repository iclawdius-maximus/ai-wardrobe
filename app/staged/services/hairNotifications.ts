/**
 * Hair-ready local notification ('Your new hairstyle is ready') —
 * Hairstyles v1. REUSES the outfitNotifications pattern verbatim
 * (guarded native-module probe; same permission + channel + immediate
 * trigger shape). Like outfit-gen, this remains a NO-OP until the next
 * native build with expo-notifications installs — on current builds every
 * helper resolves to null/false and the app continues normally.
 */

import { Platform } from 'react-native';

let NotificationsMod: typeof import('expo-notifications') | null = null;
let moduleProbeDone = false;

async function getNotifications(): Promise<typeof import('expo-notifications') | null> {
  if (moduleProbeDone) return NotificationsMod;
  moduleProbeDone = true;
  try {
    const mod = await import('expo-notifications');
    if (mod && typeof mod.setNotificationHandler === 'function') {
      NotificationsMod = mod; // native side proven present
    }
  } catch {
    NotificationsMod = null;
  }
  return NotificationsMod;
}

export interface HairNotificationData {
  kind: 'hair-ready';
  hairstyleId: string;
}

/**
 * Batch-ready notification (Hairstyles v1.2): fires when ALL viewed
 * per-user card renders land ('Your hairstyle previews are ready').
 * Same guarded native-module probe — a NO-OP until the native build with
 * expo-notifications installs (same as scheduleHairReadyNotification).
 */
export async function scheduleHairPreviewsReadyNotification(
  count?: number,
): Promise<string | null> {
  const Notifications = await getNotifications();
  if (!Notifications || Platform.OS === 'web') return null;
  try {
    const existing = await Notifications.getPermissionsAsync();
    let status = existing.status;
    if (status !== 'granted') {
      const requested = await Notifications.requestPermissionsAsync();
      status = requested.status;
    }
    if (status !== 'granted') return null;

    if (Platform.OS === 'android') {
      await Notifications.setNotificationChannelAsync('hair-ready', {
        name: 'Hairstyle ready',
        importance: Notifications.AndroidImportance.HIGH,
      });
    }

    return await Notifications.scheduleNotificationAsync({
      content: {
        title: 'AI Wardrobe',
        body:
          Number.isFinite(count) && (count as number) > 1
            ? `Your hairstyle previews are ready (${count} styles)`
            : 'Your hairstyle previews are ready',
        data: {
          kind: 'hair-ready',
          hairstyleId: '',
        } as unknown as Record<string, unknown>,
      },
      trigger: null, // fire immediately
    });
  } catch {
    return null;
  }
}

/**
 * Schedule the hair-ready local notification. Returns its id or null
 * (no native module / no permission / scheduling failed — all non-fatal).
 */
export async function scheduleHairReadyNotification(
  hairstyleId?: string,
): Promise<string | null> {
  const Notifications = await getNotifications();
  if (!Notifications || Platform.OS === 'web') return null;
  try {
    const existing = await Notifications.getPermissionsAsync();
    let status = existing.status;
    if (status !== 'granted') {
      const requested = await Notifications.requestPermissionsAsync();
      status = requested.status;
    }
    if (status !== 'granted') return null;

    if (Platform.OS === 'android') {
      await Notifications.setNotificationChannelAsync('hair-ready', {
        name: 'Hairstyle ready',
        importance: Notifications.AndroidImportance.HIGH,
      });
    }

    const data: HairNotificationData = { kind: 'hair-ready', hairstyleId: hairstyleId ?? '' };
    return await Notifications.scheduleNotificationAsync({
      content: {
        title: 'AI Wardrobe',
        body: 'Your new hairstyle is ready',
        data: (data as unknown) as Record<string, unknown>,
      },
      trigger: null, // fire immediately
    });
  } catch {
    return null;
  }
}

/** True when the notification payload is a hair-ready tap. */
export function getHairNotificationTarget(
  data: Record<string, unknown> | null | undefined,
): HairNotificationData | null {
  if (!data || data.kind !== 'hair-ready') return null;
  return { kind: 'hair-ready', hairstyleId: typeof data.hairstyleId === 'string' ? data.hairstyleId : '' };
}
