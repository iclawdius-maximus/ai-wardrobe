import React, { useRef, useState } from 'react';
import {
  ActivityIndicator,
  Platform,
  StyleSheet,
  Text,
  TouchableOpacity,
  View,
} from 'react-native';
import { CameraView, useCameraPermissions } from 'expo-camera';
import * as ImagePicker from 'expo-image-picker';
import { Image } from 'expo-image';
import { BODY_OUTLINE_SVG_URI } from '../components/CameraOverlaySvg';
import { useWardrobe } from '../state/wardrobeStore';
import { RADIUS, SPACING, STUDIO } from '../theme';
import { checkBodyCaptureFrame } from '../utils/frameCoverage';

interface BodyCaptureStageProps {
  isActive: boolean;
  onCaptureReady: () => void;
}

/**
 * S1 — Body Capture (Plan v1):
 * - Full-bleed camera viewfinder with translucent full-body SVG outline guide
 * - Top chip: `Step 1 of 5 · Body`
 * - One line: `Stand 6–8 ft back. Whole body in frame.`
 * - Primary CTA: `[ Capture ]` — secondary: `[ Use photo ]` (gallery)
 */
export function BodyCaptureStage({ isActive, onCaptureReady }: BodyCaptureStageProps) {
  const { setBodyDraft } = useWardrobe();
  const [permission, requestPermission] = useCameraPermissions();
  const cameraRef = useRef<CameraView | null>(null);
  const [busy, setBusy] = useState(false);
  const [tip, setTip] = useState<string | null>(null);

  const acceptAndAdvance = async (
    uri: string,
    width?: number,
    height?: number,
    opts?: { skipFrameCheck?: boolean },
  ) => {
    setBusy(true);
    setTip(null);
    console.log(
      `[staged:s1] accept: enter uri=${uri.slice(0, 64)}… dims=${width ?? '?'}x${height ?? '?'} skipFrameCheck=${Boolean(opts?.skipFrameCheck)}`,
    );
    try {
      const check = opts?.skipFrameCheck
        ? { ok: true as const, coveragePct: 90 }
        : await checkBodyCaptureFrame(uri, width, height);
      console.log(
        `[staged:s1] accept: frameCheck ok=${check.ok} coveragePct=${check.coveragePct}${check.tip ? ` tip="${check.tip.slice(0, 80)}"` : ''}`,
      );
      if (!check.ok) {
        setTip(
          check.tip ||
            "Let's try that again — step back to get head + shoes in frame.",
        );
        return;
      }
      console.log('[staged:s1] accept: setBodyDraft + advance to Stage 2');
      setBodyDraft({ localUri: uri, width, height });
      onCaptureReady();
    } catch (err) {
      console.error('[staged:s1] accept: FAILED', err);
      setTip("Something went wrong processing that photo — let's try again.");
    } finally {
      setBusy(false);
    }
  };

  const handleCapture = async () => {
    if (busy) return;
    if (Platform.OS === 'web' || !permission?.granted) {
      if (Platform.OS !== 'web' && !permission?.granted) {
        const res = await requestPermission();
        if (!res.granted) {
          await handlePickPhoto();
          return;
        }
      } else {
        await handlePickPhoto();
        return;
      }
    }
    if (!cameraRef.current) {
      await handlePickPhoto();
      return;
    }
    setBusy(true);
    setTip(null);
    try {
      const photo = await cameraRef.current.takePictureAsync({
        quality: 0.85,
        skipProcessing: false,
      });
      console.log(
        `[staged:s1] capture: takePictureAsync uri=${photo?.uri ? `${photo.uri.slice(0, 64)}…` : 'null'} dims=${photo?.width ?? '?'}x${photo?.height ?? '?'}`,
      );
      if (photo?.uri) {
        await acceptAndAdvance(photo.uri, photo.width, photo.height);
      } else {
        setTip("Let's try that again — we couldn't grab that frame.");
      }
    } catch (err) {
      console.error('[staged:s1] capture: FAILED', err);
      setTip("Let's try that again — we couldn't grab that frame.");
    } finally {
      setBusy(false);
    }
  };

  const handlePickPhoto = async () => {
    if (busy) return;
    setBusy(true);
    setTip(null);
    try {
      console.log('[staged:s1] pick: opening image library');
      const result = await ImagePicker.launchImageLibraryAsync({
        mediaTypes: ['images'],
        allowsEditing: false,
        quality: 0.88,
      });
      const asset = result.canceled ? undefined : result.assets[0];
      console.log(
        `[staged:s1] pick: result canceled=${result.canceled} uri=${asset?.uri ? `${asset.uri.slice(0, 64)}…` : 'none'} mimeType=${asset?.mimeType ?? '?'} dims=${asset?.width ?? '?'}x${asset?.height ?? '?'} fileSize=${asset?.fileSize ?? '?'}`,
      );
      if (asset?.uri) {
        // Deliberate gallery selection: skip the on-device dark check (calibrated for
        // live camera frames — picked content:// URIs make the manipulator return a
        // near-blank thumb, misfiring as "too dark"). Server QA validates in Stage 2.
        await acceptAndAdvance(asset.uri, asset.width, asset.height, { skipFrameCheck: true });
      }
    } catch (err) {
      console.error('[staged:s1] pick: FAILED', err);
      setTip("Let's try that again — we couldn't open that photo.");
    } finally {
      setBusy(false);
    }
  };

  const showLiveCamera = isActive && Platform.OS !== 'web' && Boolean(permission?.granted);

  return (
    <View style={styles.root}>
      {showLiveCamera ? (
        <CameraView
          ref={cameraRef}
          style={StyleSheet.absoluteFill}
          facing="front"
        />
      ) : (
        <View style={styles.cameraFallback}>
          <Text style={styles.fallbackTitle}>Full-body studio camera</Text>
          <Text style={styles.fallbackSub}>
            {Platform.OS === 'web'
              ? 'Choose a tall full-body photo to build your studio twin.'
              : 'Allow camera access or choose a full-body photo from your library.'}
          </Text>
          {Platform.OS !== 'web' && !permission?.granted && (
            <TouchableOpacity
              style={styles.permBtn}
              onPress={() => {
                requestPermission().catch(() => {});
              }}
            >
              <Text style={styles.permBtnText}>Enable camera</Text>
            </TouchableOpacity>
          )}
        </View>
      )}

      {/* Pre-baked full-body SVG outline guide */}
      <View style={styles.overlayWrap} pointerEvents="none">
        <Image
          source={{ uri: BODY_OUTLINE_SVG_URI }}
          style={styles.overlaySvg}
          contentFit="contain"
        />
      </View>

      {/* Top instruction header */}
      <View style={styles.topHud} pointerEvents="box-none">
        <View style={styles.stepChip}>
          <Text style={styles.stepChipText}>Step 1 of 5 · Body</Text>
        </View>
        <Text style={styles.instruction}>
          Stand 6–8 ft back. Whole body in frame.
        </Text>
      </View>

      {/* Bottom CTA dock — one primary CTA + subtle gallery option */}
      <View style={styles.bottomHud}>
        {tip && (
          <View style={styles.tipBanner}>
            <Text style={styles.tipText}>{tip}</Text>
          </View>
        )}

        <TouchableOpacity
          style={[styles.primaryCta, busy && styles.primaryCtaDisabled]}
          onPress={handleCapture}
          disabled={busy}
          accessibilityRole="button"
          accessibilityLabel="Capture full body photo"
        >
          {busy ? (
            <ActivityIndicator color={STUDIO.ctaText} />
          ) : (
            <Text style={styles.primaryCtaText}>Capture</Text>
          )}
        </TouchableOpacity>

        <TouchableOpacity
          style={styles.secondaryLink}
          onPress={handlePickPhoto}
          disabled={busy}
          accessibilityRole="button"
        >
          <Text style={styles.secondaryLinkText}>Use photo</Text>
        </TouchableOpacity>
      </View>
    </View>
  );
}

const styles = StyleSheet.create({
  root: {
    flex: 1,
    backgroundColor: '#1B2028',
  },
  cameraFallback: {
    ...StyleSheet.absoluteFillObject,
    backgroundColor: '#252C36',
    alignItems: 'center',
    justifyContent: 'center',
    paddingHorizontal: SPACING.xl,
    gap: 10,
  },
  fallbackTitle: {
    color: '#FFFFFF',
    fontSize: 18,
    fontWeight: '700',
    textAlign: 'center',
  },
  fallbackSub: {
    color: 'rgba(255,255,255,0.78)',
    fontSize: 14,
    textAlign: 'center',
    lineHeight: 20,
  },
  permBtn: {
    marginTop: 8,
    backgroundColor: 'rgba(255,255,255,0.16)',
    borderWidth: 1,
    borderColor: 'rgba(255,255,255,0.35)',
    borderRadius: RADIUS.pill,
    paddingHorizontal: 18,
    paddingVertical: 10,
  },
  permBtnText: {
    color: '#FFFFFF',
    fontWeight: '600',
    fontSize: 14,
  },
  overlayWrap: {
    ...StyleSheet.absoluteFillObject,
    paddingTop: 120,
    paddingBottom: 150,
    paddingHorizontal: 24,
    alignItems: 'center',
    justifyContent: 'center',
  },
  overlaySvg: {
    width: '100%',
    height: '100%',
  },
  topHud: {
    position: 'absolute',
    top: 64,
    left: SPACING.lg,
    right: SPACING.lg,
    alignItems: 'center',
    gap: 10,
  },
  stepChip: {
    backgroundColor: STUDIO.chipBg,
    borderRadius: RADIUS.pill,
    paddingHorizontal: 14,
    paddingVertical: 6,
  },
  stepChipText: {
    color: STUDIO.chipText,
    fontSize: 13,
    fontWeight: '600',
    letterSpacing: 0.2,
  },
  instruction: {
    color: '#FFFFFF',
    fontSize: 16,
    fontWeight: '600',
    textAlign: 'center',
    textShadowColor: 'rgba(0,0,0,0.55)',
    textShadowOffset: { width: 0, height: 1 },
    textShadowRadius: 4,
  },
  bottomHud: {
    position: 'absolute',
    bottom: 0,
    left: 0,
    right: 0,
    paddingHorizontal: SPACING.lg,
    paddingTop: SPACING.md,
    paddingBottom: SPACING.xl,
    backgroundColor: 'rgba(21, 25, 32, 0.56)',
    gap: 10,
    alignItems: 'center',
  },
  tipBanner: {
    width: '100%',
    backgroundColor: 'rgba(254, 243, 242, 0.96)',
    borderRadius: RADIUS.sm,
    paddingVertical: 10,
    paddingHorizontal: 14,
  },
  tipText: {
    color: STUDIO.danger,
    fontSize: 13,
    fontWeight: '500',
    textAlign: 'center',
  },
  primaryCta: {
    width: '100%',
    height: 54,
    borderRadius: RADIUS.md,
    backgroundColor: STUDIO.surface,
    alignItems: 'center',
    justifyContent: 'center',
  },
  primaryCtaDisabled: {
    opacity: 0.65,
  },
  primaryCtaText: {
    color: STUDIO.ink,
    fontSize: 16,
    fontWeight: '700',
  },
  secondaryLink: {
    paddingVertical: 6,
    paddingHorizontal: 14,
  },
  secondaryLinkText: {
    color: '#FFFFFF',
    fontSize: 14,
    fontWeight: '600',
    opacity: 0.9,
  },
});
