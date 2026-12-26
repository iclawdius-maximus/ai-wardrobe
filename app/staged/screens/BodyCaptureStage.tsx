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
import { ReticleOverlay } from '../components/ReticleOverlay';
import {
  ICON_ALERT_DANGER,
  ICON_CAMERA_ON_LIME,
  ICON_CHEVRON_LEFT_INK,
  ICON_RETAKE_ON_LIME,
} from '../components/StudioIcons';
import { TelemetryChip } from '../components/TelemetryChip';
import { useWardrobe } from '../state/wardrobeStore';
import { RADIUS, SPACING, STUDIO } from '../theme';
import { isValidBodyPhotoUrl, type BodyPhotoSource } from '../utils/bodyPhoto';
import { checkBodyCaptureFrame } from '../utils/frameCoverage';
import { traceEvent } from '../../../lib/approach2/trace';

interface BodyCaptureStageProps {
  isActive: boolean;
  onCaptureReady: () => void;
  onBack?: () => void;
  onKeepExistingPhoto?: () => void;
  onOpenAccount?: () => void;
  onOpenSettings?: () => void;
  isAuthenticated?: boolean;
}

/**
 * S1 — Body Capture (Monolith Studio):
 * - Full-bleed camera viewfinder with precision corner L-bracket reticle + HEAD/FEET datum lines
 * - Top frosted telemetry chip: `STEP 1 OF 5 · BODY`
 * - One line: `Stand 6–8 ft back. Whole body in frame.`
 * - Bottom Studio Plaster sheet with Safety Lime CTA `[ Capture ]` + `Use photo from library`
 */
export function BodyCaptureStage({
  isActive,
  onCaptureReady,
  onBack,
  onKeepExistingPhoto,
  onOpenAccount,
  onOpenSettings,
  isAuthenticated = false,
}: BodyCaptureStageProps) {
  const {
    subjectId,
    avatar,
    setBodyDraft,
    graduated,
    returnToCloset,
    setStageIndex,
    keepExistingBodyPhoto,
  } = useWardrobe();
  const [permission, requestPermission] = useCameraPermissions();
  const cameraRef = useRef<CameraView | null>(null);
  const [busy, setBusy] = useState(false);
  const [tip, setTip] = useState<string | null>(null);
  const [pendingSoftCapture, setPendingSoftCapture] = useState<{
    uri: string;
    width?: number;
    height?: number;
  } | null>(null);

  const existingPhotoUrl = isValidBodyPhotoUrl(avatar?.avatarUri)
    ? avatar.avatarUri
    : isValidBodyPhotoUrl(avatar?.frontImageUrl)
      ? avatar.frontImageUrl
      : null;

  const commitCaptureAndAdvance = (uri: string, width?: number, height?: number) => {
    console.log('[staged:s1] accept: setBodyDraft + advance to Stage 2');
    void traceEvent(String(subjectId ?? 'unknown'), 's1_commit_advance', {
      uri: uri.slice(-24),
      width: width ?? 0,
      height: height ?? 0,
    });
    setPendingSoftCapture(null);
    setTip(null);
    setBodyDraft({ localUri: uri, width, height });
    onCaptureReady();
  };

  const acceptAndAdvance = async (
    uri: string,
    width?: number,
    height?: number,
    opts?: { source?: BodyPhotoSource; skipFrameCheck?: boolean },
  ) => {
    setBusy(true);
    setTip(null);
    setPendingSoftCapture(null);
    console.log(
      `[staged:s1] accept: enter uri=${uri.slice(0, 64)}… dims=${width ?? '?'}x${height ?? '?'} source=${opts?.source ?? 'camera'} skipFrameCheck=${Boolean(opts?.skipFrameCheck)}`,
    );
    try {
      const check = await checkBodyCaptureFrame(uri, width, height, {
        source: opts?.source,
        bypassSoftWarnings: opts?.skipFrameCheck,
      });
      console.log(
        `[staged:s1] accept: frameCheck ok=${check.ok} advisory=${Boolean(check.advisory)} coveragePct=${check.coveragePct}${check.tip ? ` tip="${check.tip.slice(0, 80)}"` : ''}`,
      );
      if (!check.ok) {
        setTip(check.tip || 'No photo selected. Please choose or take a photo.');
        return;
      }
      if (check.advisory && check.tip) {
        // Soft warning only — let the user retake OR tap "Use photo anyway"
        setPendingSoftCapture({ uri, width, height });
        setTip(check.tip);
        return;
      }
      commitCaptureAndAdvance(uri, width, height);
    } catch (err) {
      console.error('[staged:s1] accept: FAILED', err);
      // Fail-open on unexpected check errors so a valid capture is never dead-ended
      commitCaptureAndAdvance(uri, width, height);
    } finally {
      setBusy(false);
    }
  };

  const handleUsePhotoAnyway = () => {
    if (!pendingSoftCapture) return;
    commitCaptureAndAdvance(
      pendingSoftCapture.uri,
      pendingSoftCapture.width,
      pendingSoftCapture.height,
    );
  };

  const handleKeepExisting = () => {
    setPendingSoftCapture(null);
    setTip(null);
    setBodyDraft(null);
    if (onKeepExistingPhoto) {
      onKeepExistingPhoto();
    } else if (keepExistingBodyPhoto) {
      keepExistingBodyPhoto();
    } else if (graduated) {
      returnToCloset();
    } else {
      setStageIndex(2);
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
        await acceptAndAdvance(photo.uri, photo.width, photo.height, { source: 'camera' });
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
        // Deliberate gallery selection skips on-device heuristics completely.
        await acceptAndAdvance(asset.uri, asset.width, asset.height, {
          source: 'gallery',
          skipFrameCheck: true,
        });
      }
    } catch (err) {
      console.error('[staged:s1] pick: FAILED', err);
      setTip("Let's try that again — we couldn't open that photo.");
    } finally {
      setBusy(false);
    }
  };

  const showLiveCamera = isActive && Platform.OS !== 'web' && Boolean(permission?.granted);
  const hasError = Boolean(tip);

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

      {/* Precision corner L-bracket reticle + HEAD/FEET datum lines + continuous body outline */}
      <ReticleOverlay
        variant="body"
        isError={hasError}
        style={styles.overlayWrap}
      />

      {/* Top instruction header */}
      <View
        style={[styles.topHud, graduated && styles.topHudPostGrad]}
        pointerEvents="box-none"
      >
        <View style={styles.topRow}>
          {onBack ? (
            <TouchableOpacity
              testID="body-capture-back"
              style={styles.backBtn}
              onPress={onBack}
              accessibilityRole="button"
              accessibilityLabel="Go back"
              hitSlop={{ top: 8, right: 8, bottom: 8, left: 8 }}
            >
              <Image
                source={{ uri: ICON_CHEVRON_LEFT_INK }}
                style={styles.backIcon}
                contentFit="contain"
              />
            </TouchableOpacity>
          ) : (
            <View style={styles.backSpacer} />
          )}

          <TelemetryChip
            label={graduated ? 'Update body' : 'Step 1 of 5 · Body'}
            tone="step"
            showDot
            uppercase
          />

          {!graduated && !isAuthenticated && onOpenAccount ? (
            <TouchableOpacity
              testID="body-capture-signin"
              style={styles.hudActionBtn}
              onPress={onOpenAccount}
              accessibilityRole="button"
              accessibilityLabel="Sign in"
              hitSlop={{ top: 8, right: 8, bottom: 8, left: 8 }}
            >
              <Text style={styles.hudActionText}>Sign in</Text>
            </TouchableOpacity>
          ) : !graduated && isAuthenticated && onOpenSettings ? (
            <TouchableOpacity
              testID="body-capture-settings"
              style={styles.hudActionBtn}
              onPress={onOpenSettings}
              accessibilityRole="button"
              accessibilityLabel="Settings"
              hitSlop={{ top: 8, right: 8, bottom: 8, left: 8 }}
            >
              <Text style={styles.hudActionText}>Settings</Text>
            </TouchableOpacity>
          ) : (
            <View style={styles.backSpacer} />
          )}
        </View>
        <Text style={styles.instruction}>
          Stand 6–8 ft back. Whole body in frame.
        </Text>
      </View>

      {/* Bottom Studio Plaster sheet — one Safety Lime primary CTA + library link + escape hatch */}
      <View style={styles.bottomHud}>
        {existingPhotoUrl && (
          <View testID="body-capture-existing-card" style={styles.existingCard}>
            <Image
              source={{ uri: existingPhotoUrl }}
              style={styles.existingThumb}
              contentFit="cover"
            />
            <View style={styles.existingBody}>
              <Text style={styles.existingTitle}>Body photo already on file</Text>
              <Text style={styles.existingSub}>Continue without taking a new photo</Text>
            </View>
            <TouchableOpacity
              testID="body-capture-keep-existing"
              style={styles.existingBtn}
              onPress={handleKeepExisting}
              disabled={busy}
              accessibilityRole="button"
              accessibilityLabel="Keep existing photo"
            >
              <Text style={styles.existingBtnText}>Keep existing photo</Text>
            </TouchableOpacity>
          </View>
        )}

        {tip && (
          <View
            testID="body-capture-tip-banner"
            style={[styles.tipBanner, pendingSoftCapture && styles.advisoryBanner]}
          >
            <View style={styles.tipBannerRow}>
              <Image
                source={{ uri: ICON_ALERT_DANGER }}
                style={styles.tipIcon}
                contentFit="contain"
              />
              <Text style={[styles.tipText, pendingSoftCapture && styles.advisoryText]}>
                {tip}
              </Text>
            </View>
            {pendingSoftCapture && (
              <TouchableOpacity
                testID="body-capture-use-anyway"
                style={styles.useAnywayBtn}
                onPress={handleUsePhotoAnyway}
                accessibilityRole="button"
                accessibilityLabel="Use photo anyway"
              >
                <Text style={styles.useAnywayBtnText}>Use photo anyway</Text>
              </TouchableOpacity>
            )}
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
            <>
              <Image
                source={{ uri: hasError ? ICON_RETAKE_ON_LIME : ICON_CAMERA_ON_LIME }}
                style={styles.ctaIcon}
                contentFit="contain"
              />
              <Text style={styles.primaryCtaText}>
                {hasError ? 'Retake capture' : 'Capture'}
              </Text>
            </>
          )}
        </TouchableOpacity>

        <TouchableOpacity
          style={styles.secondaryLink}
          onPress={handlePickPhoto}
          disabled={busy}
          accessibilityRole="button"
        >
          <Text style={styles.secondaryLinkText}>Use photo from library</Text>
        </TouchableOpacity>
      </View>
    </View>
  );
}

const styles = StyleSheet.create({
  root: {
    flex: 1,
    backgroundColor: STUDIO.cameraBackdrop,
  },
  cameraFallback: {
    ...StyleSheet.absoluteFillObject,
    backgroundColor: STUDIO.cameraFallbackBg,
    alignItems: 'center',
    justifyContent: 'center',
    paddingHorizontal: SPACING.xl,
    gap: 10,
  },
  fallbackTitle: {
    color: STUDIO.cameraInk,
    fontSize: 18,
    fontWeight: '700',
    letterSpacing: -0.3,
    textAlign: 'center',
  },
  fallbackSub: {
    color: STUDIO.cameraInkMuted,
    fontSize: 14,
    textAlign: 'center',
    lineHeight: 20,
  },
  permBtn: {
    marginTop: 8,
    backgroundColor: STUDIO.cameraBtnBg,
    borderWidth: 1,
    borderColor: STUDIO.cameraBtnBorder,
    borderRadius: RADIUS.pill,
    paddingHorizontal: 18,
    paddingVertical: 10,
  },
  permBtnText: {
    color: STUDIO.cameraInk,
    fontWeight: '600',
    fontSize: 14,
  },
  overlayWrap: {
    paddingTop: 148,
    paddingBottom: 158,
    paddingHorizontal: SPACING.page,
  },
  topHud: {
    position: 'absolute',
    top: 94,
    left: SPACING.page,
    right: SPACING.page,
    alignItems: 'center',
    gap: 10,
  },
  topHudPostGrad: {
    top: 58,
  },
  topRow: {
    width: '100%',
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
  },
  backBtn: {
    width: 38,
    height: 38,
    borderRadius: RADIUS.pill,
    backgroundColor: STUDIO.cameraGlassBg,
    borderWidth: 1,
    borderColor: STUDIO.borderHairline,
    alignItems: 'center',
    justifyContent: 'center',
  },
  backIcon: {
    width: 18,
    height: 18,
  },
  backSpacer: {
    width: 38,
  },
  hudActionBtn: {
    paddingHorizontal: 12,
    height: 34,
    borderRadius: RADIUS.pill,
    backgroundColor: STUDIO.cameraGlassBg,
    borderWidth: 1,
    borderColor: STUDIO.borderHairline,
    alignItems: 'center',
    justifyContent: 'center',
  },
  hudActionText: {
    fontSize: 12,
    fontWeight: '700',
    color: STUDIO.ink,
  },
  instruction: {
    color: STUDIO.cameraInk,
    fontSize: 15,
    fontWeight: '600',
    letterSpacing: -0.15,
    textAlign: 'center',
    textShadowColor: STUDIO.cameraTextShadow,
    textShadowOffset: { width: 0, height: 1 },
    textShadowRadius: 5,
  },
  bottomHud: {
    position: 'absolute',
    bottom: 0,
    left: 0,
    right: 0,
    paddingHorizontal: SPACING.page,
    paddingTop: SPACING.md,
    paddingBottom: SPACING.xl,
    backgroundColor: STUDIO.cameraSheetBg,
    borderTopLeftRadius: RADIUS.xl,
    borderTopRightRadius: RADIUS.xl,
    borderTopWidth: 1,
    borderColor: STUDIO.borderHairline,
    gap: 12,
    alignItems: 'center',
  },
  existingCard: {
    width: '100%',
    flexDirection: 'row',
    alignItems: 'center',
    gap: 10,
    backgroundColor: STUDIO.surface,
    borderWidth: 1,
    borderColor: STUDIO.borderHairline,
    borderRadius: RADIUS.md,
    paddingVertical: 10,
    paddingHorizontal: 12,
  },
  existingThumb: {
    width: 36,
    height: 44,
    borderRadius: RADIUS.xs,
    backgroundColor: STUDIO.surfaceSubtle,
  },
  existingBody: {
    flex: 1,
    gap: 2,
  },
  existingTitle: {
    color: STUDIO.ink,
    fontSize: 13,
    fontWeight: '700',
  },
  existingSub: {
    color: STUDIO.inkSecondary,
    fontSize: 11.5,
  },
  existingBtn: {
    backgroundColor: STUDIO.surfaceSubtle,
    borderWidth: 1,
    borderColor: STUDIO.borderStrong,
    borderRadius: RADIUS.pill,
    paddingHorizontal: 12,
    paddingVertical: 8,
  },
  existingBtnText: {
    color: STUDIO.ink,
    fontSize: 12.5,
    fontWeight: '700',
  },
  tipBanner: {
    width: '100%',
    backgroundColor: STUDIO.dangerBg,
    borderWidth: 1,
    borderColor: STUDIO.dangerBorder,
    borderRadius: RADIUS.md,
    paddingVertical: 12,
    paddingHorizontal: 14,
    gap: 10,
  },
  advisoryBanner: {
    backgroundColor: STUDIO.warnBg,
    borderColor: STUDIO.warn,
  },
  tipBannerRow: {
    flexDirection: 'row',
    alignItems: 'flex-start',
    gap: 10,
  },
  tipIcon: {
    width: 17,
    height: 17,
    marginTop: 1,
  },
  tipText: {
    flex: 1,
    color: STUDIO.danger,
    fontSize: 13.5,
    lineHeight: 19,
    fontWeight: '500',
  },
  advisoryText: {
    color: STUDIO.ink,
  },
  useAnywayBtn: {
    alignSelf: 'flex-start',
    backgroundColor: STUDIO.surface,
    borderWidth: 1,
    borderColor: STUDIO.borderStrong,
    borderRadius: RADIUS.pill,
    paddingHorizontal: 14,
    paddingVertical: 8,
  },
  useAnywayBtnText: {
    color: STUDIO.ink,
    fontSize: 13,
    fontWeight: '700',
  },
  primaryCta: {
    width: '100%',
    height: 54,
    borderRadius: RADIUS.md,
    backgroundColor: STUDIO.ctaBg,
    borderWidth: 1,
    borderColor: STUDIO.ctaBorder,
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'center',
    gap: 8,
  },
  primaryCtaDisabled: {
    opacity: 0.65,
  },
  ctaIcon: {
    width: 18,
    height: 18,
  },
  primaryCtaText: {
    color: STUDIO.ctaText,
    fontSize: 16,
    fontWeight: '700',
    letterSpacing: -0.2,
  },
  secondaryLink: {
    paddingVertical: 4,
    paddingHorizontal: 14,
  },
  secondaryLinkText: {
    color: STUDIO.inkSecondary,
    fontSize: 14,
    fontWeight: '600',
  },
});
