import React, { useRef, useState } from 'react';
import {
  ActivityIndicator,
  Platform,
  StyleSheet,
  Text,
  TextInput,
  TouchableOpacity,
  View,
} from 'react-native';
import { CameraView, useCameraPermissions } from 'expo-camera';
import * as ImagePicker from 'expo-image-picker';
import { Image } from 'expo-image';
import {
  GARMENT_BOTTOM_OUTLINE_SVG_URI,
  GARMENT_TOP_OUTLINE_SVG_URI,
} from '../components/CameraOverlaySvg';
import { useWardrobe } from '../state/wardrobeStore';
import { RADIUS, SPACING, STUDIO } from '../theme';
import {
  SLOT_DISPLAY_LABEL,
  type GarmentPhotoSource,
  type UiGarmentSlot,
} from '../types';
import { checkGarmentCaptureFrame } from '../utils/frameCoverage';

interface GarmentSnapStageProps {
  isActive: boolean;
  onGarmentConfirmed: () => void;
  onBackToCloset?: () => void;
}

const SLOTS: UiGarmentSlot[] = ['inner_top', 'bottom', 'outerwear'];

/**
 * S3 — Garment Snap (Plan v1):
 * - Camera viewfinder with pre-baked garment SVG outline (Top/Outerwear vs Bottom)
 * - Top chip: `Step 3 of 5 · Your garment` (plan copy: `Lay it flat, fill the frame.`)
 * - Slot chips: Top | Bottom | Outerwear (auto-suggested, user-confirmable)
 * - Sub-field (collapsed by default): `Size (optional)` + `flat-lay | model`
 * - Primary CTA: `[ Snap ]` -> after snap, confirm thumb + `[ Continue ]`
 */
export function GarmentSnapStage({
  isActive,
  onGarmentConfirmed,
  onBackToCloset,
}: GarmentSnapStageProps) {
  const { setGarmentDraft, graduated } = useWardrobe();
  const [permission, requestPermission] = useCameraPermissions();
  const cameraRef = useRef<CameraView | null>(null);

  const [slot, setSlot] = useState<UiGarmentSlot>('inner_top');
  const [sizeText, setSizeText] = useState('');
  const [source, setSource] = useState<GarmentPhotoSource>('flat-lay');
  const [detailsOpen, setDetailsOpen] = useState(false);

  const [pendingPhoto, setPendingPhoto] = useState<{
    uri: string;
    width?: number;
    height?: number;
    coveragePct: number;
  } | null>(null);
  const [busy, setBusy] = useState(false);
  const [tip, setTip] = useState<string | null>(null);

  const evaluatePhoto = async (uri: string, width?: number, height?: number) => {
    setBusy(true);
    setTip(null);
    try {
      const check = await checkGarmentCaptureFrame(uri, slot, width, height);
      if (!check.ok) {
        setTip(check.tip || 'Lay it flat on a plain surface and fill the outline.');
        return;
      }
      setSlot(check.suggestedSlot);
      if (check.tip) setTip(check.tip);
      setPendingPhoto({ uri, width, height, coveragePct: check.coveragePct });
    } finally {
      setBusy(false);
    }
  };

  const handleSnap = async () => {
    if (busy) return;
    if (Platform.OS === 'web' || !permission?.granted) {
      if (Platform.OS !== 'web' && !permission?.granted) {
        const res = await requestPermission();
        if (!res.granted) {
          await handlePickFromLibrary();
          return;
        }
      } else {
        await handlePickFromLibrary();
        return;
      }
    }
    if (!cameraRef.current) {
      await handlePickFromLibrary();
      return;
    }
    setBusy(true);
    setTip(null);
    try {
      const photo = await cameraRef.current.takePictureAsync({ quality: 0.85 });
      if (photo?.uri) {
        await evaluatePhoto(photo.uri, photo.width, photo.height);
      } else {
        setTip("Let's try that again — lay it flat on a plain surface.");
      }
    } catch {
      setTip("Let's try that again — lay it flat on a plain surface.");
    } finally {
      setBusy(false);
    }
  };

  const handlePickFromLibrary = async () => {
    if (busy) return;
    setBusy(true);
    setTip(null);
    try {
      const result = await ImagePicker.launchImageLibraryAsync({
        mediaTypes: ['images'],
        allowsEditing: false,
        quality: 0.88,
      });
      if (!result.canceled && result.assets[0]?.uri) {
        const asset = result.assets[0];
        await evaluatePhoto(asset.uri, asset.width, asset.height);
      }
    } catch {
      setTip("Let's try that again — we couldn't open that photo.");
    } finally {
      setBusy(false);
    }
  };

  const handleConfirm = () => {
    if (!pendingPhoto) return;
    setGarmentDraft({
      localUri: pendingPhoto.uri,
      slot,
      size: sizeText.trim(),
      source,
      width: pendingPhoto.width,
      height: pendingPhoto.height,
    });
    setPendingPhoto(null);
    onGarmentConfirmed();
  };

  // Post-snap confirm thumbnail view: confirm thumb + slot chips + optional Size + Continue
  if (pendingPhoto) {
    return (
      <View style={styles.confirmRoot}>
        <View style={styles.confirmHeader}>
          <View style={styles.lightChip}>
            <Text style={styles.lightChipText}>
              {graduated ? 'Add garment' : 'Step 3 of 5 · Your garment'}
            </Text>
          </View>
          <Text style={styles.coverageBadge}>
            Outline filled {pendingPhoto.coveragePct}% ✓
          </Text>
        </View>

        <View style={styles.thumbFrame}>
          <Image
            source={{ uri: pendingPhoto.uri }}
            style={styles.thumbImg}
            contentFit="contain"
          />
        </View>

        <View style={styles.confirmControls}>
          {tip && <Text style={styles.confirmTip}>{tip}</Text>}

          <View style={styles.slotRow}>
            {SLOTS.map((s) => {
              const selected = slot === s;
              return (
                <TouchableOpacity
                  key={s}
                  style={[styles.slotChip, selected && styles.slotChipActive]}
                  onPress={() => setSlot(s)}
                >
                  <Text style={[styles.slotChipText, selected && styles.slotChipTextActive]}>
                    {SLOT_DISPLAY_LABEL[s]}
                  </Text>
                </TouchableOpacity>
              );
            })}
          </View>

          <TouchableOpacity
            style={styles.detailsToggle}
            onPress={() => setDetailsOpen((o) => !o)}
          >
            <Text style={styles.detailsToggleText}>
              {detailsOpen ? 'Hide size (optional) ▴' : 'Size (optional) ▾'}
            </Text>
          </TouchableOpacity>

          {detailsOpen && (
            <View style={styles.optionalPanel}>
              <TextInput
                style={styles.sizeInput}
                placeholder={slot === 'bottom' ? 'Size (e.g. 32x30)' : 'Size (e.g. M, L)'}
                placeholderTextColor={STUDIO.inkMuted}
                value={sizeText}
                onChangeText={setSizeText}
                autoCapitalize="characters"
                returnKeyType="done"
              />
              <View style={styles.sourceRow}>
                {(['flat-lay', 'model'] as GarmentPhotoSource[]).map((src) => (
                  <TouchableOpacity
                    key={src}
                    style={[styles.sourcePill, source === src && styles.sourcePillActive]}
                    onPress={() => setSource(src)}
                  >
                    <Text
                      style={[
                        styles.sourcePillText,
                        source === src && styles.sourcePillTextActive,
                      ]}
                    >
                      {src === 'flat-lay' ? 'Flat-lay' : 'Worn / model'}
                    </Text>
                  </TouchableOpacity>
                ))}
              </View>
            </View>
          )}

          <TouchableOpacity
            style={styles.confirmCta}
            onPress={handleConfirm}
            accessibilityRole="button"
          >
            <Text style={styles.confirmCtaText}>Continue</Text>
          </TouchableOpacity>

          <TouchableOpacity
            style={styles.retakeBtn}
            onPress={() => {
              setPendingPhoto(null);
              setTip(null);
            }}
          >
            <Text style={styles.retakeBtnText}>Retake</Text>
          </TouchableOpacity>
        </View>
      </View>
    );
  }

  const outlineUri =
    slot === 'bottom' ? GARMENT_BOTTOM_OUTLINE_SVG_URI : GARMENT_TOP_OUTLINE_SVG_URI;
  const showLiveCamera = isActive && Platform.OS !== 'web' && Boolean(permission?.granted);

  return (
    <View style={styles.root}>
      {showLiveCamera ? (
        <CameraView ref={cameraRef} style={StyleSheet.absoluteFill} facing="back" />
      ) : (
        <View style={styles.cameraFallback}>
          <Text style={styles.fallbackTitle}>Garment studio camera</Text>
          <Text style={styles.fallbackSub}>
            Lay your garment flat on a plain surface, or choose a garment photo.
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

      {/* Pre-baked garment SVG outline overlay */}
      <View style={styles.overlayWrap} pointerEvents="none">
        <Image source={{ uri: outlineUri }} style={styles.overlaySvg} contentFit="contain" />
      </View>

      {/* Top HUD */}
      <View style={styles.topHud} pointerEvents="box-none">
        <View style={styles.topRow}>
          {graduated && onBackToCloset ? (
            <TouchableOpacity style={styles.backChip} onPress={onBackToCloset}>
              <Text style={styles.backChipText}>‹ Closet</Text>
            </TouchableOpacity>
          ) : (
            <View style={styles.spacer} />
          )}
          <View style={styles.stepChip}>
            <Text style={styles.stepChipText}>
              {graduated ? 'Add garment' : 'Step 3 of 5 · Your garment'}
            </Text>
          </View>
          <View style={styles.spacer} />
        </View>

        <Text style={styles.instruction}>Lay it flat, fill the frame.</Text>

        {/* Slot guide switcher chips (Top | Bottom | Outerwear) */}
        <View style={styles.camSlotRow}>
          {SLOTS.map((s) => {
            const active = slot === s;
            return (
              <TouchableOpacity
                key={s}
                style={[styles.camSlotChip, active && styles.camSlotChipActive]}
                onPress={() => setSlot(s)}
              >
                <Text style={[styles.camSlotText, active && styles.camSlotTextActive]}>
                  {SLOT_DISPLAY_LABEL[s]}
                </Text>
              </TouchableOpacity>
            );
          })}
        </View>
      </View>

      {/* Bottom HUD — collapsed optional size + single primary CTA `[ Snap ]` */}
      <View style={styles.bottomHud}>
        {tip && (
          <View style={styles.tipBanner}>
            <Text style={styles.tipText}>{tip}</Text>
          </View>
        )}

        <TouchableOpacity
          style={styles.camDetailsToggle}
          onPress={() => setDetailsOpen((o) => !o)}
        >
          <Text style={styles.camDetailsToggleText}>
            {detailsOpen
              ? 'Hide size (optional) ▴'
              : sizeText
                ? `Size: ${sizeText} ▾`
                : 'Size (optional) ▾'}
          </Text>
        </TouchableOpacity>

        {detailsOpen && (
          <View style={styles.camOptionalBox}>
            <TextInput
              style={styles.sizeInput}
              placeholder={slot === 'bottom' ? 'Size (e.g. 32x30)' : 'Size (e.g. M, L)'}
              placeholderTextColor={STUDIO.inkMuted}
              value={sizeText}
              onChangeText={setSizeText}
              autoCapitalize="characters"
              returnKeyType="done"
            />
          </View>
        )}

        <TouchableOpacity
          style={[styles.primaryCta, busy && styles.primaryCtaDisabled]}
          onPress={handleSnap}
          disabled={busy}
          accessibilityRole="button"
          accessibilityLabel="Snap garment photo"
        >
          {busy ? (
            <ActivityIndicator color={STUDIO.ink} />
          ) : (
            <Text style={styles.primaryCtaText}>Snap</Text>
          )}
        </TouchableOpacity>

        <TouchableOpacity
          style={styles.secondaryLink}
          onPress={handlePickFromLibrary}
          disabled={busy}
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
    paddingTop: 155,
    paddingBottom: 170,
    paddingHorizontal: 28,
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
    left: SPACING.md,
    right: SPACING.md,
    alignItems: 'center',
    gap: 8,
  },
  topRow: {
    width: '100%',
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
  },
  spacer: {
    width: 68,
  },
  backChip: {
    backgroundColor: STUDIO.chipBg,
    borderRadius: RADIUS.pill,
    paddingHorizontal: 12,
    paddingVertical: 6,
  },
  backChipText: {
    color: '#FFFFFF',
    fontSize: 13,
    fontWeight: '600',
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
  camSlotRow: {
    flexDirection: 'row',
    gap: 8,
    marginTop: 2,
  },
  camSlotChip: {
    paddingHorizontal: 14,
    paddingVertical: 6,
    borderRadius: RADIUS.pill,
    backgroundColor: 'rgba(21, 25, 32, 0.55)',
    borderWidth: 1,
    borderColor: 'rgba(255,255,255,0.28)',
  },
  camSlotChipActive: {
    backgroundColor: '#FFFFFF',
    borderColor: '#FFFFFF',
  },
  camSlotText: {
    color: '#FFFFFF',
    fontSize: 13,
    fontWeight: '600',
  },
  camSlotTextActive: {
    color: STUDIO.ink,
  },
  bottomHud: {
    position: 'absolute',
    bottom: 0,
    left: 0,
    right: 0,
    paddingHorizontal: SPACING.lg,
    paddingTop: SPACING.sm,
    paddingBottom: SPACING.xl,
    backgroundColor: 'rgba(21, 25, 32, 0.62)',
    gap: 10,
    alignItems: 'center',
  },
  tipBanner: {
    width: '100%',
    backgroundColor: 'rgba(254, 243, 242, 0.96)',
    borderRadius: RADIUS.sm,
    paddingVertical: 9,
    paddingHorizontal: 12,
  },
  tipText: {
    color: STUDIO.danger,
    fontSize: 13,
    textAlign: 'center',
    fontWeight: '500',
  },
  camDetailsToggle: {
    paddingVertical: 4,
    paddingHorizontal: 12,
  },
  camDetailsToggleText: {
    color: 'rgba(255,255,255,0.88)',
    fontSize: 13,
    fontWeight: '600',
  },
  camOptionalBox: {
    width: '100%',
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
    paddingVertical: 4,
    paddingHorizontal: 14,
  },
  secondaryLinkText: {
    color: '#FFFFFF',
    fontSize: 14,
    fontWeight: '600',
    opacity: 0.9,
  },
  // Post-snap confirm view on #EEF0F3 studio grey
  confirmRoot: {
    flex: 1,
    backgroundColor: STUDIO.bg,
    paddingTop: 64,
    paddingBottom: SPACING.xl,
    paddingHorizontal: SPACING.lg,
    justifyContent: 'space-between',
  },
  confirmHeader: {
    alignItems: 'center',
    gap: 6,
  },
  lightChip: {
    backgroundColor: STUDIO.surface,
    borderWidth: 1,
    borderColor: STUDIO.border,
    borderRadius: RADIUS.pill,
    paddingHorizontal: 14,
    paddingVertical: 6,
  },
  lightChipText: {
    fontSize: 13,
    fontWeight: '600',
    color: STUDIO.inkSecondary,
  },
  coverageBadge: {
    fontSize: 13,
    fontWeight: '600',
    color: STUDIO.success,
  },
  thumbFrame: {
    flex: 1,
    marginVertical: SPACING.md,
    backgroundColor: STUDIO.surface,
    borderRadius: RADIUS.lg,
    borderWidth: 1,
    borderColor: STUDIO.border,
    padding: SPACING.md,
    alignItems: 'center',
    justifyContent: 'center',
  },
  thumbImg: {
    width: '100%',
    height: '100%',
  },
  confirmControls: {
    gap: 10,
    alignItems: 'center',
  },
  confirmTip: {
    fontSize: 13,
    color: STUDIO.warn,
    textAlign: 'center',
  },
  slotRow: {
    flexDirection: 'row',
    gap: 8,
  },
  slotChip: {
    paddingHorizontal: 16,
    paddingVertical: 8,
    borderRadius: RADIUS.pill,
    borderWidth: 1,
    borderColor: STUDIO.border,
    backgroundColor: STUDIO.surface,
  },
  slotChipActive: {
    backgroundColor: STUDIO.ink,
    borderColor: STUDIO.ink,
  },
  slotChipText: {
    fontSize: 14,
    fontWeight: '600',
    color: STUDIO.inkSecondary,
  },
  slotChipTextActive: {
    color: '#FFFFFF',
  },
  detailsToggle: {
    paddingVertical: 4,
  },
  detailsToggleText: {
    fontSize: 13,
    fontWeight: '600',
    color: STUDIO.inkSecondary,
  },
  optionalPanel: {
    width: '100%',
    gap: 8,
  },
  sizeInput: {
    width: '100%',
    height: 44,
    borderRadius: RADIUS.sm,
    borderWidth: 1,
    borderColor: STUDIO.border,
    backgroundColor: STUDIO.surface,
    paddingHorizontal: 14,
    fontSize: 15,
    color: STUDIO.ink,
  },
  sourceRow: {
    flexDirection: 'row',
    gap: 8,
  },
  sourcePill: {
    flex: 1,
    paddingVertical: 8,
    borderRadius: RADIUS.sm,
    borderWidth: 1,
    borderColor: STUDIO.border,
    backgroundColor: STUDIO.surface,
    alignItems: 'center',
  },
  sourcePillActive: {
    borderColor: STUDIO.ink,
    backgroundColor: STUDIO.surfaceSubtle,
  },
  sourcePillText: {
    fontSize: 13,
    fontWeight: '600',
    color: STUDIO.inkSecondary,
  },
  sourcePillTextActive: {
    color: STUDIO.ink,
  },
  confirmCta: {
    width: '100%',
    height: 54,
    borderRadius: RADIUS.md,
    backgroundColor: STUDIO.ctaBg,
    alignItems: 'center',
    justifyContent: 'center',
  },
  confirmCtaText: {
    color: STUDIO.ctaText,
    fontSize: 16,
    fontWeight: '700',
  },
  retakeBtn: {
    paddingVertical: 6,
    paddingHorizontal: 14,
  },
  retakeBtnText: {
    fontSize: 14,
    fontWeight: '600',
    color: STUDIO.inkSecondary,
  },
});
