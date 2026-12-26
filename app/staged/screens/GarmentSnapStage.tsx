import React, { useEffect, useRef, useState } from 'react';
import {
  ActivityIndicator,
  Platform,
  ScrollView,
  StyleSheet,
  Text,
  TextInput,
  TouchableOpacity,
  View,
} from 'react-native';
import AsyncStorage from '@react-native-async-storage/async-storage';
import { CameraView, useCameraPermissions } from 'expo-camera';
import * as ImagePicker from 'expo-image-picker';
import { Image } from 'expo-image';
import { ReticleOverlay, type ReticleVariant } from '../components/ReticleOverlay';
import {
  ICON_ALERT_DANGER,
  ICON_CAMERA_ON_LIME,
  ICON_CHEVRON_DOWN_INK,
  ICON_CHEVRON_UP_INK,
  ICON_RETAKE_ON_LIME,
} from '../components/StudioIcons';
import { TelemetryChip } from '../components/TelemetryChip';
import { useOptionalAuth } from '../../../lib/authContext';
import { shouldGateGarmentUpload } from '../services/authGate';
import { useWardrobe } from '../state/wardrobeStore';
import { MONO_TEXT, RADIUS, SPACING, STUDIO } from '../theme';
import {
  SHOE_CATEGORY_OPTIONS,
  SLOT_DISPLAY_LABEL,
  type GarmentPhotoSource,
  type UiGarmentSlot,
} from '../types';
import { checkGarmentCaptureFrame } from '../utils/frameCoverage';

export const SHOES_CHECKLIST_COLLAPSED_KEY = '@ai_wardrobe_shoes_checklist_collapsed_v1';

interface MinimalWebStorage {
  getItem?: (key: string) => string | null;
  setItem?: (key: string, value: string) => void;
}

function getAvailableLocalStorage(): MinimalWebStorage | null {
  try {
    if (Platform.OS === 'web') {
      const ls = (globalThis as { localStorage?: MinimalWebStorage }).localStorage;
      return ls ?? null;
    }
    const desc = Object.getOwnPropertyDescriptor(globalThis, 'localStorage');
    if (desc && 'value' in desc && desc.value && typeof desc.value === 'object') {
      return desc.value as MinimalWebStorage;
    }
  } catch {
    // Ignore restricted/unavailable localStorage
  }
  return null;
}

function readSyncShoesChecklistCollapsed(): boolean | null {
  try {
    const ls = getAvailableLocalStorage();
    if (ls && typeof ls.getItem === 'function') {
      const raw = ls.getItem(SHOES_CHECKLIST_COLLAPSED_KEY);
      if (raw === 'true' || raw === '1') return true;
      if (raw === 'false' || raw === '0') return false;
    }
  } catch {
    // Ignore restricted/unavailable localStorage
  }
  return null;
}

function writeShoesChecklistCollapsed(collapsed: boolean): void {
  const serialized = collapsed ? 'true' : 'false';
  try {
    const ls = getAvailableLocalStorage();
    if (ls && typeof ls.setItem === 'function') {
      ls.setItem(SHOES_CHECKLIST_COLLAPSED_KEY, serialized);
    }
  } catch {
    // Ignore restricted/unavailable localStorage
  }
  AsyncStorage.setItem(SHOES_CHECKLIST_COLLAPSED_KEY, serialized).catch(() => {});
}

interface GarmentSnapStageProps {
  isActive: boolean;
  onGarmentConfirmed: () => void;
  onBackToCloset?: () => void;
  /** Invoked if user attempts a 2nd+ garment upload while signed out. */
  onRequireAuth?: () => void;
}

const SLOTS: UiGarmentSlot[] = [
  'inner_top',
  'bottom',
  'outerwear',
  'shoes',
  'legwear',
  'base_layer',
];

const SLOT_INSTRUCTION: Record<UiGarmentSlot, string> = {
  inner_top: 'Lay it flat, fill the frame.',
  bottom: 'Align waistband and legs inside outline.',
  outerwear: 'Open front evenly, sleeves visible.',
  shoes: 'Follow the shoe capture checklist below.',
  legwear: 'Lay tights, leggings, or socks flat from waist to toe.',
  base_layer: 'Lay slip, camisole, or bodysuit flat with straps visible.',
};

const SHOES_FLATLAY_CHECKLIST: readonly string[] = [
  'Place the pair side by side, toes pointing up',
  'Shoot from directly above (top-down), soles flat on a plain surface',
  'Use a plain, light background (floor or table — no clutter)',
  'Fill the frame: shoes should span most of the outline',
  'Even lighting, no harsh shadows',
  'One pair per photo — do not stack or overlap',
  'Whole shoes visible: crop nothing, include heels fully',
];

const SHOES_WORN_GUIDANCE =
  'Shoot the shoe from the side at foot height, plain background, full shoe visible.';

const SLOT_SIZE_PLACEHOLDER: Record<UiGarmentSlot, string> = {
  inner_top: 'L',
  bottom: '32×30',
  outerwear: 'XL',
  shoes: '9.5',
  legwear: 'M/L',
  base_layer: 'S',
};

const SLOT_RETICLE_VARIANT: Record<UiGarmentSlot, ReticleVariant> = {
  inner_top: 'top',
  bottom: 'bottom',
  outerwear: 'outerwear',
  shoes: 'shoes',
  legwear: 'bottom',
  base_layer: 'top',
};

/**
 * S3 — Garment Snap (Monolith Studio):
 * - Camera viewfinder with slot-specific corner L-bracket reticle (Top / Bottom / Outerwear)
 * - Top frosted telemetry chip + segmented slot selector (`Top | Bottom | Outerwear`)
 * - Bottom Studio Plaster sheet with compact Size + `Flat-lay | Worn / model` row + Safety Lime CTA
 * - Post-snap confirm view with SF Mono coverage pill, slot/size/source controls, and Continue CTA
 */
export function GarmentSnapStage({
  isActive,
  onGarmentConfirmed,
  onBackToCloset,
  onRequireAuth,
}: GarmentSnapStageProps) {
  const { user: authUser } = useOptionalAuth();
  const { setGarmentDraft, graduated, garments } = useWardrobe();
  const [permission, requestPermission] = useCameraPermissions();
  const cameraRef = useRef<CameraView | null>(null);

  const checkUploadGate = (): boolean => {
    if (
      onRequireAuth &&
      shouldGateGarmentUpload({
        isAuthenticated: Boolean(authUser),
        garmentCount: garments.length,
      })
    ) {
      onRequireAuth();
      return true;
    }
    return false;
  };

  const [slot, setSlot] = useState<UiGarmentSlot>('inner_top');
  const [sizeText, setSizeText] = useState('');
  const [source, setSource] = useState<GarmentPhotoSource>('flat-lay');
  const [category, setCategory] = useState<string>('');
  const [checklistCollapsed, setChecklistCollapsed] = useState<boolean>(
    () => readSyncShoesChecklistCollapsed() ?? false,
  );
  const checklistToggledRef = useRef(false);

  useEffect(() => {
    let mounted = true;
    if (readSyncShoesChecklistCollapsed() !== null) return;
    AsyncStorage.getItem(SHOES_CHECKLIST_COLLAPSED_KEY)
      .then((raw) => {
        if (!mounted || checklistToggledRef.current) return;
        if (raw === 'true' || raw === '1') {
          setChecklistCollapsed(true);
        } else if (raw === 'false' || raw === '0') {
          setChecklistCollapsed(false);
        }
      })
      .catch(() => {});
    return () => {
      mounted = false;
    };
  }, []);

  const handleToggleShoesChecklist = () => {
    checklistToggledRef.current = true;
    setChecklistCollapsed((prev) => {
      const next = !prev;
      writeShoesChecklistCollapsed(next);
      return next;
    });
  };

  const handleSelectSlot = (nextSlot: UiGarmentSlot) => {
    setSlot(nextSlot);
    if (nextSlot !== 'shoes') {
      setCategory('');
    }
  };

  const [pendingPhoto, setPendingPhoto] = useState<{
    uri: string;
    width?: number;
    height?: number;
    coveragePct: number;
  } | null>(null);
  const [pendingSoftCapture, setPendingSoftCapture] = useState<{
    uri: string;
    width?: number;
    height?: number;
    coveragePct: number;
    suggestedSlot: UiGarmentSlot;
  } | null>(null);
  const [busy, setBusy] = useState(false);
  const [tip, setTip] = useState<string | null>(null);

  const evaluatePhoto = async (
    uri: string,
    width?: number,
    height?: number,
    opts?: { source?: 'camera' | 'gallery'; skipFrameCheck?: boolean },
  ) => {
    setBusy(true);
    setTip(null);
    setPendingSoftCapture(null);
    try {
      const check = await checkGarmentCaptureFrame(uri, slot, width, height, {
        source: opts?.source,
        bypassSoftWarnings: opts?.skipFrameCheck,
      });
      if (!check.ok) {
        setTip(check.tip || 'Lay it flat on a plain surface and fill the outline.');
        return;
      }
      if (check.advisory && check.tip) {
        // Soft warning only — let the user retake OR tap "Use photo anyway"
        setPendingSoftCapture({
          uri,
          width,
          height,
          coveragePct: check.coveragePct,
          suggestedSlot: check.suggestedSlot,
        });
        setTip(check.tip);
        return;
      }
      setSlot(check.suggestedSlot);
      if (check.tip) setTip(check.tip);
      setPendingPhoto({ uri, width, height, coveragePct: check.coveragePct });
    } finally {
      setBusy(false);
    }
  };

  const handleUsePhotoAnyway = () => {
    if (!pendingSoftCapture) return;
    const capture = pendingSoftCapture;
    setPendingSoftCapture(null);
    setTip(null);
    setSlot(capture.suggestedSlot);
    setPendingPhoto({
      uri: capture.uri,
      width: capture.width,
      height: capture.height,
      coveragePct: capture.coveragePct,
    });
  };

  const handleSnap = async () => {
    if (busy) return;
    if (checkUploadGate()) return;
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
    setPendingSoftCapture(null);
    try {
      const photo = await cameraRef.current.takePictureAsync({ quality: 0.85 });
      if (photo?.uri) {
        await evaluatePhoto(photo.uri, photo.width, photo.height, { source: 'camera' });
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
    if (checkUploadGate()) return;
    setBusy(true);
    setTip(null);
    setPendingSoftCapture(null);
    try {
      const result = await ImagePicker.launchImageLibraryAsync({
        mediaTypes: ['images'],
        allowsEditing: false,
        quality: 0.88,
      });
      if (!result.canceled && result.assets[0]?.uri) {
        const asset = result.assets[0];
        // Deliberate gallery selection skips on-device heuristics completely.
        await evaluatePhoto(asset.uri, asset.width, asset.height, {
          source: 'gallery',
          skipFrameCheck: true,
        });
      }
    } catch {
      setTip("Let's try that again — we couldn't open that photo.");
    } finally {
      setBusy(false);
    }
  };

  const handleConfirm = () => {
    if (!pendingPhoto) return;
    if (checkUploadGate()) return;
    const normalizedCategory = slot === 'shoes' ? category.trim().toLowerCase() : '';
    setGarmentDraft({
      localUri: pendingPhoto.uri,
      slot,
      size: sizeText.trim(),
      source,
      ...(normalizedCategory ? { category: normalizedCategory } : {}),
      width: pendingPhoto.width,
      height: pendingPhoto.height,
    });
    setPendingPhoto(null);
    setCategory('');
    onGarmentConfirmed();
  };

  const renderShoesCategoryRow = () => {
    if (slot !== 'shoes') return null;
    return (
      <View style={styles.categoryRow} testID="garment-shoes-category-row">
        <Text style={styles.categoryLabel}>TYPE</Text>
        <ScrollView
          horizontal
          showsHorizontalScrollIndicator={false}
          contentContainerStyle={styles.categoryChipsTrack}
        >
          {SHOE_CATEGORY_OPTIONS.map((opt) => {
            const active = category === opt.value;
            return (
              <TouchableOpacity
                key={opt.value}
                testID={`garment-shoes-category-${opt.value}`}
                style={[styles.categoryChip, active && styles.categoryChipActive]}
                onPress={() => setCategory(active ? '' : opt.value)}
                accessibilityRole="button"
                accessibilityState={{ selected: active }}
              >
                <Text
                  style={[styles.categoryChipText, active && styles.categoryChipTextActive]}
                >
                  {opt.label}
                </Text>
              </TouchableOpacity>
            );
          })}
        </ScrollView>
      </View>
    );
  };

  const renderSizeAndSourceRow = () => (
    <View style={styles.metaControlRow}>
      <View style={styles.sizeWell}>
        <Text style={styles.sizeWellLabel}>SIZE</Text>
        <TextInput
          style={styles.sizeInput}
          placeholder={SLOT_SIZE_PLACEHOLDER[slot]}
          placeholderTextColor={STUDIO.inkMuted}
          value={sizeText}
          onChangeText={setSizeText}
          autoCapitalize="characters"
          returnKeyType="done"
        />
      </View>

      <View style={styles.sourceTrack}>
        {(['flat-lay', 'model'] as GarmentPhotoSource[]).map((src) => {
          const active = source === src;
          return (
            <TouchableOpacity
              key={src}
              testID={`garment-source-${src}`}
              style={[styles.sourceTab, active && styles.sourceTabActive]}
              onPress={() => setSource(src)}
              accessibilityRole="button"
            >
              <Text
                numberOfLines={1}
                style={[styles.sourceTabText, active && styles.sourceTabTextActive]}
              >
                {src === 'flat-lay' ? 'Flat-lay' : 'Worn / model'}
              </Text>
            </TouchableOpacity>
          );
        })}
      </View>
    </View>
  );

  // Post-snap confirm thumbnail view: confirm thumb + slot chips + Size + Flat-lay/Worn + Continue
  if (pendingPhoto) {
    return (
      <View style={[styles.confirmRoot, graduated && styles.confirmRootPostGrad]}>
        <View style={styles.confirmHeader}>
          <TelemetryChip
            label={graduated ? 'Add garment · Confirm' : 'Step 3 of 5 · Confirm garment'}
            tone="step"
            showDot
            uppercase
          />
          <TelemetryChip
            label={`Outline filled ${pendingPhoto.coveragePct}%`}
            tone="success"
            leadingIcon="check"
            mono
          />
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

          <ScrollView
            horizontal
            showsHorizontalScrollIndicator={false}
            style={styles.confirmSlotScroll}
            contentContainerStyle={styles.confirmSlotTrack}
            testID="garment-confirm-slot-scroll"
          >
            {SLOTS.map((s) => {
              const selected = slot === s;
              return (
                <TouchableOpacity
                  key={s}
                  style={[styles.confirmSlotChip, selected && styles.confirmSlotChipActive]}
                  onPress={() => handleSelectSlot(s)}
                  testID={`garment-confirm-slot-${s}`}
                >
                  <Text
                    style={[
                      styles.confirmSlotChipText,
                      selected && styles.confirmSlotChipTextActive,
                    ]}
                  >
                    {SLOT_DISPLAY_LABEL[s]}
                  </Text>
                </TouchableOpacity>
              );
            })}
          </ScrollView>

          {renderShoesCategoryRow()}

          {renderSizeAndSourceRow()}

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
            <Text style={styles.retakeBtnText}>Retake photo</Text>
          </TouchableOpacity>
        </View>
      </View>
    );
  }

  const showLiveCamera = isActive && Platform.OS !== 'web' && Boolean(permission?.granted);
  const hasError = Boolean(tip);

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

      {/* Precision slot-specific garment reticle overlay (Top / Bottom / Outerwear / Shoes) */}
      <ReticleOverlay
        variant={SLOT_RETICLE_VARIANT[slot]}
        isError={hasError}
        style={styles.overlayWrap}
        testID="garment-reticle-overlay"
      />

      {/* Top HUD */}
      <View style={[styles.topHud, graduated && styles.topHudPostGrad]} pointerEvents="box-none">
        <View style={styles.topRow}>
          {graduated && onBackToCloset ? (
            <TouchableOpacity style={styles.backChip} onPress={onBackToCloset}>
              <Text style={styles.backChipText}>‹ Closet</Text>
            </TouchableOpacity>
          ) : (
            <View style={styles.spacer} />
          )}

          <TelemetryChip
            label={graduated ? 'Add garment' : 'Step 3 of 5 · Your garment'}
            tone="step"
            showDot
            uppercase
          />

          <View style={styles.spacer} />
        </View>

        <Text style={styles.instruction}>{SLOT_INSTRUCTION[slot]}</Text>

        {/* Scrollable slot guide segmented pill with Safety Lime active state */}
        <ScrollView
          horizontal
          showsHorizontalScrollIndicator={false}
          style={styles.camSlotScroll}
          contentContainerStyle={styles.camSlotTrack}
          testID="garment-cam-slot-scroll"
        >
          {SLOTS.map((s) => {
            const active = slot === s;
            return (
              <TouchableOpacity
                key={s}
                style={[styles.camSlotChip, active && styles.camSlotChipActive]}
                onPress={() => {
                  handleSelectSlot(s);
                  setPendingSoftCapture(null);
                  setTip(null);
                }}
                testID={`garment-cam-slot-${s}`}
              >
                <Text style={[styles.camSlotText, active && styles.camSlotTextActive]}>
                  {SLOT_DISPLAY_LABEL[s]}
                </Text>
              </TouchableOpacity>
            );
          })}
        </ScrollView>

        {slot === 'shoes' && (
          <View
            testID="garment-shoes-checklist-card"
            style={[
              styles.checklistCard,
              checklistCollapsed && styles.checklistCardCollapsed,
            ]}
          >
            <TouchableOpacity
              testID="garment-shoes-checklist-toggle"
              style={styles.checklistHeader}
              onPress={handleToggleShoesChecklist}
              accessibilityRole="button"
              accessibilityState={{ expanded: !checklistCollapsed }}
              accessibilityLabel={
                checklistCollapsed ? 'Expand shoe capture tips' : 'Collapse shoe capture tips'
              }
              activeOpacity={0.75}
            >
              <Text testID="garment-shoes-checklist-title" style={styles.checklistTitle}>
                {source === 'model' ? 'Worn shoe tips' : 'For best results:'}
              </Text>
              <Image
                testID="garment-shoes-checklist-chevron"
                source={{ uri: checklistCollapsed ? ICON_CHEVRON_DOWN_INK : ICON_CHEVRON_UP_INK }}
                style={styles.checklistChevron}
                contentFit="contain"
              />
            </TouchableOpacity>
            {!checklistCollapsed &&
              (source === 'model' ? (
                <Text testID="garment-shoes-checklist-worn" style={styles.checklistWornText}>
                  {SHOES_WORN_GUIDANCE}
                </Text>
              ) : (
                <View testID="garment-shoes-checklist-body" style={styles.checklistList}>
                  {SHOES_FLATLAY_CHECKLIST.map((item) => (
                    <View key={item} style={styles.checklistRow}>
                      <Text style={styles.checklistBullet}>•</Text>
                      <Text style={styles.checklistItemText}>{item}</Text>
                    </View>
                  ))}
                </View>
              ))}
          </View>
        )}
      </View>

      {/* Bottom Studio Plaster sheet: Size + Flat-lay/Worn toggle + Safety Lime CTA */}
      <View style={styles.bottomHud}>
        {tip ? (
          <View
            testID="garment-capture-tip-banner"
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
                testID="garment-capture-use-anyway"
                style={styles.useAnywayBtn}
                onPress={handleUsePhotoAnyway}
                accessibilityRole="button"
                accessibilityLabel="Use photo anyway"
              >
                <Text style={styles.useAnywayBtnText}>Use photo anyway</Text>
              </TouchableOpacity>
            )}
          </View>
        ) : (
          <>
            {renderShoesCategoryRow()}
            {renderSizeAndSourceRow()}
          </>
        )}

        <TouchableOpacity
          style={[styles.primaryCta, busy && styles.primaryCtaDisabled]}
          onPress={handleSnap}
          disabled={busy}
          accessibilityRole="button"
          accessibilityLabel="Snap garment photo"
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
                {hasError ? 'Try snap again' : 'Snap garment'}
              </Text>
            </>
          )}
        </TouchableOpacity>

        <TouchableOpacity
          style={styles.secondaryLink}
          onPress={handlePickFromLibrary}
          disabled={busy}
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
    paddingTop: 198,
    paddingBottom: 205,
    paddingHorizontal: SPACING.page,
  },
  topHud: {
    position: 'absolute',
    top: 94,
    left: SPACING.page,
    right: SPACING.page,
    alignItems: 'center',
    gap: 9,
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
  spacer: {
    width: 72,
  },
  backChip: {
    minWidth: 72,
    height: 34,
    backgroundColor: STUDIO.cameraGlassBg,
    borderWidth: 1,
    borderColor: STUDIO.borderHairline,
    borderRadius: RADIUS.pill,
    paddingHorizontal: 12,
    alignItems: 'center',
    justifyContent: 'center',
  },
  backChipText: {
    color: STUDIO.ink,
    fontSize: 13,
    fontWeight: '600',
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
  camSlotScroll: {
    maxWidth: '100%',
    flexGrow: 0,
  },
  camSlotTrack: {
    flexDirection: 'row',
    alignItems: 'center',
    backgroundColor: STUDIO.cameraGlassBg,
    borderRadius: RADIUS.pill,
    borderWidth: 1,
    borderColor: STUDIO.borderHairline,
    padding: 4,
    gap: 2,
  },
  camSlotChip: {
    paddingHorizontal: 16,
    paddingVertical: 7,
    borderRadius: RADIUS.pill,
  },
  camSlotChipActive: {
    backgroundColor: STUDIO.accentLime,
  },
  camSlotText: {
    color: STUDIO.inkSecondary,
    fontSize: 13.5,
    fontWeight: '600',
  },
  camSlotTextActive: {
    color: STUDIO.accentContrastOnLime,
    fontWeight: '700',
  },
  checklistCard: {
    width: '100%',
    backgroundColor: STUDIO.cameraGlassBg,
    borderWidth: 1,
    borderColor: STUDIO.borderHairline,
    borderRadius: RADIUS.md,
    paddingVertical: 10,
    paddingHorizontal: 12,
    gap: 5,
  },
  checklistCardCollapsed: {
    paddingVertical: 7,
    gap: 0,
  },
  checklistHeader: {
    width: '100%',
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
    minHeight: 22,
    gap: 8,
  },
  checklistChevron: {
    width: 16,
    height: 16,
  },
  checklistTitle: {
    color: STUDIO.ink,
    fontSize: 12.5,
    fontWeight: '700',
    letterSpacing: -0.1,
  },
  checklistList: {
    gap: 3,
  },
  checklistRow: {
    flexDirection: 'row',
    alignItems: 'flex-start',
    gap: 6,
  },
  checklistBullet: {
    color: STUDIO.inkSecondary,
    fontSize: 11.5,
    lineHeight: 15.5,
    fontWeight: '700',
  },
  checklistItemText: {
    flex: 1,
    color: STUDIO.inkSecondary,
    fontSize: 11.5,
    lineHeight: 15.5,
    fontWeight: '500',
  },
  checklistWornText: {
    color: STUDIO.ink,
    fontSize: 12.5,
    lineHeight: 18,
    fontWeight: '600',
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
  metaControlRow: {
    width: '100%',
    flexDirection: 'row',
    alignItems: 'center',
    gap: 8,
  },
  categoryRow: {
    width: '100%',
    flexDirection: 'row',
    alignItems: 'center',
    gap: 8,
  },
  categoryLabel: {
    ...MONO_TEXT,
    fontSize: 10.5,
    fontWeight: '600',
    letterSpacing: 0.6,
    color: STUDIO.inkMuted,
  },
  categoryChipsTrack: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 6,
  },
  categoryChip: {
    paddingHorizontal: 11,
    paddingVertical: 6,
    borderRadius: RADIUS.pill,
    backgroundColor: STUDIO.surface,
    borderWidth: 1,
    borderColor: STUDIO.borderHairline,
  },
  categoryChipActive: {
    backgroundColor: STUDIO.ink,
    borderColor: STUDIO.ink,
  },
  categoryChipText: {
    fontSize: 12,
    fontWeight: '600',
    color: STUDIO.inkSecondary,
  },
  categoryChipTextActive: {
    color: STUDIO.surface,
    fontWeight: '700',
  },
  sizeWell: {
    flex: 0.92,
    height: 44,
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
    backgroundColor: STUDIO.surface,
    borderRadius: RADIUS.sm,
    borderWidth: 1,
    borderColor: STUDIO.borderHairline,
    paddingHorizontal: 12,
    gap: 6,
  },
  sizeWellLabel: {
    ...MONO_TEXT,
    fontSize: 10.5,
    fontWeight: '600',
    letterSpacing: 0.6,
    color: STUDIO.inkMuted,
  },
  sizeInput: {
    ...MONO_TEXT,
    flex: 1,
    height: '100%',
    fontSize: 14,
    fontWeight: '700',
    color: STUDIO.ink,
    textAlign: 'right',
    padding: 0,
  },
  sourceTrack: {
    flex: 1.38,
    height: 44,
    flexDirection: 'row',
    alignItems: 'center',
    backgroundColor: STUDIO.surfaceSubtle,
    borderRadius: RADIUS.sm,
    borderWidth: 1,
    borderColor: STUDIO.borderHairline,
    padding: 3,
    gap: 3,
  },
  sourceTab: {
    flex: 1,
    height: '100%',
    borderRadius: RADIUS.xs,
    alignItems: 'center',
    justifyContent: 'center',
    paddingHorizontal: 6,
  },
  sourceTabActive: {
    backgroundColor: STUDIO.surface,
    shadowColor: STUDIO.shadowColor,
    shadowOffset: { width: 0, height: 1 },
    shadowOpacity: 0.06,
    shadowRadius: 3,
    elevation: 1,
  },
  sourceTabText: {
    fontSize: 12.5,
    fontWeight: '600',
    color: STUDIO.inkSecondary,
  },
  sourceTabTextActive: {
    color: STUDIO.ink,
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
  // Post-snap confirm view on #EEF0F3 Studio Plaster
  confirmRoot: {
    flex: 1,
    backgroundColor: STUDIO.bg,
    paddingTop: 94,
    paddingBottom: SPACING.xl,
    paddingHorizontal: SPACING.page,
    justifyContent: 'space-between',
  },
  confirmRootPostGrad: {
    paddingTop: 58,
  },
  confirmHeader: {
    alignItems: 'center',
    gap: 8,
  },
  thumbFrame: {
    flex: 1,
    marginVertical: SPACING.md,
    backgroundColor: STUDIO.surface,
    borderRadius: RADIUS.xl,
    borderWidth: 1,
    borderColor: STUDIO.borderHairline,
    padding: SPACING.md,
    alignItems: 'center',
    justifyContent: 'center',
    shadowColor: STUDIO.shadowColor,
    shadowOffset: { width: 0, height: 4 },
    shadowOpacity: 0.04,
    shadowRadius: 12,
    elevation: 1,
  },
  thumbImg: {
    width: '100%',
    height: '100%',
  },
  confirmControls: {
    gap: 11,
    alignItems: 'center',
  },
  confirmTip: {
    fontSize: 13,
    color: STUDIO.warn,
    textAlign: 'center',
    fontWeight: '500',
  },
  confirmSlotScroll: {
    maxWidth: '100%',
    flexGrow: 0,
  },
  confirmSlotTrack: {
    flexDirection: 'row',
    alignItems: 'center',
    backgroundColor: STUDIO.surface,
    borderRadius: RADIUS.pill,
    borderWidth: 1,
    borderColor: STUDIO.borderHairline,
    padding: 4,
    gap: 2,
  },
  confirmSlotChip: {
    paddingHorizontal: 18,
    paddingVertical: 7,
    borderRadius: RADIUS.pill,
  },
  confirmSlotChipActive: {
    backgroundColor: STUDIO.ink,
  },
  confirmSlotChipText: {
    fontSize: 13.5,
    fontWeight: '600',
    color: STUDIO.inkSecondary,
  },
  confirmSlotChipTextActive: {
    color: STUDIO.surface,
    fontWeight: '700',
  },
  confirmCta: {
    width: '100%',
    height: 54,
    borderRadius: RADIUS.md,
    backgroundColor: STUDIO.ctaBg,
    borderWidth: 1,
    borderColor: STUDIO.ctaBorder,
    alignItems: 'center',
    justifyContent: 'center',
  },
  confirmCtaText: {
    color: STUDIO.ctaText,
    fontSize: 16,
    fontWeight: '700',
    letterSpacing: -0.2,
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
