import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  ActivityIndicator,
  NativeScrollEvent,
  NativeSyntheticEvent,
  ScrollView,
  StyleSheet,
  Text,
  TouchableOpacity,
  useWindowDimensions,
  View,
} from 'react-native';
import { Image } from 'expo-image';
import { runOutfitRenderStage } from '../services/stagedPipeline';
import { useWardrobe } from '../state/wardrobeStore';
import { RADIUS, SPACING, STUDIO } from '../theme';
import {
  SLOT_Z_INDEX,
  type AvatarProfile,
  type DigitizedGarment,
  type UiGarmentSlot,
} from '../types';

export const MIRROR_DEBOUNCE_MS = 600;
export const MIRROR_SPINNER_DELAY_MS = 800;

export interface SlotPreviewBBox {
  topPct: number;
  heightPct: number;
  leftPct: number;
  widthPct: number;
}

/**
 * Static v1 slot bounding boxes (percent of stageFrame) for instant client-side
 * cutout preview while the pass-level GPU render refines.
 *   - bottom (pants):  y 52–88%, x 20–80%
 *   - inner_top (shirt): y 22–52%, x 20–80%
 *   - outerwear:       y 18–60%, x 20–80%
 */
export const DEFAULT_SLOT_PREVIEW_BBOX: Record<UiGarmentSlot, SlotPreviewBBox> = {
  bottom: { topPct: 52, heightPct: 36, leftPct: 20, widthPct: 60 },
  inner_top: { topPct: 22, heightPct: 30, leftPct: 20, widthPct: 60 },
  outerwear: { topPct: 18, heightPct: 42, leftPct: 20, widthPct: 60 },
};

type MirrorItem =
  | { kind: 'none' }
  | { kind: 'garment'; garment: DigitizedGarment };

interface MirrorStageProps {
  onBackToCloset?: () => void;
}

const MIRROR_SLOTS: { slot: UiGarmentSlot; label: string }[] = [
  { slot: 'outerwear', label: 'Outerwear' },
  { slot: 'inner_top', label: 'Shirts' },
  { slot: 'bottom', label: 'Pants' },
];

function sortGarmentsByZ(list: DigitizedGarment[]): DigitizedGarment[] {
  return [...list].sort((a, b) => {
    const zDiff = (SLOT_Z_INDEX[a.slot] ?? 20) - (SLOT_Z_INDEX[b.slot] ?? 20);
    return zDiff !== 0 ? zDiff : a.garmentId.localeCompare(b.garmentId);
  });
}

function buildComboKey(
  avatar: AvatarProfile | null,
  sortedGarments: DigitizedGarment[],
): string | null {
  if (!avatar || sortedGarments.length === 0) return null;
  return `${avatar.avatarId}|${sortedGarments.map((g) => g.garmentId).join(',')}`;
}

function buildExpectedOutfitId(
  avatar: AvatarProfile | null,
  sortedGarments: DigitizedGarment[],
): string | null {
  if (!avatar || sortedGarments.length === 0) return null;
  return `out_${avatar.subjectId}_${sortedGarments.map((g) => g.garmentId).join('_')}`.slice(0, 64);
}

function formatElapsed(sec: number): string {
  if (sec < 60) return `${sec}s`;
  const mins = Math.floor(sec / 60);
  const rem = sec % 60;
  return `${mins}:${rem < 10 ? `0${rem}` : rem}`;
}

interface LayerSwiperRowProps {
  slot: UiGarmentSlot;
  label: string;
  garments: DigitizedGarment[];
  selectedGarmentId: string | null;
  pageWidth: number;
  onSelectItem: (item: MirrorItem) => void;
  onSettlingChange: (slot: UiGarmentSlot, settling: boolean) => void;
}

function LayerSwiperRow({
  slot,
  label,
  garments,
  selectedGarmentId,
  pageWidth,
  onSelectItem,
  onSettlingChange,
}: LayerSwiperRowProps) {
  const scrollRef = useRef<ScrollView | null>(null);
  const dragFallbackTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const hasMountedRef = useRef(false);

  const items: MirrorItem[] = useMemo(
    () => [
      { kind: 'none' as const },
      ...garments.map((garment) => ({ kind: 'garment' as const, garment })),
    ],
    [garments],
  );

  const selectedIndex = useMemo(() => {
    if (!selectedGarmentId) return 0;
    const idx = items.findIndex(
      (it) => it.kind === 'garment' && it.garment.garmentId === selectedGarmentId,
    );
    return idx >= 0 ? idx : 0;
  }, [items, selectedGarmentId]);

  const cardWidth = Math.round(pageWidth * 0.56);

  // Snap-center the active item on initial mount and whenever selection changes
  useEffect(() => {
    const animated = hasMountedRef.current;
    hasMountedRef.current = true;
    scrollRef.current?.scrollTo({ x: selectedIndex * pageWidth, animated });
  }, [selectedIndex, pageWidth]);

  useEffect(() => {
    return () => {
      if (dragFallbackTimerRef.current) {
        clearTimeout(dragFallbackTimerRef.current);
      }
      onSettlingChange(slot, false);
    };
  }, [slot, onSettlingChange]);

  const commitIndex = useCallback(
    (rawIdx: number) => {
      const clamped = Math.max(0, Math.min(items.length - 1, rawIdx));
      const item = items[clamped];
      if (item) {
        onSelectItem(item);
      }
    },
    [items, onSelectItem],
  );

  const handleScrollBeginDrag = useCallback(() => {
    if (dragFallbackTimerRef.current) {
      clearTimeout(dragFallbackTimerRef.current);
      dragFallbackTimerRef.current = null;
    }
    onSettlingChange(slot, true);
  }, [slot, onSettlingChange]);

  const handleMomentumScrollBegin = useCallback(() => {
    if (dragFallbackTimerRef.current) {
      clearTimeout(dragFallbackTimerRef.current);
      dragFallbackTimerRef.current = null;
    }
    onSettlingChange(slot, true);
  }, [slot, onSettlingChange]);

  const handleScrollEndDrag = useCallback(
    (e: NativeSyntheticEvent<NativeScrollEvent>) => {
      const offsetX = e.nativeEvent.contentOffset.x;
      // If the user dragged and held still before lifting, momentumScrollEnd may not fire.
      if (dragFallbackTimerRef.current) {
        clearTimeout(dragFallbackTimerRef.current);
      }
      dragFallbackTimerRef.current = setTimeout(() => {
        dragFallbackTimerRef.current = null;
        const idx = Math.round(offsetX / Math.max(pageWidth, 1));
        commitIndex(idx);
        onSettlingChange(slot, false);
      }, 120);
    },
    [pageWidth, commitIndex, onSettlingChange, slot],
  );

  const handleMomentumScrollEnd = useCallback(
    (e: NativeSyntheticEvent<NativeScrollEvent>) => {
      if (dragFallbackTimerRef.current) {
        clearTimeout(dragFallbackTimerRef.current);
        dragFallbackTimerRef.current = null;
      }
      const rawIdx = Math.round(e.nativeEvent.contentOffset.x / Math.max(pageWidth, 1));
      commitIndex(rawIdx);
      onSettlingChange(slot, false);
    },
    [pageWidth, commitIndex, onSettlingChange, slot],
  );

  const jumpToIndex = useCallback(
    (idx: number) => {
      const clamped = Math.max(0, Math.min(items.length - 1, idx));
      scrollRef.current?.scrollTo({ x: clamped * pageWidth, animated: true });
      commitIndex(clamped);
    },
    [items.length, pageWidth, commitIndex],
  );

  const leftItem = selectedIndex > 0 ? items[selectedIndex - 1] : null;
  const rightItem = selectedIndex < items.length - 1 ? items[selectedIndex + 1] : null;
  const leftPeekGarment = leftItem && leftItem.kind === 'garment' ? leftItem.garment : null;
  const rightPeekGarment = rightItem && rightItem.kind === 'garment' ? rightItem.garment : null;

  return (
    <View style={styles.layerSection} testID={`mirror-row-${slot}`}>
      <View style={styles.layerHeader}>
        <Text style={styles.layerLabel}>{label}</Text>
        <Text style={styles.layerCount}>
          {garments.length === 0 ? 'None uploaded' : `${garments.length}`}
        </Text>
      </View>

      <View style={styles.swiperContainer}>
        <ScrollView
          ref={scrollRef}
          testID={`mirror-swiper-${slot}`}
          horizontal
          pagingEnabled
          showsHorizontalScrollIndicator={false}
          decelerationRate="fast"
          scrollEventThrottle={16}
          onScrollBeginDrag={handleScrollBeginDrag}
          onScrollEndDrag={handleScrollEndDrag}
          onMomentumScrollBegin={handleMomentumScrollBegin}
          onMomentumScrollEnd={handleMomentumScrollEnd}
        >
          {items.map((item, idx) => {
            const isSelected = idx === selectedIndex;
            if (item.kind === 'none') {
              return (
                <View key={`${slot}_none`} style={[styles.pageCell, { width: pageWidth }]}>
                  <TouchableOpacity
                    testID={`mirror-card-${slot}-none`}
                    style={[
                      styles.noneCard,
                      { width: cardWidth },
                      isSelected && styles.noneCardSelected,
                    ]}
                    onPress={() => jumpToIndex(idx)}
                    activeOpacity={0.85}
                    accessibilityRole="button"
                    accessibilityLabel={`Clear ${label}`}
                  >
                    <Text style={[styles.noneCardTitle, isSelected && styles.noneCardTitleSelected]}>
                      None
                    </Text>
                    <Text style={styles.noneCardSub}>Base layer</Text>
                  </TouchableOpacity>
                </View>
              );
            }

            const { garment } = item;
            return (
              <View key={garment.garmentId} style={[styles.pageCell, { width: pageWidth }]}>
                <TouchableOpacity
                  testID={`mirror-card-${slot}-${garment.garmentId}`}
                  style={[
                    styles.garmentCard,
                    { width: cardWidth },
                    isSelected && styles.garmentCardSelected,
                  ]}
                  onPress={() => jumpToIndex(idx)}
                  activeOpacity={0.85}
                  accessibilityRole="button"
                  accessibilityLabel={garment.name}
                >
                  <View style={styles.garmentThumbWrap}>
                    <Image
                      source={{ uri: garment.cutoutUri }}
                      style={styles.cardImage}
                      contentFit="contain"
                    />
                  </View>
                  <View style={styles.garmentMeta}>
                    <Text style={styles.garmentName} numberOfLines={1}>
                      {garment.name}
                    </Text>
                    <Text style={styles.garmentSize}>{garment.size}</Text>
                  </View>
                </TouchableOpacity>
              </View>
            );
          })}
        </ScrollView>

        {/* Left edge peek pill: shown only when index - 1 exists and is a garment (not None) */}
        {leftPeekGarment && (
          <TouchableOpacity
            testID={`mirror-peek-left-${slot}`}
            style={[styles.peekPill, styles.peekLeft]}
            onPress={() => jumpToIndex(selectedIndex - 1)}
            activeOpacity={0.85}
            accessibilityRole="button"
            accessibilityLabel={`Previous ${label}`}
          >
            <Image
              testID={`mirror-peek-left-img-${slot}`}
              source={{ uri: leftPeekGarment.cutoutUri }}
              style={styles.peekImage}
              contentFit="contain"
            />
            <View style={styles.peekChevronBadge}>
              <Text style={styles.peekChevronText}>‹</Text>
            </View>
          </TouchableOpacity>
        )}

        {/* Right edge peek pill: shown when index + 1 exists */}
        {rightPeekGarment && (
          <TouchableOpacity
            testID={`mirror-peek-right-${slot}`}
            style={[styles.peekPill, styles.peekRight]}
            onPress={() => jumpToIndex(selectedIndex + 1)}
            activeOpacity={0.85}
            accessibilityRole="button"
            accessibilityLabel={`Next ${label}`}
          >
            <Image
              testID={`mirror-peek-right-img-${slot}`}
              source={{ uri: rightPeekGarment.cutoutUri }}
              style={styles.peekImage}
              contentFit="contain"
            />
            <View style={styles.peekChevronBadge}>
              <Text style={styles.peekChevronText}>›</Text>
            </View>
          </TouchableOpacity>
        )}
      </View>
    </View>
  );
}

/**
 * Mirror View (Post-onboarding):
 * - Default center stage: user's base digital twin (`avatar.avatarUri`) when no layers selected.
 * - Three independent horizontal layer swipers (Outerwear, Shirts, Pants) with None-clear
 *   option at left end and 44x56 edge peek previews of adjacent garments.
 * - Auto-renders debounced (>=600ms after pager settle) ONLY when combo actually changes;
 *   exploits render cache for instant image swap without spinner flash (<800ms).
 */
export function MirrorStage({ onBackToCloset }: MirrorStageProps) {
  const { width } = useWindowDimensions();
  const pageWidth = Math.max(width, 1);

  const {
    avatar,
    garments,
    activeLayerIds,
    activeRenderUri,
    activeOutfitId,
    toggleActiveLayer,
    setActiveRender,
    openComposeReveal,
    returnToCloset,
  } = useWardrobe();

  const [showSpinner, setShowSpinner] = useState(false);
  const [elapsedSec, setElapsedSec] = useState(0);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [lastVisibleUri, setLastVisibleUri] = useState<string | null>(null);
  const [settlingCount, setSettlingCount] = useState(0);
  const [cacheVersion, setCacheVersion] = useState(0);

  const settlingSlotsRef = useRef<Set<UiGarmentSlot>>(new Set());
  const comboCacheRef = useRef<Map<string, { outfitId: string; renderUri: string }>>(new Map());
  const renderedGarmentIdsRef = useRef<string[]>([]);
  const lastTriggeredComboRef = useRef<string | null>(null);
  const abortRef = useRef<AbortController | null>(null);

  const activeRenderRef = useRef({ activeRenderUri, activeOutfitId });
  activeRenderRef.current = { activeRenderUri, activeOutfitId };

  const selectedGarments = useMemo(() => {
    const picked = garments.filter((g) => activeLayerIds.includes(g.garmentId));
    return sortGarmentsByZ(picked);
  }, [garments, activeLayerIds]);

  const selectedGarmentsRef = useRef(selectedGarments);
  selectedGarmentsRef.current = selectedGarments;

  const comboKey = useMemo(
    () => buildComboKey(avatar, selectedGarments),
    [avatar, selectedGarments],
  );
  const expectedOutfitId = useMemo(
    () => buildExpectedOutfitId(avatar, selectedGarments),
    [avatar, selectedGarments],
  );

  const isPagerSettled = settlingCount === 0;

  const handleSettlingChange = useCallback((slot: UiGarmentSlot, settling: boolean) => {
    const set = settlingSlotsRef.current;
    const had = set.has(slot);
    if (settling && !had) {
      set.add(slot);
      setSettlingCount(set.size);
    } else if (!settling && had) {
      set.delete(slot);
      setSettlingCount(set.size);
    }
  }, []);

  // Group garments by slot
  const garmentsBySlot = useMemo(() => {
    const grouped: Record<UiGarmentSlot, DigitizedGarment[]> = {
      outerwear: [],
      inner_top: [],
      bottom: [],
    };
    for (const g of garments) {
      if (grouped[g.slot]) {
        grouped[g.slot].push(g);
      }
    }
    return grouped;
  }, [garments]);

  // Selection rule on swipe settle (or tap):
  // - Garment item -> ensure selected via toggleActiveLayer (replaces same-slot selection).
  // - None item -> if slot currently has a selected garment, toggle it off.
  const handleSelectForSlot = useCallback(
    (slot: UiGarmentSlot, item: MirrorItem) => {
      const slotGarments = garmentsBySlot[slot];
      const currentSlotGarment =
        slotGarments.find((g) => activeLayerIds.includes(g.garmentId)) ?? null;

      if (item.kind === 'none') {
        if (currentSlotGarment) {
          toggleActiveLayer(currentSlotGarment.garmentId);
        }
        return;
      }

      if (!activeLayerIds.includes(item.garment.garmentId)) {
        toggleActiveLayer(item.garment.garmentId);
      }
    },
    [garmentsBySlot, activeLayerIds, toggleActiveLayer],
  );

  // Debounced auto-render effect gated on real combo change + settled pager (>=600ms)
  useEffect(() => {
    // Base state: no garments selected -> show base twin, abort any pending render
    if (!comboKey || !avatar) {
      abortRef.current?.abort();
      abortRef.current = null;
      lastTriggeredComboRef.current = null;
      renderedGarmentIdsRef.current = [];
      setShowSpinner(false);
      setElapsedSec(0);
      setErrorMsg(null);
      setLastVisibleUri(null);
      return;
    }

    if (!isPagerSettled) {
      return;
    }

    // 1. Instant local session cache hit (cycling back to previously rendered combo)
    const cached = comboCacheRef.current.get(comboKey);
    if (cached) {
      abortRef.current?.abort();
      abortRef.current = null;
      lastTriggeredComboRef.current = comboKey;
      renderedGarmentIdsRef.current = selectedGarmentsRef.current.map((g) => g.garmentId);
      setShowSpinner(false);
      setErrorMsg(null);
      setLastVisibleUri(cached.renderUri);
      if (
        activeRenderRef.current.activeRenderUri !== cached.renderUri ||
        activeRenderRef.current.activeOutfitId !== cached.outfitId
      ) {
        setActiveRender(cached.outfitId, cached.renderUri);
      }
      return;
    }

    // 2. Store already holds the render for THIS exact combo
    const storeUri = activeRenderRef.current.activeRenderUri;
    const storeOutfitId = activeRenderRef.current.activeOutfitId;
    if (storeUri && storeOutfitId && expectedOutfitId && storeOutfitId === expectedOutfitId) {
      comboCacheRef.current.set(comboKey, { outfitId: storeOutfitId, renderUri: storeUri });
      renderedGarmentIdsRef.current = selectedGarmentsRef.current.map((g) => g.garmentId);
      lastTriggeredComboRef.current = comboKey;
      setShowSpinner(false);
      setErrorMsg(null);
      setLastVisibleUri(storeUri);
      setCacheVersion((v) => v + 1);
      return;
    }

    // 3. Already triggered for this exact combo -> do NOT re-render
    if (lastTriggeredComboRef.current === comboKey) {
      return;
    }

    let active = true;
    let finished = false;
    let spinnerTimer: ReturnType<typeof setTimeout> | null = null;
    let clockTimer: ReturnType<typeof setInterval> | null = null;
    let ctrl: AbortController | null = null;

    const debounceTimer = setTimeout(() => {
      if (!active) return;
      const currentLayers = selectedGarmentsRef.current;
      if (currentLayers.length === 0) return;

      lastTriggeredComboRef.current = comboKey;
      setErrorMsg(null);
      setElapsedSec(0);
      setShowSpinner(false);

      ctrl = new AbortController();
      abortRef.current = ctrl;

      // Only show spinner if render takes >800ms (fast cache hits swap cleanly with no flash)
      spinnerTimer = setTimeout(() => {
        if (active && !ctrl?.signal.aborted) {
          setShowSpinner(true);
        }
      }, MIRROR_SPINNER_DELAY_MS);

      clockTimer = setInterval(() => {
        if (active && !ctrl?.signal.aborted) {
          setElapsedSec((s) => s + 1);
        }
      }, 1000);

      runOutfitRenderStage(avatar, currentLayers, {
        signal: ctrl.signal,
        onProgress: (_stage, sec) => {
          if (active && !ctrl?.signal.aborted) {
            setElapsedSec(sec);
          }
        },
      })
        .then((res) => {
          finished = true;
          if (!active || ctrl?.signal.aborted) return;
          if (spinnerTimer) clearTimeout(spinnerTimer);
          if (clockTimer) clearInterval(clockTimer);
          setShowSpinner(false);
          setErrorMsg(null);
          comboCacheRef.current.set(comboKey, {
            outfitId: res.outfitId,
            renderUri: res.renderUri,
          });
          renderedGarmentIdsRef.current = currentLayers.map((g) => g.garmentId);
          setLastVisibleUri(res.renderUri);
          setCacheVersion((v) => v + 1);
          setActiveRender(res.outfitId, res.renderUri);
        })
        .catch((err: unknown) => {
          finished = true;
          if (
            !active ||
            ctrl?.signal.aborted ||
            (err instanceof Error && err.message === 'CANCELLED')
          ) {
            return;
          }
          if (spinnerTimer) clearTimeout(spinnerTimer);
          if (clockTimer) clearInterval(clockTimer);
          setShowSpinner(false);
          setErrorMsg('That combo needs a fresh render — tap Try on');
        });
    }, MIRROR_DEBOUNCE_MS);

    return () => {
      active = false;
      clearTimeout(debounceTimer);
      if (spinnerTimer) clearTimeout(spinnerTimer);
      if (clockTimer) clearInterval(clockTimer);
      if (ctrl && !finished) {
        ctrl.abort();
        if (lastTriggeredComboRef.current === comboKey) {
          lastTriggeredComboRef.current = null;
        }
      }
    };
  }, [avatar, comboKey, expectedOutfitId, isPagerSettled, setActiveRender]);

  // Compute displayed image: never blank the avatar
  const currentComboUri = useMemo(() => {
    void cacheVersion;
    if (!comboKey) return null;
    const cached = comboCacheRef.current.get(comboKey);
    if (cached) return cached.renderUri;
    if (activeRenderUri && activeOutfitId && expectedOutfitId && activeOutfitId === expectedOutfitId) {
      return activeRenderUri;
    }
    return null;
  }, [comboKey, activeRenderUri, activeOutfitId, expectedOutfitId, cacheVersion]);

  const displayedUri = useMemo(() => {
    if (selectedGarments.length === 0) {
      return avatar?.avatarUri ?? null;
    }
    return currentComboUri ?? lastVisibleUri ?? activeRenderUri ?? avatar?.avatarUri ?? null;
  }, [selectedGarments.length, currentComboUri, lastVisibleUri, activeRenderUri, avatar?.avatarUri]);

  // Instant-preview tier: when user selects an uncached combo, overlay cutout(s) of
  // newly-selected/swapped garment(s) at static slot bboxes over the last rendered image
  // (or base twin) while the pass-level GPU render refines.
  const previewOverlayGarments = useMemo(() => {
    if (selectedGarments.length === 0 || currentComboUri !== null || errorMsg) {
      return [];
    }
    const bakedIds = new Set(renderedGarmentIdsRef.current);
    return selectedGarments.filter(
      (g) => Boolean(g.cutoutUri) && !bakedIds.has(g.garmentId),
    );
  }, [selectedGarments, currentComboUri, errorMsg]);

  const isPreviewActive = previewOverlayGarments.length > 0 && Boolean(displayedUri);

  const handleBack = onBackToCloset ?? returnToCloset;

  return (
    <View style={styles.root}>
      {/* a. Header row */}
      <View style={styles.header}>
        <TouchableOpacity
          testID="mirror-back-closet"
          style={styles.headerGhost}
          onPress={handleBack}
          accessibilityRole="button"
          accessibilityLabel="Back to Closet"
        >
          <Text style={styles.headerGhostText}>‹ Closet</Text>
        </TouchableOpacity>
        <Text style={styles.headerTitle}>Mirror</Text>
        <View style={styles.headerSpacer} />
      </View>

      {/* b. Center stage: base twin default or active combo composite */}
      <View style={styles.stageWrap}>
        <View style={styles.stageFrame}>
          {displayedUri ? (
            <Image
              testID="mirror-stage-image"
              source={{ uri: displayedUri }}
              style={[styles.stageImage, showSpinner && styles.stageImageDimmed]}
              contentFit="contain"
              transition={150}
            />
          ) : (
            <View style={styles.stageEmpty}>
              <Text style={styles.stageEmptyText}>No avatar yet</Text>
            </View>
          )}

          {isPreviewActive && (
            <View
              testID="mirror-preview-overlay"
              style={StyleSheet.absoluteFill}
              pointerEvents="none"
            >
              {previewOverlayGarments.map((g) => {
                const bbox = DEFAULT_SLOT_PREVIEW_BBOX[g.slot];
                return (
                  <Image
                    key={g.garmentId}
                    testID={`mirror-preview-cutout-${g.slot}`}
                    source={{ uri: g.cutoutUri }}
                    style={[
                      styles.previewCutout,
                      {
                        top: `${bbox.topPct}%`,
                        left: `${bbox.leftPct}%`,
                        width: `${bbox.widthPct}%`,
                        height: `${bbox.heightPct}%`,
                      },
                    ]}
                    contentFit="contain"
                  />
                );
              })}
            </View>
          )}

          {isPreviewActive && (
            <View
              testID="mirror-preview-pill"
              style={styles.previewPill}
              pointerEvents="none"
            >
              <Text style={styles.previewPillText}>preview refining…</Text>
            </View>
          )}

          {showSpinner && (
            <View
              testID="mirror-render-spinner"
              style={styles.spinnerPill}
              pointerEvents="none"
            >
              <ActivityIndicator size="small" color={STUDIO.chipText} />
              <Text style={styles.spinnerText}>
                Styling · {formatElapsed(elapsedSec)}
              </Text>
            </View>
          )}

          {errorMsg && !showSpinner && (
            <View testID="mirror-render-error" style={styles.errorBanner}>
              <Text style={styles.errorBannerText}>{errorMsg}</Text>
            </View>
          )}
        </View>
      </View>

      {/* c. Layer swipers (top-down: Outerwear, Shirts, Pants) */}
      <View style={styles.layersBlock}>
        {MIRROR_SLOTS.map(({ slot, label }) => {
          const slotGarments = garmentsBySlot[slot];
          const selectedGarment =
            slotGarments.find((g) => activeLayerIds.includes(g.garmentId)) ?? null;

          return (
            <LayerSwiperRow
              key={slot}
              slot={slot}
              label={label}
              garments={slotGarments}
              selectedGarmentId={selectedGarment?.garmentId ?? null}
              pageWidth={pageWidth}
              onSelectItem={(item) => handleSelectForSlot(slot, item)}
              onSettlingChange={handleSettlingChange}
            />
          );
        })}
      </View>

      {/* e. Footer CTA */}
      <View style={styles.footerDock}>
        <TouchableOpacity
          testID="mirror-try-on-cta"
          style={[
            styles.composeCta,
            activeLayerIds.length === 0 && styles.composeCtaDisabled,
          ]}
          disabled={activeLayerIds.length === 0}
          onPress={() => openComposeReveal(activeLayerIds, null)}
          accessibilityRole="button"
        >
          <Text style={styles.composeCtaText}>
            {activeLayerIds.length > 0
              ? `Try on (${activeLayerIds.length})`
              : 'Swipe layers to try on'}
          </Text>
        </TouchableOpacity>
      </View>
    </View>
  );
}

const styles = StyleSheet.create({
  root: {
    flex: 1,
    backgroundColor: STUDIO.bg,
    paddingTop: 54,
  },
  header: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
    paddingHorizontal: SPACING.lg,
    paddingBottom: SPACING.sm,
  },
  headerGhost: {
    minWidth: 82,
    paddingHorizontal: 12,
    paddingVertical: 8,
    borderRadius: RADIUS.pill,
    borderWidth: 1,
    borderColor: STUDIO.border,
    backgroundColor: STUDIO.surface,
    alignItems: 'center',
  },
  headerGhostText: {
    fontSize: 13,
    fontWeight: '600',
    color: STUDIO.inkSecondary,
  },
  headerTitle: {
    fontSize: 20,
    fontWeight: '700',
    color: STUDIO.ink,
  },
  headerSpacer: {
    minWidth: 82,
  },
  stageWrap: {
    flex: 1,
    alignItems: 'center',
    justifyContent: 'center',
    paddingHorizontal: SPACING.lg,
    paddingVertical: SPACING.xs,
    minHeight: 180,
  },
  stageFrame: {
    height: '100%',
    aspectRatio: 3 / 4,
    maxWidth: '100%',
    backgroundColor: STUDIO.bg,
    borderRadius: RADIUS.md,
    overflow: 'hidden',
    alignItems: 'center',
    justifyContent: 'center',
  },
  stageImage: {
    width: '100%',
    height: '100%',
  },
  stageImageDimmed: {
    opacity: 0.72,
  },
  previewCutout: {
    position: 'absolute',
    opacity: 0.92,
  },
  previewPill: {
    position: 'absolute',
    top: 10,
    right: 10,
    backgroundColor: 'rgba(18, 18, 22, 0.72)',
    borderRadius: RADIUS.pill,
    paddingHorizontal: 10,
    paddingVertical: 4,
  },
  previewPillText: {
    color: STUDIO.chipText,
    fontSize: 11,
    fontWeight: '600',
    letterSpacing: 0.2,
  },
  stageEmpty: {
    flex: 1,
    alignItems: 'center',
    justifyContent: 'center',
  },
  stageEmptyText: {
    fontSize: 14,
    color: STUDIO.inkMuted,
  },
  spinnerPill: {
    position: 'absolute',
    bottom: 12,
    flexDirection: 'row',
    alignItems: 'center',
    gap: 8,
    backgroundColor: STUDIO.chipBg,
    borderRadius: RADIUS.pill,
    paddingHorizontal: 14,
    paddingVertical: 7,
  },
  spinnerText: {
    color: STUDIO.chipText,
    fontSize: 12,
    fontWeight: '600',
  },
  errorBanner: {
    position: 'absolute',
    bottom: 10,
    left: 10,
    right: 10,
    backgroundColor: STUDIO.dangerBg,
    borderWidth: 1,
    borderColor: STUDIO.dangerBorder,
    borderRadius: RADIUS.sm,
    paddingHorizontal: 10,
    paddingVertical: 6,
  },
  errorBannerText: {
    color: STUDIO.danger,
    fontSize: 12,
    fontWeight: '600',
    textAlign: 'center',
  },
  layersBlock: {
    gap: 6,
    paddingTop: SPACING.xs,
  },
  layerSection: {
    gap: 4,
  },
  layerHeader: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
    paddingHorizontal: SPACING.lg,
  },
  layerLabel: {
    fontSize: 12,
    fontWeight: '700',
    color: STUDIO.inkSecondary,
    textTransform: 'uppercase',
    letterSpacing: 0.6,
  },
  layerCount: {
    fontSize: 11,
    fontWeight: '600',
    color: STUDIO.inkMuted,
  },
  swiperContainer: {
    position: 'relative',
    justifyContent: 'center',
  },
  pageCell: {
    alignItems: 'center',
    justifyContent: 'center',
    paddingVertical: 2,
  },
  garmentCard: {
    height: 74,
    flexDirection: 'row',
    alignItems: 'center',
    backgroundColor: STUDIO.surface,
    borderRadius: RADIUS.md,
    borderWidth: 1.5,
    borderColor: STUDIO.border,
    overflow: 'hidden',
    paddingHorizontal: 8,
    gap: 10,
  },
  garmentCardSelected: {
    borderColor: STUDIO.ink,
  },
  garmentThumbWrap: {
    width: 54,
    height: 58,
    borderRadius: RADIUS.sm,
    backgroundColor: STUDIO.bg,
    padding: 4,
    alignItems: 'center',
    justifyContent: 'center',
  },
  cardImage: {
    width: '100%',
    height: '100%',
  },
  garmentMeta: {
    flex: 1,
    justifyContent: 'center',
    gap: 2,
  },
  garmentName: {
    fontSize: 14,
    fontWeight: '600',
    color: STUDIO.ink,
  },
  garmentSize: {
    fontSize: 12,
    fontWeight: '600',
    color: STUDIO.inkSecondary,
  },
  noneCard: {
    height: 74,
    borderRadius: RADIUS.md,
    borderWidth: 1.5,
    borderStyle: 'dashed',
    borderColor: STUDIO.border,
    backgroundColor: STUDIO.bg,
    alignItems: 'center',
    justifyContent: 'center',
    gap: 2,
  },
  noneCardSelected: {
    borderColor: STUDIO.ink,
    backgroundColor: STUDIO.surfaceSubtle,
  },
  noneCardTitle: {
    fontSize: 14,
    fontWeight: '600',
    color: STUDIO.inkSecondary,
  },
  noneCardTitleSelected: {
    color: STUDIO.ink,
    fontWeight: '700',
  },
  noneCardSub: {
    fontSize: 11,
    color: STUDIO.inkMuted,
  },
  peekPill: {
    position: 'absolute',
    width: 44,
    height: 56,
    borderRadius: RADIUS.sm,
    backgroundColor: STUDIO.surface,
    borderWidth: StyleSheet.hairlineWidth,
    borderColor: STUDIO.border,
    opacity: 0.9,
    padding: 4,
    alignItems: 'center',
    justifyContent: 'center',
    overflow: 'hidden',
  },
  peekLeft: {
    left: SPACING.sm,
  },
  peekRight: {
    right: SPACING.sm,
  },
  peekImage: {
    width: '100%',
    height: '100%',
  },
  peekChevronBadge: {
    position: 'absolute',
    bottom: 2,
    right: 3,
    backgroundColor: STUDIO.chipBg,
    borderRadius: RADIUS.pill,
    paddingHorizontal: 4,
    paddingVertical: 0,
  },
  peekChevronText: {
    color: STUDIO.chipText,
    fontSize: 10,
    fontWeight: '700',
    lineHeight: 13,
  },
  footerDock: {
    paddingHorizontal: SPACING.lg,
    paddingTop: SPACING.sm,
    paddingBottom: 26,
    backgroundColor: STUDIO.bg,
  },
  composeCta: {
    width: '100%',
    height: 52,
    borderRadius: RADIUS.md,
    backgroundColor: STUDIO.ctaBg,
    alignItems: 'center',
    justifyContent: 'center',
  },
  composeCtaDisabled: {
    backgroundColor: STUDIO.ctaDisabledBg,
  },
  composeCtaText: {
    color: STUDIO.ctaText,
    fontSize: 16,
    fontWeight: '700',
  },
});
