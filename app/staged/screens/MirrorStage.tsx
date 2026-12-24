import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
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
import type { AvatarLayerAsset } from '../../../lib/approach2/types';
import { ICON_SETTINGS_INK } from '../components/StudioIcons';
import { TelemetryChip } from '../components/TelemetryChip';
import {
  POLL_INTERVAL_MS,
  fetchAvatarLayerAssets,
  fetchAvatarPoses,
  requestAvatarPose,
  runOutfitRenderStage,
} from '../services/stagedPipeline';
import { useWardrobe } from '../state/wardrobeStore';
import { MONO_TEXT, RADIUS, SPACING, STUDIO } from '../theme';
import {
  NEUTRAL_POSE_ID,
  P1_POSE_CATALOG,
  SLOT_Z_INDEX,
  type AvatarPoseSummary,
  type AvatarProfile,
  type DigitizedGarment,
  type PoseId,
  type UiGarmentSlot,
} from '../types';

export const MIRROR_DEBOUNCE_MS = 600;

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
  shoes: { topPct: 84, heightPct: 14, leftPct: 26, widthPct: 48 },
  bottom: { topPct: 52, heightPct: 36, leftPct: 20, widthPct: 60 },
  legwear: { topPct: 52, heightPct: 38, leftPct: 22, widthPct: 56 },
  base_layer: { topPct: 24, heightPct: 32, leftPct: 24, widthPct: 52 },
  inner_top: { topPct: 22, heightPct: 30, leftPct: 20, widthPct: 60 },
  outerwear: { topPct: 18, heightPct: 42, leftPct: 20, widthPct: 60 },
};

type MirrorItem =
  | { kind: 'none' }
  | { kind: 'garment'; garment: DigitizedGarment };

const MIRROR_SLOTS: { slot: UiGarmentSlot; label: string; alwaysShow?: boolean }[] = [
  { slot: 'outerwear', label: 'Outerwear', alwaysShow: true },
  { slot: 'inner_top', label: 'Shirts', alwaysShow: true },
  { slot: 'base_layer', label: 'Base Layer' },
  { slot: 'legwear', label: 'Legwear' },
  { slot: 'bottom', label: 'Pants', alwaysShow: true },
  { slot: 'shoes', label: 'Shoes' },
];

function sortGarmentsByZ(list: readonly DigitizedGarment[]): DigitizedGarment[] {
  return [...list].sort((a, b) => {
    const zDiff = (SLOT_Z_INDEX[a.slot] ?? 20) - (SLOT_Z_INDEX[b.slot] ?? 20);
    return zDiff !== 0 ? zDiff : a.garmentId.localeCompare(b.garmentId);
  });
}

export interface GarmentLayerVariants {
  plain?: AvatarLayerAsset;
  /** Map from canonical sorted comma-joined `rendered_over` key -> context-draped asset. */
  context: Record<string, AvatarLayerAsset>;
}

export type LayerVariantsMap = Record<string, GarmentLayerVariants>;

export type LayerPickMatchKind = 'exact_context' | 'partial_context' | 'plain';

export interface PickedLayerAsset {
  asset: AvatarLayerAsset;
  matchKind: LayerPickMatchKind;
  matchedRenderedOver: string[];
}

export interface StackedLayerEntry {
  garment: DigitizedGarment;
  asset: AvatarLayerAsset;
  zIndex: number;
  matchKind: LayerPickMatchKind;
}

export function normalizeRenderedOverIds(garmentIds: readonly string[] | undefined): string[] {
  if (!garmentIds || garmentIds.length === 0) return [];
  return Array.from(
    new Set(garmentIds.map((id) => String(id ?? '').trim()).filter(Boolean)),
  ).sort();
}

export function canonicalRenderedOverKey(garmentIds: readonly string[] | undefined): string {
  return normalizeRenderedOverIds(garmentIds).join(',');
}

/**
 * Merge an array of flat `AvatarLayerAsset` records (plain + context variants)
 * into a per-garment variant map `{ plain, context: { rendered_over_key -> asset } }`.
 */
export function mergeLayerAssetsIntoVariantMap(
  prev: LayerVariantsMap,
  assets: readonly AvatarLayerAsset[],
): LayerVariantsMap {
  if (!assets || assets.length === 0) return prev;
  const next: LayerVariantsMap = { ...prev };
  for (const asset of assets) {
    if (!asset?.garmentId || !asset.uri) continue;
    const existing = next[asset.garmentId];
    const entry: GarmentLayerVariants = existing
      ? { plain: existing.plain, context: { ...existing.context } }
      : { context: {} };

    if (asset.variant === 'context') {
      const ctxKey = canonicalRenderedOverKey(asset.renderedOver);
      entry.context[ctxKey] = {
        ...asset,
        variant: 'context',
        renderedOver: normalizeRenderedOverIds(asset.renderedOver),
      };
    } else {
      entry.plain = {
        ...asset,
        variant: 'plain',
        renderedOver: [],
      };
    }
    next[asset.garmentId] = entry;
  }
  return next;
}

/**
 * Smart context-pair layer asset picker (v47):
 *   1. Exact context match: `rendered_over == exact set of selected garments beneath` (perfect drape).
 *   2. Maximal subset match: `rendered_over ⊆ beneathSet` with maximal overlap (> 0) (partial context).
 *   3. Plain fallback: v45 plain asset (or bare-twin context if no plain asset exists).
 */
export function pickBestLayerAssetForGarment(
  variants: GarmentLayerVariants | undefined,
  beneathGarmentIds: readonly string[],
  zIndexByGarmentId?: Readonly<Record<string, number>>,
): PickedLayerAsset | null {
  if (!variants) return null;

  const beneathNorm = normalizeRenderedOverIds(beneathGarmentIds);
  const beneathSet = new Set(beneathNorm);
  const exactKey = beneathNorm.join(',');

  // 1. Exact context match (perfect drape)
  const exactAsset = variants.context[exactKey];
  if (exactAsset?.uri) {
    return {
      asset: exactAsset,
      matchKind: 'exact_context',
      matchedRenderedOver: beneathNorm,
    };
  }

  // 2. Maximal subset context match (`rendered_over ⊆ beneathSet`, non-empty overlap)
  if (beneathSet.size > 0) {
    let bestPartial: {
      asset: AvatarLayerAsset;
      over: string[];
      key: string;
      maxZ: number;
      sumZ: number;
    } | null = null;

    for (const [ctxKey, candidate] of Object.entries(variants.context)) {
      if (!candidate?.uri) continue;
      const over = normalizeRenderedOverIds(
        candidate.renderedOver ?? (ctxKey ? ctxKey.split(',') : []),
      );
      if (over.length === 0) continue;
      if (!over.every((id) => beneathSet.has(id))) continue;

      let maxZ = -Infinity;
      let sumZ = 0;
      for (const id of over) {
        const z = zIndexByGarmentId?.[id] ?? 0;
        if (z > maxZ) maxZ = z;
        sumZ += z;
      }

      if (
        !bestPartial ||
        over.length > bestPartial.over.length ||
        (over.length === bestPartial.over.length && maxZ > bestPartial.maxZ) ||
        (over.length === bestPartial.over.length &&
          maxZ === bestPartial.maxZ &&
          sumZ > bestPartial.sumZ) ||
        (over.length === bestPartial.over.length &&
          maxZ === bestPartial.maxZ &&
          sumZ === bestPartial.sumZ &&
          ctxKey.localeCompare(bestPartial.key) < 0)
      ) {
        bestPartial = { asset: candidate, over, key: ctxKey, maxZ, sumZ };
      }
    }

    if (bestPartial) {
      return {
        asset: bestPartial.asset,
        matchKind: 'partial_context',
        matchedRenderedOver: bestPartial.over,
      };
    }
  }

  // 3. Plain fallback
  if (variants.plain?.uri) {
    return {
      asset: variants.plain,
      matchKind: 'plain',
      matchedRenderedOver: [],
    };
  }

  // Last-resort bare-twin context fallback if no plain variant was ever recorded
  const emptyCtx = variants.context[''];
  if (emptyCtx?.uri) {
    return {
      asset: emptyCtx,
      matchKind: 'plain',
      matchedRenderedOver: [],
    };
  }

  return null;
}

/**
 * Resolve the z-ordered client-side composite stack for a selected combo using
 * context-pair drape matching (v47). Always stacked full-frame in z order.
 */
export function selectCompositeLayerStack(
  selectedGarments: readonly DigitizedGarment[],
  variantsByGarmentId: LayerVariantsMap,
): StackedLayerEntry[] {
  if (selectedGarments.length === 0) {
    return [];
  }
  const sorted = sortGarmentsByZ(selectedGarments);
  const zIndexByGarmentId: Record<string, number> = {};
  for (const g of sorted) {
    zIndexByGarmentId[g.garmentId] = SLOT_Z_INDEX[g.slot] ?? 20;
  }

  const stack: StackedLayerEntry[] = [];
  for (let i = 0; i < sorted.length; i++) {
    const garment = sorted[i];
    const garmentZ = zIndexByGarmentId[garment.garmentId];
    const beneathIds: string[] = [];
    for (let j = 0; j < sorted.length; j++) {
      if (i === j) continue;
      const other = sorted[j];
      const otherZ = zIndexByGarmentId[other.garmentId];
      if (otherZ < garmentZ || (otherZ === garmentZ && j < i)) {
        beneathIds.push(other.garmentId);
      }
    }
    const picked = pickBestLayerAssetForGarment(
      variantsByGarmentId[garment.garmentId],
      beneathIds,
      zIndexByGarmentId,
    );
    if (picked) {
      stack.push({
        garment,
        asset: picked.asset,
        zIndex: picked.asset.zIndex ?? garmentZ,
        matchKind: picked.matchKind,
      });
    }
  }

  stack.sort(
    (a, b) => a.zIndex - b.zIndex || a.garment.garmentId.localeCompare(b.garment.garmentId),
  );
  return stack;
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
          {garments.length === 0
            ? 'None uploaded'
            : `${garments.length} ${garments.length === 1 ? 'ITEM' : 'ITEMS'}`}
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
                  {isSelected && <View style={styles.selectedDot} />}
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
 * Mirror View (Post-onboarding — spec-restored render-first display, v48+):
 * - Fetches per-garment full-frame aligned RGBA layer asset variants (plain + context
 *   with `rendered_over` metadata) once per session (`GET /v2/avatar/{avatar_id}/layers`).
 * - PRIMARY DISPLAY CONTRACT (spec): the Mirror stage shows the RENDERED full-combo
 *   result for the current selection. Cached combos swap in instantly (zero GPU wait);
 *   uncached combos trigger the outfit render on swipe-settle (>=600ms debounce, pager
 *   settled) and keep the previous image + interim preview visible while it runs —
 *   never a blank frame. A non-blocking spinner + elapsed ticker appears only after
 *   800ms; the stage dims slightly while rendering.
 * - INTERIM PREVIEW ONLY: while a combo has no render yet, the best per-garment layer
 *   asset variants (context-exact > context-subset > plain, z-stacked over the base
 *   twin) or cutout fallback previews are shown so swiping always feels live.
 * - Renders are cached per combo (session map + store activeRender), so cycling
 *   previously rendered combos never re-hits the GPU (J: no 3-min waits).
 */
export function MirrorStage() {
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
    openSettings,
  } = useWardrobe();

  const [layerVariantsByGarmentId, setLayerVariantsByGarmentId] = useState<LayerVariantsMap>({});
  const [selectedPoseId, setSelectedPoseId] = useState<PoseId>(NEUTRAL_POSE_ID);
  const [poseMenuOpen, setPoseMenuOpen] = useState(false);
  const [poseLayerVariantsByPose, setPoseLayerVariantsByPose] = useState<
    Record<string, LayerVariantsMap>
  >({});
  const [avatarPosesById, setAvatarPosesById] = useState<Record<string, AvatarPoseSummary>>({});
  const poseRequestsInFlightRef = useRef<Set<string>>(new Set());
  const [settlingCount, setSettlingCount] = useState(0);
  const [comboRenderUri, setComboRenderUri] = useState<string | null>(null);
  const [renderInProgress, setRenderInProgress] = useState(false);
  const [lastFailedComboKey, setLastFailedComboKey] = useState<string | null>(null);
  const [renderElapsedMs, setRenderElapsedMs] = useState(0);

  const settlingSlotsRef = useRef<Set<UiGarmentSlot>>(new Set());
  const comboCacheRef = useRef<Map<string, { outfitId: string; renderUri: string }>>(new Map());
  const lastTriggeredComboRef = useRef<string | null>(null);
  const abortRef = useRef<AbortController | null>(null);

  const activeRenderRef = useRef({ activeRenderUri, activeOutfitId });
  activeRenderRef.current = { activeRenderUri, activeOutfitId };

  // Fetch per-garment RGBA layer asset variants once per avatar session (never leak across avatars)
  const avatarId = avatar?.avatarId ?? null;
  useEffect(() => {
    setLayerVariantsByGarmentId({});
    setPoseLayerVariantsByPose({});
    setAvatarPosesById({});
    poseRequestsInFlightRef.current.clear();
    setSelectedPoseId(NEUTRAL_POSE_ID);
    setPoseMenuOpen(false);
    if (!avatarId) {
      return;
    }
    let cancelled = false;
    const ctrl = new AbortController();
    fetchAvatarLayerAssets(avatarId, ctrl.signal)
      .then((assets) => {
        if (cancelled || !Array.isArray(assets)) return;
        setLayerVariantsByGarmentId(mergeLayerAssetsIntoVariantMap({}, assets));
      })
      .catch((err: unknown) => {
        if (!cancelled) {
          console.warn('[mirror] layer assets fetch failed:', err);
        }
      });

    return () => {
      cancelled = true;
      ctrl.abort();
    };
  }, [avatarId]);

  // Lazily fetch pose twin metadata & pose-scoped RGBA layers when the user opens
  // the pose picker or selects a non-neutral pose (never adds latency to neutral boot).
  useEffect(() => {
    if (!avatarId) return;
    if (selectedPoseId === NEUTRAL_POSE_ID && !poseMenuOpen) return;

    let cancelled = false;
    const ctrl = new AbortController();

    if (typeof fetchAvatarPoses === 'function') {
      fetchAvatarPoses(avatarId, ctrl.signal)
        .then((poses) => {
          if (cancelled || !Array.isArray(poses)) return;
          const map: Record<string, AvatarPoseSummary> = {};
          for (const p of poses) {
            if (p?.poseId) map[p.poseId] = p;
          }
          setAvatarPosesById(map);
        })
        .catch(() => {
          // Graceful neutral fallback
        });
    }

    if (selectedPoseId !== NEUTRAL_POSE_ID && typeof fetchAvatarLayerAssets === 'function') {
      fetchAvatarLayerAssets(avatarId, ctrl.signal, selectedPoseId)
        .then((assets) => {
          if (cancelled || !Array.isArray(assets)) return;
          setPoseLayerVariantsByPose((prev) => ({
            ...prev,
            [selectedPoseId]: mergeLayerAssetsIntoVariantMap({}, assets),
          }));
        })
        .catch(() => {
          // Graceful neutral fallback
        });
    }

    return () => {
      cancelled = true;
      ctrl.abort();
    };
  }, [avatarId, selectedPoseId, poseMenuOpen]);

  // On-demand pose generation (2026-12-24): the app previously only ever *fetched*
  // pose status — a pose the avatar-completion fan-out never generated stayed
  // `not_generated` forever, so selecting it silently fell back to Neutral.
  // Selecting/opening such a pose now calls the engine's idempotent
  // POST /v2/avatar/{id}/poses/{pose_id} (cache hit → complete, active job →
  // dedup, else enqueue `avatar_pose`).
  const ensurePoseGeneration = useCallback(
    (poseId: string) => {
      if (!avatarId || poseId === NEUTRAL_POSE_ID) return;
      if (poseRequestsInFlightRef.current.has(poseId)) return;
      const summary = avatarPosesById[poseId];
      if (summary?.status === 'complete') return;
      // A pending/running engine job is already in flight — the poll effect below
      // will pick it up; don't re-POST (even if the job id hasn't propagated yet).
      if (summary && (summary.status === 'pending' || summary.status === 'running' ||
        (summary.jobId && summary.status !== 'failed'))) return;

      poseRequestsInFlightRef.current.add(poseId);
      requestAvatarPose(avatarId, poseId)
        .then((res) => {
          setAvatarPosesById((prev) => ({
            ...prev,
            [poseId]: {
              avatarId,
              poseId,
              label: P1_POSE_CATALOG.find((p) => p.poseId === poseId)?.label ?? poseId,
              status: res?.status ?? summary?.status ?? 'not_generated',
              imageUri: res?.imageUri ?? summary?.imageUri ?? null,
              jobId: res?.jobId ?? summary?.jobId ?? null,
              error: null,
            },
          }));
        })
        .finally(() => {
          poseRequestsInFlightRef.current.delete(poseId);
        });
    },
    [avatarId, avatarPosesById],
  );

  // Opening the pose menu eagerly requests any missing non-neutral pose twins so
  // the ready-dots go pending → complete live instead of on a dead end.
  useEffect(() => {
    if (!poseMenuOpen) return;
    for (const pose of P1_POSE_CATALOG) {
      ensurePoseGeneration(pose.poseId);
    }
  }, [poseMenuOpen, ensurePoseGeneration]);

  // Live poll while a non-neutral pose is selected but not ready yet (pending job).
  useEffect(() => {
    if (!avatarId || selectedPoseId === NEUTRAL_POSE_ID) return;
    if (avatarPosesById[selectedPoseId]?.status === 'complete') return;
    let cancelled = false;
    const ctrl = new AbortController();
    const interval = setInterval(async () => {
      try {
        const poses = await fetchAvatarPoses(avatarId, ctrl.signal);
        if (cancelled || !Array.isArray(poses)) return;
        const map: Record<string, AvatarPoseSummary> = {};
        for (const p of poses) {
          if (p?.poseId) map[p.poseId] = p;
        }
        setAvatarPosesById((prev) => ({ ...prev, ...map }));
      } catch {
        // Graceful: keep polling; neutral fallback stays in place meanwhile.
      }
    }, POLL_INTERVAL_MS);
    return () => {
      cancelled = true;
      clearInterval(interval);
      ctrl.abort();
    };
  }, [avatarId, selectedPoseId, avatarPosesById]);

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

  // Keep the displayed render in sync with the current combo (cache hits swap instantly).
  useEffect(() => {
    if (!comboKey) {
      setComboRenderUri(null);
      setRenderInProgress(false);
      setLastFailedComboKey(null);
      return;
    }
    const cached = comboCacheRef.current.get(comboKey);
    setComboRenderUri(cached?.renderUri ?? null);
    setRenderInProgress(false);
  }, [comboKey]);

  // Elapsed ticker for the non-blocking render spinner (appears only after 800ms).
  useEffect(() => {
    if (!renderInProgress) {
      setRenderElapsedMs(0);
      return;
    }
    const started = Date.now();
    setRenderElapsedMs(0);
    const iv = setInterval(() => setRenderElapsedMs(Date.now() - started), 500);
    return () => clearInterval(iv);
  }, [renderInProgress]);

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
      base_layer: [],
      legwear: [],
      bottom: [],
      shoes: [],
    };
    for (const g of garments) {
      if (grouped[g.slot]) {
        grouped[g.slot].push(g);
      }
    }
    return grouped;
  }, [garments]);

  const visibleMirrorSlots = useMemo(
    () => MIRROR_SLOTS.filter((s) => s.alwaysShow || garmentsBySlot[s.slot].length > 0),
    [garmentsBySlot],
  );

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

  // Silent non-blocking background refine gated on real combo change + settled pager (>=600ms).
  // Stores the full-combo render for Reveal/saving and refreshes in-memory layer assets if
  // returned by the worker, without ever swapping Mirror's displayed asset stack.
  useEffect(() => {
    // Base state: no garments selected -> show base twin, abort any pending refine
    if (!comboKey || !avatar) {
      abortRef.current?.abort();
      abortRef.current = null;
      lastTriggeredComboRef.current = null;
      return;
    }

    if (!isPagerSettled) {
      return;
    }

    // 1. Instant local session cache hit (cycling back to previously refined combo)
    const cached = comboCacheRef.current.get(comboKey);
    if (cached) {
      abortRef.current?.abort();
      abortRef.current = null;
      lastTriggeredComboRef.current = comboKey;
      setComboRenderUri(cached.renderUri);
      setRenderInProgress(false);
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
      lastTriggeredComboRef.current = comboKey;
      setComboRenderUri(storeUri);
      setRenderInProgress(false);
      return;
    }

    // 3. Already triggered for this exact combo -> do NOT re-render
    if (lastTriggeredComboRef.current === comboKey) {
      return;
    }

    let active = true;
    let finished = false;
    let ctrl: AbortController | null = null;

    const debounceTimer = setTimeout(() => {
      if (!active) return;
      const currentLayers = selectedGarmentsRef.current;
      if (currentLayers.length === 0) return;

      lastTriggeredComboRef.current = comboKey;
      setRenderInProgress(true);
      setLastFailedComboKey(null);

      ctrl = new AbortController();
      abortRef.current = ctrl;

      runOutfitRenderStage(avatar, currentLayers, {
        signal: ctrl.signal,
      })
        .then((res) => {
          finished = true;
          if (!active || ctrl?.signal.aborted) return;
          comboCacheRef.current.set(comboKey, {
            outfitId: res.outfitId,
            renderUri: res.renderUri,
          });
          setActiveRender(res.outfitId, res.renderUri);
          setComboRenderUri(res.renderUri);
          setRenderInProgress(false);
          if (res.layerAssets && res.layerAssets.length > 0) {
            setLayerVariantsByGarmentId((prev) =>
              mergeLayerAssetsIntoVariantMap(prev, res.layerAssets!),
            );
          } else if (res.cacheHit && avatar.avatarId) {
            // Silently refresh avatar layers after a server cache hit so any accrued
            // context-pair variants become available without blocking the UI.
            fetchAvatarLayerAssets(avatar.avatarId, ctrl?.signal)
              .then((refreshed) => {
                if (!active || ctrl?.signal.aborted || !Array.isArray(refreshed)) return;
                if (refreshed.length > 0) {
                  setLayerVariantsByGarmentId((prev) =>
                    mergeLayerAssetsIntoVariantMap(prev, refreshed),
                  );
                }
              })
              .catch(() => {
                // Best-effort silent refresh only
              });
          }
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
          // Silently keep stacked layers composite on background failure (log only)
          console.warn('[mirror] silent background refine failed:', err);
          setRenderInProgress(false);
          setLastFailedComboKey(comboKey);
          // J 2026-12-04 permanent fix: a failed/abandoned render must NOT lock the
          // combo out forever (previously lastTriggeredComboRef stayed set, so the
          // combo never re-probed and draped results that later completed server-
          // side were never fetched). Resetting allows the next swipe-settle to
          // re-trigger; the engine now dedups/adopts in-flight jobs, so re-probes
          // are cheap (cache_hit or adopt) rather than duplicate GPU spends.
          if (lastTriggeredComboRef.current === comboKey) {
            lastTriggeredComboRef.current = null;
          }
        });
    }, MIRROR_DEBOUNCE_MS);

    return () => {
      active = false;
      clearTimeout(debounceTimer);
      setRenderInProgress(false);
      if (ctrl && !finished) {
        ctrl.abort();
        if (lastTriggeredComboRef.current === comboKey) {
          lastTriggeredComboRef.current = null;
        }
      }
    };
  }, [avatar, comboKey, expectedOutfitId, isPagerSettled, setActiveRender]);

  // Synchronous client-side layer stack (z-stable: bottom < inner_top < outerwear).
  // Smart context-pair picker selects exact draped context -> maximal subset context -> plain fallback.
  const neutralStackedLayerAssets = useMemo(
    () => selectCompositeLayerStack(selectedGarments, layerVariantsByGarmentId),
    [selectedGarments, layerVariantsByGarmentId],
  );

  // Pose-scoped stack for non-neutral poses (Addendum A): falls back gracefully to
  // neutral whenever the posed twin or any selected garment's pose layer isn't ready yet.
  const isNonNeutralPose = selectedPoseId !== NEUTRAL_POSE_ID;
  const activePoseEntry = useMemo(
    () => P1_POSE_CATALOG.find((p) => p.poseId === selectedPoseId) ?? P1_POSE_CATALOG[0],
    [selectedPoseId],
  );
  const activePoseSummary = isNonNeutralPose ? avatarPosesById[selectedPoseId] : undefined;
  const poseBaseUri =
    isNonNeutralPose && activePoseSummary?.status === 'complete' && activePoseSummary.imageUri
      ? activePoseSummary.imageUri
      : null;
  const poseStackedLayerAssets = useMemo(() => {
    if (!isNonNeutralPose) return [];
    const poseMap = poseLayerVariantsByPose[selectedPoseId];
    if (!poseMap) return [];
    return selectCompositeLayerStack(selectedGarments, poseMap);
  }, [isNonNeutralPose, poseLayerVariantsByPose, selectedPoseId, selectedGarments]);

  // J 2026-12-05: the posed BODY shows the moment the pose twin is cached —
  // missing garment layers simply don't composite onto it (never fall back to
  // Neutral just because a layer is still processing). Body-first.
  const isPoseRenderReady =
    isNonNeutralPose && Boolean(poseBaseUri);
  const isPoseFallingBackToNeutral = isNonNeutralPose && !isPoseRenderReady;

  const stackedLayerAssets = isPoseRenderReady
    ? poseStackedLayerAssets
    : neutralStackedLayerAssets;

  const hasLayerComposite = stackedLayerAssets.length > 0;

  // PRIMARY DISPLAY: when a non-neutral pose is ready, show the posed twin + pose layers;
  // otherwise show the neutral rendered full-combo (or neutral interim stack). Never blank.
  const displayedUri = isPoseRenderReady
    ? poseBaseUri
    : comboRenderUri ?? avatar?.avatarUri ?? null;
  const isInterimPreview = !comboRenderUri;

  // Fallback cutout preview overlay ONLY for selected garments that have NO layer asset yet
  // (never rendered on this avatar). Still displays zero pills or wait labels.
  const previewOverlayGarments = useMemo(() => {
    if (selectedGarments.length === 0) {
      return [];
    }
    const coveredIds = new Set(stackedLayerAssets.map((entry) => entry.garment.garmentId));
    return selectedGarments.filter(
      (g) => Boolean(g.cutoutUri) && !coveredIds.has(g.garmentId),
    );
  }, [selectedGarments, stackedLayerAssets]);

  const isPreviewActive =
    previewOverlayGarments.length > 0 &&
    Boolean(displayedUri) &&
    isInterimPreview &&
    !isNonNeutralPose; // J 2026-12-05: never paste neutral-position cutouts onto a posed body

  const isWaitingOnRender = renderInProgress && !comboRenderUri;
  const showRenderSpinner = isWaitingOnRender && renderElapsedMs > 800;
  const renderElapsedSec = Math.floor(renderElapsedMs / 1000);
  const showRenderFailTip =
    lastFailedComboKey === comboKey && Boolean(comboKey) && !comboRenderUri && !renderInProgress;

  return (
    <View style={styles.root}>
      {/* a. Header row (tab-hosted: no back arrow to Closet) */}
      <View style={styles.header}>
        <Text style={styles.headerTitle}>Mirror</Text>
        <View style={styles.headerRight}>
          {activeLayerIds.length > 0 && (
            <TelemetryChip
              label={`${activeLayerIds.length} ${activeLayerIds.length === 1 ? 'LAYER' : 'LAYERS'}`}
              tone={activeLayerIds.length >= 3 ? 'accent' : 'mono'}
              mono
            />
          )}
          <TouchableOpacity
            testID="header-settings-btn"
            style={styles.headerSettingsBtn}
            onPress={() => openSettings?.()}
            accessibilityRole="button"
            accessibilityLabel="Settings"
            hitSlop={{ top: 6, right: 6, bottom: 6, left: 6 }}
          >
            <Image
              source={{ uri: ICON_SETTINGS_INK }}
              style={styles.headerSettingsIcon}
              contentFit="contain"
            />
          </TouchableOpacity>
        </View>
      </View>

      {/* b. Center stage: base twin + z-ordered RGBA layer stack ONLY (never swaps to full render) */}
      <View style={styles.stageWrap}>
        <View style={styles.stageFrame}>
          {displayedUri ? (
            <Image
              testID="mirror-stage-image"
              source={{ uri: displayedUri }}
              style={[
                styles.stageImage,
                isWaitingOnRender && styles.stageImageRendering,
              ]}
              contentFit="contain"
              transition={0}
            />
          ) : (
            <View style={styles.stageEmpty}>
              <Text style={styles.stageEmptyText}>No avatar yet</Text>
            </View>
          )}

          {hasLayerComposite && (isInterimPreview || isNonNeutralPose) && Boolean(displayedUri) && (
            <View
              testID="mirror-layer-stack"
              style={StyleSheet.absoluteFill}
              pointerEvents="none"
            >
              {stackedLayerAssets.map(({ garment, asset }) => (
                <Image
                  key={garment.garmentId}
                  testID={`mirror-layer-asset-${garment.slot}-${garment.garmentId}`}
                  source={{ uri: asset.uri }}
                  style={StyleSheet.absoluteFill}
                  contentFit="contain"
                  transition={0}
                />
              ))}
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

          {showRenderSpinner && (
            <View style={styles.renderStatusChip} pointerEvents="none">
              <View testID="mirror-render-spinner" style={styles.renderSpinnerDot} />
              <Text style={styles.renderStatusText}>Styling… {renderElapsedSec}s</Text>
            </View>
          )}

          {showRenderFailTip && (
            <View testID="mirror-render-error" style={styles.renderFailTip} pointerEvents="none">
              <Text style={styles.renderFailTipText}>
                That combo needs a fresh render — tap Try on
              </Text>
            </View>
          )}

          {/* P1 Pose Selector Pill (Addendum A): Neutral first, graceful neutral fallback */}
          {Boolean(avatar) && (
            <View style={styles.poseOverlayWrap} pointerEvents="box-none">
              {isPoseFallingBackToNeutral && (
                <View
                  testID="mirror-pose-processing-hint"
                  style={styles.poseHintChip}
                  pointerEvents="none"
                >
                  <View style={styles.poseHintDot} />
                  <Text style={styles.poseHintText}>
                    Pose processing · showing Neutral
                  </Text>
                </View>
              )}

              {poseMenuOpen && (
                <View testID="mirror-pose-strip" style={styles.poseStrip}>
                  {P1_POSE_CATALOG.map((pose) => {
                    const isSelected = pose.poseId === selectedPoseId;
                    const summary = avatarPosesById[pose.poseId];
                    const isReady = pose.isNeutral || summary?.status === 'complete';
                    return (
                      <TouchableOpacity
                        key={pose.poseId}
                        testID={`mirror-pose-option-${pose.poseId}`}
                        style={[
                          styles.poseOption,
                          isSelected && styles.poseOptionSelected,
                        ]}
                        onPress={() => {
                          ensurePoseGeneration(pose.poseId);
                          setSelectedPoseId(pose.poseId);
                          setPoseMenuOpen(false);
                        }}
                        accessibilityRole="button"
                        accessibilityState={{ selected: isSelected }}
                      >
                        <View
                          style={[
                            styles.poseReadyDot,
                            isReady ? styles.poseReadyDotReady : styles.poseReadyDotPending,
                          ]}
                        />
                        <Text
                          style={[
                            styles.poseOptionText,
                            isSelected && styles.poseOptionTextSelected,
                          ]}
                        >
                          {pose.label}
                        </Text>
                      </TouchableOpacity>
                    );
                  })}
                </View>
              )}

              <TouchableOpacity
                testID="mirror-pose-pill"
                style={styles.posePill}
                onPress={() => setPoseMenuOpen((prev) => !prev)}
                activeOpacity={0.85}
                accessibilityRole="button"
                accessibilityLabel={`Pose: ${activePoseEntry.label}`}
                accessibilityState={{ expanded: poseMenuOpen }}
              >
                <Text style={styles.posePillText}>
                  {activePoseEntry.label} {poseMenuOpen ? '▴' : '▾'}
                </Text>
              </TouchableOpacity>
            </View>
          )}
        </View>
      </View>

      {/* c. Layer swipers (z-ordered high -> low) */}
      <View style={styles.layersBlock}>
        {visibleMirrorSlots.map(({ slot, label }) => {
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
          <Text
            style={[
              styles.composeCtaText,
              activeLayerIds.length === 0 && styles.composeCtaTextDisabled,
            ]}
          >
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
    paddingTop: 58,
  },
  header: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
    paddingHorizontal: SPACING.page,
    paddingBottom: SPACING.sm,
  },
  headerTitle: {
    fontSize: 26,
    fontWeight: '700',
    letterSpacing: -0.7,
    color: STUDIO.ink,
  },
  headerRight: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'flex-end',
    gap: 8,
  },
  headerSettingsBtn: {
    width: 34,
    height: 34,
    borderRadius: RADIUS.pill,
    borderWidth: 1,
    borderColor: STUDIO.borderHairline,
    backgroundColor: STUDIO.surface,
    alignItems: 'center',
    justifyContent: 'center',
  },
  headerSettingsIcon: {
    width: 16,
    height: 16,
  },
  stageWrap: {
    flex: 1,
    alignItems: 'center',
    justifyContent: 'center',
    paddingHorizontal: SPACING.page,
    paddingVertical: SPACING.xs,
    minHeight: 180,
  },
  stageFrame: {
    height: '100%',
    aspectRatio: 3 / 4,
    maxWidth: '100%',
    backgroundColor: STUDIO.backdropPlasterLight,
    borderRadius: RADIUS.xl,
    borderWidth: 1,
    borderColor: STUDIO.borderHairline,
    overflow: 'hidden',
    alignItems: 'center',
    justifyContent: 'center',
  },
  stageImage: {
    width: '100%',
    height: '100%',
  },
  stageImageRendering: {
    opacity: 0.85,
  },
  renderStatusChip: {
    position: 'absolute',
    bottom: 12,
    alignSelf: 'center',
    flexDirection: 'row',
    alignItems: 'center',
    gap: 6,
    paddingHorizontal: 10,
    paddingVertical: 6,
    borderRadius: RADIUS.pill,
    backgroundColor: STUDIO.surface,
    borderWidth: 1,
    borderColor: STUDIO.borderHairline,
  },
  renderSpinnerDot: {
    width: 8,
    height: 8,
    borderRadius: RADIUS.pill,
    backgroundColor: STUDIO.accentLime,
    borderWidth: 1,
    borderColor: STUDIO.accentBorder,
  },
  renderStatusText: {
    ...MONO_TEXT,
    fontSize: 11,
    fontWeight: '600',
    color: STUDIO.inkSecondary,
  },
  renderFailTip: {
    position: 'absolute',
    bottom: 12,
    left: 12,
    right: 12,
    paddingHorizontal: 10,
    paddingVertical: 6,
    borderRadius: RADIUS.sm,
    backgroundColor: STUDIO.surface,
    borderWidth: 1,
    borderColor: STUDIO.borderHairline,
  },
  renderFailTipText: {
    fontSize: 12,
    color: STUDIO.inkSecondary,
    textAlign: 'center',
  },
  poseOverlayWrap: {
    position: 'absolute',
    left: 10,
    right: 10,
    bottom: 10,
    alignItems: 'flex-start',
    gap: 6,
  },
  poseHintChip: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 5,
    paddingHorizontal: 9,
    paddingVertical: 4,
    borderRadius: RADIUS.pill,
    backgroundColor: STUDIO.glassBg,
    borderWidth: 1,
    borderColor: STUDIO.borderHairline,
  },
  poseHintDot: {
    width: 6,
    height: 6,
    borderRadius: RADIUS.pill,
    backgroundColor: STUDIO.accentLime,
    borderWidth: 1,
    borderColor: STUDIO.accentBorder,
  },
  poseHintText: {
    ...MONO_TEXT,
    fontSize: 10,
    fontWeight: '600',
    color: STUDIO.inkSecondary,
  },
  poseStrip: {
    flexDirection: 'row',
    flexWrap: 'wrap',
    gap: 6,
    padding: 5,
    borderRadius: RADIUS.md,
    backgroundColor: STUDIO.sheetBg,
    borderWidth: 1,
    borderColor: STUDIO.borderHairline,
  },
  poseOption: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 5,
    paddingHorizontal: 9,
    paddingVertical: 5,
    borderRadius: RADIUS.pill,
    backgroundColor: STUDIO.backdropPlasterLight,
    borderWidth: 1,
    borderColor: STUDIO.borderHairline,
  },
  poseOptionSelected: {
    backgroundColor: STUDIO.ink,
    borderColor: STUDIO.ink,
  },
  poseReadyDot: {
    width: 6,
    height: 6,
    borderRadius: RADIUS.pill,
  },
  poseReadyDotReady: {
    backgroundColor: STUDIO.success,
  },
  poseReadyDotPending: {
    backgroundColor: STUDIO.inkMuted,
  },
  poseOptionText: {
    fontSize: 11.5,
    fontWeight: '600',
    color: STUDIO.ink,
  },
  poseOptionTextSelected: {
    color: STUDIO.surface,
  },
  posePill: {
    paddingHorizontal: 11,
    paddingVertical: 5,
    borderRadius: RADIUS.pill,
    backgroundColor: STUDIO.glassBg,
    borderWidth: 1,
    borderColor: STUDIO.borderHairline,
  },
  posePillText: {
    ...MONO_TEXT,
    fontSize: 11,
    fontWeight: '700',
    color: STUDIO.ink,
  },
  previewCutout: {
    position: 'absolute',
    opacity: 0.92,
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
    paddingHorizontal: SPACING.page,
  },
  layerLabel: {
    fontSize: 11,
    fontWeight: '700',
    color: STUDIO.inkSecondary,
    textTransform: 'uppercase',
    letterSpacing: 0.9,
  },
  layerCount: {
    ...MONO_TEXT,
    fontSize: 10.5,
    fontWeight: '600',
    letterSpacing: 0.4,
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
    height: 68,
    flexDirection: 'row',
    alignItems: 'center',
    backgroundColor: STUDIO.surface,
    borderRadius: RADIUS.md,
    borderWidth: 1,
    borderColor: STUDIO.borderHairline,
    overflow: 'hidden',
    paddingLeft: 8,
    paddingRight: 12,
    gap: 10,
  },
  garmentCardSelected: {
    borderWidth: 2,
    borderColor: STUDIO.accentBorder,
    shadowColor: STUDIO.accentBorder,
    shadowOffset: { width: 0, height: 0 },
    shadowOpacity: 0.24,
    shadowRadius: 6,
    elevation: 2,
  },
  garmentThumbWrap: {
    width: 48,
    height: 52,
    borderRadius: RADIUS.sm,
    backgroundColor: STUDIO.bg,
    borderWidth: 1,
    borderColor: STUDIO.borderHairline,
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
    gap: 3,
  },
  garmentName: {
    fontSize: 13.5,
    fontWeight: '600',
    letterSpacing: -0.15,
    color: STUDIO.ink,
  },
  garmentSize: {
    ...MONO_TEXT,
    fontSize: 11,
    fontWeight: '600',
    color: STUDIO.inkSecondary,
  },
  selectedDot: {
    width: 8,
    height: 8,
    borderRadius: RADIUS.pill,
    backgroundColor: STUDIO.accentLime,
    borderWidth: 1,
    borderColor: STUDIO.accentBorder,
  },
  noneCard: {
    height: 68,
    borderRadius: RADIUS.md,
    borderWidth: 1.5,
    borderStyle: 'dashed',
    borderColor: STUDIO.borderStrong,
    backgroundColor: STUDIO.bg,
    alignItems: 'center',
    justifyContent: 'center',
    gap: 2,
  },
  noneCardSelected: {
    borderStyle: 'solid',
    borderColor: STUDIO.borderStrong,
    backgroundColor: STUDIO.surface,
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
    fontSize: 11.5,
    color: STUDIO.inkMuted,
  },
  peekPill: {
    position: 'absolute',
    width: 44,
    height: 56,
    borderRadius: RADIUS.sm,
    backgroundColor: STUDIO.surface,
    borderWidth: 1,
    borderColor: STUDIO.borderHairline,
    opacity: 0.94,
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
    bottom: 3,
    right: 3,
    width: 16,
    height: 16,
    backgroundColor: STUDIO.ink,
    borderRadius: RADIUS.pill,
    alignItems: 'center',
    justifyContent: 'center',
  },
  peekChevronText: {
    color: STUDIO.chipText,
    fontSize: 11,
    fontWeight: '700',
    lineHeight: 13,
  },
  footerDock: {
    paddingHorizontal: SPACING.page,
    paddingTop: SPACING.sm,
    paddingBottom: SPACING.sm,
    backgroundColor: STUDIO.bg,
  },
  composeCta: {
    width: '100%',
    height: 54,
    borderRadius: RADIUS.md,
    backgroundColor: STUDIO.ctaBg,
    borderWidth: 1,
    borderColor: STUDIO.ctaBorder,
    alignItems: 'center',
    justifyContent: 'center',
  },
  composeCtaDisabled: {
    backgroundColor: STUDIO.ctaDisabledBg,
    borderColor: STUDIO.borderHairline,
  },
  composeCtaText: {
    color: STUDIO.ctaText,
    fontSize: 16,
    fontWeight: '700',
    letterSpacing: -0.2,
  },
  composeCtaTextDisabled: {
    color: STUDIO.ctaDisabledText,
  },
});
