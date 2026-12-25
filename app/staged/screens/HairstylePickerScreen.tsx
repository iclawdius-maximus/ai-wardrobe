import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  ActivityIndicator,
  FlatList,
  StyleSheet,
  Text,
  TouchableOpacity,
  View,
  useWindowDimensions,
} from 'react-native';
import { Image } from 'expo-image';
import { ICON_CHEVRON_LEFT_INK } from '../components/StudioIcons';
import { MONO_TEXT, RADIUS, SPACING, STUDIO } from '../theme';
import {
  HAIRSTYLE_CATALOG,
  HAIR_COLOR_PALETTE,
  hairColorLabel,
} from '../services/hairstyleCatalog';
import { hairCardAsset } from '../services/hairTemplateAssets';
import {
  applyHairChoice,
  loadHairPrefs,
  toggleHairFavorite,
  type HairPreferencesRecord,
} from '../services/hairPreferences';
import { ensureAvatarSegmented } from '../services/hairSegmentation';
import type { AvatarProfile } from '../types';

/** Visible OTA delivery marker (Outfit Gen v1 / Style Prefs v1 convention). */
export const HAIR_PICKER_MARKER = 'Hair v1 · Avatar Hairstyles';

const DECK_MARKER = 'Hair v1';

type PickerPhase =
  | 'segmenting' // lazy one-time plate backfill (spec decision 4)
  | 'segment_failed' // picker disabled + retry row (never blocks Settings)
  | 'deck' // the swipeable one-face deck
  | 'applying'; // single head render job in flight

interface HairstylePickerScreenProps {
  onBack: () => void;
  /** Staged-flow subject id (hair persistence + job scope). */
  subjectId?: string | null;
  /** Current avatar profile (plate source for segmentation + Apply job). */
  avatar: AvatarProfile | null;
}

export function HairstylePickerScreen({
  onBack,
  subjectId,
  avatar,
}: HairstylePickerScreenProps) {
  const { width } = useWindowDimensions();
  const cardW = width;
  const cardH = Math.round(width * 1.22); // head-focused portrait frames

  const [phase, setPhase] = useState<PickerPhase>(avatar ? 'segmenting' : 'segment_failed');
  const [segmentStage, setSegmentStage] = useState('preparing');
  const [prefs, setPrefs] = useState<HairPreferencesRecord>({
    hairstyleId: '',
    hairColor: '',
    favorites: [],
  });
  const [index, setIndex] = useState(0);
  const [chipByStyle, setChipByStyle] = useState<Record<string, string>>({});
  const [applyStatus, setApplyStatus] = useState('');
  const [applyError, setApplyError] = useState<string | null>(null);
  const flatRef = useRef<FlatList<{ id: string; name: string; definition: string }>>(null);

  const activeStyle = HAIRSTYLE_CATALOG[index] ?? HAIRSTYLE_CATALOG[0];
  const activeColor = chipByStyle[activeStyle?.id] ?? 'black';

  // Load persisted prefs + run the LAZY SEGMENTATION backfill on first open
  // (spec decision 4: one-time per avatar, job-free afterwards).
  const runSegmentation = useCallback(async () => {
    setPhase('segmenting');
    setSegmentStage('preparing');
    setApplyError(null);
    try {
      const [loaded] = await Promise.all([
        loadHairPrefs(subjectId),
        avatar
          ? ensureAvatarSegmented(avatar, (stage) => setSegmentStage(stage))
          : Promise.reject(new Error('NO_AVATAR')),
      ]);
      setPrefs(loaded);
      // Seed chip state + land the deck on the current look
      if (loaded.hairstyleId) {
        const loadedIndex = HAIRSTYLE_CATALOG.findIndex((s) => s.id === loaded.hairstyleId);
        if (loadedIndex >= 0) {
          setChipByStyle((prev) => ({ ...prev, [loaded.hairstyleId]: loaded.hairColor || 'black' }));
          requestAnimationFrame(() => flatRef.current?.scrollToOffset({ offset: loadedIndex * cardW, animated: false }));
        }
      }
      setPhase('deck');
    } catch (err) {
      console.warn('[hairPicker] segmentation failed:', err);
      setPhase('segment_failed');
    }
  }, [avatar, subjectId, cardW]);

  useEffect(() => {
    void runSegmentation();
    // one-shot per mount; retry button re-invokes runSegmentation
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const onMomentumEnd = useCallback(
    (e: { nativeEvent: { contentOffset: { x: number } } }) => {
      const i = Math.max(0, Math.min(HAIRSTYLE_CATALOG.length - 1, Math.round(e.nativeEvent.contentOffset.x / cardW)));
      setIndex(i);
      const style = HAIRSTYLE_CATALOG[i];
      if (!style) return;
      setChipByStyle((prev) => ({ ...prev, [style.id]: prev[style.id] ?? (prefs.hairColor || 'black') }));
    },
    [cardW, prefs.hairColor],
  );

  const toggleFavorite = useCallback(
    (styleId: string, color: string) => {
      const key = `${styleId}@${color}`;
      setPrefs((prev) => ({
        ...prev,
        favorites: prev.favorites.includes(key)
          ? prev.favorites.filter((f) => f !== key)
          : [...prev.favorites, key],
      }));
      void toggleHairFavorite(key, subjectId);
    },
    [subjectId],
  );

  const selectChip = useCallback((color: string) => {
    setChipByStyle((prev) => ({ ...prev, [activeStyle.id]: color }));
  }, [activeStyle]);

  // APPLY: persist choice FIRST (optimistic), then queue ONE small head job
  // (user's head plate × hairstyle × color). Previous head is kept on any
  // failure (seam-fail fallback lives in renderHeadWithSeamFallback); a
  // bad composite is NEVER displayed (spec seam-quality rule). Outfit
  // renders are NEVER triggered here (spec decision 2).
  const apply = useCallback(async () => {
    if (!activeStyle || phase !== 'deck') return;
    setPhase('applying');
    setApplyError(null);
    setApplyStatus('Saving your choice…');
    try {
      await applyHairChoice(activeStyle.id, activeColor, subjectId);
      setPrefs((prev) => ({ ...prev, hairstyleId: activeStyle.id, hairColor: activeColor }));
      setApplyStatus('Rendering your new hair…');
      // The head job runs through the pipeline infra (hairJobs). The
      // notification ('Your new hairstyle is ready') + Mirror composition
      // swap are handled by the job watcher; see hairJobs.ts.
      const { applyHairChoiceWithRender } = await import('../services/hairApplyFlow');
      const result = await applyHairChoiceWithRender({
        avatar,
        hairstyleId: activeStyle.id,
        hairColor: activeColor,
        subjectId,
        onStage: (s) => setApplyStatus(s === 'seam_retry' ? 'Seam check · re-rendering…' : 'Rendering your new hair…'),
      });
      setApplyStatus(result.retriedOnce ? 'Ready · (seam retry used)' : 'Ready');
      onBack();
    } catch (err) {
      // Choice stays persisted; failed composite is never shown. The user
      // can re-apply (retry) from the deck.
      console.warn('[hairPicker] apply render failed:', err);
      setApplyError('Render failed — your previous hair is still active. Try again.');
      setPhase('deck');
    }
  }, [activeStyle, activeColor, phase, subjectId, avatar, onBack]);

  const favKeys = prefs.favorites;

  return (
    <View style={styles.root} testID="hairstyle-picker-screen">
      {/* Header */}
      <View style={styles.header}>
        <TouchableOpacity
          testID="hair-picker-back-btn"
          style={styles.backBtn}
          onPress={onBack}
          accessibilityRole="button"
          accessibilityLabel="Back to Settings"
          hitSlop={{ top: 8, right: 8, bottom: 8, left: 8 }}
        >
          <Image source={{ uri: ICON_CHEVRON_LEFT_INK }} style={styles.backIcon} contentFit="contain" />
        </TouchableOpacity>
        <Text style={styles.headerTitle}>Hairstyles</Text>
        <View style={styles.headerSpacer} />
      </View>

      {phase === 'segmenting' && (
        <View style={styles.centerWrap} testID="hair-picker-segmenting">
          <ActivityIndicator color={STUDIO.inkSecondary} />
          <Text style={styles.centerTitle}>Preparing your avatar plates</Text>
          <Text style={styles.centerHint} numberOfLines={2}>
            {segmentStage} · splitting head & body (one-time) · {DECK_MARKER}
          </Text>
        </View>
      )}

      {phase === 'segment_failed' && (
        <View style={styles.centerWrap} testID="hair-picker-segment-failed">
          <Text style={styles.centerTitle}>Hair styles unavailable right now</Text>
          <Text style={styles.centerHint} numberOfLines={3}>
            Your avatar could not be prepared for hairstyle changes. The rest of Settings
            still works — try again in a moment. · {DECK_MARKER}
          </Text>
          <TouchableOpacity style={styles.retryBtn} onPress={() => void runSegmentation()} activeOpacity={0.8}>
            <Text style={styles.retryText}>Retry</Text>
          </TouchableOpacity>
        </View>
      )}

      {(phase === 'deck' || phase === 'applying') && activeStyle && (
        <>
          {/* FAVORITES STRIP (re-apply a favorite = select + Apply) */}
          {favKeys.length > 0 && (
            <View style={styles.favStrip} testID="hair-favorites-strip">
              <Text style={styles.favStripLabel}>MY HAIR</Text>
              <FlatList
                horizontal
                data={favKeys}
                keyExtractor={(k) => k}
                showsHorizontalScrollIndicator={false}
                renderItem={({ item: key }) => {
                  const [sid, color] = key.split('@');
                  const style = HAIRSTYLE_CATALOG.find((s) => s.id === sid);
                  const asset = style ? hairCardAsset(sid, color, 0) : null;
                  const active = prefs.hairstyleId === sid && prefs.hairColor === color;
                  return (
                    <TouchableOpacity
                      testID={`hair-fav-${key}`}
                      style={[styles.favChip, active && styles.favChipActive]}
                      onPress={() => {
                        setChipByStyle((prev) => ({ ...prev, [sid]: color }));
                        const i = HAIRSTYLE_CATALOG.findIndex((s) => s.id === sid);
                        if (i >= 0) {
                          setIndex(i);
                          requestAnimationFrame(() => flatRef.current?.scrollToOffset({ offset: i * cardW }));
                        }
                      }}
                    >
                      {asset != null && <Image source={asset} style={styles.favThumb} contentFit="cover" />}
                      <Text numberOfLines={1} style={styles.favText}>
                        {style?.name ?? sid}
                      </Text>
                    </TouchableOpacity>
                  );
                }}
              />
            </View>
          )}

          {/* ONE-FACE DECK: same generic neutral head, only hair varies
              (Decision 5). v1 cards = approved exemplar head-focused frames
              (hairTemplateAssets swap point → generated head templates). */}
          <FlatList
            ref={flatRef}
            testID="hair-deck"
            data={HAIRSTYLE_CATALOG}
            keyExtractor={(s) => s.id}
            horizontal
            pagingEnabled
            showsHorizontalScrollIndicator={false}
            onMomentumScrollEnd={onMomentumEnd}
            getItemLayout={(_d, i) => ({ length: cardW, offset: cardW * i, index: i })}
            renderItem={({ item: style, index: i }) => {
              const asset = hairCardAsset(style.id, chipByStyle[style.id] ?? 'black', 0);
              const color = chipByStyle[style.id] ?? 'black';
              const favKey = `${style.id}@${color}`;
              const isFav = favKeys.includes(favKey);
              return (
                <View style={{ width: cardW }} testID={`hair-card-${style.id}`}>
                  <View style={[styles.card, { height: cardH }]}>
                    {asset != null && (
                      <Image source={asset} style={styles.cardImage} contentFit="cover" />
                    )}
                    <View style={styles.cardMeta}>
                      <Text style={styles.cardName}>{style.name}</Text>
                      <Text style={styles.cardDef} numberOfLines={2}>
                        {style.definition}
                      </Text>
                    </View>
                    <TouchableOpacity
                      testID={`hair-fav-btn-${style.id}`}
                      style={[styles.heartBtn, isFav && styles.heartBtnActive]}
                      onPress={() => toggleFavorite(style.id, color)}
                      accessibilityRole="button"
                      accessibilityLabel={isFav ? 'Unfavorite hairstyle' : 'Favorite hairstyle'}
                    >
                      <Text style={[styles.heartGlyph, isFav && styles.heartGlyphActive]}>{isFav ? '♥' : '♡'}</Text>
                    </TouchableOpacity>
                    {i === index && <View style={styles.pageDotActive} />}
                  </View>
                </View>
              );
            }}
          />

          {/* COLOR CHIPS (natural 8 only, Decision 6) + APPLY */}
          <View style={styles.bottomPanel}>
            <View style={styles.chipRow} testID="hair-color-chips">
              {HAIR_COLOR_PALETTE.map((c) => {
                const selected = c === activeColor;
                return (
                  <TouchableOpacity
                    key={c}
                    testID={`hair-chip-${c}`}
                    style={[styles.chip, selected && styles.chipSelected]}
                    onPress={() => selectChip(c)}
                    accessibilityRole="button"
                    accessibilityState={{ selected }}
                    accessibilityLabel={hairColorLabel(c)}
                  >
                    <Text style={[styles.chipLabel, selected && styles.chipLabelSelected]}>
                      {hairColorLabel(c)}
                    </Text>
                  </TouchableOpacity>
                );
              })}
            </View>

            {applyError && <Text style={styles.applyError} numberOfLines={2}>{applyError}</Text>}

            <TouchableOpacity
              testID="hair-apply-btn"
              style={[styles.applyBtn, phase === 'applying' && styles.applyBtnBusy]}
              onPress={() => void apply()}
              disabled={phase === 'applying'}
              activeOpacity={0.8}
              accessibilityRole="button"
              accessibilityLabel={`Apply ${activeStyle.name} in ${hairColorLabel(activeColor)}`}
            >
              {phase === 'applying' ? (
                <>
                  <ActivityIndicator size="small" color={STUDIO.inkOnLime} />
                  <Text style={styles.applyText}>{applyStatus}</Text>
                </>
              ) : (
                <Text style={styles.applyText}>
                  Apply · {activeStyle.name} · {hairColorLabel(activeColor)}
                </Text>
              )}
            </TouchableOpacity>
            <Text style={styles.deckHint}>
              Swipe for styles · {HAIR_PICKER_MARKER}
            </Text>
          </View>
        </>
      )}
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
  backBtn: {
    width: 38,
    height: 38,
    borderRadius: RADIUS.pill,
    backgroundColor: STUDIO.surface,
    borderWidth: 1,
    borderColor: STUDIO.borderHairline,
    alignItems: 'center',
    justifyContent: 'center',
  },
  backIcon: {
    width: 18,
    height: 18,
  },
  headerTitle: {
    fontSize: 22,
    fontWeight: '700',
    letterSpacing: -0.6,
    color: STUDIO.ink,
  },
  headerSpacer: {
    width: 38,
  },
  centerWrap: {
    flex: 1,
    alignItems: 'center',
    justifyContent: 'center',
    gap: SPACING.sm,
    paddingHorizontal: SPACING.xl,
  },
  centerTitle: {
    fontSize: 16,
    fontWeight: '600',
    color: STUDIO.ink,
    textAlign: 'center',
  },
  centerHint: {
    ...MONO_TEXT,
    fontSize: 11,
    color: STUDIO.inkMuted,
    textAlign: 'center',
  },
  retryBtn: {
    marginTop: SPACING.sm,
    paddingHorizontal: 20,
    paddingVertical: 10,
    borderRadius: RADIUS.pill,
    backgroundColor: STUDIO.ctaBg,
  },
  retryText: {
    color: STUDIO.ctaText,
    fontWeight: '700',
    fontSize: 14,
  },
  favStrip: {
    paddingHorizontal: SPACING.page,
    paddingBottom: SPACING.xs,
    flexDirection: 'row',
    alignItems: 'center',
    gap: SPACING.sm,
  },
  favStripLabel: {
    ...MONO_TEXT,
    fontSize: 10,
    fontWeight: '700',
    letterSpacing: 1,
    color: STUDIO.inkMuted,
  },
  favChip: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 6,
    paddingHorizontal: 8,
    paddingVertical: 4,
    borderRadius: RADIUS.pill,
    backgroundColor: STUDIO.surface,
    borderWidth: 1,
    borderColor: STUDIO.borderHairline,
  },
  favChipActive: {
    borderColor: STUDIO.accentLime,
    backgroundColor: STUDIO.accentSoft,
  },
  favThumb: {
    width: 20,
    height: 20,
    borderRadius: 10,
  },
  favText: {
    fontSize: 11.5,
    fontWeight: '600',
    color: STUDIO.ink,
    maxWidth: 90,
  },
  card: {
    marginHorizontal: SPACING.page,
    marginBottom: SPACING.sm,
    borderRadius: RADIUS.card,
    backgroundColor: STUDIO.surface,
    borderWidth: 1,
    borderColor: STUDIO.borderHairline,
    overflow: 'hidden',
  },
  cardImage: {
    ...StyleSheet.absoluteFillObject,
  },
  cardMeta: {
    position: 'absolute',
    left: 0,
    right: 0,
    bottom: 0,
    padding: SPACING.md,
    backgroundColor: STUDIO.cameraGlassBg,
  },
  cardName: {
    fontSize: 18,
    fontWeight: '700',
    color: STUDIO.ink,
    letterSpacing: -0.3,
  },
  cardDef: {
    fontSize: 12,
    color: STUDIO.inkSecondary,
    marginTop: 2,
  },
  heartBtn: {
    position: 'absolute',
    top: SPACING.sm,
    right: SPACING.sm,
    width: 40,
    height: 40,
    borderRadius: 20,
    backgroundColor: STUDIO.cameraGlassBg,
    borderWidth: 1,
    borderColor: STUDIO.borderHairline,
    alignItems: 'center',
    justifyContent: 'center',
  },
  heartBtnActive: {
    backgroundColor: STUDIO.accentLime,
    borderColor: STUDIO.accentBorder,
  },
  heartGlyph: {
    fontSize: 20,
    color: STUDIO.ink,
  },
  heartGlyphActive: {
    color: STUDIO.inkOnLime,
  },
  pageDotActive: {
    position: 'absolute',
    top: SPACING.sm,
    left: SPACING.sm,
    width: 8,
    height: 8,
    borderRadius: 4,
    backgroundColor: STUDIO.accentLime,
  },
  bottomPanel: {
    paddingHorizontal: SPACING.page,
    paddingBottom: SPACING.xl,
    gap: SPACING.xs,
  },
  chipRow: {
    flexDirection: 'row',
    flexWrap: 'wrap',
    gap: 6,
  },
  chip: {
    paddingHorizontal: 10,
    paddingVertical: 6,
    borderRadius: RADIUS.pill,
    backgroundColor: STUDIO.surface,
    borderWidth: 1,
    borderColor: STUDIO.borderHairline,
  },
  chipSelected: {
    backgroundColor: STUDIO.ctaBg,
    borderColor: STUDIO.ctaBorder,
  },
  chipLabel: {
    fontSize: 11.5,
    fontWeight: '600',
    color: STUDIO.inkSecondary,
  },
  chipLabelSelected: {
    color: STUDIO.ctaText,
    fontWeight: '700',
  },
  applyBtn: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'center',
    gap: SPACING.sm,
    marginTop: SPACING.xs,
    paddingVertical: 14,
    borderRadius: RADIUS.pill,
    backgroundColor: STUDIO.ctaBg,
    borderWidth: 1,
    borderColor: STUDIO.ctaBorder,
  },
  applyBtnBusy: {
    opacity: 0.85,
  },
  applyText: {
    color: STUDIO.ctaText,
    fontWeight: '700',
    fontSize: 15,
  },
  applyError: {
    fontSize: 11.5,
    color: STUDIO.danger,
    textAlign: 'center',
  },
  deckHint: {
    ...MONO_TEXT,
    fontSize: 10,
    color: STUDIO.inkMuted,
    textAlign: 'center',
  },
});
