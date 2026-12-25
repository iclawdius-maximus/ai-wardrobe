import React, { useMemo, useState } from 'react';
import {
  Modal,
  ScrollView,
  StyleSheet,
  Text,
  TouchableOpacity,
  View,
} from 'react-native';
import { Image } from 'expo-image';
import {
  ICON_CHEVRON_LEFT_INK,
  ICON_CHEVRON_RIGHT_INK,
} from '../components/StudioIcons';
import { MONO_TEXT, RADIUS, SPACING, STUDIO } from '../theme';
import { STYLE_CATALOG, type StyleCatalogEntry } from '../services/styleCatalog';
import { EXEMPLAR_REQUIRE } from '../services/exemplarAssetMap';

/**
 * Style Onboarding modal (Onboard v2) — two sequential stages:
 *   1. "What styles do you enjoy wearing?"       (self preferences)
 *   2. "What style preferences do you enjoy in partners?" (partner prefs)
 *
 * Per-stage UI: vertically scrolling list of ALL 33 catalog styles; each row
 * carries a horizontally scrolling exemplar carousel (approved exemplars,
 * falling back to unrated when the approved list has < 2 images, placeholder
 * tile when a style has no usable images), the style name + identity line
 * (an examination of what the style includes) plus its first cue as subtle
 * secondary text, and a tap-to-include affordance (whole row + heart affordance;
 * selected = lime fill/border). Multi-select, no required minimum, and each
 * stage carries an explicit Skip.
 *
 * Visible OTA delivery marker: 'Onboard v2' (dev/device proof of update).
 */
export const STYLE_ONBOARDING_MARKER = 'Onboard v2';

export interface StyleOnboardingModalProps {
  visible: boolean;
  /** Selected self ids from stage 1 (carried into stage 2's state). */
  selfIds: string[];
  partnerIds: string[];
  stage: 1 | 2;
  onSelectSelf: (ids: string[]) => void;
  onSelectPartner: (ids: string[]) => void;
  /** Stage 1 → advance to stage 2. */
  onAdvance: () => void;
  /** Stage 2 → persist + close. */
  onComplete: () => void;
  /** Explicit skip (either stage) — latches done without persisting arrays. */
  onSkip: () => void;
}

/** Resolve the image list for a style's carousel. Returns entries pairs
 * (file path, bundled module number from the static require map) so expo-image
 * gets real bundled assets rather than unresolved relative paths. */
export function exemplarUrisFor(entry: StyleCatalogEntry): string[] {
  const approved = entry.exemplars.map((e) => e.file).filter(Boolean);
  if (approved.length >= 2) return approved;
  const unrated = (entry.unrated ?? [])
    .filter((e) => e.curator_vote !== 'reject')
    .map((e) => e.file)
    .filter(Boolean);
  const merged = [...approved, ...unrated];
  if (merged.length >= 2) return merged;
  return approved.length > 0 ? approved : [];
}

function StyleExemplarCarousel({ entry }: { entry: StyleCatalogEntry }) {
  const uris = useMemo(() => {
    // Pair each resolved file path with its bundled module from the generated
    // static require map; only images that Metro bundled are rendered.
    const files = exemplarUrisFor(entry);
    const bundled: number[] = [];
    files.forEach((file, idx) => {
      const mod = EXEMPLAR_REQUIRE[`${entry.id}@${idx}`];
      if (typeof mod === 'number') bundled.push(mod);
    });
    return bundled;
  }, [entry]);
  if (uris.length === 0) {
    // Placeholder tile: hairline drafting-grid square, studio convention.
    return (
      <View
        style={styles.exemplarPlaceholder}
        testID={`style-exemplar-placeholder-${entry.id}`}
      >
        <Text style={[styles.exemplarPlaceholderText, MONO_TEXT]}>NO IMAGERY</Text>
      </View>
    );
  }
  return (
    <ScrollView
      horizontal
      showsHorizontalScrollIndicator={false}
      scrollEventThrottle={16}
      nestedScrollEnabled
      style={styles.carousel}
      contentContainerStyle={styles.carouselContent}
      testID={`style-carousel-${entry.id}`}
    >
      {uris.map((mod, idx) => (
        <Image
          key={`${entry.id}-${idx}`}
          source={mod as unknown as { uri: string }}
          style={styles.exemplarImage}
          contentFit="cover"
          recyclingKey={`${entry.id}-${idx}`}
          placeholder={null}
        />
      ))}
    </ScrollView>
  );
}

function StageHeader({ stage }: { stage: 1 | 2 }) {
  const title =
    stage === 1
      ? 'What styles do you enjoy wearing?'
      : 'What style preferences do you enjoy in partners?';
  return (
    <>
      <View style={styles.stageChipRow}>
        <View style={styles.stageChip}>
          <Text style={[styles.stageChipText, MONO_TEXT]}>
            {stage === 1 ? 'STEP 1 / 2 · YOUR STYLES' : 'STEP 2 / 2 · PARTNER STYLES'}
          </Text>
        </View>
        <View style={styles.markerChip}>
          <Text style={[styles.markerChipText, MONO_TEXT]}>{STYLE_ONBOARDING_MARKER}</Text>
        </View>
      </View>
      <Text style={styles.title}>{title}</Text>
      <Text style={styles.subtitle}>
        Tap any style to include it — choose as many as you like, or none at all.
      </Text>
    </>
  );
}

export function StyleOnboardingModal({
  visible,
  selfIds,
  partnerIds,
  stage,
  onSelectSelf,
  onSelectPartner,
  onAdvance,
  onComplete,
  onSkip,
}: StyleOnboardingModalProps) {
  const selected = stage === 1 ? selfIds : partnerIds;
  const toggle = (styleId: string) => {
    if (selected.includes(styleId)) {
      const next = selected.filter((id) => id !== styleId);
      if (stage === 1) onSelectSelf(next);
      else onSelectPartner(next);
    } else {
      const next = [...selected, styleId];
      if (stage === 1) onSelectSelf(next);
      else onSelectPartner(next);
    }
  };

  const advance = () => {
    if (stage === 1) onAdvance();
    else onComplete();
  };

  if (!visible) return null;

  return (
    <Modal
      visible={visible}
      transparent
      animationType="fade"
      statusBarTranslucent
      onRequestClose={onSkip}
    >
      <View style={styles.backdrop} testID="style-onboarding-modal">
        <View style={styles.sheet}>
          {/* Frosted grab handle + back control (stage 2 returns to stage 1) */}
          <View style={styles.handleRow} pointerEvents="box-none">
            {stage === 2 ? (
              <TouchableOpacity
                testID="style-onboard-back-btn"
                style={styles.backBtn}
                onPress={onAdvance}
                accessibilityRole="button"
                accessibilityLabel={`Back to stage 1: your own styles`}
                hitSlop={{ top: 8, right: 8, bottom: 8, left: 8 }}
              >
                <Image
                  source={{ uri: ICON_CHEVRON_LEFT_INK }}
                  style={styles.backIcon}
                  contentFit="contain"
                />
                <Text style={styles.backText}>Your styles</Text>
              </TouchableOpacity>
            ) : (
              <View style={styles.handle} />
            )}
          </View>

          <ScrollView
            style={styles.bodyScroll}
            contentContainerStyle={styles.bodyContent}
            showsVerticalScrollIndicator={false}
            testID="style-onboard-list"
          >
            <StageHeader stage={stage} />

            {STYLE_CATALOG.map((entry) => {
              const isEnabled = selected.includes(entry.id);
              return (
                <TouchableOpacity
                  key={entry.id}
                  testID={`style-row-${entry.id}`}
                  style={[styles.row, isEnabled && styles.rowEnabled]}
                  onPress={() => toggle(entry.id)}
                  activeOpacity={0.85}
                  accessibilityRole="button"
                  accessibilityState={{ selected: isEnabled }}
                  accessibilityLabel={`${entry.name}${isEnabled ? ', selected' : ''}`}
                >
                  <StyleExemplarCarousel entry={entry} />

                  <View style={styles.rowTextBlock}>
                    <View style={styles.rowTitleRow}>
                      <Text style={[styles.rowName, isEnabled && styles.rowNameEnabled]} numberOfLines={1}>
                        {entry.name}
                      </Text>
                      {/* Heart/select affordance — lime filled when included */}
                      <View
                        style={[styles.heart, isEnabled && styles.heartEnabled]}
                        testID={`style-heart-${entry.id}`}
                      >
                        <Text style={[styles.heartGlyph, isEnabled && styles.heartGlyphEnabled]}>
                          ♡
                        </Text>
                      </View>
                    </View>
                    <Text style={styles.rowIdentity} numberOfLines={2}>
                      {entry.identity}
                    </Text>
                    {entry.cues.length > 0 && (
                      <Text style={styles.rowCue} numberOfLines={1}>
                        {entry.cues[0]}
                      </Text>
                    )}
                  </View>
                </TouchableOpacity>
              );
            })}
          </ScrollView>

          {/* Bottom dock: skip ghost + lime confirm */}
          <View style={styles.dock}>
            <TouchableOpacity
              testID="style-onboard-skip-btn"
              style={styles.skipBtn}
              onPress={onSkip}
              accessibilityRole="button"
              accessibilityLabel="Skip style onboarding"
            >
              <Text style={styles.skipText}>Skip</Text>
            </TouchableOpacity>
            <TouchableOpacity
              testID="style-onboard-confirm-btn"
              style={styles.confirmBtn}
              onPress={advance}
              activeOpacity={0.85}
              accessibilityRole="button"
              accessibilityLabel={stage === 1 ? 'Continue to partner styles' : 'Save style preferences'}
            >
              <Text style={styles.confirmText}>
                {stage === 1 ? 'Next' : 'Save preferences'}
              </Text>
              <Image
                source={{ uri: ICON_CHEVRON_RIGHT_INK }}
                style={styles.confirmIcon}
                contentFit="contain"
              />
            </TouchableOpacity>
          </View>
        </View>
      </View>
    </Modal>
  );
}

const styles = StyleSheet.create({
  backdrop: {
    flex: 1,
    backgroundColor: STUDIO.modalBackdrop,
    alignItems: 'center',
    justifyContent: 'flex-end',
  },
  sheet: {
    width: '100%',
    height: '94%',
    backgroundColor: STUDIO.sheetBg,
    borderTopLeftRadius: RADIUS.sheet,
    borderTopRightRadius: RADIUS.sheet,
    borderWidth: 1,
    borderColor: STUDIO.borderHairline,
    overflow: 'hidden',
    paddingTop: SPACING.sm,
  },
  handleRow: {
    alignItems: 'center',
    height: 30,
    justifyContent: 'center',
    paddingHorizontal: SPACING.page,
  },
  handle: {
    width: 44,
    height: 4,
    borderRadius: 2,
    backgroundColor: STUDIO.inkMuted,
    opacity: 0.5,
  },
  backBtn: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 4,
  },
  backIcon: {
    width: 18,
    height: 18,
  },
  backText: {
    fontSize: 13,
    fontWeight: '600',
    color: STUDIO.ink,
  },
  bodyScroll: {
    flex: 1,
  },
  bodyContent: {
    paddingHorizontal: SPACING.page,
    paddingBottom: SPACING.xl,
  },
  stageChipRow: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: SPACING.xs,
    paddingTop: SPACING.sm,
    paddingBottom: SPACING.sm,
  },
  stageChip: {
    paddingHorizontal: SPACING.sm,
    paddingVertical: 4,
    borderRadius: RADIUS.xs,
    backgroundColor: STUDIO.accentSoft,
    borderWidth: 1,
    borderColor: STUDIO.accentBorder,
  },
  stageChipText: {
    fontSize: 11,
    fontWeight: '700',
    color: STUDIO.ink,
    letterSpacing: 0.4,
  },
  markerChip: {
    paddingHorizontal: SPACING.sm,
    paddingVertical: 4,
    borderRadius: RADIUS.xs,
    backgroundColor: STUDIO.surface,
    borderWidth: 1,
    borderColor: STUDIO.borderHairline,
  },
  markerChipText: {
    fontSize: 11,
    fontWeight: '700',
    color: STUDIO.inkMuted,
    letterSpacing: 0.4,
  },
  title: {
    fontSize: 22,
    fontWeight: '800',
    color: STUDIO.ink,
    letterSpacing: 0.2,
  },
  subtitle: {
    fontSize: 13,
    color: STUDIO.inkSecondary,
    paddingTop: 4,
    paddingBottom: SPACING.md,
  },
  row: {
    borderRadius: RADIUS.card,
    backgroundColor: STUDIO.surface,
    borderWidth: 1,
    borderColor: STUDIO.borderHairline,
    padding: SPACING.sm,
    marginBottom: SPACING.sm,
  },
  rowEnabled: {
    backgroundColor: STUDIO.accentSoft,
    borderColor: STUDIO.accentLime,
    borderWidth: 2,
  },
  carousel: {
    height: 132,
  },
  carouselContent: {
    gap: SPACING.xs,
  },
  exemplarImage: {
    width: 176,
    height: 132,
    borderRadius: RADIUS.sm,
    backgroundColor: STUDIO.surfaceSubtle,
  },
  exemplarPlaceholder: {
    width: 176,
    height: 132,
    borderRadius: RADIUS.sm,
    backgroundColor: STUDIO.surfaceSubtle,
    borderWidth: 1,
    borderColor: STUDIO.borderHairline,
    alignItems: 'center',
    justifyContent: 'center',
  },
  exemplarPlaceholderText: {
    fontSize: 10,
    fontWeight: '700',
    color: STUDIO.inkMuted,
    letterSpacing: 0.6,
  },
  rowTextBlock: {
    paddingTop: SPACING.xs,
    gap: 3,
  },
  rowTitleRow: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
  },
  rowName: {
    flexShrink: 1,
    fontSize: 15,
    fontWeight: '700',
    color: STUDIO.ink,
    letterSpacing: 0.2,
  },
  rowNameEnabled: {
    color: STUDIO.ink,
  },
  heart: {
    width: 30,
    height: 30,
    borderRadius: RADIUS.pill,
    alignItems: 'center',
    justifyContent: 'center',
    borderWidth: 1,
    borderColor: STUDIO.borderHairline,
    backgroundColor: STUDIO.surface,
    marginLeft: SPACING.xs,
  },
  heartGlyph: {
    fontSize: 15,
    color: STUDIO.inkMuted,
    marginTop: -1,
  },
  heartEnabled: {
    backgroundColor: STUDIO.accentLime,
    borderColor: STUDIO.accentLime,
  },
  heartGlyphEnabled: {
    color: STUDIO.inkOnLime,
    fontWeight: '800',
  },
  rowIdentity: {
    fontSize: 12,
    lineHeight: 16,
    color: STUDIO.inkSecondary,
  },
  rowCue: {
    fontSize: 11,
    lineHeight: 14,
    color: STUDIO.inkMuted,
  },
  dock: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: SPACING.sm,
    paddingHorizontal: SPACING.page,
    paddingVertical: SPACING.md,
    borderTopWidth: 1,
    borderTopColor: STUDIO.borderHairline,
    backgroundColor: STUDIO.glassBg,
  },
  skipBtn: {
    flex: 1,
    paddingVertical: 14,
    borderRadius: RADIUS.pill,
    borderWidth: 1,
    borderColor: STUDIO.borderHairline,
    backgroundColor: STUDIO.surface,
    alignItems: 'center',
  },
  skipText: {
    fontSize: 14,
    fontWeight: '600',
    color: STUDIO.inkSecondary,
  },
  confirmBtn: {
    flex: 2.2,
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'center',
    gap: 6,
    paddingVertical: 14,
    borderRadius: RADIUS.pill,
    backgroundColor: STUDIO.ctaBg,
    borderWidth: 1,
    borderColor: STUDIO.ctaBorder,
  },
  confirmText: {
    fontSize: 15,
    fontWeight: '700',
    color: STUDIO.ctaText,
  },
  confirmIcon: {
    width: 16,
    height: 16,
    // Chevron rides on lime — recolored via stroke ink
    tintColor: STUDIO.ctaText,
  },
});
