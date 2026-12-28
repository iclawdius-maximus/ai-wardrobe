import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  ActivityIndicator,
  FlatList,
  Modal,
  ScrollView,
  StyleSheet,
  Text,
  TouchableOpacity,
  View,
  useWindowDimensions,
} from 'react-native';
import { Image } from 'expo-image';
import {
  ICON_CHEVRON_LEFT_INK,
  ICON_CHEVRON_RIGHT_INK,
} from './StudioIcons';
import { MONO_TEXT, RADIUS, SPACING, STUDIO } from '../theme';
import {
  FACE_SHAPE_META,
  FACE_SHAPE_OPTIONS,
  HAIR_TEXTURE_META,
  HAIR_TEXTURE_OPTIONS,
  countAnsweredHairQuestions,
  getQuestionnaireHairColors,
  isHairQuestionnaireComplete,
  type FaceShape,
  type HairQuestionnaireProfile,
  type HairTexture,
} from '../services/hairQuestionnaire';
import {
  FACE_SHAPES_GUIDE_IMAGE,
} from '../services/hairQuestionnaireAssets';
import {
  HAIR_GENERATE_BUTTON_LABEL,
  HAIR_GENERATE_PENDING_LABEL,
} from '../services/hairRenderGate';

export const HAIR_QUESTIONNAIRE_MARKER = 'Hair Questionnaire v1';

type QuestionnaireStepId = 'hair_color' | 'hair_texture' | 'face_shape';

interface QuestionnaireStep {
  id: QuestionnaireStepId;
  badge: string;
  title: string;
  subtitle: string;
}

const STEPS: QuestionnaireStep[] = [
  {
    id: 'hair_color',
    badge: 'STEP 1 / 3 · HAIR COLOR',
    title: 'Choose your hair color',
    subtitle: 'We generate your hairstyle headshots in this selected color.',
  },
  {
    id: 'hair_texture',
    badge: 'STEP 2 / 3 · HAIR TEXTURE',
    title: 'What is your hair texture?',
    subtitle: 'Tell us how your hair naturally falls so we can personalize your profile.',
  },
  {
    id: 'face_shape',
    badge: 'STEP 3 / 3 · FACE SHAPE',
    title: 'What is your face shape?',
    subtitle: 'Use the shape guide below to pick the closest match.',
  },
];

export interface HairQuestionnaireModalProps {
  visible: boolean;
  profile: HairQuestionnaireProfile;
  /** True when the user can immediately trigger headshot generation (signed in + avatar + 0 renders). */
  canGenerate: boolean;
  /** True while generation jobs are being enqueued. */
  isGenerating?: boolean;
  /** Optional initial step to land on when opened (0 = Q1, 1 = Q2, 2 = Q3). */
  initialStep?: 0 | 1 | 2;
  onSelectHairColor: (color: string) => void;
  onSelectHairTexture: (texture: HairTexture) => void;
  onSelectFaceShape: (faceShape: FaceShape) => void;
  /** Invoked ONLY when all 3 questions are answered and canGenerate is true. */
  onGenerate: () => void;
  /** Close/dismiss modal (or Save & continue when canGenerate is false). */
  onClose: () => void;
}

export function HairQuestionnaireModal({
  visible,
  profile,
  canGenerate,
  isGenerating = false,
  initialStep = 0,
  onSelectHairColor,
  onSelectHairTexture,
  onSelectFaceShape,
  onGenerate,
  onClose,
}: HairQuestionnaireModalProps) {
  const { width } = useWindowDimensions();
  const pageWidth = Math.max(width, 320);
  const [stepIndex, setStepIndex] = useState<number>(initialStep);
  const pagerRef = useRef<FlatList<QuestionnaireStep>>(null);

  const colorOptions = useMemo(() => getQuestionnaireHairColors(), []);
  const allAnswered = useMemo(() => isHairQuestionnaireComplete(profile), [profile]);
  const answeredCount = useMemo(() => countAnsweredHairQuestions(profile), [profile]);

  // Reset to requested initial step whenever modal opens.
  useEffect(() => {
    if (!visible) return;
    const clamped = Math.max(0, Math.min(STEPS.length - 1, initialStep));
    setStepIndex(clamped);
    requestAnimationFrame(() => {
      pagerRef.current?.scrollToOffset({
        offset: clamped * pageWidth,
        animated: false,
      });
    });
  }, [visible, initialStep, pageWidth]);

  const goToStep = useCallback(
    (nextIndex: number) => {
      const clamped = Math.max(0, Math.min(STEPS.length - 1, nextIndex));
      setStepIndex(clamped);
      pagerRef.current?.scrollToOffset({
        offset: clamped * pageWidth,
        animated: true,
      });
    },
    [pageWidth],
  );

  const onMomentumScrollEnd = useCallback(
    (e: { nativeEvent: { contentOffset: { x: number } } }) => {
      const next = Math.max(
        0,
        Math.min(STEPS.length - 1, Math.round(e.nativeEvent.contentOffset.x / pageWidth)),
      );
      setStepIndex(next);
    },
    [pageWidth],
  );

  const stepAnswered = useCallback(
    (id: QuestionnaireStepId): boolean => {
      if (id === 'hair_color') return Boolean(profile.hairColor);
      if (id === 'hair_texture') return Boolean(profile.hairTexture);
      return Boolean(profile.faceShape);
    },
    [profile.faceShape, profile.hairColor, profile.hairTexture],
  );

  if (!visible) return null;

  const isLastStep = stepIndex === STEPS.length - 1;
  const showGenerateCta = allAnswered && canGenerate;

  return (
    <Modal
      visible={visible}
      transparent
      animationType="slide"
      statusBarTranslucent
      onRequestClose={onClose}
    >
      <View style={styles.backdrop} testID="hair-questionnaire-modal">
        <View style={styles.sheet}>
          {/* Top chrome: grab handle, step dots, close */}
          <View style={styles.topBar}>
            <View style={styles.topBarSide}>
              {stepIndex > 0 ? (
                <TouchableOpacity
                  testID="hair-q-back-btn"
                  style={styles.topIconBtn}
                  onPress={() => goToStep(stepIndex - 1)}
                  accessibilityRole="button"
                  accessibilityLabel="Previous question"
                  hitSlop={{ top: 8, right: 8, bottom: 8, left: 8 }}
                >
                  <Image
                    source={{ uri: ICON_CHEVRON_LEFT_INK }}
                    style={styles.topIcon}
                    contentFit="contain"
                  />
                </TouchableOpacity>
              ) : (
                <View style={styles.topBarSpacer} />
              )}
            </View>

            <View style={styles.stepDotsRow} testID="hair-q-step-dots">
              {STEPS.map((s, idx) => {
                const active = idx === stepIndex;
                const done = stepAnswered(s.id);
                return (
                  <TouchableOpacity
                    key={s.id}
                    testID={`hair-q-dot-${idx}`}
                    onPress={() => goToStep(idx)}
                    style={[
                      styles.stepDot,
                      done && styles.stepDotDone,
                      active && styles.stepDotActive,
                    ]}
                    accessibilityRole="button"
                    accessibilityLabel={`Go to step ${idx + 1}: ${s.title}`}
                    hitSlop={{ top: 8, right: 6, bottom: 8, left: 6 }}
                  />
                );
              })}
            </View>

            <View style={[styles.topBarSide, styles.topBarSideRight]}>
              <TouchableOpacity
                testID="hair-q-close-btn"
                style={styles.closeBtn}
                onPress={onClose}
                accessibilityRole="button"
                accessibilityLabel="Close hair questionnaire"
                hitSlop={{ top: 8, right: 8, bottom: 8, left: 8 }}
              >
                <Text style={styles.closeBtnText}>Close</Text>
              </TouchableOpacity>
            </View>
          </View>

          {/* Swipeable horizontal pager across Q1 / Q2 / Q3 */}
          <FlatList
            ref={pagerRef}
            testID="hair-q-pager"
            data={STEPS}
            keyExtractor={(item) => item.id}
            horizontal
            pagingEnabled
            showsHorizontalScrollIndicator={false}
            onMomentumScrollEnd={onMomentumScrollEnd}
            getItemLayout={(_d, i) => ({
              length: pageWidth,
              offset: pageWidth * i,
              index: i,
            })}
            renderItem={({ item }) => (
              <ScrollView
                style={{ width: pageWidth }}
                contentContainerStyle={styles.pageContent}
                showsVerticalScrollIndicator={false}
                nestedScrollEnabled
                testID={`hair-q-page-${item.id}`}
              >
                <View style={styles.badgeRow}>
                  <View style={styles.stepBadge}>
                    <Text style={[styles.stepBadgeText, MONO_TEXT]}>{item.badge}</Text>
                  </View>
                  <View style={styles.markerBadge}>
                    <Text style={[styles.markerBadgeText, MONO_TEXT]}>
                      {answeredCount}/3 ANSWERED
                    </Text>
                  </View>
                </View>

                <Text style={styles.title}>{item.title}</Text>
                <Text style={styles.subtitle}>{item.subtitle}</Text>

                {/* Q1: Hair Color — selectable color circles for ALL catalog colors */}
                {item.id === 'hair_color' && (
                  <View style={styles.colorGrid} testID="hair-q1-color-grid">
                    {colorOptions.map((opt) => {
                      const selected = profile.hairColor === opt.id;
                      return (
                        <TouchableOpacity
                          key={opt.id}
                          testID={`hair-q1-color-${opt.id}`}
                          style={[styles.colorCell, selected && styles.colorCellSelected]}
                          onPress={() => onSelectHairColor(opt.id)}
                          activeOpacity={0.8}
                          accessibilityRole="button"
                          accessibilityState={{ selected }}
                          accessibilityLabel={`Hair color ${opt.label}${selected ? ', selected' : ''}`}
                        >
                          <View
                            style={[
                              styles.colorRing,
                              selected && styles.colorRingSelected,
                            ]}
                          >
                            <View
                              style={[
                                styles.colorCircle,
                                { backgroundColor: opt.swatchHex },
                                opt.isLight && styles.colorCircleLightBorder,
                              ]}
                            >
                              {selected && (
                                <Text
                                  style={[
                                    styles.colorCheck,
                                    opt.isLight && styles.colorCheckOnLight,
                                  ]}
                                >
                                  ✓
                                </Text>
                              )}
                            </View>
                          </View>
                          <Text
                            style={[
                              styles.colorLabel,
                              selected && styles.colorLabelSelected,
                            ]}
                            numberOfLines={1}
                          >
                            {opt.label}
                          </Text>
                        </TouchableOpacity>
                      );
                    })}
                  </View>
                )}

                {/* Q2: Hair Texture — straight / wavy / curly */}
                {item.id === 'hair_texture' && (
                  <View style={styles.optionList} testID="hair-q2-texture-list">
                    {HAIR_TEXTURE_OPTIONS.map((texture) => {
                      const meta = HAIR_TEXTURE_META[texture];
                      const selected = profile.hairTexture === texture;
                      return (
                        <TouchableOpacity
                          key={texture}
                          testID={`hair-q2-texture-${texture}`}
                          style={[styles.optionCard, selected && styles.optionCardSelected]}
                          onPress={() => onSelectHairTexture(texture)}
                          activeOpacity={0.85}
                          accessibilityRole="button"
                          accessibilityState={{ selected }}
                          accessibilityLabel={`Hair texture ${meta.label}${selected ? ', selected' : ''}`}
                        >
                          <View style={styles.optionTextBlock}>
                            <Text style={styles.optionTitle}>{meta.label}</Text>
                            <Text style={styles.optionDesc}>{meta.description}</Text>
                          </View>
                          <View
                            style={[
                              styles.radioOuter,
                              selected && styles.radioOuterSelected,
                            ]}
                          >
                            {selected && <View style={styles.radioInner} />}
                          </View>
                        </TouchableOpacity>
                      );
                    })}
                  </View>
                )}

                {/* Q3: Face Shape — explanatory diagram + 7 shape options */}
                {item.id === 'face_shape' && (
                  <View style={styles.faceShapeWrap} testID="hair-q3-face-shape-section">
                    <View style={styles.diagramCard}>
                      <Image
                        source={FACE_SHAPES_GUIDE_IMAGE}
                        style={styles.diagramImage}
                        contentFit="contain"
                        testID="hair-q3-face-shapes-guide"
                        accessibilityLabel="Face shapes visual guide showing oval, square, oblong, triangular, round, diamond, and heart"
                      />
                    </View>

                    <View style={styles.faceShapeGrid} testID="hair-q3-face-shape-options">
                      {FACE_SHAPE_OPTIONS.map((shape) => {
                        const meta = FACE_SHAPE_META[shape];
                        const selected = profile.faceShape === shape;
                        return (
                          <TouchableOpacity
                            key={shape}
                            testID={`hair-q3-face-shape-${shape}`}
                            style={[
                              styles.faceChip,
                              selected && styles.faceChipSelected,
                            ]}
                            onPress={() => onSelectFaceShape(shape)}
                            activeOpacity={0.85}
                            accessibilityRole="button"
                            accessibilityState={{ selected }}
                            accessibilityLabel={`Face shape ${meta.label}${selected ? ', selected' : ''}`}
                          >
                            <Text
                              style={[
                                styles.faceChipTitle,
                                selected && styles.faceChipTitleSelected,
                              ]}
                            >
                              {meta.label}
                            </Text>
                            <Text style={styles.faceChipCue} numberOfLines={2}>
                              {meta.cue}
                            </Text>
                          </TouchableOpacity>
                        );
                      })}
                    </View>
                  </View>
                )}
              </ScrollView>
            )}
          />

          {/* Bottom dock: swipe hint + gated Generate CTA */}
          <View style={styles.dock}>
            {showGenerateCta ? (
              <TouchableOpacity
                testID="hair-questionnaire-generate-btn"
                style={[styles.primaryBtn, isGenerating && styles.primaryBtnBusy]}
                onPress={onGenerate}
                disabled={isGenerating}
                activeOpacity={0.85}
                accessibilityRole="button"
                accessibilityLabel={
                  isGenerating ? HAIR_GENERATE_PENDING_LABEL : HAIR_GENERATE_BUTTON_LABEL
                }
              >
                {isGenerating ? (
                  <>
                    <ActivityIndicator size="small" color={STUDIO.inkOnLime} />
                    <Text style={styles.primaryBtnText}>{HAIR_GENERATE_PENDING_LABEL}</Text>
                  </>
                ) : (
                  <Text style={styles.primaryBtnText}>{HAIR_GENERATE_BUTTON_LABEL}</Text>
                )}
              </TouchableOpacity>
            ) : allAnswered ? (
              <TouchableOpacity
                testID="hair-questionnaire-done-btn"
                style={styles.primaryBtn}
                onPress={onClose}
                activeOpacity={0.85}
                accessibilityRole="button"
                accessibilityLabel="Save hair profile and continue"
              >
                <Text style={styles.primaryBtnText}>Save & continue</Text>
              </TouchableOpacity>
            ) : !isLastStep ? (
              <TouchableOpacity
                testID="hair-q-next-btn"
                style={styles.nextBtn}
                onPress={() => goToStep(stepIndex + 1)}
                activeOpacity={0.85}
                accessibilityRole="button"
                accessibilityLabel="Next question"
              >
                <Text style={styles.nextBtnText}>Next</Text>
                <Image
                  source={{ uri: ICON_CHEVRON_RIGHT_INK }}
                  style={styles.nextIcon}
                  contentFit="contain"
                />
              </TouchableOpacity>
            ) : (
              <View style={styles.lockedHintBox} testID="hair-q-incomplete-hint">
                <Text style={styles.lockedHintText}>
                  Answer all 3 questions ({answeredCount}/3) to unlock preview generation
                </Text>
              </View>
            )}

            <Text style={[styles.swipeHint, MONO_TEXT]}>
              Swipe left or right between questions · {HAIR_QUESTIONNAIRE_MARKER}
            </Text>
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
    justifyContent: 'flex-end',
  },
  sheet: {
    width: '100%',
    height: '92%',
    backgroundColor: STUDIO.sheetBg,
    borderTopLeftRadius: RADIUS.sheet,
    borderTopRightRadius: RADIUS.sheet,
    borderWidth: 1,
    borderColor: STUDIO.borderHairline,
    overflow: 'hidden',
    paddingTop: SPACING.sm,
  },
  topBar: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
    paddingHorizontal: SPACING.page,
    paddingBottom: SPACING.xs,
    minHeight: 40,
  },
  topBarSide: {
    width: 68,
    alignItems: 'flex-start',
  },
  topBarSideRight: {
    alignItems: 'flex-end',
  },
  topBarSpacer: {
    width: 34,
    height: 34,
  },
  topIconBtn: {
    width: 34,
    height: 34,
    borderRadius: RADIUS.pill,
    backgroundColor: STUDIO.surface,
    borderWidth: 1,
    borderColor: STUDIO.borderHairline,
    alignItems: 'center',
    justifyContent: 'center',
  },
  topIcon: {
    width: 16,
    height: 16,
  },
  stepDotsRow: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 8,
  },
  stepDot: {
    width: 8,
    height: 8,
    borderRadius: 4,
    backgroundColor: STUDIO.surfaceSubtle,
    borderWidth: 1,
    borderColor: STUDIO.borderHairline,
  },
  stepDotDone: {
    backgroundColor: STUDIO.accentSoft,
    borderColor: STUDIO.accentBorder,
  },
  stepDotActive: {
    width: 24,
    backgroundColor: STUDIO.accentLime,
    borderColor: STUDIO.accentBorder,
  },
  closeBtn: {
    paddingHorizontal: 10,
    paddingVertical: 6,
    borderRadius: RADIUS.pill,
    backgroundColor: STUDIO.surface,
    borderWidth: 1,
    borderColor: STUDIO.borderHairline,
  },
  closeBtnText: {
    fontSize: 12,
    fontWeight: '600',
    color: STUDIO.inkSecondary,
  },
  pageContent: {
    paddingHorizontal: SPACING.page,
    paddingTop: SPACING.xs,
    paddingBottom: SPACING.xl,
  },
  badgeRow: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: SPACING.xs,
    marginBottom: SPACING.sm,
  },
  stepBadge: {
    paddingHorizontal: SPACING.sm,
    paddingVertical: 4,
    borderRadius: RADIUS.xs,
    backgroundColor: STUDIO.accentSoft,
    borderWidth: 1,
    borderColor: STUDIO.accentBorder,
  },
  stepBadgeText: {
    fontSize: 10.5,
    fontWeight: '700',
    color: STUDIO.ink,
    letterSpacing: 0.4,
  },
  markerBadge: {
    paddingHorizontal: SPACING.sm,
    paddingVertical: 4,
    borderRadius: RADIUS.xs,
    backgroundColor: STUDIO.surface,
    borderWidth: 1,
    borderColor: STUDIO.borderHairline,
  },
  markerBadgeText: {
    fontSize: 10.5,
    fontWeight: '700',
    color: STUDIO.inkMuted,
    letterSpacing: 0.4,
  },
  title: {
    fontSize: 22,
    fontWeight: '800',
    color: STUDIO.ink,
    letterSpacing: -0.3,
  },
  subtitle: {
    fontSize: 13.5,
    lineHeight: 19,
    color: STUDIO.inkSecondary,
    marginTop: 4,
    marginBottom: SPACING.lg,
  },
  colorGrid: {
    flexDirection: 'row',
    flexWrap: 'wrap',
    justifyContent: 'space-between',
    rowGap: SPACING.md,
  },
  colorCell: {
    width: '23.5%',
    alignItems: 'center',
    paddingVertical: SPACING.sm,
    paddingHorizontal: 4,
    borderRadius: RADIUS.md,
    borderWidth: 1,
    borderColor: 'transparent',
  },
  colorCellSelected: {
    backgroundColor: STUDIO.accentSoft,
    borderColor: STUDIO.accentBorder,
  },
  colorRing: {
    width: 60,
    height: 60,
    borderRadius: 30,
    padding: 3,
    alignItems: 'center',
    justifyContent: 'center',
    borderWidth: 2,
    borderColor: 'transparent',
  },
  colorRingSelected: {
    borderColor: STUDIO.accentLime,
  },
  colorCircle: {
    width: 50,
    height: 50,
    borderRadius: 25,
    alignItems: 'center',
    justifyContent: 'center',
    borderWidth: 1,
    borderColor: 'rgba(17, 20, 24, 0.14)',
  },
  colorCircleLightBorder: {
    borderColor: 'rgba(17, 20, 24, 0.28)',
  },
  colorCheck: {
    color: '#FFFFFF',
    fontSize: 18,
    fontWeight: '800',
  },
  colorCheckOnLight: {
    color: STUDIO.ink,
  },
  colorLabel: {
    marginTop: 6,
    fontSize: 12,
    fontWeight: '600',
    color: STUDIO.inkSecondary,
    textAlign: 'center',
  },
  colorLabelSelected: {
    color: STUDIO.ink,
    fontWeight: '700',
  },
  optionList: {
    gap: SPACING.sm,
  },
  optionCard: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
    padding: SPACING.md,
    borderRadius: RADIUS.card,
    backgroundColor: STUDIO.surface,
    borderWidth: 1,
    borderColor: STUDIO.borderHairline,
    gap: SPACING.sm,
  },
  optionCardSelected: {
    backgroundColor: STUDIO.accentSoft,
    borderColor: STUDIO.accentLime,
    borderWidth: 2,
  },
  optionTextBlock: {
    flex: 1,
    gap: 3,
  },
  optionTitle: {
    fontSize: 16,
    fontWeight: '700',
    color: STUDIO.ink,
  },
  optionDesc: {
    fontSize: 12.5,
    lineHeight: 17,
    color: STUDIO.inkSecondary,
  },
  radioOuter: {
    width: 24,
    height: 24,
    borderRadius: 12,
    borderWidth: 2,
    borderColor: STUDIO.borderStrong,
    alignItems: 'center',
    justifyContent: 'center',
    backgroundColor: STUDIO.surface,
  },
  radioOuterSelected: {
    borderColor: STUDIO.accentBorder,
    backgroundColor: STUDIO.accentLime,
  },
  radioInner: {
    width: 8,
    height: 8,
    borderRadius: 4,
    backgroundColor: STUDIO.inkOnLime,
  },
  faceShapeWrap: {
    gap: SPACING.md,
  },
  diagramCard: {
    width: '100%',
    height: 196,
    borderRadius: RADIUS.card,
    backgroundColor: STUDIO.surface,
    borderWidth: 1,
    borderColor: STUDIO.borderHairline,
    overflow: 'hidden',
    padding: SPACING.xs,
    alignItems: 'center',
    justifyContent: 'center',
  },
  diagramImage: {
    width: '100%',
    height: '100%',
  },
  faceShapeGrid: {
    flexDirection: 'row',
    flexWrap: 'wrap',
    justifyContent: 'space-between',
    rowGap: SPACING.sm,
  },
  faceChip: {
    width: '48.5%',
    padding: SPACING.sm,
    borderRadius: RADIUS.md,
    backgroundColor: STUDIO.surface,
    borderWidth: 1,
    borderColor: STUDIO.borderHairline,
    gap: 2,
  },
  faceChipSelected: {
    backgroundColor: STUDIO.accentSoft,
    borderColor: STUDIO.accentLime,
    borderWidth: 2,
  },
  faceChipTitle: {
    fontSize: 14,
    fontWeight: '700',
    color: STUDIO.ink,
  },
  faceChipTitleSelected: {
    color: STUDIO.ink,
  },
  faceChipCue: {
    fontSize: 11,
    lineHeight: 14.5,
    color: STUDIO.inkSecondary,
  },
  dock: {
    paddingHorizontal: SPACING.page,
    paddingTop: SPACING.sm,
    paddingBottom: SPACING.lg,
    borderTopWidth: 1,
    borderTopColor: STUDIO.borderHairline,
    backgroundColor: STUDIO.glassBg,
    gap: SPACING.xs,
  },
  primaryBtn: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'center',
    gap: SPACING.sm,
    paddingVertical: 14,
    borderRadius: RADIUS.pill,
    backgroundColor: STUDIO.ctaBg,
    borderWidth: 1,
    borderColor: STUDIO.ctaBorder,
  },
  primaryBtnBusy: {
    opacity: 0.85,
  },
  primaryBtnText: {
    fontSize: 15,
    fontWeight: '700',
    color: STUDIO.ctaText,
  },
  nextBtn: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'center',
    gap: 6,
    paddingVertical: 14,
    borderRadius: RADIUS.pill,
    backgroundColor: STUDIO.surface,
    borderWidth: 1,
    borderColor: STUDIO.borderStrong,
  },
  nextBtnText: {
    fontSize: 15,
    fontWeight: '700',
    color: STUDIO.ink,
  },
  nextIcon: {
    width: 16,
    height: 16,
  },
  lockedHintBox: {
    paddingVertical: 12,
    paddingHorizontal: SPACING.md,
    borderRadius: RADIUS.pill,
    backgroundColor: STUDIO.ctaDisabledBg,
    alignItems: 'center',
  },
  lockedHintText: {
    fontSize: 13,
    fontWeight: '600',
    color: STUDIO.ctaDisabledText,
    textAlign: 'center',
  },
  swipeHint: {
    fontSize: 10,
    color: STUDIO.inkMuted,
    textAlign: 'center',
    letterSpacing: 0.3,
  },
});
