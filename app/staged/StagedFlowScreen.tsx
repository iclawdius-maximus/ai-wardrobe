import React, { useCallback, useEffect, useRef, useState } from 'react';
import {
  ActivityIndicator,
  NativeScrollEvent,
  NativeSyntheticEvent,
  ScrollView,
  StyleSheet,
  useWindowDimensions,
  View,
} from 'react-native';
import { StageDots } from './components/StageDots';
import { StyleOnboardingModal } from './components/StyleOnboardingModal';
import { AvatarBuildStage } from './screens/AvatarBuildStage';
import { BodyCaptureStage } from './screens/BodyCaptureStage';
import { ClosetStage } from './screens/ClosetStage';
import { DigitizeStage } from './screens/DigitizeStage';
import { GarmentQueueScreen } from './screens/GarmentQueueScreen';
import { GarmentSnapStage } from './screens/GarmentSnapStage';
import { RevealStage } from './screens/RevealStage';
import { StylePreferencesScreen } from './screens/StylePreferencesScreen';
import { UserSettingsScreen } from './screens/UserSettingsScreen';
import { useWardrobe } from './state/wardrobeStore';
import { prewarmOnboardingPod } from './services/stagedPipeline';
import { useStyleOnboardingModal } from './services/useStyleOnboardingModal';
import { STUDIO } from './theme';
import type { OnboardingStageIndex } from './types';

/**
 * Staged First-Run Controller (Plan v1):
 * - First run: Horizontal paginated slider across 5 onboarding stages
 *   (S1 Body Capture -> S2 Avatar Build -> S3 Garment Snap -> S4 Digitize -> S5 Reveal)
 *   with top-center stage dots (`●○○○○`).
 * - After graduation (or returning session with cached avatar + garments):
 *   Stage 6 (`ClosetStage`) replaces the slider with persistent 3-tab navigation
 *   (`Closet` / `Favorites` / `Mirror`), using S5 as the compose view and S3->S4->S5
 *   as the add-garment loop.
 */
interface StagedFlowScreenProps {
  navigation?: {
    canGoBack?: () => boolean;
    goBack?: () => void;
  };
}

export function StagedFlowScreen({ navigation }: StagedFlowScreenProps = {}) {
  const { width } = useWindowDimensions();
  const scrollRef = useRef<ScrollView | null>(null);
  const {
    hydrated,
    avatar,
    garments,
    graduated,
    postGradView,
    stageIndex,
    maxUnlockedStage,
    setStageIndex,
    setPostGradView,
    subjectId,
    startAddAnotherGarment,
    openComposeReveal,
    returnToCloset,
    retakeBody,
    openSettings,
    openGarmentQueue,
    stylePrefs,
    onboardingStyleRecord,
    setOnboardingStyleRecord,
  } = useWardrobe();

  // STYLE ONBOARDING (Onboard v2): two-stage style-preferences overlay that
  // fires when body + first garment are both present (graduation condition).
  // Stage 1 = self prefs, stage 2 = partner prefs; finalize persists both
  // arrays on the USER record (user_style_preferences) and sets the
  // onboard_completed flag so it never re-shows. Stage 1 seeds from the
  // device-scope Style Prefs v1 pills (stylePrefs) when those exist — one-way
  // seed; the onboarding record is independent (merge semantics in
  // styleOnboarding.ts header). In-session stage state lives here; the
  // done-latch lives in useStyleOnboardingModal + the persisted flag.
  const [onboardStage, setOnboardStage] = useState<1 | 2>(1);
  const [onboardSelfDraft, setOnboardSelfDraft] = useState<string[]>(
    onboardingStyleRecord.selfStyleIds,
  );
  const [onboardPartnerDraft, setOnboardPartnerDraft] = useState<string[]>(
    onboardingStyleRecord.partnerStyleIds,
  );
  const onboarding = useStyleOnboardingModal(
    { avatar, garments },
    stylePrefs,
    subjectId,
  );
  const handleOnboardFinalize = useCallback(async () => {
    setOnboardingStyleRecord({
      selfStyleIds: onboardSelfDraft,
      partnerStyleIds: onboardPartnerDraft,
      onboardCompleted: true,
    });
    await onboarding.finalize(onboardSelfDraft, onboardPartnerDraft);
  }, [onboarding, onboardSelfDraft, onboardPartnerDraft, setOnboardingStyleRecord]);
  const handleOnboardSkip = useCallback(async () => {
    setOnboardingStyleRecord({
      selfStyleIds: [],
      partnerStyleIds: [],
      onboardCompleted: true,
    });
    await onboarding.skip();
  }, [onboarding, setOnboardingStyleRecord]);

  const goToStage = useCallback(
    (next: OnboardingStageIndex) => {
      console.log(`[staged:flow] goToStage ${stageIndex} → ${next}`);
      programmaticScrollRef.current = true;
      setStageIndex(next);
      scrollRef.current?.scrollTo({ x: next * width, animated: true });
    },
    [setStageIndex, width, stageIndex],
  );

  // Keep horizontal pager synced with programmatic stage changes
  useEffect(() => {
    if (!graduated && hydrated) {
      scrollRef.current?.scrollTo({ x: stageIndex * width, animated: true });
    }
  }, [stageIndex, width, graduated, hydrated]);

  // Onboarding preboot (J 2026-12-03): fire once when a non-graduated session
  // enters the slider so the RunPod bootstrap hides behind photo-taking time.
  // Fire-and-forget; engine throttles duplicates + idle countdown reaps unused pods.
  useEffect(() => {
    if (hydrated && !graduated) {
      prewarmOnboardingPod();
    }
  }, [hydrated, graduated]);

  // Ignore momentum-end during programmatic scrolls: goToStage sets stageIndex first,
  // then scrolls — the animated scroll's momentum-end would otherwise read the
  // pre-scroll position and snap the stage state (and app) back to the old page.
  const programmaticScrollRef = useRef(false);

  const handleMomentumScrollEnd = (e: NativeSyntheticEvent<NativeScrollEvent>) => {
    if (programmaticScrollRef.current) {
      programmaticScrollRef.current = false;
      console.log('[staged:flow] momentumScrollEnd: skipped (programmatic scroll)');
      return;
    }
    const rawIdx = Math.round(e.nativeEvent.contentOffset.x / Math.max(width, 1));
    const clamped = Math.max(0, Math.min(maxUnlockedStage, rawIdx)) as OnboardingStageIndex;
    if (clamped !== rawIdx) {
      console.log(`[staged:flow] momentumScrollEnd: clamped raw=${rawIdx} → ${clamped} (maxUnlocked=${maxUnlockedStage})`);
      scrollRef.current?.scrollTo({ x: clamped * width, animated: true });
    }
    if (clamped !== stageIndex) {
      console.log(`[staged:flow] momentumScrollEnd: stage ${stageIndex} → ${clamped}`);
      setStageIndex(clamped);
    }
  };

  if (!hydrated) {
    return (
      <View style={styles.boot}>
        <ActivityIndicator size="large" color={STUDIO.ink} />
      </View>
    );
  }

  // STYLE ONBOARDING (Onboard v2): hoisted modal element shared by BOTH app
  // shells. FIX (J 22:37): the graduated branch previously early-returned
  // before this modal mounted, so users who already had body+garment never
  // saw the flow. StyleOnboardingModal is an RN Modal (native overlay), so
  // mounting it in each branch's return is enough.
  const onboardModal = (
    <StyleOnboardingModal
      visible={onboarding.visible}
      selfIds={onboardSelfDraft}
      partnerIds={onboardPartnerDraft}
      stage={onboardStage}
      onSelectSelf={setOnboardSelfDraft}
      onSelectPartner={setOnboardPartnerDraft}
      onAdvance={() => setOnboardStage(2)}
      onComplete={handleOnboardFinalize}
      onSkip={handleOnboardSkip}
    />
  );

  // Graduated experience: Stage 6 Closet replaces the onboarding slider
  if (graduated) {
    if (postGradView === 'add_garment') {
      if (stageIndex === 3) {
        return (
          <DigitizeStage
            isActive
            onDigitized={() => openComposeReveal(undefined, null)}
            onCancelToSnap={() => setStageIndex(2)}
            onLeaveToCloset={returnToCloset}
          />
        );
      }
      return (
        <GarmentSnapStage
          isActive
          onGarmentConfirmed={() => setStageIndex(3)}
          onBackToCloset={returnToCloset}
        />
      );
    }

    if (postGradView === 'retake_body') {
      if (stageIndex === 1) {
        return (
          <AvatarBuildStage
            isActive
            onApproved={returnToCloset}
            onCancelToCapture={() => setStageIndex(0)}
            onKeepExistingPhoto={returnToCloset}
          />
        );
      }
      return (
        <BodyCaptureStage
          isActive
          onCaptureReady={() => setStageIndex(1)}
          onBack={returnToCloset}
          onKeepExistingPhoto={returnToCloset}
        />
      );
    }

    if (postGradView === 'style_preferences') {
      return (
        <StylePreferencesScreen
          onBack={() => setPostGradView('settings')}
          deviceSubjectId={subjectId}
        />
      );
    }

    if (postGradView === 'settings') {
      return (
        <UserSettingsScreen
          onBack={returnToCloset}
          onAvatarUpload={retakeBody}
          onOpenGarmentQueue={() => openGarmentQueue?.()}
          onOpenStylePreferences={() => setPostGradView('style_preferences')}
          stylePrefsCount={stylePrefs.length}
        />
      );
    }

    if (postGradView === 'garment_queue') {
      return (
        <GarmentQueueScreen
          onBack={() => (openSettings ? openSettings() : returnToCloset())}
        />
      );
    }

    if (postGradView === 'reveal') {
      return (
        <RevealStage
          isActive
          onAddAnotherGarment={startAddAnotherGarment}
          onBackToCloset={returnToCloset}
        />
      );
    }

    // Both 'closet' and 'mirror' render inside ClosetStage so the 3-tab bar persists
    return (
      <>
        {onboardModal}
        <ClosetStage />
      </>
    );
  }

  // First-run horizontal paginated slider (S1..S5)
  const overCamera = stageIndex === 0 || stageIndex === 2;
  const canGoBackFromOnboarding = Boolean(navigation?.canGoBack?.());

  return (
    <View style={styles.root}>
      <ScrollView
        ref={scrollRef}
        horizontal
        pagingEnabled
        showsHorizontalScrollIndicator={false}
        bounces={false}
        scrollEventThrottle={16}
        onMomentumScrollEnd={handleMomentumScrollEnd}
        keyboardShouldPersistTaps="handled"
      >
        <View style={[styles.page, { width }]}>
          <BodyCaptureStage
            isActive={stageIndex === 0}
            onCaptureReady={() => goToStage(1)}
            onBack={canGoBackFromOnboarding ? () => navigation?.goBack?.() : undefined}
            onKeepExistingPhoto={() => goToStage(2)}
          />
        </View>

        <View style={[styles.page, { width }]}>
          <AvatarBuildStage
            isActive={stageIndex === 1}
            onApproved={() => goToStage(2)}
            onCancelToCapture={() => goToStage(0)}
            onKeepExistingPhoto={() => goToStage(2)}
          />
        </View>

        <View style={[styles.page, { width }]}>
          <GarmentSnapStage
            isActive={stageIndex === 2}
            onGarmentConfirmed={() => goToStage(3)}
          />
        </View>

        <View style={[styles.page, { width }]}>
          <DigitizeStage
            isActive={stageIndex === 3}
            onDigitized={() => goToStage(4)}
            onCancelToSnap={() => goToStage(2)}
          />
        </View>

        <View style={[styles.page, { width }]}>
          <RevealStage
            isActive={stageIndex === 4}
            onAddAnotherGarment={() => goToStage(2)}
          />
        </View>
      </ScrollView>

        {/* STYLE ONBOARDING (Onboard v2) overlay — hoisted above and shared
         * with the graduated branch (mount-site fix, see onboardModal note). */}
      {onboardModal}
      <View style={styles.dotsOverlay} pointerEvents="box-none">
        <StageDots
          currentStage={stageIndex}
          maxUnlockedStage={maxUnlockedStage}
          onSelectStage={goToStage}
          overCamera={overCamera}
        />
      </View>
    </View>
  );
}

const styles = StyleSheet.create({
  root: {
    flex: 1,
    backgroundColor: STUDIO.bg,
  },
  boot: {
    flex: 1,
    backgroundColor: STUDIO.bg,
    alignItems: 'center',
    justifyContent: 'center',
  },
  page: {
    flex: 1,
  },
  dotsOverlay: {
    position: 'absolute',
    top: 52,
    left: 0,
    right: 0,
    alignItems: 'center',
  },
});
