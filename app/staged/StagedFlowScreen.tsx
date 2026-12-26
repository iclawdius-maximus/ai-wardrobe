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
import { HairstylePickerScreen } from './screens/HairstylePickerScreen';
import { BodyMeasurementsScreen } from './screens/BodyMeasurementsScreen';
import LoginScreen from '../auth/LoginScreen';
import SignUpScreen from '../auth/SignUpScreen';
import { useOptionalAuth } from '../../lib/authContext';
import { shouldGateGarmentUpload } from './services/authGate';
import { loadHairPrefs } from './services/hairPreferences';
import {
  formatBodyMeasurementsSummary,
  loadBodyMeasurements,
} from './services/bodyMeasurements';
import { HAIRSTYLE_CATALOG } from './services/hairstyleCatalog';

/** Settings-row label lookups (catalog ids → human labels; mirror of
 * hairstyleCatalog.hairColorLabel kept inline to avoid StagedFlowScreen
 * importing a React Native module chain it doesn't otherwise need). */
const HAIRSTYLE_NAME_BY_ID: Record<string, string> = Object.fromEntries(
  HAIRSTYLE_CATALOG.map((s) => [s.id, s.name]),
);
const HAIR_COLOR_LABELS: Record<string, string> = {
  black: 'Black',
  dark_brown: 'Dark Brown',
  chestnut: 'Chestnut',
  blonde: 'Blonde',
  auburn: 'Auburn',
  gray: 'Gray',
  silver: 'Silver',
  platinum: 'Platinum',
};
void HAIR_COLOR_LABELS;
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
    bodyMeasurements,
    setBodyMeasurements,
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

  // HAIRSTYLES v1.1: the Settings row detail shows the current hairstyle +
  // color once set ('Not set' otherwise). Loaded from user_hair_preferences
  // on settings entry (cheap single-row read; AsyncStorage mirror fallback).
  // Load failure never changes the row — the picker opens unconditionally
  // (apply-time segmentation owns render readiness now).
  const [hairPrefLabel, setHairPrefLabel] = useState('');
  const [bodyMeasurementsLabel, setBodyMeasurementsLabel] = useState('');
  const [accountMode, setAccountMode] = useState<'login' | 'signup'>('login');
  const [accountReturnView, setAccountReturnView] = useState<
    'settings' | 'hairstyles' | 'closet' | 'add_garment'
  >('settings');
  const [accountGatePrompt, setAccountGatePrompt] = useState<string | null>(null);
  const [accountInitialEmail, setAccountInitialEmail] = useState<string>('');
  const [accountNotice, setAccountNotice] = useState<string | null>(null);
  const { user: authUser } = useOptionalAuth();
  const openAccountFrom = useCallback(
    (
      from: 'settings' | 'hairstyles' | 'closet' | 'add_garment',
      mode: 'login' | 'signup' = 'login',
      prompt: string | null = null,
    ) => {
      setAccountReturnView(from);
      setAccountMode(mode);
      setAccountGatePrompt(prompt);
      setAccountNotice(null);
      setPostGradView('account');
    },
    [setPostGradView],
  );

  // Auth Gate v1 (Requirement 1): attempting a garment upload while signed out
  // AND already having >=1 garment redirects to sign-in; after successful sign-in
  // or registration, returns the user directly to continue the upload. First
  // anonymous upload (garments.length === 0) remains ungated.
  const handleAddGarmentAttempt = useCallback(() => {
    if (
      shouldGateGarmentUpload({
        isAuthenticated: Boolean(authUser),
        garmentCount: garments.length,
      })
    ) {
      openAccountFrom(
        'add_garment',
        'login',
        'Sign in or create an account to upload more garments and save your avatar & closet.',
      );
      return;
    }
    if (graduated) {
      startAddAnotherGarment();
    } else {
      goToStage(2);
    }
  }, [authUser, garments.length, graduated, openAccountFrom, startAddAnotherGarment, goToStage]);

  const handleAccountSuccess = useCallback(() => {
    setAccountGatePrompt(null);
    setAccountNotice(null);
    if (accountReturnView === 'add_garment') {
      if (graduated) {
        startAddAnotherGarment();
      } else {
        setPostGradView('closet');
        goToStage(2);
      }
      return;
    }
    setPostGradView(accountReturnView);
  }, [accountReturnView, graduated, startAddAnotherGarment, setPostGradView, goToStage]);

  const handleAccountBack = useCallback(() => {
    setAccountGatePrompt(null);
    setAccountNotice(null);
    if (accountReturnView === 'add_garment') {
      setPostGradView('closet');
      return;
    }
    setPostGradView(accountReturnView);
  }, [accountReturnView, setPostGradView]);
  useEffect(() => {
    if (postGradView !== 'settings' || !hydrated) return;
    let mounted = true;
    (async () => {
      try {
        const prefs = await loadHairPrefs(subjectId);
        if (mounted) {
          const styleName = prefs.hairstyleId
            ? HAIRSTYLE_NAME_BY_ID[prefs.hairstyleId] ?? prefs.hairstyleId
            : '';
          const colorLabel = prefs.hairColor ? HAIR_COLOR_LABELS[prefs.hairColor] ?? prefs.hairColor : '';
          setHairPrefLabel([styleName, colorLabel].filter(Boolean).join(' · '));
        }
      } catch {
        if (mounted) setHairPrefLabel('');
      }
      try {
        const meas = await loadBodyMeasurements(subjectId);
        if (mounted) {
          setBodyMeasurements?.(meas);
          setBodyMeasurementsLabel(formatBodyMeasurementsSummary(meas));
        }
      } catch {
        if (mounted) {
          setBodyMeasurementsLabel(
            bodyMeasurements ? formatBodyMeasurementsSummary(bodyMeasurements) : '',
          );
        }
      }
    })();
    return () => {
      mounted = false;
    };
  }, [postGradView, hydrated, subjectId, authUser?.id]);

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

  // Account sign-in / sign-up screen works in BOTH graduated and pre-graduation
  // flows (e.g. onboarding 2nd-garment upload gate or Settings / Closet / Favorites CTA).
  if (postGradView === 'account') {
    if (accountMode === 'signup') {
      return (
        <SignUpScreen
          onBack={handleAccountBack}
          onSwitchToLogin={() => setAccountMode('login')}
          onSuccess={handleAccountSuccess}
          onSignedUp={(signedUpEmail) => {
            setAccountInitialEmail(signedUpEmail);
            setAccountNotice(
              'Account created! Confirm your email, then sign in to migrate your data and continue.',
            );
            setAccountMode('login');
          }}
          gatePrompt={accountGatePrompt}
        />
      );
    }
    return (
      <LoginScreen
        onBack={handleAccountBack}
        onSuccess={handleAccountSuccess}
        onSwitchToSignUp={() => {
          setAccountNotice(null);
          setAccountMode('signup');
        }}
        initialEmail={accountInitialEmail}
        gatePrompt={accountGatePrompt}
        noticeMessage={accountNotice}
      />
    );
  }

  // Hairstyles & Settings work in BOTH graduated and pre-graduation flows so
  // returning/newly signed-in accounts without an avatar yet can reach Settings
  // and verify their Hairstyles deck cleanly.
  if (!graduated && postGradView === 'hairstyles') {
    return (
      <HairstylePickerScreen
        onBack={() => setPostGradView('settings')}
        onOpenAccount={() => openAccountFrom('hairstyles')}
        subjectId={subjectId}
        avatar={avatar}
      />
    );
  }

  if (!graduated && postGradView === 'settings') {
    return (
      <UserSettingsScreen
        onBack={() => setPostGradView('closet')}
        onAvatarUpload={() => setPostGradView('closet')}
        onOpenGarmentQueue={() => openGarmentQueue?.()}
        onOpenStylePreferences={() => setPostGradView('style_preferences')}
        stylePrefsCount={stylePrefs.length}
        onOpenHairstyles={() => setPostGradView('hairstyles')}
        hairPrefLabel={hairPrefLabel}
        onOpenBodyMeasurements={() => setPostGradView('body_measurements')}
        bodyMeasurementsLabel={
          bodyMeasurementsLabel ||
          (bodyMeasurements ? formatBodyMeasurementsSummary(bodyMeasurements) : '')
        }
        onOpenAccount={() => openAccountFrom('settings')}
        accountEmail={authUser?.email ?? null}
      />
    );
  }

  // Graduated experience: Stage 6 Closet replaces the onboarding slider
  if (graduated) {
    if (postGradView === 'add_garment') {
      if (
        shouldGateGarmentUpload({
          isAuthenticated: Boolean(authUser),
          garmentCount: garments.length,
        })
      ) {
        return (
          <LoginScreen
            onBack={() => setPostGradView('closet')}
            onSuccess={() => startAddAnotherGarment()}
            onSwitchToSignUp={() =>
              openAccountFrom(
                'add_garment',
                'signup',
                'Create an account to upload more garments and save your avatar & closet.',
              )
            }
            initialEmail={accountInitialEmail}
            gatePrompt="Sign in or create an account to upload more garments and save your avatar & closet."
            noticeMessage={accountNotice}
          />
        );
      }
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
          onRequireAuth={handleAddGarmentAttempt}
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

    // Hairstyles v1 (Plan B): full-screen one-face deck launched from the
    // Settings 'Avatar Hair styles' row. The avatar profile provides the
    // plate source for lazy segmentation + Apply head jobs.
    if (postGradView === 'hairstyles') {
      return (
        <HairstylePickerScreen
          onBack={() => setPostGradView('settings')}
          onOpenAccount={() => openAccountFrom('hairstyles')}
          subjectId={subjectId}
          avatar={avatar}
        />
      );
    }

    if (postGradView === 'body_measurements') {
      return (
        <BodyMeasurementsScreen
          onBack={() => setPostGradView('settings')}
          subjectId={subjectId}
          initialRecord={bodyMeasurements}
          onSaved={(saved) => {
            setBodyMeasurements?.(saved);
            setBodyMeasurementsLabel(formatBodyMeasurementsSummary(saved));
          }}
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
          onOpenHairstyles={() => setPostGradView('hairstyles')}
          hairPrefLabel={hairPrefLabel}
          onOpenBodyMeasurements={() => setPostGradView('body_measurements')}
          bodyMeasurementsLabel={
            bodyMeasurementsLabel ||
            (bodyMeasurements ? formatBodyMeasurementsSummary(bodyMeasurements) : '')
          }
          onOpenAccount={() => openAccountFrom('settings')}
          accountEmail={authUser?.email ?? null}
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
          onAddAnotherGarment={handleAddGarmentAttempt}
          onBackToCloset={returnToCloset}
        />
      );
    }

    // Both 'closet' and 'mirror' render inside ClosetStage so the 3-tab bar persists
    return (
      <>
        {onboardModal}
        <ClosetStage
          onRequestAddGarment={handleAddGarmentAttempt}
          onOpenAuth={(mode, reason) =>
            openAccountFrom(
              'closet',
              mode,
              reason === 'favorites_cta'
                ? 'Sign in or create an account to view and sync your favorite outfits.'
                : 'Sign in or create an account to keep your avatar and closet past 7 days.',
            )
          }
        />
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
            onOpenAccount={() => openAccountFrom('closet', 'login')}
            onOpenSettings={() => setPostGradView('settings')}
            isAuthenticated={Boolean(authUser)}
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
            onRequireAuth={handleAddGarmentAttempt}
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
            onAddAnotherGarment={handleAddGarmentAttempt}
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
