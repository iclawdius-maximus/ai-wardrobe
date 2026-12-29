import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  ActivityIndicator,
  AppState,
  FlatList,
  StyleSheet,
  Text,
  TouchableOpacity,
  View,
  useWindowDimensions,
} from 'react-native';
import { Image } from 'expo-image';
import { ICON_CHEVRON_LEFT_INK } from '../components/StudioIcons';
import { HairQuestionnaireModal } from '../components/HairQuestionnaireModal';
import { MONO_TEXT, RADIUS, SPACING, STUDIO } from '../theme';
import {
  HAIRSTYLE_CATALOG,
  HAIR_COLOR_PALETTE,
  hairColorLabel,
} from '../services/hairstyleCatalog';
import {
  EMPTY_HAIR_PROFILE,
  countAnsweredHairQuestions,
  isHairQuestionnaireComplete,
  loadHairProfile,
  saveHairProfileFields,
  type FaceShape,
  type HairQuestionnaireProfile,
  type HairTexture,
} from '../services/hairQuestionnaire';
import {
  RECOMMENDED_BADGE_LABEL,
  getRecommendedHairstyleSet,
} from '../services/hairRecommendations';
import {
  applyHairChoice,
  isAuthenticatedHairRef,
  loadHairPrefs,
  resolveHairUserId,
  toggleHairFavorite,
  type HairPreferencesRecord,
} from '../services/hairPreferences';
import {
  enqueueHairApplyJobs,
  HAIR_APPLY_OFFLINE_MESSAGE,
  HAIR_APPLY_QUEUED_MESSAGE,
} from '../services/hairSegmentationGate';
import {
  resolveUserHeadshot,
  resolveUserHeadshotWithRemoteFallback,
  HAIR_HEADSHOT_UPLOAD_HINT,
  type UserHeadshot,
} from '../services/hairHeadshot';
import {
  getHairCardRender,
  peekHairCardRender,
  settleHairCards,
  type HairCardRender,
} from '../services/hairCardHydration';
import {
  RENDER_GATE_MARKER,
  HAIR_GENERATE_BUTTON_LABEL,
  HAIR_GENERATE_PENDING_LABEL,
  HAIR_GENERATE_OFFLINE_MESSAGE,
  countCompletedHairRenders,
  hasQueuedHairRenders,
  probeDeckHairRenders,
  shouldShowGeneratePreviewsButton,
  triggerHairPreviewGeneration,
} from '../services/hairRenderGate';
import { scheduleHairPreviewsReadyNotification } from '../services/hairNotifications';
import {
  KEEP_ALIVE_INTERVAL_MS,
  markPrewarmTrigger,
  sendPodKeepAlive,
} from '../services/stagedPipeline';
import { useOptionalAuth } from '../../../lib/authContext';
import type { AvatarProfile } from '../types';

/** Visible OTA delivery marker (Outfit Gen v1 / Style Prefs v1 convention). */
export const HAIR_PICKER_MARKER = 'Hair v1.2 · Avatar Hairstyles';

/** Number of columns in the scrollable hairstyle catalog grid. */
export const HAIR_PICKER_GRID_COLUMNS = 2;

const DECK_MARKER = 'Hair v1.2';
const RENDER_POLL_INTERVAL_MS = 8_000;

type PickerPhase =
  | 'deck' // the scrollable two-column per-user headshot grid (IMMEDIATE — opens before hydration)
  | 'applying' // apply in flight (persist + enqueue)
  | 'queued'; // apply jobs queued, worker pending (visible queued state)

interface HairstylePickerScreenProps {
  onBack: () => void;
  /** Optional navigation to Account sign-in when unauthenticated. */
  onOpenAccount?: () => void;
  /** Staged-flow subject id (hair persistence + job scope). */
  subjectId?: string | null;
  /** Current avatar profile (headshot source + Apply job base). */
  avatar: AvatarProfile | null;
}

export function HairstylePickerScreen({
  onBack,
  onOpenAccount,
  subjectId,
  avatar,
}: HairstylePickerScreenProps) {
  const { width } = useWindowDimensions();
  const gridCardW = Math.max(
    120,
    Math.floor(
      (width - SPACING.page * 2 - SPACING.grid) / HAIR_PICKER_GRID_COLUMNS,
    ),
  );
  const gridCardH = Math.round(gridCardW * 1.32);
  const gridRowH = gridCardH + SPACING.grid;
  const { session, loading: authLoading } = useOptionalAuth();
  const authUid = session?.user?.id ?? null;
  const keepAliveSubjectId = authUid
    ? `auth_${authUid}`
    : (subjectId?.trim() || undefined);

  // Keep-alive heartbeat while the hairstyle deck is foreground (2026-12-27):
  // pings BOTH engines at <60s intervals (45s) with the signed-in subject id
  // so bootstrapping/rendering pods are never hard-fuse-killed while the user
  // is actively on the deck. Strictly a heartbeat (enqueues zero render jobs).
  useEffect(() => {
    const ping = () => {
      if (typeof sendPodKeepAlive === 'function') {
        sendPodKeepAlive(keepAliveSubjectId);
      }
    };
    const intervalMs =
      typeof KEEP_ALIVE_INTERVAL_MS === 'number' && KEEP_ALIVE_INTERVAL_MS > 0
        ? KEEP_ALIVE_INTERVAL_MS
        : 45_000;
    let timer: ReturnType<typeof setInterval> | null = null;

    const clearTimer = () => {
      if (timer !== null) {
        clearInterval(timer);
        timer = null;
      }
    };
    const startTimer = () => {
      clearTimer();
      timer = setInterval(ping, intervalMs);
    };

    if (AppState.currentState !== 'background') {
      ping();
      startTimer();
    }

    const sub = AppState.addEventListener?.('change', (nextState) => {
      if (nextState === 'active') {
        ping();
        startTimer();
      } else if (nextState === 'background') {
        clearTimer();
      }
    });

    return () => {
      clearTimer();
      sub?.remove?.();
    };
  }, [keepAliveSubjectId]);

  const [phase, setPhase] = useState<PickerPhase>('deck');
  const [prefs, setPrefs] = useState<HairPreferencesRecord>({
    hairstyleId: '',
    hairColor: '',
    favorites: [],
  });
  const [prefsLoaded, setPrefsLoaded] = useState(false);
  const [hairProfile, setHairProfile] = useState<HairQuestionnaireProfile>({
    ...EMPTY_HAIR_PROFILE,
  });
  const [profileLoaded, setProfileLoaded] = useState(false);
  const [questionnaireOpen, setQuestionnaireOpen] = useState(false);
  const questionnaireAutoOpenedRef = useRef(false);
  const [index, setIndex] = useState(0);
  const [chipByStyle, setChipByStyle] = useState<Record<string, string>>({});
  const [applyStatus, setApplyStatus] = useState('');
  const [applyError, setApplyError] = useState<string | null>(null);
  // v1.2 per-user deck: headshot base + per-combo read-only hydration map.
  const [headshot, setHeadshot] = useState<UserHeadshot | null>(null);
  const [cardRenders, setCardRenders] = useState<Record<string, HairCardRender>>({});
  const [initialProbeDone, setInitialProbeDone] = useState(false);
  const [generatingPreviews, setGeneratingPreviews] = useState(false);
  const [generationTriggered, setGenerationTriggered] = useState(false);
  const [generateError, setGenerateError] = useState<string | null>(null);
  const viewedKeysRef = useRef<Set<string>>(new Set());
  const cardRendersRef = useRef<Record<string, HairCardRender>>({});
  const generatingPreviewsRef = useRef(false);
  const hadPendingGenerationRef = useRef(false);
  const notifiedBatchRef = useRef(false);
  const flatRef = useRef<FlatList<{ id: string; name: string; definition: string }>>(null);

  useEffect(() => {
    cardRendersRef.current = cardRenders;
  }, [cardRenders]);

  useEffect(() => {
    generatingPreviewsRef.current = generatingPreviews;
  }, [generatingPreviews]);

  const totalCatalogCombos = useMemo(
    () =>
      HAIRSTYLE_CATALOG.reduce(
        (sum, style) => sum + (style.colorways?.length ?? 0),
        0,
      ),
    [],
  );

  const questionnaireComplete = useMemo(
    () => isHairQuestionnaireComplete(hairProfile),
    [hairProfile],
  );
  const answeredQuestionCount = useMemo(
    () => countAnsweredHairQuestions(hairProfile),
    [hairProfile],
  );
  const selectedGenerationColor = hairProfile.hairColor;
  const recommendedStyleIds = useMemo(
    () => getRecommendedHairstyleSet(hairProfile.faceShape),
    [hairProfile.faceShape],
  );

  const renderedCount = useMemo(
    () => countCompletedHairRenders(cardRenders),
    [cardRenders],
  );
  const queuedPending = useMemo(
    () => hasQueuedHairRenders(cardRenders),
    [cardRenders],
  );
  const showGenerateButton = shouldShowGeneratePreviewsButton({
    authLoading,
    authUid,
    initialProbeDone,
    hasAvatar: Boolean(avatar),
    completedRenderCount: renderedCount,
    questionnaireComplete,
  });
  const showCompleteProfileCta =
    !authLoading &&
    Boolean(authUid) &&
    initialProbeDone &&
    profileLoaded &&
    Boolean(avatar) &&
    renderedCount === 0 &&
    !questionnaireComplete;
  const isGenerating =
    generatingPreviews || (renderedCount === 0 && (generationTriggered || queuedPending));

  // Reset in-screen render map & gate state if the signed-in account changes.
  useEffect(() => {
    setCardRenders({});
    setInitialProbeDone(false);
    setGeneratingPreviews(false);
    setGenerationTriggered(false);
    setGenerateError(null);
    setProfileLoaded(false);
    setHairProfile({ ...EMPTY_HAIR_PROFILE });
    setQuestionnaireOpen(false);
    questionnaireAutoOpenedRef.current = false;
    hadPendingGenerationRef.current = false;
    notifiedBatchRef.current = false;
  }, [authUid]);

  const activeStyle = HAIRSTYLE_CATALOG[index] ?? HAIRSTYLE_CATALOG[0];
  const defaultDeckColor = selectedGenerationColor || prefs.hairColor || 'black';
  const activeColor = chipByStyle[activeStyle?.id] ?? defaultDeckColor;

  // v1.2 HEADSHOT BASE (J amendment 14:43): crop the neckline-up headshot
  // from the existing avatar photo — the SAME base for every card. This
  // is a client-side local crop: the picker opens immediately regardless
  // (fallback = bundled exemplar cards + upload hint while null). When an
  // in-memory/cached avatar URI is stale, self-heal from the signed-in
  // account's authoritative Supabase subject row.
  useEffect(() => {
    let mounted = true;
    (async () => {
      try {
        const resolved = authUid
          ? await resolveUserHeadshotWithRemoteFallback(avatar, authUid)
          : { headshot: await resolveUserHeadshot(avatar), avatar };
        if (!mounted) return;
        setHeadshot(resolved.headshot);
      } catch (err) {
        console.warn('[hairPicker] headshot resolve failed (fallback deck):', err);
      }
    })();
    return () => {
      mounted = false;
    };
  }, [avatar, authUid]);

  // DECK-FIRST LOAD (Hair v1.1): open IMMEDIATELY on the bundled exemplars —
  // no Supabase, no network to browse. Persisted prefs are a non-blocking
  // refresh (seed chip + land on the current look when they arrive; the
  // AsyncStorage mirror serves offline).
  useEffect(() => {
    let mounted = true;
    (async () => {
      try {
        const loaded = await loadHairPrefs(subjectId);
        if (!mounted) return;
        setPrefs(loaded);
        if (loaded.hairstyleId) {
          const loadedIndex = HAIRSTYLE_CATALOG.findIndex((s) => s.id === loaded.hairstyleId);
          if (loadedIndex >= 0) {
            setIndex(loadedIndex);
            setChipByStyle((prev) => ({ ...prev, [loaded.hairstyleId]: loaded.hairColor || 'black' }));
            const row = Math.floor(loadedIndex / HAIR_PICKER_GRID_COLUMNS);
            requestAnimationFrame(() =>
              flatRef.current?.scrollToOffset({ offset: row * gridRowH, animated: false }),
            );
          }
        }
      } catch (err) {
        console.warn('[hairPicker] prefs load failed (deck still browsable):', err);
      } finally {
        if (mounted) setPrefsLoaded(true);
      }
    })();
    return () => {
      mounted = false;
    };
    // one-shot per mount
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // Load Q1–Q3 hair questionnaire answers from Supabase `profiles` (+ local mirror).
  useEffect(() => {
    if (authLoading) return;
    let mounted = true;
    (async () => {
      try {
        const loaded = await loadHairProfile({ authUid, subjectId });
        if (!mounted) return;
        setHairProfile(loaded);
      } catch (err) {
        console.warn('[hairPicker] hair profile load failed:', err);
      } finally {
        if (mounted) setProfileLoaded(true);
      }
    })();
    return () => {
      mounted = false;
    };
  }, [authLoading, authUid, subjectId]);

  // Open the swipeable intro questionnaire automatically on entry when the
  // user has not yet answered all 3 questions and has zero previews rendered.
  useEffect(() => {
    if (
      authLoading ||
      !profileLoaded ||
      !initialProbeDone ||
      questionnaireAutoOpenedRef.current
    ) {
      return;
    }
    if (!questionnaireComplete && renderedCount === 0) {
      questionnaireAutoOpenedRef.current = true;
      setQuestionnaireOpen(true);
    }
  }, [authLoading, profileLoaded, initialProbeDone, questionnaireComplete, renderedCount]);

  // RENDER GATE v1 — INITIAL READ-ONLY DECK PROBE (ZERO ENQUEUES).
  // Once auth settles and prefs/profile load, inspect cached/stored renders
  // across the catalog so we know whether the user has any hairstyle
  // renderings available. Never uploads headshots or enqueues jobs.
  useEffect(() => {
    if (authLoading || !prefsLoaded || !profileLoaded) return;
    if (!authUid) {
      setInitialProbeDone(true);
      return;
    }
    let mounted = true;
    (async () => {
      try {
        const userRef = await resolveHairUserId(subjectId);
        if (!mounted) return;
        if (!isAuthenticatedHairRef(userRef)) {
          setInitialProbeDone(true);
          return;
        }
        const colors = Array.from(
          new Set(
            [hairProfile.hairColor, prefs.hairColor, 'black'].filter(
              (c): c is string => Boolean(c && c.trim()),
            ),
          ),
        );
        const probe = await probeDeckHairRenders(userRef, {
          colors,
          extraCombos: prefs.favorites,
        });
        if (!mounted) return;
        setCardRenders((prev) => ({ ...prev, ...probe.rendersByCombo }));
      } catch (err) {
        console.warn('[hairPicker] initial read-only probe failed:', err);
      } finally {
        if (mounted) setInitialProbeDone(true);
      }
    })();
    return () => {
      mounted = false;
    };
  }, [
    authLoading,
    authUid,
    prefsLoaded,
    profileLoaded,
    hairProfile.hairColor,
    prefs.hairColor,
    prefs.favorites,
    subjectId,
  ]);

  // RENDER GATE v1 — READ-ONLY CARD HYDRATION ON VIEW (ZERO AUTO-ENQUEUE).
  // Opening the deck, swiping across cards, or tapping color chips ONLY
  // reads existing cached/stored renders for the signed-in user. New
  // renders are strictly gated behind explicit button presses
  // ("Generate my previews" or "Apply"). Anonymous users never probe
  // private plates.
  useEffect(() => {
    if (!activeStyle) return;
    if (authLoading) return; // wait for Supabase session restore before probing
    if (!authUid) return; // hard-block anonymous hydration
    let mounted = true;
    const combo = `${activeStyle.id}@${activeColor}`;
    viewedKeysRef.current.add(combo);
    (async () => {
      try {
        const userRef = await resolveHairUserId(subjectId);
        if (!isAuthenticatedHairRef(userRef)) return;
        const render = await getHairCardRender(userRef, activeStyle.id, activeColor);
        if (!mounted) return;
        setCardRenders((prev) => ({ ...prev, [combo]: render }));
      } catch (err) {
        console.warn('[hairPicker] read-only card hydrate skipped:', err);
      }
    })();
    return () => {
      mounted = false;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [activeStyle?.id, activeColor, authLoading, authUid]);

  // v1.2 SETTLE SWEEP (read-only re-focus/poll): flip previously-queued
  // cards when workers complete them; when the deck finishes landing, fire
  // the guarded batch-ready notification once.
  const settleAll = useCallback(async (maybeNotify: boolean) => {
    try {
      if (authLoading || !authUid) return;
      const userRef = await resolveHairUserId(subjectId);
      if (!isAuthenticatedHairRef(userRef)) return;
      const viewed = Array.from(viewedKeysRef.current);
      const batchColor = selectedGenerationColor || activeColor;
      const activeDeckCombos = HAIRSTYLE_CATALOG.map((s) => `${s.id}@${batchColor}`);
      const settleCombos = Array.from(new Set([...viewed, ...activeDeckCombos]));
      if (settleCombos.length > 0) {
        await settleHairCards(userRef, settleCombos);
      }
      const colors = Array.from(
        new Set([batchColor, activeColor, 'black'].filter(Boolean)),
      );
      const probe = await probeDeckHairRenders(userRef, {
        colors,
        extraCombos: viewed,
      });
      setCardRenders((prev) => ({ ...prev, ...probe.rendersByCombo }));
      const stillQueued = hasQueuedHairRenders(probe.rendersByCombo);
      if (probe.completedCount > 0) {
        setGenerationTriggered(false);
      } else if (!generatingPreviewsRef.current && !stillQueued) {
        // Active deck queued markers cleared (e.g. stale burst expiry): also reconcile
        // any remaining queued combos so stale `queued:` markers do not pin the button
        // in pending state.
        const extraQueued = Object.entries(cardRendersRef.current)
          .filter(
            ([comboKey, entry]) =>
              !(comboKey in probe.rendersByCombo) &&
              entry?.status === 'pending' &&
              Boolean(entry.error?.startsWith('queued:')),
          )
          .map(([comboKey]) => comboKey);
        if (extraQueued.length > 0) {
          await settleHairCards(userRef, extraQueued);
          const refreshedExtras: Record<string, HairCardRender> = {};
          for (const comboKey of extraQueued) {
            const [sid, clr] = comboKey.split('@');
            if (sid && clr) {
              refreshedExtras[comboKey] =
                typeof peekHairCardRender === 'function'
                  ? peekHairCardRender(userRef, sid, clr)
                  : { status: 'pending', imageUri: null, error: null };
            }
          }
          setCardRenders((prev) => ({
            ...prev,
            ...probe.rendersByCombo,
            ...refreshedExtras,
          }));
          if (!hasQueuedHairRenders(refreshedExtras)) {
            setGenerationTriggered(false);
            hadPendingGenerationRef.current = false;
          }
        } else {
          // All queued jobs expired/failed without producing renders: revert cleanly
          // back to the Generate CTA rather than staying stuck on queued text.
          setGenerationTriggered(false);
          hadPendingGenerationRef.current = false;
        }
      }
      const activeBatchComplete = HAIRSTYLE_CATALOG.every(
        (s) => probe.rendersByCombo[`${s.id}@${batchColor}`]?.status === 'completed',
      );
      if (
        activeBatchComplete &&
        maybeNotify &&
        hadPendingGenerationRef.current &&
        !notifiedBatchRef.current
      ) {
        notifiedBatchRef.current = true;
        hadPendingGenerationRef.current = false;
        void scheduleHairPreviewsReadyNotification(HAIRSTYLE_CATALOG.length);
      }
    } catch {
      // sweep is best-effort
    }
  }, [subjectId, authLoading, authUid, activeColor, selectedGenerationColor]);

  // Re-focus settle sweep (active card changed — strictly read-only).
  useEffect(() => {
    if (!initialProbeDone) return;
    void settleAll(true);
  }, [activeStyle?.id, initialProbeDone, settleAll]);

  // Live poll while explicit generation jobs are in flight so landed
  // renders hydrate automatically and hide the Generate button.
  useEffect(() => {
    if (!isGenerating && !queuedPending) return;
    if (authLoading || !authUid) return;
    const timer = setInterval(() => {
      void settleAll(true);
    }, RENDER_POLL_INTERVAL_MS);
    return () => clearInterval(timer);
  }, [isGenerating, queuedPending, authLoading, authUid, settleAll]);

  // EXPLICIT RENDER GATE BUTTON HANDLER ("Generate my previews"):
  // Gated strictly behind all 3 questionnaire answers (Q1 color, Q2 texture,
  // Q3 face shape). Ensures plate split is queued if missing + enqueues
  // head_render jobs for ONLY the hair color chosen in Q1.
  const onGeneratePreviews = useCallback(async () => {
    if (
      isGenerating ||
      !avatar ||
      !authUid ||
      !questionnaireComplete ||
      !selectedGenerationColor
    ) {
      return;
    }
    setQuestionnaireOpen(false);
    setGeneratingPreviews(true);
    setGenerationTriggered(true);
    hadPendingGenerationRef.current = true;
    setGenerateError(null);
    try {
      const userRef = await resolveHairUserId(subjectId);
      if (!isAuthenticatedHairRef(userRef)) {
        setGenerateError('Sign in to generate your private hairstyle previews');
        setGenerationTriggered(false);
        return;
      }
      if (typeof markPrewarmTrigger === 'function') {
        markPrewarmTrigger();
      }
      if (typeof sendPodKeepAlive === 'function') {
        sendPodKeepAlive(userRef);
      }
      const result = await triggerHairPreviewGeneration({
        avatar,
        userRef,
        headshot,
        targetColor: selectedGenerationColor,
        onSettled: (sid, clr) => {
          void getHairCardRender(userRef, sid, clr, { skipMarkerRow: true }).then(
            (settled) => {
              if (settled.status === 'completed' && settled.imageUri) {
                setCardRenders((p) => ({ ...p, [`${sid}@${clr}`]: settled }));
              }
            },
          );
        },
      });
      setCardRenders((prev) => ({ ...prev, ...result.rendersByCombo }));
      if (result.combosCompleted.length > 0) {
        setGenerationTriggered(false);
      } else if (result.allFailed) {
        setGenerationTriggered(false);
        setGenerateError(HAIR_GENERATE_OFFLINE_MESSAGE);
      }
    } catch (err) {
      // Owner directive: never mask the real failure as 'render engine offline'
      // (both engines were healthy while phones showed that tonight).
      const msg = String((err as Error)?.message ?? err);
      console.warn('[hairPicker] explicit preview generation failed:', msg.slice(0, 200));
      if (msg.includes('HEADSHOT_UNAVAILABLE') || msg.includes('NO_AVATAR')) {
        setGenerateError('Add a body photo in Avatar Upload first — previews render from your photo');
      } else if (msg.includes('AUTH_REQUIRED')) {
        setGenerateError('Sign in to generate your private hairstyle previews');
      } else if (msg.includes('HAIR_COLOR_REQUIRED')) {
        setGenerateError('Choose your hair color in the questionnaire first');
      } else if (/Network|fetch|timeout|timed out/i.test(msg)) {
        setGenerateError('Network hiccup — tap Generate again');
      } else {
        setGenerateError("Couldn't start previews — tap Generate to try again");
      }
      setGenerationTriggered(false);
    } finally {
      setGeneratingPreviews(false);
    }
  }, [
    isGenerating,
    avatar,
    authUid,
    questionnaireComplete,
    selectedGenerationColor,
    subjectId,
    headshot,
  ]);

  const handleSelectProfileColor = useCallback(
    (color: string) => {
      setHairProfile((prev) => ({ ...prev, hairColor: color }));
      setChipByStyle((prev) => {
        const next: Record<string, string> = { ...prev };
        for (const style of HAIRSTYLE_CATALOG) {
          next[style.id] = color;
        }
        return next;
      });
      void saveHairProfileFields({ hairColor: color }, { authUid, subjectId });
    },
    [authUid, subjectId],
  );

  const handleSelectProfileTexture = useCallback(
    (texture: HairTexture) => {
      setHairProfile((prev) => ({ ...prev, hairTexture: texture }));
      void saveHairProfileFields({ hairTexture: texture }, { authUid, subjectId });
    },
    [authUid, subjectId],
  );

  const handleSelectProfileFaceShape = useCallback(
    (faceShape: FaceShape) => {
      setHairProfile((prev) => ({ ...prev, faceShape }));
      void saveHairProfileFields({ faceShape }, { authUid, subjectId });
    },
    [authUid, subjectId],
  );

  const selectStyle = useCallback(
    (styleIndex: number) => {
      const clamped = Math.max(0, Math.min(HAIRSTYLE_CATALOG.length - 1, styleIndex));
      setIndex(clamped);
      const style = HAIRSTYLE_CATALOG[clamped];
      if (!style) return;
      setChipByStyle((prev) => ({
        ...prev,
        [style.id]: prev[style.id] ?? defaultDeckColor,
      }));
    },
    [defaultDeckColor],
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

  // APPLY (Hair v1.1): persist choice FIRST (optimistic), then queue the
  // render chain at APPLY TIME: when the avatar is not yet segmented the
  // one-time plate split + head_render enqueue TOGETHER through pipeline
  // infra; jobs waiting on an engine worker = the visible "Queued" state
  // (NOT an error). If admission endpoints are unreachable the choice
  // stays saved and the inline offline hint shows. Deck is NEVER gated.
  // Outfit renders are NEVER triggered here (spec decision 2).
  const apply = useCallback(async () => {
    if (!activeStyle || phase !== 'deck') return;
    setPhase('applying');
    setApplyError(null);
    setApplyStatus('Saving your choice…');
    try {
      await applyHairChoice(activeStyle.id, activeColor, subjectId);
      setPrefs((prev) => ({ ...prev, hairstyleId: activeStyle.id, hairColor: activeColor }));
    } catch (err) {
      console.warn('[hairPicker] preference save failed:', err);
    }
    if (!avatar) {
      // Persistence-only path: preference saved; nothing to render against.
      setApplyStatus("Saved — we'll render when your avatar is ready");
      setPhase('deck');
      return;
    }
    const userRef = await resolveHairUserId(subjectId);
    if (!isAuthenticatedHairRef(userRef)) {
      setApplyStatus('Sign in to generate your private hairstyle render');
      setPhase('deck');
      return;
    }
    setApplyStatus(HAIR_APPLY_QUEUED_MESSAGE);
    try {
      await enqueueHairApplyJobs(avatar, activeStyle.id, activeColor, userRef);
      setApplyStatus(HAIR_APPLY_QUEUED_MESSAGE);
      setTimeout(() => onBack(), 1600);
    } catch (err) {
      // Choice stays persisted; engine admission unreachable = inline
      // offline hint (never an alert, never a gate).
      console.warn('[hairPicker] apply enqueue failed:', err);
      setApplyStatus(HAIR_APPLY_OFFLINE_MESSAGE);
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
        <TouchableOpacity
          testID="hair-edit-profile-btn"
          style={styles.profileBtn}
          onPress={() => setQuestionnaireOpen(true)}
          accessibilityRole="button"
          accessibilityLabel="Open hair profile questionnaire"
          hitSlop={{ top: 8, right: 8, bottom: 8, left: 8 }}
        >
          <Text style={styles.profileBtnText}>
            {questionnaireComplete ? 'Profile ✓' : `Setup ${answeredQuestionCount}/3`}
          </Text>
        </TouchableOpacity>
      </View>

      {(phase === 'deck' || phase === 'applying' || phase === 'queued') && activeStyle && (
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
                  const userRenderUri =
                    cardRenders[key]?.status === 'completed' ? cardRenders[key]?.imageUri : null;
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
                          const row = Math.floor(i / HAIR_PICKER_GRID_COLUMNS);
                          requestAnimationFrame(() =>
                            flatRef.current?.scrollToOffset({ offset: row * gridRowH, animated: true }),
                          );
                        }
                      }}
                    >
                      {userRenderUri != null && (
                        <Image source={{ uri: userRenderUri }} style={styles.favThumb} contentFit="cover" />
                      )}
                      <Text numberOfLines={1} style={styles.favText}>
                        {style?.name ?? sid}
                      </Text>
                    </TouchableOpacity>
                  );
                }}
              />
            </View>
          )}

          {/* PER-USER TWO-COLUMN CATALOG GRID (Hair v1.2 — zero exemplar photos):
              shows all 25 catalog styles in a scrollable two-column grid. Each
              card uses THE USER'S OWN headshot base with the style rendered onto
              it, plus a "Recommended" pill when the style matches the user's
              selected `profiles.face_shape`. Pending cards keep the user base +
              calm text chip ('see it on you — rendering'). A failed render NEVER
              replaces the base card. No avatar → clean placeholder + upload hint. */}
          <FlatList
            ref={flatRef}
            key="hair-grid-2col"
            testID="hair-deck"
            data={HAIRSTYLE_CATALOG}
            keyExtractor={(s) => s.id}
            numColumns={HAIR_PICKER_GRID_COLUMNS}
            initialNumToRender={HAIRSTYLE_CATALOG.length}
            style={styles.gridList}
            contentContainerStyle={styles.gridContent}
            columnWrapperStyle={styles.gridRow}
            showsVerticalScrollIndicator={false}
            extraData={{
              index,
              faceShape: hairProfile.faceShape,
              chipByStyle,
              cardRenders,
              favKeys,
              isGenerating,
              headshot,
              showGenerateButton,
              showCompleteProfileCta,
            }}
            getItemLayout={(_d, rowIndex) => ({
              length: gridRowH,
              offset: gridRowH * rowIndex,
              index: rowIndex,
            })}
            renderItem={({ item: style, index: i }) => {
              const color = chipByStyle[style.id] ?? defaultDeckColor;
              const combo = `${style.id}@${color}`;
              const isFav = favKeys.includes(combo);
              const isSelected = i === index;
              const isRecommended = recommendedStyleIds.has(style.id);
              const render = cardRenders[combo];
              const rendered = render?.status === 'completed' && render.imageUri;
              const pendingVisual = !rendered;
              const showRetry = render?.status === 'failed';
              return (
                <TouchableOpacity
                  testID={`hair-card-${style.id}`}
                  style={[
                    styles.card,
                    { width: gridCardW, height: gridCardH },
                    isSelected && styles.cardSelected,
                  ]}
                  onPress={() => selectStyle(i)}
                  activeOpacity={0.88}
                  accessibilityRole="button"
                  accessibilityState={{ selected: isSelected }}
                  accessibilityLabel={
                    isRecommended
                      ? `${style.name}, ${RECOMMENDED_BADGE_LABEL}`
                      : style.name
                  }
                >
                  {/* BASE: strictly the user's own headshot (identical across cards).
                      No avatar: clean studio placeholder with upload prompt (zero exemplar faces). */}
                  {headshot ? (
                    <Image
                      source={{ uri: headshot.localUri }}
                      style={styles.cardImage}
                      contentFit="cover"
                      testID={`hair-card-base-${style.id}`}
                    />
                  ) : (
                    <View
                      style={styles.noAvatarPlaceholder}
                      testID={`hair-card-no-avatar-${style.id}`}
                    >
                      <Text style={styles.noAvatarStyleLabel} numberOfLines={2}>
                        {style.name}
                      </Text>
                      <Text style={styles.noAvatarHint} numberOfLines={3}>
                        {HAIR_HEADSHOT_UPLOAD_HINT}
                      </Text>
                    </View>
                  )}
                  {/* COMPLETED: engine render of THIS style × color on the
                      user's headshot — swaps over the base when present. */}
                  {rendered && render?.imageUri != null && (
                    <Image
                      source={{ uri: render.imageUri }}
                      style={styles.cardImage}
                      contentFit="cover"
                      testID={`hair-card-render-${style.id}`}
                    />
                  )}
                  {/* PENDING overlay: calm text chip only over the user's own
                      clean headshot base (zero exemplar thumbnails). */}
                  {pendingVisual && headshot != null && (
                    <View style={styles.cardPendingLayer} pointerEvents="box-none">
                      <View style={styles.pendingChip} testID={`hair-card-pending-${style.id}`}>
                        {!authLoading && !authUid ? (
                          <>
                            <Text style={styles.pendingText} numberOfLines={2}>
                              Sign in to preview
                            </Text>
                            <Text style={styles.pendingSub} numberOfLines={1}>
                              {hairColorLabel(color)}
                            </Text>
                          </>
                        ) : showRetry ? (
                          <>
                            <Text style={styles.pendingText} numberOfLines={2}>
                              Couldn't finish preview
                            </Text>
                            <Text style={styles.pendingSub} numberOfLines={1}>
                              Retrying shortly
                            </Text>
                          </>
                        ) : isGenerating || render?.error?.startsWith('queued:') ? (
                          <>
                            <Text style={styles.pendingText} numberOfLines={2}>
                              see it on you — rendering
                            </Text>
                            <Text style={styles.pendingSub} numberOfLines={1}>
                              queued on engine
                            </Text>
                          </>
                        ) : showGenerateButton ? (
                          <>
                            <Text style={styles.pendingText} numberOfLines={2}>
                              Not generated yet
                            </Text>
                            <Text style={styles.pendingSub} numberOfLines={1}>
                              Tap Generate below
                            </Text>
                          </>
                        ) : showCompleteProfileCta ? (
                          <>
                            <Text style={styles.pendingText} numberOfLines={2}>
                              Profile ({answeredQuestionCount}/3)
                            </Text>
                            <Text style={styles.pendingSub} numberOfLines={1}>
                              Finish setup to generate
                            </Text>
                          </>
                        ) : (
                          <>
                            <Text style={styles.pendingText} numberOfLines={2}>
                              Not rendered yet
                            </Text>
                            <Text style={styles.pendingSub} numberOfLines={1}>
                              Tap Apply to render
                            </Text>
                          </>
                        )}
                      </View>
                    </View>
                  )}
                  {/* Top bar: Recommended pill (when face_shape matches) + favorite heart */}
                  <View style={styles.cardTopBar} pointerEvents="box-none">
                    <View style={styles.cardTopLeft} pointerEvents="none">
                      {isRecommended && (
                        <View
                          style={styles.recommendedBadge}
                          testID={`hair-recommended-badge-${style.id}`}
                        >
                          <Text style={styles.recommendedBadgeText} numberOfLines={1}>
                            {RECOMMENDED_BADGE_LABEL}
                          </Text>
                        </View>
                      )}
                    </View>
                    <TouchableOpacity
                      testID={`hair-fav-btn-${style.id}`}
                      style={[styles.heartBtn, isFav && styles.heartBtnActive]}
                      onPress={() => toggleFavorite(style.id, color)}
                      hitSlop={{ top: 6, right: 6, bottom: 6, left: 6 }}
                      accessibilityRole="button"
                      accessibilityLabel={isFav ? 'Unfavorite hairstyle' : 'Favorite hairstyle'}
                    >
                      <Text style={[styles.heartGlyph, isFav && styles.heartGlyphActive]}>
                        {isFav ? '♥' : '♡'}
                      </Text>
                    </TouchableOpacity>
                  </View>
                  <View style={styles.cardMeta}>
                    <View style={styles.cardNameRow}>
                      {isSelected && (
                        <View
                          style={styles.selectedDot}
                          testID={`hair-card-selected-dot-${style.id}`}
                        />
                      )}
                      <Text style={styles.cardName} numberOfLines={1}>
                        {style.name}
                      </Text>
                    </View>
                    <Text style={styles.cardDef} numberOfLines={2}>
                      {style.definition}
                    </Text>
                  </View>
                </TouchableOpacity>
              );
            }}
          />

          {/* COLOR CHIPS (natural 8 only, Decision 6) + APPLY */}
          <View style={styles.bottomPanel}>
            {!authLoading && !authUid && onOpenAccount && (
              <TouchableOpacity
                testID="hair-signin-cta"
                style={styles.signInBanner}
                onPress={onOpenAccount}
                activeOpacity={0.85}
                accessibilityRole="button"
                accessibilityLabel="Sign in to view your hairstyle previews"
              >
                <Text style={styles.signInBannerText}>
                  Sign in to load your private hairstyle previews →
                </Text>
              </TouchableOpacity>
            )}
            {/* QUESTIONNAIRE GATE PROMPT: while any of Q1–Q3 is unanswered,
                hide the Generate CTA and let the user reopen the swipeable
                intro questionnaire. */}
            {showCompleteProfileCta && (
              <View style={styles.generateGateWrap} testID="hair-questionnaire-gate-banner">
                <TouchableOpacity
                  testID="hair-open-questionnaire-cta"
                  style={styles.questionnairePromptBtn}
                  onPress={() => setQuestionnaireOpen(true)}
                  activeOpacity={0.85}
                  accessibilityRole="button"
                  accessibilityLabel={`Complete hair profile (${answeredQuestionCount} of 3 answered)`}
                >
                  <Text style={styles.questionnairePromptBtnText}>
                    Complete hair profile ({answeredQuestionCount}/3) to generate
                  </Text>
                </TouchableOpacity>
              </View>
            )}
            {/* EXPLICIT RENDER GATE CTA: visible ONLY when signed-in user has
                answered all 3 intro questionnaire questions AND has zero
                hairstyle renderings available. Hides automatically once
                any render exists or lands. */}
            {showGenerateButton && (
              <View style={styles.generateGateWrap} testID="hair-render-gate-container">
                <TouchableOpacity
                  testID="hair-generate-previews-btn"
                  style={[styles.generateBtn, isGenerating && styles.generateBtnBusy]}
                  onPress={() => void onGeneratePreviews()}
                  disabled={isGenerating}
                  activeOpacity={0.8}
                  accessibilityRole="button"
                  accessibilityLabel={
                    isGenerating ? HAIR_GENERATE_PENDING_LABEL : HAIR_GENERATE_BUTTON_LABEL
                  }
                >
                  {isGenerating ? (
                    <>
                      <ActivityIndicator size="small" color={STUDIO.inkOnLime} />
                      <Text style={styles.generateBtnText}>{HAIR_GENERATE_PENDING_LABEL}</Text>
                    </>
                  ) : (
                    <Text style={styles.generateBtnText}>{HAIR_GENERATE_BUTTON_LABEL}</Text>
                  )}
                </TouchableOpacity>
                {generateError && (
                  <Text style={styles.applyError} testID="hair-generate-error" numberOfLines={2}>
                    {generateError}
                  </Text>
                )}
                <Text style={styles.renderGateMarker} testID="hair-render-gate-marker">
                  {RENDER_GATE_MARKER}
                </Text>
              </View>
            )}
            {/* v1.2 progress note: calm hydration accounting. */}
            {headshot != null && (
              <Text style={styles.progressNote} testID="hair-progress-note">
                {renderedCount > 0
                  ? `${renderedCount} of ${selectedGenerationColor ? HAIRSTYLE_CATALOG.length : totalCatalogCombos} ${selectedGenerationColor ? `${hairColorLabel(selectedGenerationColor)} ` : ''}previews ready`
                  : isGenerating
                    ? HAIR_GENERATE_PENDING_LABEL
                    : questionnaireComplete && selectedGenerationColor
                      ? `Ready to generate in ${hairColorLabel(selectedGenerationColor)}`
                      : 'Answer 3 quick questions to generate previews'}
              </Text>
            )}
            {headshot == null && avatar == null && (
              <Text style={styles.uploadHint} testID="hair-upload-hint">
                {HAIR_HEADSHOT_UPLOAD_HINT}
              </Text>
            )}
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
            <Text style={styles.deckHint} testID="hair-deck-hint">
              Tap a style to select · {DECK_MARKER} · {RENDER_GATE_MARKER}
            </Text>
          </View>
        </>
      )}

      <HairQuestionnaireModal
        visible={questionnaireOpen}
        profile={hairProfile}
        canGenerate={showGenerateButton}
        isGenerating={isGenerating}
        onSelectHairColor={handleSelectProfileColor}
        onSelectHairTexture={handleSelectProfileTexture}
        onSelectFaceShape={handleSelectProfileFaceShape}
        onGenerate={() => void onGeneratePreviews()}
        onClose={() => setQuestionnaireOpen(false)}
      />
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
  profileBtn: {
    paddingHorizontal: 10,
    paddingVertical: 6,
    borderRadius: RADIUS.pill,
    backgroundColor: STUDIO.surface,
    borderWidth: 1,
    borderColor: STUDIO.borderHairline,
  },
  profileBtnText: {
    fontSize: 11.5,
    fontWeight: '700',
    color: STUDIO.ink,
  },
  questionnairePromptBtn: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'center',
    paddingVertical: 13,
    paddingHorizontal: SPACING.md,
    borderRadius: RADIUS.pill,
    backgroundColor: STUDIO.surface,
    borderWidth: 1,
    borderColor: STUDIO.borderStrong,
  },
  questionnairePromptBtnText: {
    fontSize: 14,
    fontWeight: '700',
    color: STUDIO.ink,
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
  gridList: {
    flex: 1,
  },
  gridContent: {
    paddingTop: SPACING.xs,
    paddingBottom: SPACING.md,
    gap: SPACING.grid,
  },
  gridRow: {
    paddingHorizontal: SPACING.page,
    gap: SPACING.grid,
    justifyContent: 'flex-start',
  },
  card: {
    borderRadius: RADIUS.card,
    backgroundColor: STUDIO.surface,
    borderWidth: 1,
    borderColor: STUDIO.borderHairline,
    overflow: 'hidden',
  },
  cardSelected: {
    borderWidth: 2,
    borderColor: STUDIO.accentBorder,
  },
  cardImage: {
    ...StyleSheet.absoluteFillObject,
  },
  cardTopBar: {
    position: 'absolute',
    top: SPACING.xs,
    left: SPACING.xs,
    right: SPACING.xs,
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
    gap: SPACING.xxs,
  },
  cardTopLeft: {
    flex: 1,
    flexDirection: 'row',
    alignItems: 'center',
  },
  recommendedBadge: {
    paddingHorizontal: 7,
    paddingVertical: 3,
    borderRadius: RADIUS.pill,
    backgroundColor: STUDIO.accentLime,
    borderWidth: 1,
    borderColor: STUDIO.accentBorder,
    maxWidth: '100%',
  },
  recommendedBadgeText: {
    fontSize: 9.5,
    fontWeight: '700',
    letterSpacing: 0.2,
    color: STUDIO.inkOnLime,
  },
  cardMeta: {
    position: 'absolute',
    left: 0,
    right: 0,
    bottom: 0,
    paddingHorizontal: SPACING.sm,
    paddingVertical: SPACING.xs,
    backgroundColor: STUDIO.cameraGlassBg,
  },
  cardNameRow: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 5,
  },
  selectedDot: {
    width: 7,
    height: 7,
    borderRadius: 3.5,
    backgroundColor: STUDIO.accentLime,
    borderWidth: 1,
    borderColor: STUDIO.accentBorder,
  },
  cardName: {
    flex: 1,
    fontSize: 13.5,
    fontWeight: '700',
    color: STUDIO.ink,
    letterSpacing: -0.2,
  },
  cardDef: {
    fontSize: 10.5,
    lineHeight: 13.5,
    color: STUDIO.inkSecondary,
    marginTop: 2,
  },
  heartBtn: {
    width: 28,
    height: 28,
    borderRadius: 14,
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
    fontSize: 14,
    color: STUDIO.ink,
  },
  heartGlyphActive: {
    color: STUDIO.inkOnLime,
  },
  bottomPanel: {
    paddingHorizontal: SPACING.page,
    paddingTop: SPACING.xs,
    paddingBottom: SPACING.xl,
    gap: SPACING.xs,
    borderTopWidth: 1,
    borderTopColor: STUDIO.borderHairline,
    backgroundColor: STUDIO.bg,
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
  generateGateWrap: {
    gap: 4,
    marginBottom: 2,
  },
  generateBtn: {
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
  generateBtnBusy: {
    opacity: 0.85,
  },
  generateBtnText: {
    color: STUDIO.ctaText,
    fontWeight: '700',
    fontSize: 15,
  },
  renderGateMarker: {
    ...MONO_TEXT,
    fontSize: 10,
    letterSpacing: 0.5,
    color: STUDIO.inkMuted,
    textAlign: 'center',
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
  progressNote: {
    ...MONO_TEXT,
    fontSize: 10,
    letterSpacing: 0.4,
    color: STUDIO.inkMuted,
    textAlign: 'center',
  },
  signInBanner: {
    paddingVertical: 8,
    paddingHorizontal: 12,
    borderRadius: RADIUS.pill,
    backgroundColor: STUDIO.accentSoft,
    borderWidth: 1,
    borderColor: STUDIO.accentLime,
    alignItems: 'center',
  },
  signInBannerText: {
    fontSize: 12,
    fontWeight: '600',
    color: STUDIO.ink,
    textAlign: 'center',
  },
  uploadHint: {
    fontSize: 11.5,
    color: STUDIO.inkSecondary,
    textAlign: 'center',
  },
  cardPendingLayer: {
    ...StyleSheet.absoluteFillObject,
    alignItems: 'center',
    justifyContent: 'center',
    paddingHorizontal: SPACING.xs,
    paddingTop: 34,
    paddingBottom: 56,
  },
  noAvatarPlaceholder: {
    ...StyleSheet.absoluteFillObject,
    alignItems: 'center',
    justifyContent: 'center',
    paddingHorizontal: SPACING.sm,
    paddingTop: 34,
    paddingBottom: 56,
    backgroundColor: STUDIO.surface,
    gap: SPACING.xxs,
  },
  noAvatarStyleLabel: {
    ...MONO_TEXT,
    fontSize: 10.5,
    fontWeight: '700',
    letterSpacing: 0.6,
    textTransform: 'uppercase',
    color: STUDIO.inkMuted,
    textAlign: 'center',
  },
  noAvatarHint: {
    fontSize: 10.5,
    lineHeight: 14,
    color: STUDIO.inkSecondary,
    textAlign: 'center',
  },
  pendingChip: {
    width: '100%',
    paddingVertical: 5,
    paddingHorizontal: 8,
    borderRadius: RADIUS.sm,
    backgroundColor: STUDIO.cameraGlassBg,
    borderWidth: 1,
    borderColor: STUDIO.borderHairline,
  },
  pendingText: {
    ...MONO_TEXT,
    fontSize: 9.5,
    fontWeight: '700',
    letterSpacing: 0.3,
    color: STUDIO.ink,
    textAlign: 'center',
  },
  pendingSub: {
    fontSize: 9,
    color: STUDIO.inkMuted,
    textAlign: 'center',
    marginTop: 1,
  },
});
