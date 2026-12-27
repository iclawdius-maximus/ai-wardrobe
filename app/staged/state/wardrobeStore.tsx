import React, {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useRef,
  useState,
  type ReactNode,
} from 'react';
import AsyncStorage from '@react-native-async-storage/async-storage';
import { useOptionalAuth } from '../../../lib/authContext';
import type {
  AvatarProfile,
  BodyCaptureDraft,
  DigitizedGarment,
  GarmentCaptureDraft,
  OnboardingStageIndex,
  SavedOutfit,
} from '../types';
import { fetchExistingBodyPhotoFromSupabase } from '../utils/bodyPhoto';
import {
  loadAccountWardrobeFromSupabase,
  migrateAnonymousDataToAccount,
  persistGarmentRecord,
  persistSubjectAvatarRecord,
} from '../services/anonDataMigration';
import { loadStylePrefs } from '../services/stylePreferences';
import {
  loadStyleOnboarding,
  readLocalOnboardingMirror,
  type StyleOnboardingRecord,
} from '../services/styleOnboarding';
import {
  EMPTY_BODY_MEASUREMENTS,
  loadBodyMeasurements,
  type BodyMeasurementsRecord,
} from '../services/bodyMeasurements';
import { traceEvent } from '../../../lib/approach2/trace';
import { extractR2OrArtifactKey } from '../../../lib/approach2/r2Storage';

const STORAGE_KEY = '@ai_wardrobe_staged_v1';

/**
 * Reconcile a locally cached avatar against the signed-in account's
 * authoritative server-side avatar from `approach2_subjects`.
 *
 * Prevents stale AsyncStorage avatars (deleted object keys, expired/legacy
 * `profiles` URLs, purged `file:///var/mobile/...` cache paths, or prior
 * accounts' avatars) from permanently shadowing a repaired server body photo.
 */
export function reconcileRemoteAccountAvatar(
  prev: AvatarProfile | null,
  remoteAvatar: AvatarProfile | null,
): AvatarProfile | null {
  if (!remoteAvatar) return prev;
  if (!prev) return remoteAvatar;

  const prevKey = extractR2OrArtifactKey(prev.frontImageUrl || prev.avatarUri);
  const remoteKey = extractR2OrArtifactKey(
    remoteAvatar.frontImageUrl || remoteAvatar.avatarUri,
  );

  if (
    prev.subjectId === remoteAvatar.subjectId &&
    prev.avatarId === remoteAvatar.avatarId &&
    prevKey &&
    remoteKey &&
    prevKey === remoteKey
  ) {
    return {
      ...prev,
      ...remoteAvatar,
      localFrontUri: prev.localFrontUri,
    };
  }

  return remoteAvatar;
}

interface PersistedState {
  subjectId: string;
  avatar: AvatarProfile | null;
  garments: DigitizedGarment[];
  activeLayerIds: string[];
  savedOutfits: SavedOutfit[];
  graduated: boolean;
}

function generateSubjectId(): string {
  const rand = Math.random().toString(36).slice(2, 10);
  return `subj_${Date.now().toString(36)}_${rand}`;
}

/** Synchronous initial value for the onboarding record: the local mirror
 * (reads are offline-safe; server truth loads right after hydration). */
function readLocalOnboardingMirrorSync(): StyleOnboardingRecord {
  // Initial state must be synchronous; start empty and let the hydration
  // effect reconcile with the AsyncStorage mirror + server record.
  return { selfStyleIds: [], partnerStyleIds: [], onboardCompleted: false };
}

export interface WardrobeContextValue {
  hydrated: boolean;
  subjectId: string;
  avatar: AvatarProfile | null;
  garments: DigitizedGarment[];
  activeLayerIds: string[];
  savedOutfits: SavedOutfit[];
  graduated: boolean;
  /** Current view when graduated — see postGradView union. */
  postGradView:
    | 'closet'
    | 'reveal'
    | 'add_garment'
    | 'mirror'
    | 'retake_body'
    | 'settings'
    | 'garment_queue'
    | 'style_preferences'
    | 'hairstyles'
    | 'body_measurements'
    | 'account';
  /** Current stage index (0..4) while in the onboarding slider. */
  stageIndex: OnboardingStageIndex;
  /** Highest unlocked stage index (0..4) for swipe gating. */
  maxUnlockedStage: OnboardingStageIndex;
  bodyDraft: BodyCaptureDraft | null;
  garmentDraft: GarmentCaptureDraft | null;
  activeRenderUri: string | null;
  activeOutfitId: string | null;
  renderTriggerKey: number;
  setStageIndex: (idx: OnboardingStageIndex) => void;
  setBodyDraft: (draft: BodyCaptureDraft | null) => void;
  setAvatar: (avatar: AvatarProfile) => void;
  setGarmentDraft: (draft: GarmentCaptureDraft | null) => void;
  addDigitizedGarment: (garment: DigitizedGarment) => void;
  updateGarment?: (garmentId: string, patch: Partial<DigitizedGarment>) => void;
  deleteGarment: (garmentId: string) => void;
  deleteSavedOutfit: (outfitId: string) => void;
  toggleActiveLayer: (garmentId: string) => void;
  setActiveRender: (outfitId: string, renderUri: string) => void;
  saveCurrentOutfit: (outfit: SavedOutfit) => void;
  startAddAnotherGarment: () => void;
  openComposeReveal: (layerIds?: string[], presetRenderUri?: string | null) => void;
  openMirror: () => void;
  returnToCloset: () => void;
  retakeBody: () => void;
  keepExistingBodyPhoto?: () => void;
  openSettings?: () => void;
  openGarmentQueue?: () => void;
  /** Selected style ids (Style Prefs v1, device-scoped). */
  stylePrefs: string[];
  /** STYLE ONBOARDING (Onboard v2) — user-scope selections + completion flag.
   * Loaded post-hydration; written once by the two-stage modal's finalize/skip.
   * Distinct from stylePrefs (device-scope pills) — see styleOnboarding.ts
   * header for scope + intended merge semantics. */
  onboardingStyleRecord: StyleOnboardingRecord;
  /** Write-through when the modal finishes/skips (mirrors the user record). */
  setOnboardingStyleRecord: (record: StyleOnboardingRecord) => void;
  /** Body Measurements v1 — persisted user measurements (optional for test mocks). */
  bodyMeasurements?: BodyMeasurementsRecord;
  /** Write-through when BodyMeasurementsScreen saves. */
  setBodyMeasurements?: (record: BodyMeasurementsRecord) => void;
  /** Raw view setter (used for the Settings -> Style Preferences hop). */
  setPostGradView: (view: WardrobeContextValue['postGradView']) => void;
}

const WardrobeContext = createContext<WardrobeContextValue | undefined>(undefined);

export function WardrobeProvider({ children }: { children: ReactNode }) {
  const { user: authUser } = useOptionalAuth();
  const [hydrated, setHydrated] = useState(false);
  const [subjectId, setSubjectId] = useState<string>(() => generateSubjectId());
  const [avatar, setAvatarState] = useState<AvatarProfile | null>(null);
  const [garments, setGarments] = useState<DigitizedGarment[]>([]);
  const [activeLayerIds, setActiveLayerIds] = useState<string[]>([]);
  const [savedOutfits, setSavedOutfits] = useState<SavedOutfit[]>([]);
  const [graduated, setGraduated] = useState(false);
  const [postGradView, setPostGradView] = useState<
    'closet' | 'reveal' | 'add_garment' | 'mirror' | 'retake_body' | 'settings' | 'garment_queue' | 'style_preferences' | 'hairstyles' | 'body_measurements' | 'account'
  >('closet');
  const migratedUidRef = useRef<string | null>(null);
  const latestStateRef = useRef({ subjectId, avatar, garments });
  latestStateRef.current = { subjectId, avatar, garments };

  /** Device-scoped selected style ids (Style Prefs v1; source of truth is
   * the Supabase style_preferences row via stylePreferences.ts, mirrored
   * locally). Loaded after hydration; toggled from StylePreferencesScreen.
   * Consumed at the outfit-generation seam via styleGrammarBridge. */
  const [stylePrefs, setStylePrefs] = useState<string[]>([]);

  /** STYLE ONBOARDING (Onboard v2) — user-scope self/partner arrays + done
   * flag on the user record (user_style_preferences). Hydrated after the
   * store's own hydration; modal writes go through setOnboardingStyleRecord. */
  const [onboardingStyleRecord, setOnboardingStyleRecordState] =
    useState<StyleOnboardingRecord>(readLocalOnboardingMirrorSync);
  const [bodyMeasurements, setBodyMeasurementsState] =
    useState<BodyMeasurementsRecord>(EMPTY_BODY_MEASUREMENTS);

  const [stageIndex, setStageIndexState] = useState<OnboardingStageIndex>(0);
  const [bodyDraft, setBodyDraft] = useState<BodyCaptureDraft | null>(null);
  const [garmentDraft, setGarmentDraft] = useState<GarmentCaptureDraft | null>(null);
  const [activeRenderUri, setActiveRenderUri] = useState<string | null>(null);
  const [activeOutfitId, setActiveOutfitId] = useState<string | null>(null);
  const [renderTriggerKey, setRenderTriggerKey] = useState(0);

  // Hydrate cached avatar/garments/outfits from AsyncStorage (Plan v1 skip rules),
  // falling back to Supabase (profiles / approach2_subjects / completed avatar jobs)
  // when local storage is empty or missing an avatar so users with a valid server-side
  // body photo are never force-looped through S1 body capture.
  useEffect(() => {
    let mounted = true;
    (async () => {
      try {
        const raw = await AsyncStorage.getItem(STORAGE_KEY);
        if (!mounted) return;

        let loadedSubjectId: string | undefined;
        let loadedAvatar: AvatarProfile | null = null;
        let loadedGarments: DigitizedGarment[] = [];
        let loadedOutfits: SavedOutfit[] = [];
        let loadedLayers: string[] = [];
        let loadedGraduated = false;

        if (raw) {
          const parsed = JSON.parse(raw) as Partial<PersistedState>;
          if (parsed.subjectId) {
            loadedSubjectId = parsed.subjectId;
            setSubjectId(parsed.subjectId);
          }
          loadedAvatar = parsed.avatar ?? null;
          loadedGarments = Array.isArray(parsed.garments) ? parsed.garments : [];
          loadedOutfits = Array.isArray(parsed.savedOutfits) ? parsed.savedOutfits : [];
          loadedLayers = Array.isArray(parsed.activeLayerIds)
            ? parsed.activeLayerIds
            : loadedGarments.slice(-1).map((g) => g.garmentId);
          loadedGraduated = Boolean(parsed.graduated);
        }

        if (!loadedAvatar) {
          const remoteAvatar = await fetchExistingBodyPhotoFromSupabase(loadedSubjectId);
          if (!mounted) return;
          void traceEvent(
            String(loadedSubjectId ?? 'unknown'),
            'store_hydrate_remote',
            {
              found: Boolean(remoteAvatar),
              subj: String(remoteAvatar?.subjectId ?? '').slice(-16),
            },
          );
          if (remoteAvatar) {
            loadedAvatar = remoteAvatar;
            if (remoteAvatar.subjectId) {
              setSubjectId(remoteAvatar.subjectId);
            }
          }
        }

        setAvatarState(loadedAvatar);
        setGarments(loadedGarments);
        setSavedOutfits(loadedOutfits);
        // Sanitize restored selection: IDs pointing at garments that no longer
        // exist (deleted / replaced across sessions) must not inflate the count.
        const validLayers = loadedLayers.filter((id) =>
          loadedGarments.some((g) => g.garmentId === id),
        );
        setActiveLayerIds(validLayers);

        // Skip rule (Note #9): cached avatar + garments jump directly into S6 Closet;
        // existing avatar (local or hydrated from Supabase) skips S1/S2 to S3 Garment Snap.
        if (loadedGraduated || (loadedAvatar && loadedGarments.length > 0)) {
          setGraduated(true);
          setPostGradView('closet');
        } else if (loadedAvatar) {
          setStageIndexState(2);
        }
      } catch (hydrateErr) {
        // Fresh state fallback
        void traceEvent('unknown', 'store_hydrate_error', {
          msg: String((hydrateErr as Error)?.message ?? hydrateErr).slice(0, 140),
        });
      } finally {
        if (mounted) setHydrated(true);
      }
    })();
    return () => {
      mounted = false;
    };
  }, []);

  // Auth Gate v1: on sign-in / registration, migrate any prior anonymous
  // avatar + garments + preferences into the new account (re-key DB rows to
  // auth uid + copy/move storage objects to auth-scoped paths), switch identity
  // to `auth_<uid>`, and hydrate any server-side account wardrobe rows so data
  // persists cleanly across restarts and reinstalls.
  useEffect(() => {
    if (!hydrated) return;
    const uid = authUser?.id?.trim();
    if (!uid) {
      if (migratedUidRef.current) {
        // User explicitly signed out of an authenticated account: drop auth-scoped
        // avatar so a subsequent sign-in under another uid cannot inherit it.
        const prevAuthRef = `auth_${migratedUidRef.current}`;
        setAvatarState((prev) =>
          prev && (prev.subjectId === prevAuthRef || prev.subjectId.startsWith('auth_'))
            ? null
            : prev,
        );
      }
      migratedUidRef.current = null;
      return;
    }
    const authRef = `auth_${uid}`;
    if (migratedUidRef.current === uid) return;
    migratedUidRef.current = uid;

    let mounted = true;
    (async () => {
      const snap = latestStateRef.current;
      // If local state holds a different auth account's avatar, clear it before
      // hydrating the newly signed-in account.
      if (
        snap.avatar &&
        snap.avatar.subjectId.startsWith('auth_') &&
        snap.avatar.subjectId !== authRef
      ) {
        setAvatarState(null);
      }
      const priorAnonSubjectId =
        snap.subjectId && !snap.subjectId.startsWith('auth_') ? snap.subjectId : null;

      if (priorAnonSubjectId) {
        const res = await migrateAnonymousDataToAccount({
          userId: uid,
          anonSubjectId: priorAnonSubjectId,
          avatar: snap.avatar,
          garments: snap.garments,
        });
        if (!mounted) return;
        void traceEvent(authRef, 'anon_data_migration', {
          method: res.method,
          migrated: res.migrated,
          copied: res.storageCopied,
          removed: res.storageRemoved,
          prior: priorAnonSubjectId.slice(-16),
        });
        if (res.updatedAvatar) {
          setAvatarState(res.updatedAvatar);
        }
        if (res.updatedGarments.length > 0) {
          setGarments(res.updatedGarments);
        }
        setSubjectId(authRef);
      } else if (snap.subjectId !== authRef) {
        setSubjectId(authRef);
      }

      // Hydrate owned account rows from Supabase (authoritative remote avatar
      // supersedes stale/deleted/different-key cached avatars cleanly)
      const remote = await loadAccountWardrobeFromSupabase(uid);
      if (!mounted) return;
      if (remote.avatar) {
        setAvatarState((prev) => reconcileRemoteAccountAvatar(prev, remote.avatar));
      }
      if (remote.garments.length > 0) {
        setGarments((prev) => {
          const existingIds = new Set(prev.map((g) => g.garmentId));
          const merged = [...prev];
          for (const rg of remote.garments) {
            if (!existingIds.has(rg.garmentId)) {
              merged.push(rg);
            }
          }
          return merged;
        });
      }
      if ((remote.avatar || latestStateRef.current.avatar) && remote.garments.length > 0) {
        setGraduated(true);
      }
    })();

    return () => {
      mounted = false;
    };
  }, [hydrated, authUser?.id]);

  // Prune stale selection IDs whenever the closet contents change (delete /
  // replace / hydration races) so the compose count always equals the true
  // number of selected garments. J report 2026-12-03: "Try on (4)" with 3.
  useEffect(() => {
    if (!hydrated) return;
    setActiveLayerIds((prev) => {
      const valid = prev.filter((id) => garments.some((g) => g.garmentId === id));
      return valid.length === prev.length ? prev : valid;
    });
  }, [hydrated, garments]);

  // Persist changes to AsyncStorage
  useEffect(() => {
    if (!hydrated) return;
    const payload: PersistedState = {
      subjectId,
      avatar,
      garments,
      activeLayerIds,
      savedOutfits,
      graduated,
    };
    AsyncStorage.setItem(STORAGE_KEY, JSON.stringify(payload)).catch(() => {});
  }, [hydrated, subjectId, avatar, garments, activeLayerIds, savedOutfits, graduated]);

  const maxUnlockedStage: OnboardingStageIndex = useMemo(() => {
    if (avatar && garments.length > 0) return 4;
    if (avatar && garmentDraft) return 3;
    if (avatar) return 2;
    if (bodyDraft) return 1;
    return 0;
  }, [avatar, bodyDraft, garmentDraft, garments.length]);

  const setStageIndex = useCallback((idx: OnboardingStageIndex) => {
    setStageIndexState(idx);
  }, []);

  const setAvatar = useCallback((next: AvatarProfile) => {
    setAvatarState(next);
    void persistSubjectAvatarRecord(next.subjectId || latestStateRef.current.subjectId, next);
  }, []);

  const addDigitizedGarment = useCallback((garment: DigitizedGarment) => {
    setGarments((prev) => {
      const idx = prev.findIndex((g) => g.garmentId === garment.garmentId);
      if (idx >= 0) {
        const next = [...prev];
        next[idx] = { ...prev[idx], ...garment };
        return next;
      }
      return [garment, ...prev];
    });
    void persistGarmentRecord(latestStateRef.current.subjectId, garment);
    // J 2026-12-04: a freshly digitized garment becomes the ONLY active layer.
    // The user just uploaded it to see it on the avatar in isolation — carrying
    // over prior selections (e.g. outerwear) rendered stale combos behind it.
    setActiveLayerIds([garment.garmentId]);
    setActiveRenderUri(null);
    setRenderTriggerKey((k) => k + 1);
  }, []);

  const updateGarment = useCallback(
    (garmentId: string, patch: Partial<DigitizedGarment>) => {
      setGarments((prev) =>
        prev.map((g) => (g.garmentId === garmentId ? { ...g, ...patch } : g)),
      );
    },
    [],
  );

  const deleteGarment = useCallback((garmentId: string) => {
    setGarments((prev) => prev.filter((g) => g.garmentId !== garmentId));
    setActiveLayerIds((prev) => prev.filter((id) => id !== garmentId));
  }, []);

  const deleteSavedOutfit = useCallback((outfitId: string) => {
    setSavedOutfits((prev) => prev.filter((o) => o.outfitId !== outfitId));
  }, []);

  const toggleActiveLayer = useCallback((garmentId: string) => {
    setActiveLayerIds((prev) => {
      if (prev.includes(garmentId)) {
        return prev.filter((id) => id !== garmentId);
      }
      const picked = garments.find((g) => g.garmentId === garmentId);
      const filtered = picked
        ? prev.filter((id) => {
            const existing = garments.find((g) => g.garmentId === id);
            return !existing || existing.slot !== picked.slot;
          })
        : prev;
      return [...filtered, garmentId];
    });
  }, [garments]);

  const setActiveRender = useCallback((outfitId: string, renderUri: string) => {
    setActiveOutfitId(outfitId);
    setActiveRenderUri(renderUri);
  }, []);

  const saveCurrentOutfit = useCallback((outfit: SavedOutfit) => {
    setSavedOutfits((prev) => {
      const withoutDup = prev.filter((o) => o.renderUri !== outfit.renderUri);
      return [outfit, ...withoutDup];
    });
    // Plan v1 Note #1: after S5 win, app graduates to Stage 6 (Closet replaces slider)
    setGraduated(true);
    setPostGradView('closet');
  }, []);

  const startAddAnotherGarment = useCallback(() => {
    setGarmentDraft(null);
    if (graduated) {
      setPostGradView('add_garment');
      setStageIndexState(2);
    } else {
      setStageIndexState(2);
    }
  }, [graduated]);

  const openComposeReveal = useCallback(
    (layerIds?: string[], presetRenderUri?: string | null) => {
      if (layerIds && layerIds.length > 0) {
        setActiveLayerIds(layerIds);
      }
      if (presetRenderUri) {
        setActiveRenderUri(presetRenderUri);
      } else {
        setActiveRenderUri(null);
        setRenderTriggerKey((k) => k + 1);
      }
      if (graduated) {
        setPostGradView('reveal');
      } else {
        setStageIndexState(4);
      }
    },
    [graduated],
  );

  const openMirror = useCallback(() => {
    setGraduated(true);
    setPostGradView('mirror');
  }, []);

  const returnToCloset = useCallback(() => {
    setGraduated(true);
    setPostGradView('closet');
  }, []);

  const retakeBody = useCallback(() => {
    setBodyDraft(null);
    if (graduated) {
      setPostGradView('retake_body');
      setStageIndexState(0);
    } else {
      setStageIndexState(0);
    }
  }, [graduated]);

  const keepExistingBodyPhoto = useCallback(() => {
    if (!avatar) return;
    setBodyDraft(null);
    if (graduated) {
      setPostGradView('closet');
    } else {
      setStageIndexState(2);
    }
  }, [avatar, graduated]);

  const openSettings = useCallback(() => {
    setGraduated(true);
    setPostGradView('settings');
  }, []);

  const openGarmentQueue = useCallback(() => {
    setGraduated(true);
    setPostGradView('garment_queue');
  }, []);

  // Style Prefs v1: hydrate the device-scoped selection after the store's
  // own hydration cycle (local subject id is stable by then). Server-first
  // with local-mirror fallback inside loadStylePrefs.
  useEffect(() => {
    if (!hydrated) return;
    let mounted = true;
    void loadStylePrefs(subjectId).then((ids) => {
      if (mounted) setStylePrefs(ids);
    });
    return () => {
      mounted = false;
    };
  }, [hydrated, subjectId]);

  // STYLE ONBOARDING (Onboard v2): hydrate the user-scope record the same
  // way (server-first via loadStyleOnboarding, AsyncStorage mirror fallback).
  useEffect(() => {
    if (!hydrated) return;
    let mounted = true;
    (async () => {
      try {
        const record = await loadStyleOnboarding(subjectId);
        if (mounted) setOnboardingStyleRecordState(record);
      } catch {
        // keep initial/empty state on failure
      }
    })();
    return () => {
      mounted = false;
    };
  }, [hydrated, subjectId]);

  /** Write-through for the modal's finalize/skip: mirror + local state.
   * (Server write lives in styleOnboarding.saveStyleOnboarding.) */
  const setOnboardingStyleRecord = useCallback((record: StyleOnboardingRecord) => {
    setOnboardingStyleRecordState(record);
  }, []);

  // Body Measurements v1: hydrate persisted measurements post-hydration
  // (server-first via user_body_measurements, AsyncStorage mirror fallback).
  useEffect(() => {
    if (!hydrated) return;
    let mounted = true;
    (async () => {
      try {
        const record = await loadBodyMeasurements(subjectId);
        if (mounted) setBodyMeasurementsState(record);
      } catch {
        // keep default empty state on failure
      }
    })();
    return () => {
      mounted = false;
    };
  }, [hydrated, subjectId]);

  const setBodyMeasurements = useCallback((record: BodyMeasurementsRecord) => {
    setBodyMeasurementsState(record);
  }, []);

  const value = useMemo<WardrobeContextValue>(
    () => ({
      hydrated,
      subjectId,
      avatar,
      garments,
      activeLayerIds,
      savedOutfits,
      graduated,
      postGradView,
      stageIndex,
      maxUnlockedStage,
      bodyDraft,
      garmentDraft,
      activeRenderUri,
      activeOutfitId,
      renderTriggerKey,
      setStageIndex,
      setBodyDraft,
      setAvatar,
      setGarmentDraft,
      addDigitizedGarment,
      updateGarment,
      deleteGarment,
      deleteSavedOutfit,
      toggleActiveLayer,
      setActiveRender,
      saveCurrentOutfit,
      startAddAnotherGarment,
      openComposeReveal,
      openMirror,
      returnToCloset,
      retakeBody,
      keepExistingBodyPhoto,
      openSettings,
      openGarmentQueue,
      stylePrefs,
      onboardingStyleRecord,
      setOnboardingStyleRecord,
      bodyMeasurements,
      setBodyMeasurements,
      setPostGradView,
    }),
    [
      hydrated,
      subjectId,
      avatar,
      garments,
      activeLayerIds,
      savedOutfits,
      graduated,
      postGradView,
      stageIndex,
      maxUnlockedStage,
      bodyDraft,
      garmentDraft,
      activeRenderUri,
      activeOutfitId,
      renderTriggerKey,
      setStageIndex,
      setAvatar,
      addDigitizedGarment,
      updateGarment,
      deleteGarment,
      deleteSavedOutfit,
      toggleActiveLayer,
      setActiveRender,
      saveCurrentOutfit,
      startAddAnotherGarment,
      openComposeReveal,
      openMirror,
      returnToCloset,
      retakeBody,
      keepExistingBodyPhoto,
      openSettings,
      openGarmentQueue,
      stylePrefs,
      onboardingStyleRecord,
      setOnboardingStyleRecord,
      bodyMeasurements,
      setBodyMeasurements,
    ],
  );

  return <WardrobeContext.Provider value={value}>{children}</WardrobeContext.Provider>;
}

export function useWardrobe(): WardrobeContextValue {
  const ctx = useContext(WardrobeContext);
  if (!ctx) {
    throw new Error('useWardrobe must be used inside a WardrobeProvider');
  }
  return ctx;
}
