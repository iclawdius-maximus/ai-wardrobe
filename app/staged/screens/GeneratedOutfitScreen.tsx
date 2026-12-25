import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  Modal,
  ScrollView,
  StyleSheet,
  Text,
  TouchableOpacity,
  View,
} from 'react-native';
import { Image } from 'expo-image';
import { MONO_TEXT, RADIUS, SPACING, STUDIO } from '../theme';
import { ProcessingStage } from '../components/ProcessingStage';
import {
  getOutfitNotificationTarget,
  scheduleOutfitReadyNotification,
} from '../services/outfitNotifications';
import {
  canSeedGenerateOutfit,
  generateOutfitFromGarment,
} from '../services/outfitGen';
import { loadStyleGrammarForGeneration } from '../services/styleGrammarBridge';
import { runOutfitRenderStage } from '../services/stagedPipeline';
import { useWardrobe } from '../state/wardrobeStore';
import { SLOT_DISPLAY_LABEL, type DigitizedGarment, type SavedOutfit } from '../types';
import {
  resolveStageErrorPresentation,
  type StageErrorPresentation,
} from '../utils/stageErrors';

const GEN_TICKER = [
  'Reading the seed garment',
  'Balancing silhouette and palette',
  'Composing the full look',
  'Dressing your studio twin',
  'Finishing studio lighting',
];

/** Visible OTA delivery marker (Techniques-feature convention). */
const OUTFIT_GEN_MARKER = 'Outfit Gen v1 · generated from your garment';

interface GeneratedOutfitScreenProps {
  /** Seed garment chosen via the closet ellipsis menu. */
  seedGarmentId: string;
  /** Pre-existing outfit to display directly (notification tap on a saved look). */
  outfitId?: string;
  onClose: () => void;
  /** Optional store-backed delete (Favorites parity). */
  onDeleteOutfit?: (outfit: SavedOutfit) => void;
}

/**
 * Generate Outfit by Garment (v1):
 * - Generates an attribute-compatible outfit around the seed garment
 *   (outfitGen.ts; styleGrammar seam kept for the pending style feature).
 * - Renders through the standard engine pipeline (FASHN v1.5 track2_vton),
 *   reusing the exact RevealStage call path.
 * - On completion: schedules the local "outfit ready" notification and
 *   saves the look to Favorites (the app's outfits list).
 * - Outfit screen: render + avatar take the majority; garment chips with
 *   names as supporting info; Studio design conventions (glass sheet,
 *   hairline borders, lime primary CTA).
 */
export function GeneratedOutfitScreen({
  seedGarmentId,
  outfitId: presetOutfitId,
  onClose,
  onDeleteOutfit,
}: GeneratedOutfitScreenProps) {
  const {
    avatar,
    garments,
    savedOutfits,
    deleteSavedOutfit,
    saveCurrentOutfit,
    subjectId,
  } = useWardrobe();

  const seed = useMemo(
    () => garments.find((g) => g.garmentId === seedGarmentId) ?? null,
    [garments, seedGarmentId],
  );

  const [phase, setPhase] = useState<'generating' | 'reveal' | 'error'>(
    presetOutfitId ? 'reveal' : 'generating',
  );
  const [elapsedSec, setElapsedSec] = useState(0);
  const [stageError, setStageError] = useState<StageErrorPresentation | null>(null);
  const [result, setResult] = useState<{ outfitId: string; renderUri: string; layerIds: string[]; engineUsed?: string } | null>(
    () => {
      if (!presetOutfitId) return null;
      const preset = savedOutfits.find((o) => o.outfitId === presetOutfitId);
      return preset
        ? { outfitId: preset.outfitId, renderUri: preset.renderUri, layerIds: preset.layerIds, engineUsed: preset.engineUsed }
        : null;
    },
  );
  const startedRef = useRef(false);

  const layers: DigitizedGarment[] = useMemo(() => {
    if (!result) return seed ? [seed] : [];
    return result.layerIds
      .map((id) => garments.find((g) => g.garmentId === id))
      .filter((g): g is DigitizedGarment => Boolean(g));
  }, [garments, result, seed]);

  const outfitTitle = useMemo(() => {
    if (layers.length === 0) return 'Generated outfit';
    const names = layers.map((g) => g.name || SLOT_DISPLAY_LABEL[g.slot]);
    return names.length === 1 ? names[0] : names.join(' + ');
  }, [layers]);

  const runGeneration = useCallback(async () => {
    if (!avatar || !seed) return;
    // Style Prefs v1 read side: load the user's selected styles adjacent to
    // the call site and thread them into the documented STYLE INTEGRATION
    // POINT seam (styleGrammar). v1 bridge supplies ids + formality centers;
    // full quantitative grammar mapping is TODO in styleGrammarBridge.ts.
    const { styleGrammars } = await loadStyleGrammarForGeneration(subjectId);
    const primaryGrammar = styleGrammars?.[0];
    const gen = generateOutfitFromGarment(seed, garments, {
      styleGrammar: primaryGrammar,
    });
    const layerGarments = gen.layerIds
      .map((id) => garments.find((g) => g.garmentId === id))
      .filter((g): g is DigitizedGarment => Boolean(g));
    if (layerGarments.length === 0) {
      setStageError({
        kind: 'server',
        title: 'Could not compose an outfit',
        body: 'Add a few more garments to your closet first.',
        preferRetry: false,
      });
      setPhase('error');
      return;
    }

    setPhase('generating');
    setElapsedSec(0);
    const clock = setInterval(() => setElapsedSec((s) => s + 1), 1000);

    try {
      const res = await runOutfitRenderStage(avatar, layerGarments, {
        onProgress: (_stage, sec) => setElapsedSec(sec),
      });
      const outfitId = res.outfitId;
      setResult({ outfitId, renderUri: res.renderUri, layerIds: gen.layerIds, engineUsed: res.engineUsed });
      setPhase('reveal');
      // Save to Favorites (the app's outfits list) immediately.
      saveCurrentOutfit({
        outfitId,
        avatarUri: avatar.avatarUri,
        renderUri: res.renderUri,
        layerIds: gen.layerIds,
        engineUsed: res.engineUsed,
        createdAt: new Date().toISOString(),
      });
      // Local "ready" notification (guarded no-op when native module absent).
      void scheduleOutfitReadyNotification(outfitId);
    } catch (err) {
      const resolved = resolveStageErrorPresentation('reveal', err, {
        defaultTitle: 'Could not finish render',
      });
      if (!resolved) return; // cancelled
      setStageError(resolved);
      setPhase('error');
    } finally {
      clearInterval(clock);
    }
  }, [avatar, garments, saveCurrentOutfit, seed]);

  // Kick generation once on mount (and on Retry).
  useEffect(() => {
    if (presetOutfitId || startedRef.current) return;
    if (!avatar || !seed) return;
    if (!canSeedGenerateOutfit(seed, garments)) {
      setStageError({
        kind: 'server',
        title: 'Not enough garments',
        body: `Add matching pieces (e.g. ${
          seed.slot === 'shoes' ? 'a top and bottom' : 'companion garments'
        }) so the engine can complete this look.`,
        preferRetry: false,
      });
      setPhase('error');
      startedRef.current = true;
      return;
    }
    startedRef.current = true;
    void runGeneration();
  }, [avatar, garments, presetOutfitId, runGeneration, seed]);

  const displayOutfit: SavedOutfit | null = useMemo(() => {
    if (!result || !avatar) return null;
    return {
      outfitId: result.outfitId,
      avatarUri: avatar.avatarUri,
      renderUri: result.renderUri,
      layerIds: result.layerIds,
      engineUsed: result.engineUsed,
      createdAt: new Date().toISOString(),
    };
  }, [avatar, result]);

  const handleDelete = () => {
    if (!result) return;
    if (onDeleteOutfit) {
      onDeleteOutfit(displayOutfit as SavedOutfit);
    } else {
      deleteSavedOutfit(result.outfitId);
    }
    onClose();
  };

  if (!seed && !presetOutfitId) {
    return (
      <View style={styles.centerBox}>
        <Text style={styles.emptyTitle}>Garment not found</Text>
        <TouchableOpacity style={styles.ghostPill} onPress={onClose}>
          <Text style={styles.ghostPillText}>‹ Closet</Text>
        </TouchableOpacity>
      </View>
    );
  }

  // Generating / error phase
  if (phase !== 'reveal' || !displayOutfit) {
    return (
      <View style={styles.root} testID="generated-outfit-screen">
        <View style={styles.processWrap}>
          <ProcessingStage
            stepChip="Generate outfit"
            title="Composing an outfit around your garment"
            errorTitle={stageError?.title ?? 'Could not finish the look'}
            etaLabel="About 3–4 minutes"
            tickerSteps={GEN_TICKER}
            visualKind="outfit"
            elapsedSec={elapsedSec}
            errorMessage={stageError?.body ?? null}
            preferRetry={stageError?.preferRetry ?? true}
            retryLabel="Try again"
            backLabel="‹ Closet"
            onBack={onClose}
            onCancel={onClose}
            onRetry={stageError?.preferRetry ? () => void runGeneration() : undefined}
          />
        </View>
      </View>
    );
  }

  // Reveal phase — outfit (render on avatar) takes the majority; chips below.
  const matchedGarments = layers;
  return (
    <View style={styles.root} testID="generated-outfit-screen">
      {/* Top bar */}
      <View style={styles.topBar}>
        <TouchableOpacity
          style={styles.ghostPill}
          onPress={onClose}
          accessibilityRole="button"
          accessibilityLabel="Back to Closet"
        >
          <Text style={styles.ghostPillText}>‹ Closet</Text>
        </TouchableOpacity>
        <TouchableOpacity
          style={styles.iconCircle}
          onPress={handleDelete}
          accessibilityRole="button"
          accessibilityLabel="Delete generated outfit"
        >
          <Text style={styles.moreDots}>···</Text>
        </TouchableOpacity>
      </View>

      {/* Majority: the full-body render (avatar in the generated outfit) */}
      <View style={styles.stageWrap}>
        <View style={styles.contactShadow} pointerEvents="none" />
        <Image source={{ uri: displayOutfit.renderUri }} style={styles.stageImage} contentFit="contain" />
      </View>

      {/* Bottom frosted detail sheet — glass convention */}
      <View style={styles.sheet}>
        <View style={styles.grabHandle} />
        <View style={styles.markerRow}>
          <Text style={styles.markerText}>{OUTFIT_GEN_MARKER}</Text>
        </View>

        <View style={styles.sheetHeader}>
          <Text style={styles.sheetTitle} numberOfLines={1}>
            {outfitTitle}
          </Text>
          <Text style={styles.layerCount}>
            {layers.length} {layers.length === 1 ? 'PIECE' : 'PIECES'}
          </Text>
        </View>

        {matchedGarments.length > 0 && (
          <ScrollView horizontal showsHorizontalScrollIndicator={false} contentContainerStyle={styles.pieceRow}>
            {matchedGarments.map((g) => (
              <View key={g.garmentId} style={styles.pieceChip}>
                <View style={styles.pieceThumbWrap}>
                  <Image source={{ uri: g.cutoutUri }} style={styles.pieceThumb} contentFit="contain" />
                </View>
                <View style={styles.pieceMeta}>
                  <Text style={styles.pieceName} numberOfLines={1}>
                    {g.name || SLOT_DISPLAY_LABEL[g.slot]}
                  </Text>
                  {g.size ? <Text style={styles.pieceSize}>{g.size}</Text> : null}
                </View>
              </View>
            ))}
          </ScrollView>
        )}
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
  centerBox: {
    flex: 1,
    backgroundColor: STUDIO.bg,
    alignItems: 'center',
    justifyContent: 'center',
    gap: 14,
  },
  emptyTitle: {
    fontSize: 16,
    fontWeight: '600',
    color: STUDIO.inkSecondary,
  },
  processWrap: {
    flex: 1,
  },
  topBar: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
    paddingHorizontal: SPACING.page,
    paddingBottom: SPACING.sm,
  },
  ghostPill: {
    height: 36,
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'center',
    gap: 6,
    backgroundColor: STUDIO.surface,
    borderWidth: 1,
    borderColor: STUDIO.borderHairline,
    borderRadius: RADIUS.pill,
    paddingHorizontal: 14,
  },
  ghostPillText: {
    fontSize: 13.5,
    fontWeight: '600',
    color: STUDIO.ink,
  },
  iconCircle: {
    width: 36,
    height: 36,
    borderRadius: RADIUS.pill,
    backgroundColor: STUDIO.surface,
    borderWidth: 1,
    borderColor: STUDIO.borderHairline,
    alignItems: 'center',
    justifyContent: 'center',
  },
  moreDots: {
    fontSize: 15,
    fontWeight: '700',
    color: STUDIO.ink,
    letterSpacing: 1,
  },
  stageWrap: {
    flex: 1,
    alignItems: 'center',
    justifyContent: 'center',
    paddingHorizontal: SPACING.page,
    paddingVertical: SPACING.sm,
  },
  contactShadow: {
    position: 'absolute',
    bottom: 16,
    width: 168,
    height: 16,
    borderRadius: RADIUS.pill,
    backgroundColor: STUDIO.contactShadow,
  },
  stageImage: {
    width: '100%',
    height: '100%',
  },
  sheet: {
    backgroundColor: STUDIO.sheetBg,
    borderTopLeftRadius: RADIUS.sheet,
    borderTopRightRadius: RADIUS.sheet,
    borderTopWidth: 1,
    borderColor: STUDIO.borderHairline,
    paddingTop: 10,
    paddingHorizontal: SPACING.page,
    paddingBottom: 18,
    gap: 12,
  },
  grabHandle: {
    alignSelf: 'center',
    width: 38,
    height: 4,
    borderRadius: RADIUS.pill,
    backgroundColor: STUDIO.borderStrong,
  },
  markerRow: {
    alignSelf: 'flex-start',
    backgroundColor: STUDIO.accentSoft,
    borderColor: STUDIO.accentBorder,
    borderWidth: 1,
    borderRadius: RADIUS.pill,
    paddingHorizontal: 10,
    paddingVertical: 4,
  },
  markerText: {
    ...MONO_TEXT,
    fontSize: 10.5,
    fontWeight: '700',
    letterSpacing: 0.6,
    color: STUDIO.ink,
  },
  sheetHeader: {
    flexDirection: 'row',
    alignItems: 'baseline',
    justifyContent: 'space-between',
    gap: 10,
  },
  sheetTitle: {
    fontSize: 19,
    fontWeight: '700',
    letterSpacing: -0.35,
    color: STUDIO.ink,
    flex: 1,
  },
  layerCount: {
    ...MONO_TEXT,
    fontSize: 11,
    fontWeight: '600',
    letterSpacing: 0.6,
    color: STUDIO.inkMuted,
  },
  pieceRow: {
    gap: 8,
  },
  pieceChip: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 8,
    backgroundColor: STUDIO.bg,
    borderWidth: 1,
    borderColor: STUDIO.borderHairline,
    borderRadius: RADIUS.md,
    paddingVertical: 7,
    paddingHorizontal: 9,
    minWidth: 112,
    maxWidth: 156,
  },
  pieceThumbWrap: {
    width: 34,
    height: 38,
    borderRadius: RADIUS.xs,
    backgroundColor: STUDIO.surface,
    alignItems: 'center',
    justifyContent: 'center',
    overflow: 'hidden',
  },
  pieceThumb: {
    width: '100%',
    height: '100%',
  },
  pieceMeta: {
    flex: 1,
    gap: 2,
  },
  pieceName: {
    fontSize: 12.5,
    fontWeight: '600',
    color: STUDIO.ink,
  },
  pieceSize: {
    ...MONO_TEXT,
    fontSize: 10.5,
    fontWeight: '600',
    color: STUDIO.inkSecondary,
  },
});
