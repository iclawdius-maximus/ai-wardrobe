import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  Share,
  StyleSheet,
  Text,
  TouchableOpacity,
  View,
} from 'react-native';
import { Image } from 'expo-image';
import { ProcessingStage } from '../components/ProcessingStage';
import { ICON_SHARE_INK } from '../components/StudioIcons';
import { TelemetryChip } from '../components/TelemetryChip';
import { runOutfitRenderStage } from '../services/stagedPipeline';
import { useWardrobe } from '../state/wardrobeStore';
import { RADIUS, SPACING, STUDIO } from '../theme';
import { SLOT_DISPLAY_LABEL, type DigitizedGarment } from '../types';
import {
  resolveStageErrorPresentation,
  type StageErrorPresentation,
} from '../utils/stageErrors';

interface RevealStageProps {
  isActive: boolean;
  onAddAnotherGarment: () => void;
  onBackToCloset?: () => void;
}

const REVEAL_TICKER = [
  'Matching your proportions',
  'Draping fabric to your frame',
  'Finishing studio lighting',
];

/**
 * S5 — The Reveal (Monolith Studio, onboarding + post-graduation compose):
 * - While rendering: shared Monolith ProcessingStage spinner with SF Mono elapsed
 *   timer, drafting-grid silhouette card, and structured fact ticker.
 * - Post-reveal: full-bleed render canvas on #EEF0F3 Studio Plaster, frosted top bar
 *   (`THE REVEAL` / `‹ Closet` + `Share`), floating active garment caption pill, and
 *   two-button bottom dock (`Save outfit` Safety Lime + `+ Add garment` secondary).
 */
export function RevealStage({
  isActive,
  onAddAnotherGarment,
  onBackToCloset,
}: RevealStageProps) {
  const {
    avatar,
    garments,
    activeLayerIds,
    activeRenderUri,
    activeOutfitId,
    renderTriggerKey,
    graduated,
    setActiveRender,
    saveCurrentOutfit,
  } = useWardrobe();

  const [elapsedSec, setElapsedSec] = useState(0);
  const [stageError, setStageError] = useState<StageErrorPresentation | null>(null);
  const [engineUsed, setEngineUsed] = useState<string | undefined>(undefined);
  const [retrySeed, setRetrySeed] = useState(0);

  const startedKeyRef = useRef<string | null>(null);
  const abortRef = useRef<AbortController | null>(null);

  const activeLayers: DigitizedGarment[] = useMemo(() => {
    const picked = garments.filter((g) => activeLayerIds.includes(g.garmentId));
    return picked.length > 0 ? picked : garments.slice(0, 1);
  }, [garments, activeLayerIds]);

  const requestKey = useMemo(() => {
    if (!avatar || activeLayers.length === 0) return null;
    return `${avatar.avatarId}|${activeLayers.map((g) => g.garmentId).join(',')}|${renderTriggerKey}|${retrySeed}`;
  }, [avatar, activeLayers, renderTriggerKey, retrySeed]);

  useEffect(() => {
    if (!isActive || !avatar || activeLayers.length === 0 || !requestKey) return;
    if (activeRenderUri) return;
    if (startedKeyRef.current === requestKey) return;

    startedKeyRef.current = requestKey;
    const ctrl = new AbortController();
    abortRef.current = ctrl;
    setStageError(null);
    setElapsedSec(0);

    const clock = setInterval(() => {
      setElapsedSec((s) => s + 1);
    }, 1000);

    runOutfitRenderStage(avatar, activeLayers, {
      signal: ctrl.signal,
      onProgress: (_stage, sec) => setElapsedSec(sec),
    })
      .then((res) => {
        if (ctrl.signal.aborted) return;
        setEngineUsed(res.engineUsed);
        setActiveRender(res.outfitId, res.renderUri);
      })
      .catch((err: unknown) => {
        if (ctrl.signal.aborted) {
          return;
        }
        const resolved = resolveStageErrorPresentation('reveal', err, {
          defaultTitle: graduated ? 'Could not finish render' : 'Styling interrupted',
        });
        if (!resolved) {
          return;
        }
        startedKeyRef.current = null;
        setStageError(resolved);
      })
      .finally(() => {
        clearInterval(clock);
      });

    return () => {
      clearInterval(clock);
      ctrl.abort();
    };
  }, [isActive, avatar, activeLayers, requestKey, activeRenderUri, setActiveRender, graduated]);

  const handleCancel = () => {
    abortRef.current?.abort();
    startedKeyRef.current = null;
    if (graduated && onBackToCloset) {
      onBackToCloset();
    } else {
      onAddAnotherGarment();
    }
  };

  const handleRetry = () => {
    abortRef.current?.abort();
    startedKeyRef.current = null;
    setStageError(null);
    setRetrySeed((n) => n + 1);
  };

  const handleShare = async () => {
    if (!activeRenderUri) return;
    try {
      await Share.share({
        message: 'Styled in AI Wardrobe',
        url: activeRenderUri,
      });
    } catch {
      // User dismissed share sheet
    }
  };

  const handleSaveOutfit = () => {
    if (!avatar || !activeRenderUri) return;
    saveCurrentOutfit({
      outfitId: activeOutfitId || `out_${Date.now().toString(36)}`,
      avatarUri: avatar.avatarUri,
      renderUri: activeRenderUri,
      layerIds: activeLayers.map((g) => g.garmentId),
      engineUsed,
      createdAt: new Date().toISOString(),
    });
  };

  const layerSummary = useMemo(() => {
    if (activeLayers.length === 0) return null;
    if (activeLayers.length === 1) {
      const only = activeLayers[0];
      const base = only.name || SLOT_DISPLAY_LABEL[only.slot];
      return only.size ? `${base} · Size ${only.size}` : base;
    }
    return activeLayers
      .map((g) => g.name || SLOT_DISPLAY_LABEL[g.slot])
      .join(' · ');
  }, [activeLayers]);

  // Show shared ProcessingStage while first render streams or on stage-owned retry
  if (!activeRenderUri) {
    const postGradChip =
      activeLayers.length > 0
        ? `Styling outfit · ${activeLayers.length} ${activeLayers.length === 1 ? 'layer' : 'layers'}`
        : 'Styling outfit';
    const layeringSub =
      graduated && activeLayers.length > 1
        ? `Layering ${activeLayers.map((g) => g.name || SLOT_DISPLAY_LABEL[g.slot]).join(' → ')}`
        : undefined;

    return (
      <ProcessingStage
        stepChip={graduated ? postGradChip : 'Step 5 of 5 · The Reveal'}
        title="Dressing your studio twin"
        errorTitle={
          stageError?.title ?? (graduated ? 'Could not finish render' : 'Styling interrupted')
        }
        etaLabel="About 3–4 minutes"
        etaSubLabel={layeringSub}
        tickerSteps={REVEAL_TICKER}
        visualKind="outfit"
        elapsedSec={elapsedSec}
        errorMessage={stageError?.body ?? null}
        preferRetry={stageError?.preferRetry ?? true}
        retryLabel="Try again"
        backLabel={graduated && onBackToCloset ? '‹ Closet' : undefined}
        onBack={graduated && onBackToCloset ? handleCancel : undefined}
        isOnboarding={!graduated}
        onCancel={handleCancel}
        onRetry={handleRetry}
      />
    );
  }

  return (
    <View style={styles.root}>
      {/* Full-bleed render canvas on matching #EEF0F3 Studio Plaster backdrop */}
      <Image
        source={{ uri: activeRenderUri }}
        style={[styles.canvas, graduated && styles.canvasPostGrad]}
        contentFit="contain"
        transition={280}
      />

      {/* Top bar: ‹ Closet (post-graduation) or THE REVEAL chip (onboarding) + Share pill */}
      <View style={[styles.topBar, graduated && styles.topBarPostGrad]} pointerEvents="box-none">
        {graduated && onBackToCloset ? (
          <TouchableOpacity style={styles.ghostPill} onPress={onBackToCloset}>
            <Text style={styles.ghostPillText}>‹ Closet</Text>
          </TouchableOpacity>
        ) : (
          <TelemetryChip label="The Reveal" tone="step" showDot uppercase />
        )}

        <TouchableOpacity
          style={styles.ghostPill}
          onPress={handleShare}
          accessibilityRole="button"
          accessibilityLabel="Share outfit"
        >
          <Image source={{ uri: ICON_SHARE_INK }} style={styles.shareIcon} contentFit="contain" />
          <Text style={styles.ghostPillText}>Share</Text>
        </TouchableOpacity>
      </View>

      {/* Bottom dock: active garment caption pill + two-button bar */}
      <View style={styles.bottomDock}>
        {layerSummary && (
          <View style={styles.captionPill}>
            <View style={styles.captionDot} />
            <Text style={styles.captionText} numberOfLines={1}>
              {layerSummary}
            </Text>
          </View>
        )}

        <View style={styles.actionBar}>
          <TouchableOpacity
            style={styles.primaryBtn}
            onPress={handleSaveOutfit}
            accessibilityRole="button"
          >
            <Text style={styles.primaryBtnText}>Save outfit</Text>
          </TouchableOpacity>

          <TouchableOpacity
            style={styles.secondaryBtn}
            onPress={onAddAnotherGarment}
            accessibilityRole="button"
          >
            <Text style={styles.secondaryBtnText}>+ Add garment</Text>
          </TouchableOpacity>
        </View>
      </View>
    </View>
  );
}

const styles = StyleSheet.create({
  root: {
    flex: 1,
    backgroundColor: STUDIO.bg,
  },
  canvas: {
    flex: 1,
    width: '100%',
    backgroundColor: STUDIO.bg,
    marginTop: 96,
    marginBottom: 142,
  },
  canvasPostGrad: {
    marginTop: 64,
  },
  topBar: {
    position: 'absolute',
    top: 94,
    left: SPACING.page,
    right: SPACING.page,
    flexDirection: 'row',
    justifyContent: 'space-between',
    alignItems: 'center',
  },
  topBarPostGrad: {
    top: 58,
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
    shadowColor: STUDIO.shadowColor,
    shadowOffset: { width: 0, height: 2 },
    shadowOpacity: 0.05,
    shadowRadius: 6,
    elevation: 1,
  },
  shareIcon: {
    width: 15,
    height: 15,
  },
  ghostPillText: {
    fontSize: 13.5,
    fontWeight: '600',
    color: STUDIO.ink,
  },
  bottomDock: {
    position: 'absolute',
    bottom: 0,
    left: 0,
    right: 0,
    paddingHorizontal: SPACING.page,
    paddingTop: SPACING.sm,
    paddingBottom: SPACING.xl,
    backgroundColor: STUDIO.bg,
    alignItems: 'center',
    gap: 12,
  },
  captionPill: {
    maxWidth: '100%',
    flexDirection: 'row',
    alignItems: 'center',
    gap: 7,
    backgroundColor: STUDIO.glassBg,
    borderWidth: 1,
    borderColor: STUDIO.borderHairline,
    borderRadius: RADIUS.pill,
    paddingHorizontal: 14,
    paddingVertical: 7,
  },
  captionDot: {
    width: 7,
    height: 7,
    borderRadius: RADIUS.pill,
    backgroundColor: STUDIO.accentLime,
    borderWidth: 1,
    borderColor: STUDIO.accentBorder,
  },
  captionText: {
    fontSize: 13,
    fontWeight: '600',
    color: STUDIO.inkSecondary,
    flexShrink: 1,
  },
  actionBar: {
    width: '100%',
    flexDirection: 'row',
    gap: 10,
  },
  primaryBtn: {
    flex: 1,
    height: 54,
    borderRadius: RADIUS.md,
    backgroundColor: STUDIO.ctaBg,
    borderWidth: 1,
    borderColor: STUDIO.ctaBorder,
    alignItems: 'center',
    justifyContent: 'center',
  },
  primaryBtnText: {
    color: STUDIO.ctaText,
    fontSize: 16,
    fontWeight: '700',
    letterSpacing: -0.2,
  },
  secondaryBtn: {
    flex: 1,
    height: 54,
    borderRadius: RADIUS.md,
    backgroundColor: STUDIO.surface,
    borderWidth: 1,
    borderColor: STUDIO.borderStrong,
    alignItems: 'center',
    justifyContent: 'center',
  },
  secondaryBtnText: {
    color: STUDIO.ink,
    fontSize: 16,
    fontWeight: '700',
    letterSpacing: -0.2,
  },
});
