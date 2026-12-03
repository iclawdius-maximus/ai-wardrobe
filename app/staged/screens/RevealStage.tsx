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
import { runOutfitRenderStage } from '../services/stagedPipeline';
import { useWardrobe } from '../state/wardrobeStore';
import { RADIUS, SPACING, STUDIO } from '../theme';
import type { DigitizedGarment } from '../types';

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
 * S5 — The Reveal (Plan v1):
 * - While rendering: shares the identical ProcessingStage spinner (ETA ~3–4 min;
 *   IP-4/IP-5 QA retries run invisibly server-side).
 * - Post-reveal: full-bleed render canvas on #EEF0F3 studio grey,
 *   top-right Share icon (post-reveal only), bottom bar with two buttons max:
 *   `[ Save outfit ]` and `[ Add garment + ]`.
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
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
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
    setErrorMsg(null);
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
        if (ctrl.signal.aborted || (err instanceof Error && err.message === 'CANCELLED')) {
          return;
        }
        startedKeyRef.current = null;
        setErrorMsg(
          "Let's try that again — styling took a little longer than expected.",
        );
      })
      .finally(() => {
        clearInterval(clock);
      });

    return () => {
      clearInterval(clock);
      ctrl.abort();
    };
  }, [isActive, avatar, activeLayers, requestKey, activeRenderUri, setActiveRender]);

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
    startedKeyRef.current = null;
    setErrorMsg(null);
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

  // Show shared ProcessingStage while first render streams or on stage-owned retry
  if (!activeRenderUri) {
    return (
      <ProcessingStage
        stepChip={graduated ? 'Styling outfit' : 'Step 5 of 5 · The Reveal'}
        title="Dressing your studio twin"
        etaLabel="About 3–4 minutes"
        tickerSteps={REVEAL_TICKER}
        visualKind="outfit"
        elapsedSec={elapsedSec}
        errorMessage={errorMsg}
        retakeLabel="Try again"
        onCancel={handleCancel}
        onRetake={handleRetry}
      />
    );
  }

  return (
    <View style={styles.root}>
      {/* Full-bleed render canvas on matching #EEF0F3 studio backdrop */}
      <Image
        source={{ uri: activeRenderUri }}
        style={styles.canvas}
        contentFit="contain"
        transition={280}
      />

      {/* Top bar: back to closet (post-graduation) + Share icon (post-reveal only) */}
      <View style={styles.topBar} pointerEvents="box-none">
        {graduated && onBackToCloset ? (
          <TouchableOpacity style={styles.iconPill} onPress={onBackToCloset}>
            <Text style={styles.iconPillText}>‹ Closet</Text>
          </TouchableOpacity>
        ) : (
          <View />
        )}

        <TouchableOpacity
          style={styles.iconPill}
          onPress={handleShare}
          accessibilityRole="button"
          accessibilityLabel="Share outfit"
        >
          <Text style={styles.iconPillText}>Share ↗</Text>
        </TouchableOpacity>
      </View>

      {/* Bottom action bar — two buttons max per Plan v1 */}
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
          <Text style={styles.secondaryBtnText}>Add garment +</Text>
        </TouchableOpacity>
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
    marginTop: 48,
    marginBottom: 96,
  },
  topBar: {
    position: 'absolute',
    top: 60,
    left: SPACING.md,
    right: SPACING.md,
    flexDirection: 'row',
    justifyContent: 'space-between',
    alignItems: 'center',
  },
  iconPill: {
    backgroundColor: STUDIO.surface,
    borderWidth: 1,
    borderColor: STUDIO.border,
    borderRadius: RADIUS.pill,
    paddingHorizontal: 14,
    paddingVertical: 8,
  },
  iconPillText: {
    fontSize: 14,
    fontWeight: '600',
    color: STUDIO.ink,
  },
  actionBar: {
    position: 'absolute',
    bottom: 0,
    left: 0,
    right: 0,
    flexDirection: 'row',
    gap: 10,
    paddingHorizontal: SPACING.lg,
    paddingTop: SPACING.sm,
    paddingBottom: SPACING.xl,
    backgroundColor: STUDIO.bg,
  },
  primaryBtn: {
    flex: 1,
    height: 54,
    borderRadius: RADIUS.md,
    backgroundColor: STUDIO.ctaBg,
    alignItems: 'center',
    justifyContent: 'center',
  },
  primaryBtnText: {
    color: STUDIO.ctaText,
    fontSize: 16,
    fontWeight: '700',
  },
  secondaryBtn: {
    flex: 1,
    height: 54,
    borderRadius: RADIUS.md,
    backgroundColor: STUDIO.surface,
    borderWidth: 1,
    borderColor: STUDIO.border,
    alignItems: 'center',
    justifyContent: 'center',
  },
  secondaryBtnText: {
    color: STUDIO.ink,
    fontSize: 16,
    fontWeight: '700',
  },
});
