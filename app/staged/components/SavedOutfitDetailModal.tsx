import React, { useMemo } from 'react';
import {
  Modal,
  ScrollView,
  Share,
  StyleSheet,
  Text,
  TouchableOpacity,
  View,
} from 'react-native';
import { Image } from 'expo-image';
import { MONO_TEXT, RADIUS, SPACING, STUDIO } from '../theme';
import { SLOT_DISPLAY_LABEL, type DigitizedGarment, type SavedOutfit } from '../types';
import { ICON_MIRROR_ON_LIME, ICON_SHARE_INK } from './StudioIcons';

interface SavedOutfitDetailModalProps {
  outfit: SavedOutfit | null;
  garments: DigitizedGarment[];
  onClose: () => void;
  onRemixInMirror: () => void;
  onDelete: (outfit: SavedOutfit) => void;
}

const MONTH_SHORT = [
  'JAN',
  'FEB',
  'MAR',
  'APR',
  'MAY',
  'JUN',
  'JUL',
  'AUG',
  'SEP',
  'OCT',
  'NOV',
  'DEC',
] as const;

function formatSavedDate(iso: string): string {
  const dt = new Date(iso);
  if (Number.isNaN(dt.getTime())) return 'SAVED';
  return `SAVED ${MONTH_SHORT[dt.getMonth()]} ${dt.getDate()}`;
}

/**
 * Pure-presentational Saved Outfit Detail modal (Monolith Studio):
 * Reachable from Closet's Saved outfits cards. Displays the full-body saved render
 * on #EEF0F3 Studio Plaster, matched garment chips, native Share sheet trigger,
 * Remix in Mirror action, and delete confirmation hook.
 */
export function SavedOutfitDetailModal({
  outfit,
  garments,
  onClose,
  onRemixInMirror,
  onDelete,
}: SavedOutfitDetailModalProps) {
  const matchedGarments = useMemo(() => {
    if (!outfit) return [];
    return outfit.layerIds
      .map((id) => garments.find((g) => g.garmentId === id))
      .filter((g): g is DigitizedGarment => Boolean(g));
  }, [outfit, garments]);

  if (!outfit) return null;

  const pieceCount = outfit.layerIds.length;
  const lookTitle =
    pieceCount >= 2
      ? `${pieceCount}-piece layered look`
      : pieceCount === 1
        ? '1-piece studio look'
        : 'Saved look';

  const handleShare = async () => {
    try {
      await Share.share({
        message: 'Styled in AI Wardrobe',
        url: outfit.renderUri,
      });
    } catch {
      // User dismissed native share sheet
    }
  };

  return (
    <Modal
      visible={Boolean(outfit)}
      animationType="slide"
      presentationStyle="fullScreen"
      onRequestClose={onClose}
    >
      <View style={styles.root}>
        {/* Top bar */}
        <View style={styles.topBar}>
          <TouchableOpacity
            style={styles.ghostPill}
            onPress={onClose}
            accessibilityRole="button"
            accessibilityLabel="Back to Saved outfits"
          >
            <Text style={styles.ghostPillText}>‹ Saved outfits</Text>
          </TouchableOpacity>

          <View style={styles.topRight}>
            <TouchableOpacity
              style={styles.iconCircle}
              onPress={() => onDelete(outfit)}
              accessibilityRole="button"
              accessibilityLabel="Delete saved outfit"
            >
              <Text style={styles.moreDots}>···</Text>
            </TouchableOpacity>

            <TouchableOpacity
              style={styles.ghostPill}
              onPress={handleShare}
              accessibilityRole="button"
              accessibilityLabel="Share saved outfit"
            >
              <Image
                source={{ uri: ICON_SHARE_INK }}
                style={styles.shareIcon}
                contentFit="contain"
              />
              <Text style={styles.ghostPillText}>Share</Text>
            </TouchableOpacity>
          </View>
        </View>

        {/* Full-body studio render */}
        <View style={styles.stageWrap}>
          <View style={styles.contactShadow} pointerEvents="none" />
          <Image
            source={{ uri: outfit.renderUri }}
            style={styles.stageImage}
            contentFit="contain"
          />
        </View>

        {/* Bottom frosted detail sheet */}
        <View style={styles.sheet}>
          <View style={styles.grabHandle} />

          <View style={styles.sheetHeader}>
            <Text style={styles.sheetTitle} numberOfLines={1}>
              {lookTitle}
            </Text>
            <Text style={styles.savedDate}>{formatSavedDate(outfit.createdAt)}</Text>
          </View>

          {matchedGarments.length > 0 && (
            <ScrollView
              horizontal
              showsHorizontalScrollIndicator={false}
              contentContainerStyle={styles.pieceRow}
            >
              {matchedGarments.map((g) => (
                <View key={g.garmentId} style={styles.pieceChip}>
                  <View style={styles.pieceThumbWrap}>
                    <Image
                      source={{ uri: g.cutoutUri }}
                      style={styles.pieceThumb}
                      contentFit="contain"
                    />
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

          <View style={styles.ctaRow}>
            <TouchableOpacity
              style={styles.primaryCta}
              onPress={onRemixInMirror}
              accessibilityRole="button"
            >
              <Image
                source={{ uri: ICON_MIRROR_ON_LIME }}
                style={styles.ctaIcon}
                contentFit="contain"
              />
              <Text style={styles.primaryCtaText}>Remix in Mirror</Text>
            </TouchableOpacity>

            <TouchableOpacity
              style={styles.secondaryCta}
              onPress={handleShare}
              accessibilityRole="button"
            >
              <Image
                source={{ uri: ICON_SHARE_INK }}
                style={styles.ctaIcon}
                contentFit="contain"
              />
              <Text style={styles.secondaryCtaText}>Share</Text>
            </TouchableOpacity>
          </View>
        </View>
      </View>
    </Modal>
  );
}

const styles = StyleSheet.create({
  root: {
    flex: 1,
    backgroundColor: STUDIO.bg,
    paddingTop: 58,
  },
  topBar: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
    paddingHorizontal: SPACING.page,
    paddingBottom: SPACING.sm,
  },
  topRight: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 8,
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
  shareIcon: {
    width: 15,
    height: 15,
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
    paddingHorizontal: SPACING.page,
    paddingTop: 10,
    paddingBottom: SPACING.xl,
    gap: 14,
  },
  grabHandle: {
    alignSelf: 'center',
    width: 38,
    height: 4,
    borderRadius: RADIUS.pill,
    backgroundColor: STUDIO.borderStrong,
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
  savedDate: {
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
    padding: 3,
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
  ctaRow: {
    flexDirection: 'row',
    gap: 10,
  },
  primaryCta: {
    flex: 1.45,
    height: 54,
    borderRadius: RADIUS.md,
    backgroundColor: STUDIO.ctaBg,
    borderWidth: 1,
    borderColor: STUDIO.ctaBorder,
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'center',
    gap: 7,
  },
  primaryCtaText: {
    fontSize: 15.5,
    fontWeight: '700',
    letterSpacing: -0.2,
    color: STUDIO.ctaText,
  },
  secondaryCta: {
    flex: 1,
    height: 54,
    borderRadius: RADIUS.md,
    backgroundColor: STUDIO.surface,
    borderWidth: 1,
    borderColor: STUDIO.borderStrong,
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'center',
    gap: 7,
  },
  secondaryCtaText: {
    fontSize: 15.5,
    fontWeight: '700',
    letterSpacing: -0.2,
    color: STUDIO.ink,
  },
  ctaIcon: {
    width: 17,
    height: 17,
  },
});
