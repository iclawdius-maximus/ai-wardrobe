import React, { useState } from 'react';
import {
  Alert,
  FlatList,
  StyleSheet,
  Text,
  TouchableOpacity,
  View,
} from 'react-native';
import { Image } from 'expo-image';
import { SavedOutfitDetailModal } from '../components/SavedOutfitDetailModal';
import {
  ICON_BODY_INK,
  ICON_BOOKMARK_ACTIVE,
  ICON_BOOKMARK_MUTED,
  ICON_HANGER_ACTIVE,
  ICON_HANGER_MUTED,
  ICON_MIRROR_ACTIVE,
  ICON_MIRROR_MUTED,
} from '../components/StudioIcons';
import { useWardrobe } from '../state/wardrobeStore';
import { MONO_TEXT, RADIUS, SPACING, STUDIO } from '../theme';
import {
  SLOT_DISPLAY_LABEL,
  type DigitizedGarment,
  type SavedOutfit,
} from '../types';

type ClosetTab = 'garments' | 'outfits';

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

function formatShortDate(iso: string): string {
  const dt = new Date(iso);
  if (Number.isNaN(dt.getTime())) return 'SAVED';
  return `${MONTH_SHORT[dt.getMonth()]} ${dt.getDate()}`;
}

/**
 * S6 — Closet & Outfits (Monolith Studio):
 * Replaces the onboarding slider after graduation (stage dots hidden; 3-tab bar appears).
 * - Editorial 31pt header with `Body` ghost pill & Safety Lime `+ Add` compact pill
 * - Two-column studio-grey photo-well grid (`Garments` / `Saved outfits`) with hairline
 *   borders, floating SF Mono slot/layer pills, and Safety Lime selection rings
 * - Tap garments to add/remove from active outfit -> Safety Lime `[ Try on (N) ]` CTA
 * - Bottom 3-tab bar (`Garments`, `Saved outfits`, `Mirror`) with lime active bar
 */
export function ClosetStage() {
  const {
    garments,
    savedOutfits,
    activeLayerIds,
    toggleActiveLayer,
    deleteGarment,
    deleteSavedOutfit,
    openComposeReveal,
    openMirror,
    startAddAnotherGarment,
    retakeBody,
  } = useWardrobe();

  const [activeTab, setActiveTab] = useState<ClosetTab>('garments');
  const [detailOutfit, setDetailOutfit] = useState<SavedOutfit | null>(null);

  const confirmDelete = (title: string, message: string, onDelete: () => void) => {
    Alert.alert(title, message, [
      { text: 'Cancel', style: 'cancel' },
      { text: 'Delete', style: 'destructive', onPress: onDelete },
    ]);
  };

  const renderGarmentCard = ({ item }: { item: DigitizedGarment }) => {
    const selected = activeLayerIds.includes(item.garmentId);
    return (
      <TouchableOpacity
        style={[styles.card, selected && styles.cardSelected]}
        onPress={() => toggleActiveLayer(item.garmentId)}
        onLongPress={() =>
          confirmDelete(
            'Delete garment?',
            `Remove "${SLOT_DISPLAY_LABEL[item.slot]}" from your closet?`,
            () => deleteGarment(item.garmentId),
          )
        }
        activeOpacity={0.85}
      >
        <View style={styles.cardImageWrap}>
          <View style={styles.slotBadge}>
            <Text style={styles.slotBadgeText}>{SLOT_DISPLAY_LABEL[item.slot]}</Text>
          </View>
          <Image
            source={{ uri: item.cutoutUri }}
            style={styles.cardImage}
            contentFit="contain"
          />
          {selected && (
            <View style={styles.selectedBadge}>
              <Text style={styles.selectedBadgeText}>✓</Text>
            </View>
          )}
        </View>
        <View style={styles.cardMeta}>
          <Text style={styles.cardTitle} numberOfLines={1}>
            {item.name || SLOT_DISPLAY_LABEL[item.slot]}
          </Text>
          {item.size ? (
            <View style={styles.sizePill}>
              <Text style={styles.sizePillText}>{item.size}</Text>
            </View>
          ) : null}
        </View>
      </TouchableOpacity>
    );
  };

  const renderOutfitCard = ({ item }: { item: SavedOutfit }) => {
    const pieceNames = item.layerIds
      .map((id) => garments.find((g) => g.garmentId === id)?.name)
      .filter((n): n is string => Boolean(n));
    const outfitTitle =
      pieceNames.length > 0
        ? pieceNames.join(' + ')
        : `${item.layerIds.length} ${item.layerIds.length === 1 ? 'garment' : 'garments'}`;
    const layerTag = `${item.layerIds.length} ${item.layerIds.length === 1 ? 'LAYER' : 'LAYERS'}`;

    return (
      <TouchableOpacity
        style={styles.card}
        onPress={() => setDetailOutfit(item)}
        onLongPress={() =>
          confirmDelete('Delete outfit?', 'Remove this saved look from your closet?', () =>
            deleteSavedOutfit(item.outfitId),
          )
        }
        activeOpacity={0.85}
      >
        <View style={styles.outfitImageWrap}>
          <View style={styles.slotBadge}>
            <Text style={styles.slotBadgeText}>{layerTag}</Text>
          </View>
          <Image
            source={{ uri: item.renderUri }}
            style={styles.cardImage}
            contentFit="contain"
          />
        </View>
        <View style={styles.cardMeta}>
          <Text style={styles.cardTitle} numberOfLines={1}>
            {outfitTitle}
          </Text>
          <View style={styles.sizePill}>
            <Text style={styles.sizePillText}>{formatShortDate(item.createdAt)}</Text>
          </View>
        </View>
      </TouchableOpacity>
    );
  };

  return (
    <View style={styles.root}>
      {/* Editorial studio header */}
      <View style={styles.header}>
        <Text style={styles.headerTitle}>
          {activeTab === 'garments' ? 'Closet' : 'Saved outfits'}
        </Text>
        <View style={styles.headerActions}>
          <TouchableOpacity style={styles.headerGhost} onPress={retakeBody}>
            <Image source={{ uri: ICON_BODY_INK }} style={styles.headerIcon} contentFit="contain" />
            <Text style={styles.headerGhostText}>Body</Text>
          </TouchableOpacity>
          <TouchableOpacity style={styles.headerAdd} onPress={startAddAnotherGarment}>
            <Text style={styles.headerAddText}>+ Add</Text>
          </TouchableOpacity>
        </View>
      </View>

      {/* Main grid */}
      {activeTab === 'garments' ? (
        garments.length === 0 ? (
          <View style={styles.emptyBox}>
            <View style={styles.emptyIconTile}>
              <Image
                source={{ uri: ICON_HANGER_MUTED }}
                style={styles.emptyIcon}
                contentFit="contain"
              />
            </View>
            <Text style={styles.emptyTitle}>Your closet is empty</Text>
            <Text style={styles.emptySub}>
              Snap your first garment flat-lay or worn photo to build your digital rack.
            </Text>
            <TouchableOpacity style={styles.emptyCta} onPress={startAddAnotherGarment}>
              <Text style={styles.emptyCtaText}>+ Add garment</Text>
            </TouchableOpacity>
          </View>
        ) : (
          <FlatList
            data={garments}
            keyExtractor={(item) => item.garmentId}
            numColumns={2}
            columnWrapperStyle={styles.gridRow}
            contentContainerStyle={styles.gridContent}
            renderItem={renderGarmentCard}
          />
        )
      ) : savedOutfits.length === 0 ? (
        <View style={styles.emptyBox}>
          <View style={styles.emptyIconTile}>
            <Image
              source={{ uri: ICON_BOOKMARK_MUTED }}
              style={styles.emptyIcon}
              contentFit="contain"
            />
          </View>
          <Text style={styles.emptyTitle}>No saved outfits yet</Text>
          <Text style={styles.emptySub}>
            Tap garments in your closet or swipe combinations in Mirror to save looks here.
          </Text>
          <TouchableOpacity style={styles.emptySecondaryCta} onPress={openMirror}>
            <Image
              source={{ uri: ICON_MIRROR_ACTIVE }}
              style={styles.emptyBtnIcon}
              contentFit="contain"
            />
            <Text style={styles.emptySecondaryCtaText}>Open Mirror</Text>
          </TouchableOpacity>
        </View>
      ) : (
        <FlatList
          data={savedOutfits}
          keyExtractor={(item) => item.outfitId}
          numColumns={2}
          columnWrapperStyle={styles.gridRow}
          contentContainerStyle={styles.gridContent}
          renderItem={renderOutfitCard}
        />
      )}

      {/* Single primary Safety Lime CTA when composing garments */}
      {activeTab === 'garments' && garments.length > 0 && (
        <View style={styles.composeDock}>
          <TouchableOpacity
            style={[
              styles.composeCta,
              activeLayerIds.length === 0 && styles.composeCtaDisabled,
            ]}
            disabled={activeLayerIds.length === 0}
            onPress={() => openComposeReveal(activeLayerIds, null)}
            accessibilityRole="button"
          >
            <Text
              style={[
                styles.composeCtaText,
                activeLayerIds.length === 0 && styles.composeCtaTextDisabled,
              ]}
            >
              {activeLayerIds.length > 0
                ? `Try on (${activeLayerIds.length})`
                : 'Tap garments to try on'}
            </Text>
          </TouchableOpacity>
        </View>
      )}

      {/* Post-graduation 3-tab bottom bar (Garments / Saved outfits / Mirror) */}
      <View style={styles.tabBar}>
        <TouchableOpacity
          style={[styles.tabItem, activeTab === 'garments' && styles.tabItemActive]}
          onPress={() => setActiveTab('garments')}
        >
          {activeTab === 'garments' && <View style={styles.tabActiveIndicator} />}
          <Image
            source={{
              uri: activeTab === 'garments' ? ICON_HANGER_ACTIVE : ICON_HANGER_MUTED,
            }}
            style={styles.tabIcon}
            contentFit="contain"
          />
          <Text
            style={[styles.tabLabel, activeTab === 'garments' && styles.tabLabelActive]}
            numberOfLines={1}
          >
            Garments ({garments.length})
          </Text>
        </TouchableOpacity>

        <TouchableOpacity
          style={[styles.tabItem, activeTab === 'outfits' && styles.tabItemActive]}
          onPress={() => setActiveTab('outfits')}
        >
          {activeTab === 'outfits' && <View style={styles.tabActiveIndicator} />}
          <Image
            source={{
              uri: activeTab === 'outfits' ? ICON_BOOKMARK_ACTIVE : ICON_BOOKMARK_MUTED,
            }}
            style={styles.tabIcon}
            contentFit="contain"
          />
          <Text
            style={[styles.tabLabel, activeTab === 'outfits' && styles.tabLabelActive]}
            numberOfLines={1}
          >
            Saved outfits ({savedOutfits.length})
          </Text>
        </TouchableOpacity>

        <TouchableOpacity
          style={styles.tabItem}
          onPress={openMirror}
          accessibilityRole="button"
          accessibilityLabel="Open Mirror"
        >
          <Image source={{ uri: ICON_MIRROR_MUTED }} style={styles.tabIcon} contentFit="contain" />
          <Text style={styles.tabLabel} numberOfLines={1}>
            Mirror
          </Text>
        </TouchableOpacity>
      </View>

      <SavedOutfitDetailModal
        outfit={detailOutfit}
        garments={garments}
        onClose={() => setDetailOutfit(null)}
        onRemixInMirror={() => {
          setDetailOutfit(null);
          openMirror();
        }}
        onDelete={(outfit) =>
          confirmDelete('Delete outfit?', 'Remove this saved look from your closet?', () => {
            deleteSavedOutfit(outfit.outfitId);
            setDetailOutfit(null);
          })
        }
      />
    </View>
  );
}

const styles = StyleSheet.create({
  root: {
    flex: 1,
    backgroundColor: STUDIO.bg,
    paddingTop: 60,
  },
  header: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
    paddingHorizontal: SPACING.page,
    paddingBottom: SPACING.md,
  },
  headerTitle: {
    fontSize: 31,
    fontWeight: '700',
    letterSpacing: -0.95,
    color: STUDIO.ink,
  },
  headerActions: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 8,
  },
  headerGhost: {
    height: 36,
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'center',
    gap: 5,
    paddingHorizontal: 13,
    borderRadius: RADIUS.pill,
    borderWidth: 1,
    borderColor: STUDIO.borderHairline,
    backgroundColor: STUDIO.surface,
  },
  headerIcon: {
    width: 14,
    height: 14,
  },
  headerGhostText: {
    fontSize: 13.5,
    fontWeight: '600',
    color: STUDIO.ink,
  },
  headerAdd: {
    height: 36,
    paddingHorizontal: 15,
    borderRadius: RADIUS.pill,
    backgroundColor: STUDIO.accentLime,
    borderWidth: 1,
    borderColor: STUDIO.ctaBorder,
    alignItems: 'center',
    justifyContent: 'center',
  },
  headerAddText: {
    fontSize: 13.5,
    fontWeight: '700',
    color: STUDIO.accentContrastOnLime,
  },
  gridContent: {
    paddingHorizontal: SPACING.page,
    paddingBottom: 112,
    gap: SPACING.grid,
  },
  gridRow: {
    gap: SPACING.grid,
  },
  card: {
    flex: 1,
    backgroundColor: STUDIO.surface,
    borderRadius: RADIUS.card,
    borderWidth: 1,
    borderColor: STUDIO.borderHairline,
    overflow: 'hidden',
    shadowColor: STUDIO.shadowColor,
    shadowOffset: { width: 0, height: 3 },
    shadowOpacity: 0.04,
    shadowRadius: 8,
    elevation: 1,
  },
  cardSelected: {
    borderWidth: 2,
    borderColor: STUDIO.accentBorder,
    shadowColor: STUDIO.accentBorder,
    shadowOpacity: 0.22,
    shadowRadius: 10,
  },
  cardImageWrap: {
    height: 166,
    backgroundColor: STUDIO.backdropPlasterLight,
    paddingTop: 28,
    paddingBottom: 10,
    paddingHorizontal: 12,
    alignItems: 'center',
    justifyContent: 'center',
  },
  outfitImageWrap: {
    height: 238,
    backgroundColor: STUDIO.backdropPlasterLight,
    paddingTop: 28,
    paddingBottom: 6,
    paddingHorizontal: 6,
    alignItems: 'center',
    justifyContent: 'center',
  },
  slotBadge: {
    position: 'absolute',
    top: 8,
    left: 8,
    backgroundColor: STUDIO.glassBg,
    borderWidth: 1,
    borderColor: STUDIO.borderHairline,
    borderRadius: RADIUS.pill,
    paddingHorizontal: 8,
    paddingVertical: 3,
    zIndex: 2,
  },
  slotBadgeText: {
    ...MONO_TEXT,
    fontSize: 9.5,
    fontWeight: '600',
    letterSpacing: 0.6,
    textTransform: 'uppercase',
    color: STUDIO.inkSecondary,
  },
  cardImage: {
    width: '100%',
    height: '100%',
  },
  selectedBadge: {
    position: 'absolute',
    top: 8,
    right: 8,
    width: 24,
    height: 24,
    borderRadius: RADIUS.pill,
    backgroundColor: STUDIO.accentLime,
    borderWidth: 1.5,
    borderColor: STUDIO.accentBorder,
    alignItems: 'center',
    justifyContent: 'center',
    zIndex: 2,
  },
  selectedBadgeText: {
    color: STUDIO.accentContrastOnLime,
    fontSize: 13,
    fontWeight: '800',
  },
  cardMeta: {
    flexDirection: 'row',
    justifyContent: 'space-between',
    alignItems: 'center',
    paddingHorizontal: 11,
    paddingVertical: 10,
    gap: 6,
    backgroundColor: STUDIO.surface,
  },
  cardTitle: {
    fontSize: 13.5,
    fontWeight: '600',
    letterSpacing: -0.15,
    color: STUDIO.ink,
    flex: 1,
  },
  sizePill: {
    backgroundColor: STUDIO.surfaceSubtle,
    borderRadius: RADIUS.xs,
    paddingHorizontal: 7,
    paddingVertical: 3,
  },
  sizePillText: {
    ...MONO_TEXT,
    fontSize: 10.5,
    fontWeight: '600',
    color: STUDIO.inkSecondary,
  },
  emptyBox: {
    flex: 1,
    alignItems: 'center',
    justifyContent: 'center',
    paddingHorizontal: SPACING.xl,
    gap: 10,
  },
  emptyIconTile: {
    width: 68,
    height: 68,
    borderRadius: RADIUS.card,
    backgroundColor: STUDIO.surface,
    borderWidth: 1,
    borderColor: STUDIO.borderHairline,
    alignItems: 'center',
    justifyContent: 'center',
    marginBottom: 4,
    shadowColor: STUDIO.shadowColor,
    shadowOffset: { width: 0, height: 4 },
    shadowOpacity: 0.05,
    shadowRadius: 10,
    elevation: 1,
  },
  emptyIcon: {
    width: 28,
    height: 28,
  },
  emptyTitle: {
    fontSize: 21,
    fontWeight: '700',
    letterSpacing: -0.45,
    color: STUDIO.ink,
    textAlign: 'center',
  },
  emptySub: {
    fontSize: 14,
    color: STUDIO.inkSecondary,
    textAlign: 'center',
    lineHeight: 20,
    maxWidth: 280,
  },
  emptyCta: {
    marginTop: 8,
    height: 52,
    paddingHorizontal: 28,
    borderRadius: RADIUS.md,
    backgroundColor: STUDIO.ctaBg,
    borderWidth: 1,
    borderColor: STUDIO.ctaBorder,
    alignItems: 'center',
    justifyContent: 'center',
  },
  emptyCtaText: {
    color: STUDIO.ctaText,
    fontSize: 16,
    fontWeight: '700',
    letterSpacing: -0.2,
  },
  emptySecondaryCta: {
    marginTop: 8,
    height: 50,
    paddingHorizontal: 26,
    borderRadius: RADIUS.md,
    backgroundColor: STUDIO.surface,
    borderWidth: 1,
    borderColor: STUDIO.borderStrong,
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'center',
    gap: 8,
  },
  emptyBtnIcon: {
    width: 17,
    height: 17,
  },
  emptySecondaryCtaText: {
    color: STUDIO.ink,
    fontSize: 15,
    fontWeight: '700',
    letterSpacing: -0.15,
  },
  composeDock: {
    paddingHorizontal: SPACING.page,
    paddingTop: SPACING.sm,
    paddingBottom: SPACING.sm,
    backgroundColor: STUDIO.bg,
  },
  composeCta: {
    width: '100%',
    height: 54,
    borderRadius: RADIUS.md,
    backgroundColor: STUDIO.ctaBg,
    borderWidth: 1,
    borderColor: STUDIO.ctaBorder,
    alignItems: 'center',
    justifyContent: 'center',
  },
  composeCtaDisabled: {
    backgroundColor: STUDIO.ctaDisabledBg,
    borderColor: STUDIO.borderHairline,
  },
  composeCtaText: {
    color: STUDIO.ctaText,
    fontSize: 16,
    fontWeight: '700',
    letterSpacing: -0.2,
  },
  composeCtaTextDisabled: {
    color: STUDIO.ctaDisabledText,
  },
  tabBar: {
    flexDirection: 'row',
    backgroundColor: STUDIO.surface,
    borderTopWidth: 1,
    borderTopColor: STUDIO.borderHairline,
    paddingTop: 8,
    paddingBottom: 26,
    paddingHorizontal: 14,
    gap: 8,
  },
  tabItem: {
    flex: 1,
    alignItems: 'center',
    justifyContent: 'center',
    paddingVertical: 8,
    paddingHorizontal: 6,
    borderRadius: RADIUS.md,
    gap: 4,
    overflow: 'hidden',
  },
  tabItemActive: {
    backgroundColor: STUDIO.surfaceSubtle,
  },
  tabActiveIndicator: {
    position: 'absolute',
    top: 0,
    width: 24,
    height: 3,
    borderRadius: RADIUS.pill,
    backgroundColor: STUDIO.accentBorder,
  },
  tabIcon: {
    width: 19,
    height: 19,
  },
  tabLabel: {
    fontSize: 12,
    fontWeight: '600',
    color: STUDIO.inkSecondary,
  },
  tabLabelActive: {
    color: STUDIO.ink,
    fontWeight: '700',
  },
});
