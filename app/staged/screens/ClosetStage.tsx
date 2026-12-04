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
import { useWardrobe } from '../state/wardrobeStore';
import { RADIUS, SPACING, STUDIO } from '../theme';
import {
  SLOT_DISPLAY_LABEL,
  type DigitizedGarment,
  type SavedOutfit,
} from '../types';

type ClosetTab = 'garments' | 'outfits';

/**
 * S6 — Closet & Outfits (Plan v1):
 * Replaces the onboarding slider after graduation (stage dots hidden; two-tab bar appears).
 * - Two-tab grid: `Garments` / `Saved outfits`
 * - Tap garments to add/remove from active outfit -> single CTA `[ Try on outfit ]`
 *   triggers 1-pass cached compose in S5 Reveal.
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
          confirmDelete('Delete garment?', `Remove "${SLOT_DISPLAY_LABEL[item.slot]}" from your closet?`, () =>
            deleteGarment(item.garmentId),
          )
        }
        activeOpacity={0.85}
      >
        <View style={styles.cardImageWrap}>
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
            {SLOT_DISPLAY_LABEL[item.slot]}
          </Text>
          <Text style={styles.cardSub}>{item.size}</Text>
        </View>
      </TouchableOpacity>
    );
  };

  const renderOutfitCard = ({ item }: { item: SavedOutfit }) => (
    <TouchableOpacity
      style={styles.card}
      onPress={() => openComposeReveal(item.layerIds, item.renderUri)}
      onLongPress={() =>
        confirmDelete('Delete outfit?', 'Remove this saved look from your closet?', () =>
          deleteSavedOutfit(item.outfitId),
        )
      }
      activeOpacity={0.85}
    >
      <View style={styles.outfitImageWrap}>
        <Image
          source={{ uri: item.renderUri }}
          style={styles.cardImage}
          contentFit="contain"
        />
      </View>
      <View style={styles.cardMeta}>
        <Text style={styles.cardTitle} numberOfLines={1}>
          {item.layerIds.length} {item.layerIds.length === 1 ? 'garment' : 'garments'}
        </Text>
        <Text style={styles.cardSub}>Saved</Text>
      </View>
    </TouchableOpacity>
  );

  return (
    <View style={styles.root}>
      {/* Clean studio header */}
      <View style={styles.header}>
        <Text style={styles.headerTitle}>
          {activeTab === 'garments' ? 'Closet' : 'Saved outfits'}
        </Text>
        <View style={styles.headerActions}>
          <TouchableOpacity style={styles.headerGhost} onPress={retakeBody}>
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
            <Text style={styles.emptyTitle}>Your closet is empty</Text>
            <Text style={styles.emptySub}>Snap your first garment to try it on.</Text>
            <TouchableOpacity style={styles.emptyCta} onPress={startAddAnotherGarment}>
              <Text style={styles.emptyCtaText}>Add garment +</Text>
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
          <Text style={styles.emptyTitle}>No saved outfits yet</Text>
          <Text style={styles.emptySub}>
            Tap garments in your closet to try them on and save looks here.
          </Text>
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

      {/* Single primary CTA when composing garments */}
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
            <Text style={styles.composeCtaText}>
              {activeLayerIds.length > 0
                ? `Try on (${activeLayerIds.length})`
                : 'Tap garments to try on'}
            </Text>
          </TouchableOpacity>
        </View>
      )}

      {/* Post-graduation bottom tab bar replacing the onboarding stage dots */}
      <View style={styles.tabBar}>
        <TouchableOpacity
          style={[styles.tabItem, activeTab === 'garments' && styles.tabItemActive]}
          onPress={() => setActiveTab('garments')}
        >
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
          <Text style={styles.tabLabel} numberOfLines={1}>
            Mirror
          </Text>
        </TouchableOpacity>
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
  header: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
    paddingHorizontal: SPACING.lg,
    paddingBottom: SPACING.md,
  },
  headerTitle: {
    fontSize: 26,
    fontWeight: '700',
    color: STUDIO.ink,
  },
  headerActions: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 8,
  },
  headerGhost: {
    paddingHorizontal: 12,
    paddingVertical: 8,
    borderRadius: RADIUS.pill,
    borderWidth: 1,
    borderColor: STUDIO.border,
    backgroundColor: STUDIO.surface,
  },
  headerGhostText: {
    fontSize: 13,
    fontWeight: '600',
    color: STUDIO.inkSecondary,
  },
  headerAdd: {
    paddingHorizontal: 14,
    paddingVertical: 8,
    borderRadius: RADIUS.pill,
    backgroundColor: STUDIO.ctaBg,
  },
  headerAddText: {
    fontSize: 13,
    fontWeight: '700',
    color: STUDIO.ctaText,
  },
  gridContent: {
    paddingHorizontal: SPACING.lg,
    paddingBottom: 120,
    gap: 12,
  },
  gridRow: {
    gap: 12,
  },
  card: {
    flex: 1,
    backgroundColor: STUDIO.surface,
    borderRadius: RADIUS.md,
    borderWidth: 1.5,
    borderColor: STUDIO.border,
    overflow: 'hidden',
  },
  cardSelected: {
    borderColor: STUDIO.ink,
  },
  cardImageWrap: {
    height: 176,
    backgroundColor: STUDIO.bg,
    padding: 10,
    alignItems: 'center',
    justifyContent: 'center',
  },
  outfitImageWrap: {
    height: 230,
    backgroundColor: STUDIO.bg,
    alignItems: 'center',
    justifyContent: 'center',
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
    borderRadius: 999,
    backgroundColor: STUDIO.ink,
    alignItems: 'center',
    justifyContent: 'center',
  },
  selectedBadgeText: {
    color: '#FFFFFF',
    fontSize: 13,
    fontWeight: '700',
  },
  cardMeta: {
    flexDirection: 'row',
    justifyContent: 'space-between',
    alignItems: 'center',
    paddingHorizontal: 12,
    paddingVertical: 10,
  },
  cardTitle: {
    fontSize: 14,
    fontWeight: '600',
    color: STUDIO.ink,
    flex: 1,
  },
  cardSub: {
    fontSize: 12,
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
  emptyTitle: {
    fontSize: 18,
    fontWeight: '700',
    color: STUDIO.ink,
  },
  emptySub: {
    fontSize: 14,
    color: STUDIO.inkSecondary,
    textAlign: 'center',
    lineHeight: 20,
  },
  emptyCta: {
    marginTop: 8,
    paddingHorizontal: 22,
    paddingVertical: 12,
    borderRadius: RADIUS.md,
    backgroundColor: STUDIO.ctaBg,
  },
  emptyCtaText: {
    color: STUDIO.ctaText,
    fontSize: 15,
    fontWeight: '700',
  },
  composeDock: {
    paddingHorizontal: SPACING.lg,
    paddingTop: SPACING.sm,
    paddingBottom: SPACING.sm,
    backgroundColor: STUDIO.bg,
  },
  composeCta: {
    width: '100%',
    height: 52,
    borderRadius: RADIUS.md,
    backgroundColor: STUDIO.ctaBg,
    alignItems: 'center',
    justifyContent: 'center',
  },
  composeCtaDisabled: {
    backgroundColor: STUDIO.ctaDisabledBg,
  },
  composeCtaText: {
    color: STUDIO.ctaText,
    fontSize: 16,
    fontWeight: '700',
  },
  tabBar: {
    flexDirection: 'row',
    backgroundColor: STUDIO.surface,
    borderTopWidth: 1,
    borderTopColor: STUDIO.border,
    paddingTop: 10,
    paddingBottom: 26,
    paddingHorizontal: SPACING.md,
    gap: 8,
  },
  tabItem: {
    flex: 1,
    alignItems: 'center',
    justifyContent: 'center',
    paddingVertical: 10,
    borderRadius: RADIUS.sm,
  },
  tabItemActive: {
    backgroundColor: STUDIO.bg,
  },
  tabLabel: {
    fontSize: 14,
    fontWeight: '600',
    color: STUDIO.inkMuted,
  },
  tabLabelActive: {
    color: STUDIO.ink,
    fontWeight: '700',
  },
});
