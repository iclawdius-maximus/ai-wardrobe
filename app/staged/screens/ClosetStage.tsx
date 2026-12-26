import React, { useEffect, useMemo, useState } from 'react';
import {
  Alert,
  FlatList,
  ScrollView,
  StyleSheet,
  Text,
  TouchableOpacity,
  View,
} from 'react-native';
import { Image } from 'expo-image';
import { useOptionalAuth } from '../../../lib/authContext';
import { AuthGateOverlay } from '../components/AuthGateOverlay';
import { SavedOutfitDetailModal } from '../components/SavedOutfitDetailModal';
import { shouldShowTabAuthOverlay } from '../services/authGate';
import {
  ICON_BODY_INK,
  ICON_BOOKMARK_ACTIVE,
  ICON_BOOKMARK_MUTED,
  ICON_HANGER_ACTIVE,
  ICON_HANGER_MUTED,
  ICON_MIRROR_ACTIVE,
  ICON_MIRROR_MUTED,
  ICON_SETTINGS_INK,
} from '../components/StudioIcons';
import { fetchJobStatus } from '../services/stagedPipeline';
import { useWardrobe } from '../state/wardrobeStore';
import { MONO_TEXT, RADIUS, SPACING, STUDIO } from '../theme';
import {
  SLOT_DISPLAY_LABEL,
  type DigitizedGarment,
  type SavedOutfit,
  type UiGarmentSlot,
} from '../types';
import { MirrorStage } from './MirrorStage';
import { GeneratedOutfitScreen } from './GeneratedOutfitScreen';

type ClosetTab = 'closet' | 'favorites' | 'mirror';

export const CLOSET_FILTER_SLOTS: UiGarmentSlot[] = [
  'inner_top',
  'bottom',
  'outerwear',
  'shoes',
  'legwear',
  'base_layer',
];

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

export interface ClosetStageProps {
  /** Optional gate-aware add-garment handler (provided by StagedFlowScreen). */
  onRequestAddGarment?: () => void;
  /** Optional auth navigation handler for Closet/Favorites sign-in CTA overlays. */
  onOpenAuth?: (mode: 'login' | 'signup', reason: 'closet_cta' | 'favorites_cta') => void;
}

/**
 * S6 — Post-graduation Tab Shell (Monolith Studio):
 * Replaces the onboarding slider after graduation with a persistent 3-tab bottom bar
 * (`Closet`, `Favorites`, `Mirror`):
 * - Closet tab: multi-select horizontal slot filter bar, non-tappable garment grid with
 *   per-item top-right ellipsis dropdown (`Select items` / `Delete`), and primary Safety
 *   Lime `Add garment` CTA. Shows a non-blocking Sign In / Create Account CTA banner
 *   until authenticated (browsing remains open).
 * - Favorites tab: two-column saved looks grid opening `SavedOutfitDetailModal`,
 *   gated behind a Sign In / Create Account overlay until authenticated.
 * - Mirror tab: renders `MirrorStage` directly inside the tab shell so the tab bar stays visible.
 */
export function ClosetStage({
  onRequestAddGarment,
  onOpenAuth,
}: ClosetStageProps = {}) {
  const { user: authUser } = useOptionalAuth();
  const isAuthenticated = Boolean(authUser);
  const {
    garments,
    savedOutfits,
    postGradView,
    updateGarment,
    deleteGarment,
    deleteSavedOutfit,
    openMirror,
    returnToCloset,
    startAddAnotherGarment,
    retakeBody,
    openSettings,
    setPostGradView,
  } = useWardrobe();

  const handleAddGarmentPress = () => {
    if (onRequestAddGarment) {
      onRequestAddGarment();
    } else {
      startAddAnotherGarment();
    }
  };

  const handleOpenAuthCta = (
    mode: 'login' | 'signup',
    reason: 'closet_cta' | 'favorites_cta',
  ) => {
    if (onOpenAuth) {
      onOpenAuth(mode, reason);
    } else {
      setPostGradView('account');
    }
  };

  const [activeTab, setActiveTab] = useState<ClosetTab>(() =>
    postGradView === 'mirror' ? 'mirror' : 'closet',
  );
  const [selectedSlots, setSelectedSlots] = useState<UiGarmentSlot[]>([]);
  const [openMenuGarmentId, setOpenMenuGarmentId] = useState<string | null>(null);
  const [isSelecting, setIsSelecting] = useState(false);
  const [selectedGarmentIds, setSelectedGarmentIds] = useState<string[]>([]);
  const [detailOutfit, setDetailOutfit] = useState<SavedOutfit | null>(null);
  const [generateSeedGarmentId, setGenerateSeedGarmentId] = useState<string | null>(null);

  // Keep active tab synced when external actions switch between Closet and Mirror
  useEffect(() => {
    if (postGradView === 'mirror') {
      setActiveTab('mirror');
      setOpenMenuGarmentId(null);
      setIsSelecting(false);
      setSelectedGarmentIds([]);
    } else if (postGradView === 'closet') {
      setActiveTab((prev) => (prev === 'mirror' ? 'closet' : prev));
    }
  }, [postGradView]);

  // Prune bulk-selection state if garments are removed
  useEffect(() => {
    setSelectedGarmentIds((prev) => {
      const valid = prev.filter((id) => garments.some((g) => g.garmentId === id));
      return valid.length === prev.length ? prev : valid;
    });
    if (garments.length === 0) {
      setIsSelecting(false);
      setOpenMenuGarmentId(null);
    }
  }, [garments]);

  // Poll any enhancing garments until their digitize job reaches terminal status, clearing the enhancing chip
  useEffect(() => {
    const enhancingGarments = garments.filter((g) => g.enhancing && g.digitizeJobId);
    if (enhancingGarments.length === 0 || !updateGarment || typeof fetchJobStatus !== 'function') {
      return;
    }
    const ctrl = new AbortController();
    const checkAll = async () => {
      for (const g of enhancingGarments) {
        if (ctrl.signal.aborted || !g.digitizeJobId) return;
        const job = await fetchJobStatus(g.digitizeJobId, ctrl.signal);
        if (!job || ctrl.signal.aborted) continue;
        if (job.status === 'complete' || job.status === 'failed') {
          const nextUri =
            (typeof job.render_uri === 'string' && job.render_uri) ||
            (typeof job.cutout_uri === 'string' && job.cutout_uri) ||
            g.cutoutUri;
          updateGarment(g.garmentId, {
            enhancing: false,
            ...(nextUri ? { cutoutUri: nextUri } : {}),
          });
        }
      }
    };
    void checkAll();
    const timer = setInterval(() => {
      void checkAll();
    }, 3_000);
    return () => {
      clearInterval(timer);
      ctrl.abort();
    };
  }, [garments, updateGarment]);

  const filteredGarments = useMemo(() => {
    if (selectedSlots.length === 0) return garments;
    return garments.filter((g) => selectedSlots.includes(g.slot));
  }, [garments, selectedSlots]);

  const confirmDelete = (title: string, message: string, onDelete: () => void) => {
    Alert.alert(title, message, [
      { text: 'Cancel', style: 'cancel' },
      { text: 'Delete', style: 'destructive', onPress: onDelete },
    ]);
  };

  const handleSelectTab = (tab: ClosetTab) => {
    setOpenMenuGarmentId(null);
    if (tab !== 'closet') {
      setIsSelecting(false);
      setSelectedGarmentIds([]);
    }
    setActiveTab(tab);
    if (tab === 'mirror') {
      openMirror();
    } else if (postGradView === 'mirror') {
      returnToCloset();
    }
  };

  const toggleFilterSlot = (slot: UiGarmentSlot) => {
    setOpenMenuGarmentId(null);
    setSelectedSlots((prev) =>
      prev.includes(slot) ? prev.filter((s) => s !== slot) : [...prev, slot],
    );
  };

  const handleEnterSelectMode = (initialGarmentId: string) => {
    setOpenMenuGarmentId(null);
    setIsSelecting(true);
    setSelectedGarmentIds([initialGarmentId]);
  };

  const handleGenerateOutfit = (garmentId: string) => {
    setGenerateSeedGarmentId(garmentId);
  };

  const handleCloseGenerate = () => {
    setGenerateSeedGarmentId(null);
  };

  const handleExitSelectMode = () => {
    setIsSelecting(false);
    setSelectedGarmentIds([]);
  };

  const toggleBulkSelect = (garmentId: string) => {
    setSelectedGarmentIds((prev) =>
      prev.includes(garmentId) ? prev.filter((id) => id !== garmentId) : [...prev, garmentId],
    );
  };

  const handleDeleteSelected = () => {
    const ids = [...selectedGarmentIds];
    if (ids.length === 0) return;
    const count = ids.length;
    confirmDelete(
      count === 1 ? 'Delete garment?' : `Delete ${count} garments?`,
      count === 1
        ? 'Remove this garment from your closet?'
        : `Remove ${count} selected garments from your closet?`,
      () => {
        ids.forEach((id) => deleteGarment(id));
        setSelectedGarmentIds([]);
        setIsSelecting(false);
      },
    );
  };

  const renderGarmentCard = ({ item }: { item: DigitizedGarment }) => {
    const isMenuOpen = openMenuGarmentId === item.garmentId;
    const isChecked = selectedGarmentIds.includes(item.garmentId);
    const displayName = item.name || SLOT_DISPLAY_LABEL[item.slot];

    const cardBody = (
      <>
        <View style={styles.cardImageWrap}>
          <View style={styles.slotBadge}>
            <Text style={styles.slotBadgeText}>{SLOT_DISPLAY_LABEL[item.slot]}</Text>
          </View>
          {item.enhancing ? (
            <View
              testID={`garment-enhancing-chip-${item.garmentId}`}
              style={styles.enhancingChip}
              accessibilityLabel="Enhancing garment details"
            >
              <Text style={styles.enhancingChipText}>Enhancing…</Text>
            </View>
          ) : null}
          <Image
            source={{ uri: item.cutoutUri }}
            style={styles.cardImage}
            contentFit="contain"
          />
          {isSelecting ? (
            <View
              testID={`garment-select-indicator-${item.garmentId}`}
              style={[styles.selectIndicator, isChecked && styles.selectedBadge]}
            >
              {isChecked && <Text style={styles.selectedBadgeText}>✓</Text>}
            </View>
          ) : (
            <TouchableOpacity
              testID={`garment-menu-btn-${item.garmentId}`}
              style={[styles.ellipsisBtn, isMenuOpen && styles.ellipsisBtnActive]}
              onPress={() =>
                setOpenMenuGarmentId((prev) =>
                  prev === item.garmentId ? null : item.garmentId,
                )
              }
              accessibilityRole="button"
              accessibilityLabel={`Options for ${displayName}`}
              hitSlop={{ top: 6, right: 6, bottom: 6, left: 6 }}
            >
              <Text style={styles.ellipsisText}>⋯</Text>
            </TouchableOpacity>
          )}
        </View>

        {isMenuOpen && !isSelecting && (
          <View testID={`garment-menu-${item.garmentId}`} style={styles.inlineMenu}>
            <TouchableOpacity
              testID={`garment-menu-generate-${item.garmentId}`}
              style={styles.inlineMenuItem}
              onPress={() => {
                setOpenMenuGarmentId(null);
                handleGenerateOutfit(item.garmentId);
              }}
              accessibilityRole="button"
              accessibilityLabel={`Generate outfit from ${displayName}`}
            >
              <Text style={styles.inlineMenuItemText}>Generate outfit from this garment</Text>
            </TouchableOpacity>
            <View style={styles.inlineMenuDivider} />
            <TouchableOpacity
              testID={`garment-menu-select-${item.garmentId}`}
              style={styles.inlineMenuItem}
              onPress={() => handleEnterSelectMode(item.garmentId)}
              accessibilityRole="button"
            >
              <Text style={styles.inlineMenuItemText}>Select items</Text>
            </TouchableOpacity>
            <View style={styles.inlineMenuDivider} />
            <TouchableOpacity
              testID={`garment-menu-delete-${item.garmentId}`}
              style={styles.inlineMenuItem}
              onPress={() => {
                setOpenMenuGarmentId(null);
                confirmDelete(
                  'Delete garment?',
                  `Remove "${displayName}" from your closet?`,
                  () => deleteGarment(item.garmentId),
                );
              }}
              accessibilityRole="button"
            >
              <Text style={styles.inlineMenuDeleteText}>Delete</Text>
            </TouchableOpacity>
          </View>
        )}

        <View style={styles.cardMeta}>
          <Text style={styles.cardTitle} numberOfLines={1}>
            {displayName}
          </Text>
          {item.size ? (
            <View style={styles.sizePill}>
              <Text style={styles.sizePillText}>{item.size}</Text>
            </View>
          ) : null}
        </View>
      </>
    );

    if (isSelecting) {
      return (
        <TouchableOpacity
          testID={`garment-card-${item.garmentId}`}
          style={[styles.card, isChecked && styles.cardSelected]}
          onPress={() => toggleBulkSelect(item.garmentId)}
          activeOpacity={0.85}
          accessibilityRole="checkbox"
          accessibilityState={{ checked: isChecked }}
        >
          {cardBody}
        </TouchableOpacity>
      );
    }

    return (
      <View testID={`garment-card-${item.garmentId}`} style={styles.card}>
        {cardBody}
      </View>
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

  const headerTitle =
    activeTab === 'closet'
      ? isSelecting
        ? selectedGarmentIds.length > 0
          ? `${selectedGarmentIds.length} selected`
          : 'Select items'
        : 'Closet'
      : 'Favorites';

  return (
    <View style={styles.root}>
      {activeTab === 'mirror' ? (
        <View style={styles.tabBody}>
          <MirrorStage />
        </View>
      ) : (
        <View style={[styles.tabBody, styles.closetBody]}>
          {/* Editorial studio header */}
          <View style={styles.header}>
            <Text style={styles.headerTitle}>{headerTitle}</Text>
            <View style={styles.headerActions}>
              {activeTab === 'closet' && isSelecting ? (
                <TouchableOpacity
                  testID="closet-select-cancel"
                  style={styles.headerGhost}
                  onPress={handleExitSelectMode}
                  accessibilityRole="button"
                >
                  <Text style={styles.headerGhostText}>Cancel</Text>
                </TouchableOpacity>
              ) : (
                <>
                  <TouchableOpacity
                    testID="closet-body-btn"
                    style={styles.headerGhost}
                    onPress={retakeBody}
                    accessibilityRole="button"
                  >
                    <Image
                      source={{ uri: ICON_BODY_INK }}
                      style={styles.headerIcon}
                      contentFit="contain"
                    />
                    <Text style={styles.headerGhostText}>Body</Text>
                  </TouchableOpacity>
                  <TouchableOpacity
                    testID="header-settings-btn"
                    style={styles.headerIconBtn}
                    onPress={() => openSettings?.()}
                    accessibilityRole="button"
                    accessibilityLabel="Settings"
                    hitSlop={{ top: 6, right: 6, bottom: 6, left: 6 }}
                  >
                    <Image
                      source={{ uri: ICON_SETTINGS_INK }}
                      style={styles.headerSettingsIcon}
                      contentFit="contain"
                    />
                  </TouchableOpacity>
                </>
              )}
            </View>
          </View>

          {/* Horizontally scrolling multi-select layer filter bar (Closet tab) */}
          {activeTab === 'closet' && (
            <ScrollView
              horizontal
              showsHorizontalScrollIndicator={false}
              style={styles.filterScroll}
              contentContainerStyle={styles.filterTrack}
              testID="closet-filter-scroll"
            >
              {selectedSlots.length > 0 && (
                <TouchableOpacity
                  testID="closet-filter-clear"
                  style={styles.filterClearChip}
                  onPress={() => {
                    setOpenMenuGarmentId(null);
                    setSelectedSlots([]);
                  }}
                  accessibilityRole="button"
                  accessibilityLabel="Clear layer filters"
                >
                  <Text style={styles.filterClearText}>Clear</Text>
                </TouchableOpacity>
              )}
              {CLOSET_FILTER_SLOTS.map((slot) => {
                const active = selectedSlots.includes(slot);
                return (
                  <TouchableOpacity
                    key={slot}
                    testID={`closet-filter-chip-${slot}`}
                    style={[styles.filterChip, active && styles.filterChipActive]}
                    onPress={() => toggleFilterSlot(slot)}
                    accessibilityRole="button"
                    accessibilityState={{ selected: active }}
                  >
                    <Text
                      style={[
                        styles.filterChipText,
                        active && styles.filterChipTextActive,
                      ]}
                    >
                      {SLOT_DISPLAY_LABEL[slot]}
                    </Text>
                  </TouchableOpacity>
                );
              })}
            </ScrollView>
          )}

          {/* Non-blocking Closet sign-in CTA banner (Auth Gate v1) — browsing stays open */}
          {activeTab === 'closet' && shouldShowTabAuthOverlay(isAuthenticated, 'closet') && (
            <AuthGateOverlay
              variant="closet"
              onSignIn={() => handleOpenAuthCta('login', 'closet_cta')}
              onCreateAccount={() => handleOpenAuthCta('signup', 'closet_cta')}
            />
          )}

          {/* Main grid */}
          {activeTab === 'closet' ? (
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
                <TouchableOpacity
                  testID="closet-add-garment-cta"
                  style={styles.emptyCta}
                  onPress={handleAddGarmentPress}
                  accessibilityRole="button"
                >
                  <Text style={styles.emptyCtaText}>Add garment</Text>
                </TouchableOpacity>
              </View>
            ) : filteredGarments.length === 0 ? (
              <View style={styles.emptyBox}>
                <Text style={styles.emptyTitle}>No matching garments</Text>
                <Text style={styles.emptySub}>
                  Try selecting another layer or clear your active filters.
                </Text>
                <TouchableOpacity
                  testID="closet-filter-empty-clear"
                  style={styles.emptySecondaryCta}
                  onPress={() => setSelectedSlots([])}
                  accessibilityRole="button"
                >
                  <Text style={styles.emptySecondaryCtaText}>Clear filters</Text>
                </TouchableOpacity>
              </View>
            ) : (
              <FlatList
                data={filteredGarments}
                keyExtractor={(item) => item.garmentId}
                extraData={{ openMenuGarmentId, isSelecting, selectedGarmentIds }}
                numColumns={2}
                columnWrapperStyle={styles.gridRow}
                contentContainerStyle={styles.gridContent}
                renderItem={renderGarmentCard}
                onScrollBeginDrag={() => {
                  if (openMenuGarmentId) setOpenMenuGarmentId(null);
                }}
              />
            )
          ) : (
            <View style={styles.favoritesContentWrap}>
              {savedOutfits.length === 0 ? (
                <View style={styles.emptyBox}>
                  <View style={styles.emptyIconTile}>
                    <Image
                      source={{ uri: ICON_BOOKMARK_MUTED }}
                      style={styles.emptyIcon}
                      contentFit="contain"
                    />
                  </View>
                  <Text style={styles.emptyTitle}>No favorites yet</Text>
                  <Text style={styles.emptySub}>
                    Swipe combinations in Mirror to save looks here.
                  </Text>
                  <TouchableOpacity
                    style={styles.emptySecondaryCta}
                    onPress={() => handleSelectTab('mirror')}
                    accessibilityRole="button"
                  >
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
              {/* Favorites tab gated behind login/register CTA overlay until signed in */}
              {shouldShowTabAuthOverlay(isAuthenticated, 'favorites') && (
                <AuthGateOverlay
                  variant="favorites"
                  onSignIn={() => handleOpenAuthCta('login', 'favorites_cta')}
                  onCreateAccount={() => handleOpenAuthCta('signup', 'favorites_cta')}
                />
              )}
            </View>
          )}

          {/* Primary CTA dock on Closet tab */}
          {activeTab === 'closet' && garments.length > 0 && (
            <View style={styles.primaryDock}>
              {isSelecting ? (
                <TouchableOpacity
                  testID="closet-bulk-delete-cta"
                  style={[
                    styles.bulkDeleteCta,
                    selectedGarmentIds.length === 0 && styles.primaryCtaDisabled,
                  ]}
                  disabled={selectedGarmentIds.length === 0}
                  onPress={handleDeleteSelected}
                  accessibilityRole="button"
                >
                  <Text
                    style={[
                      styles.bulkDeleteCtaText,
                      selectedGarmentIds.length === 0 && styles.primaryCtaTextDisabled,
                    ]}
                  >
                    {selectedGarmentIds.length > 0
                      ? `Delete selected (${selectedGarmentIds.length})`
                      : 'Select items to delete'}
                  </Text>
                </TouchableOpacity>
              ) : (
                <TouchableOpacity
                  testID="closet-add-garment-cta"
                  style={styles.primaryCta}
                  onPress={handleAddGarmentPress}
                  accessibilityRole="button"
                >
                  <Text style={styles.primaryCtaText}>Add garment</Text>
                </TouchableOpacity>
              )}
            </View>
          )}
        </View>
      )}

      {/* Persistent post-graduation 3-tab bottom bar (Closet / Favorites / Mirror) */}
      <View testID="staged-tab-bar" style={styles.tabBar}>
        <TouchableOpacity
          testID="tab-closet"
          style={[styles.tabItem, activeTab === 'closet' && styles.tabItemActive]}
          onPress={() => handleSelectTab('closet')}
          accessibilityRole="tab"
          accessibilityLabel="Closet"
          accessibilityState={{ selected: activeTab === 'closet' }}
        >
          {activeTab === 'closet' && <View style={styles.tabActiveIndicator} />}
          <Image
            source={{
              uri: activeTab === 'closet' ? ICON_HANGER_ACTIVE : ICON_HANGER_MUTED,
            }}
            style={styles.tabIcon}
            contentFit="contain"
          />
          <Text
            style={[styles.tabLabel, activeTab === 'closet' && styles.tabLabelActive]}
            numberOfLines={1}
          >
            Closet ({garments.length})
          </Text>
        </TouchableOpacity>

        <TouchableOpacity
          testID="tab-favorites"
          style={[styles.tabItem, activeTab === 'favorites' && styles.tabItemActive]}
          onPress={() => handleSelectTab('favorites')}
          accessibilityRole="tab"
          accessibilityLabel="Favorites"
          accessibilityState={{ selected: activeTab === 'favorites' }}
        >
          {activeTab === 'favorites' && <View style={styles.tabActiveIndicator} />}
          <Image
            source={{
              uri: activeTab === 'favorites' ? ICON_BOOKMARK_ACTIVE : ICON_BOOKMARK_MUTED,
            }}
            style={styles.tabIcon}
            contentFit="contain"
          />
          <Text
            style={[styles.tabLabel, activeTab === 'favorites' && styles.tabLabelActive]}
            numberOfLines={1}
          >
            Favorites ({savedOutfits.length})
          </Text>
        </TouchableOpacity>

        <TouchableOpacity
          testID="tab-mirror"
          style={[styles.tabItem, activeTab === 'mirror' && styles.tabItemActive]}
          onPress={() => handleSelectTab('mirror')}
          accessibilityRole="tab"
          accessibilityLabel="Mirror"
          accessibilityState={{ selected: activeTab === 'mirror' }}
        >
          {activeTab === 'mirror' && <View style={styles.tabActiveIndicator} />}
          <Image
            source={{
              uri: activeTab === 'mirror' ? ICON_MIRROR_ACTIVE : ICON_MIRROR_MUTED,
            }}
            style={styles.tabIcon}
            contentFit="contain"
          />
          <Text
            style={[styles.tabLabel, activeTab === 'mirror' && styles.tabLabelActive]}
            numberOfLines={1}
          >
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
          confirmDelete('Delete outfit?', 'Remove this saved look from your favorites?', () => {
            deleteSavedOutfit(outfit.outfitId);
            setDetailOutfit(null);
          })
        }
      />

      {/* Generate Outfit by Garment: full-screen generator/reveal (v1) */}
      {generateSeedGarmentId ? (
        <GeneratedOutfitScreen
          seedGarmentId={generateSeedGarmentId}
          onClose={handleCloseGenerate}
          onDeleteOutfit={(outfit) => {
            deleteSavedOutfit(outfit.outfitId);
            setGenerateSeedGarmentId(null);
          }}
        />
      ) : null}
    </View>
  );
}

const styles = StyleSheet.create({
  root: {
    flex: 1,
    backgroundColor: STUDIO.bg,
  },
  tabBody: {
    flex: 1,
  },
  favoritesContentWrap: {
    flex: 1,
    position: 'relative',
  },
  closetBody: {
    paddingTop: 60,
  },
  header: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
    paddingHorizontal: SPACING.page,
    paddingBottom: SPACING.sm,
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
  headerIconBtn: {
    width: 36,
    height: 36,
    borderRadius: RADIUS.pill,
    borderWidth: 1,
    borderColor: STUDIO.borderHairline,
    backgroundColor: STUDIO.surface,
    alignItems: 'center',
    justifyContent: 'center',
  },
  headerSettingsIcon: {
    width: 17,
    height: 17,
  },
  headerGhostText: {
    fontSize: 13.5,
    fontWeight: '600',
    color: STUDIO.ink,
  },
  filterScroll: {
    flexGrow: 0,
    marginBottom: SPACING.sm,
  },
  filterTrack: {
    paddingHorizontal: SPACING.page,
    gap: 8,
    alignItems: 'center',
  },
  filterChip: {
    height: 34,
    paddingHorizontal: 14,
    borderRadius: RADIUS.pill,
    backgroundColor: STUDIO.surface,
    borderWidth: 1,
    borderColor: STUDIO.borderHairline,
    alignItems: 'center',
    justifyContent: 'center',
  },
  filterChipActive: {
    backgroundColor: STUDIO.ink,
    borderColor: STUDIO.ink,
  },
  filterChipText: {
    fontSize: 13,
    fontWeight: '600',
    color: STUDIO.inkSecondary,
  },
  filterChipTextActive: {
    color: STUDIO.surface,
    fontWeight: '700',
  },
  filterClearChip: {
    height: 34,
    paddingHorizontal: 12,
    borderRadius: RADIUS.pill,
    backgroundColor: STUDIO.surfaceSubtle,
    borderWidth: 1,
    borderColor: STUDIO.borderHairline,
    alignItems: 'center',
    justifyContent: 'center',
  },
  filterClearText: {
    fontSize: 12.5,
    fontWeight: '600',
    color: STUDIO.inkSecondary,
  },
  gridContent: {
    paddingHorizontal: SPACING.page,
    paddingBottom: 24,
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
  enhancingChip: {
    position: 'absolute',
    bottom: 8,
    left: 8,
    zIndex: 2,
    paddingHorizontal: 8,
    paddingVertical: 3,
    borderRadius: RADIUS.pill,
    backgroundColor: STUDIO.accentSoft,
    borderWidth: 1,
    borderColor: STUDIO.accentBorder,
  },
  enhancingChipText: {
    ...MONO_TEXT,
    fontSize: 9.5,
    fontWeight: '700',
    letterSpacing: 0.3,
    color: STUDIO.ink,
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
  ellipsisBtn: {
    position: 'absolute',
    top: 8,
    right: 8,
    width: 28,
    height: 28,
    borderRadius: RADIUS.pill,
    backgroundColor: STUDIO.glassBg,
    borderWidth: 1,
    borderColor: STUDIO.borderHairline,
    alignItems: 'center',
    justifyContent: 'center',
    zIndex: 3,
  },
  ellipsisBtnActive: {
    backgroundColor: STUDIO.surface,
    borderColor: STUDIO.borderStrong,
  },
  ellipsisText: {
    color: STUDIO.ink,
    fontSize: 15,
    fontWeight: '700',
    lineHeight: 17,
  },
  inlineMenu: {
    position: 'absolute',
    top: 40,
    right: 8,
    minWidth: 126,
    backgroundColor: STUDIO.surface,
    borderRadius: RADIUS.sm,
    borderWidth: 1,
    borderColor: STUDIO.borderStrong,
    zIndex: 20,
    shadowColor: STUDIO.shadowColor,
    shadowOffset: { width: 0, height: 4 },
    shadowOpacity: 0.12,
    shadowRadius: 10,
    elevation: 6,
    overflow: 'hidden',
  },
  inlineMenuItem: {
    paddingHorizontal: 12,
    paddingVertical: 10,
  },
  inlineMenuDivider: {
    height: 1,
    backgroundColor: STUDIO.borderHairline,
  },
  inlineMenuItemText: {
    fontSize: 13,
    fontWeight: '600',
    color: STUDIO.ink,
  },
  inlineMenuDeleteText: {
    fontSize: 13,
    fontWeight: '600',
    color: STUDIO.danger,
  },
  selectIndicator: {
    position: 'absolute',
    top: 8,
    right: 8,
    width: 24,
    height: 24,
    borderRadius: RADIUS.pill,
    backgroundColor: STUDIO.glassBg,
    borderWidth: 1.5,
    borderColor: STUDIO.borderStrong,
    alignItems: 'center',
    justifyContent: 'center',
    zIndex: 2,
  },
  selectedBadge: {
    backgroundColor: STUDIO.accentLime,
    borderColor: STUDIO.accentBorder,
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
  primaryDock: {
    paddingHorizontal: SPACING.page,
    paddingTop: SPACING.sm,
    paddingBottom: SPACING.sm,
    backgroundColor: STUDIO.bg,
  },
  primaryCta: {
    width: '100%',
    height: 54,
    borderRadius: RADIUS.md,
    backgroundColor: STUDIO.ctaBg,
    borderWidth: 1,
    borderColor: STUDIO.ctaBorder,
    alignItems: 'center',
    justifyContent: 'center',
  },
  primaryCtaDisabled: {
    backgroundColor: STUDIO.ctaDisabledBg,
    borderColor: STUDIO.borderHairline,
  },
  primaryCtaText: {
    color: STUDIO.ctaText,
    fontSize: 16,
    fontWeight: '700',
    letterSpacing: -0.2,
  },
  primaryCtaTextDisabled: {
    color: STUDIO.ctaDisabledText,
  },
  bulkDeleteCta: {
    width: '100%',
    height: 54,
    borderRadius: RADIUS.md,
    backgroundColor: STUDIO.dangerBg,
    borderWidth: 1,
    borderColor: STUDIO.dangerBorder,
    alignItems: 'center',
    justifyContent: 'center',
  },
  bulkDeleteCtaText: {
    color: STUDIO.danger,
    fontSize: 16,
    fontWeight: '700',
    letterSpacing: -0.2,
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
