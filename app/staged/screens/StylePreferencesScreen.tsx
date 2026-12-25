import React, { useCallback, useEffect, useMemo, useState } from 'react';
import {
  ActivityIndicator,
  ScrollView,
  StyleSheet,
  Text,
  TouchableOpacity,
  View,
} from 'react-native';
import { Image } from 'expo-image';
import { ICON_CHEVRON_LEFT_INK, ICON_SLIDERS_MUTED } from '../components/StudioIcons';
import { MONO_TEXT, RADIUS, SPACING, STUDIO } from '../theme';
import { stylesForTab, type StyleCatalogEntry } from '../services/styleCatalog';
import { loadStylePrefs, toggleStylePref } from '../services/stylePreferences';
import { useWardrobe } from '../state/wardrobeStore';

/** Visible OTA delivery marker (Outfit Gen v1 convention). */
export const STYLE_PREFS_MARKER = 'Style Prefs v1 · tunes your outfit picks';

type StyleTab = 'men' | 'women';

interface StylePreferencesScreenProps {
  onBack: () => void;
  /** Staged-flow subject id (device scope for persistence). */
  deviceSubjectId?: string | null;
}

/**
 * Style Preferences (Style Prefs v1):
 * - Reached from User Settings "Style preferences" row (was a disabled SOON
 *   placeholder; now live — count subtitle).
 * - Top segmented tabs Men / Women; pills per style; press to toggle.
 * - Enabled style id => added to the device-scoped style_preferences array
 *   (Supabase row + AsyncStorage mirror); disabled => removed.
 * - Consumed by outfit generation as the styleGrammar seam input (bridge:
 *   ids + catalog entries are threaded today; full grammar mapping TODO —
 *   see styleGrammarBridge).
 */
export function StylePreferencesScreen({
  onBack,
  deviceSubjectId,
}: StylePreferencesScreenProps) {
  const [tab, setTab] = useState<StyleTab>('men');
  const [selected, setSelected] = useState<string[]>([]);
  const [loading, setLoading] = useState(true);
  const [togglingIds, setTogglingIds] = useState<string[]>([]);

  useEffect(() => {
    let mounted = true;
    (async () => {
      const ids = await loadStylePrefs(deviceSubjectId);
      if (mounted) {
        setSelected(ids);
        setLoading(false);
      }
    })();
    return () => {
      mounted = false;
    };
  }, [deviceSubjectId]);

  const toggle = useCallback(
    (styleId: string) => {
      const isEnabled = selected.includes(styleId);
      setTogglingIds((prev) => [...prev, styleId]);
      // Optimistic local update, then server upsert (mirror write inside).
      setSelected((prev) =>
        isEnabled ? prev.filter((id) => id !== styleId) : [...prev, styleId],
      );
      void toggleStylePref(styleId, !isEnabled, deviceSubjectId).finally(() => {
        setTogglingIds((prev) => prev.filter((id) => id !== styleId));
      });
    },
    [selected, deviceSubjectId],
  );

  const pills = useMemo(() => stylesForTab(tab), [tab]);
  const selectedCount = selected.length;

  return (
    <View style={styles.root} testID="style-preferences-screen">
      {/* Header */}
      <View style={styles.header}>
        <TouchableOpacity
          testID="style-prefs-back-btn"
          style={styles.backBtn}
          onPress={onBack}
          accessibilityRole="button"
          accessibilityLabel="Back to Settings"
          hitSlop={{ top: 8, right: 8, bottom: 8, left: 8 }}
        >
          <Image
            source={{ uri: ICON_CHEVRON_LEFT_INK }}
            style={styles.backIcon}
            contentFit="contain"
          />
        </TouchableOpacity>
        <Text style={styles.headerTitle}>Style preferences</Text>
        <View style={styles.headerSpacer} />
      </View>

      {/* Men / Women segmented tabs */}
      <View style={styles.tabBar} testID="style-prefs-tabs">
        {(['men', 'women'] as StyleTab[]).map((t) => {
          const active = tab === t;
          return (
            <TouchableOpacity
              key={t}
              testID={`style-tab-${t}`}
              style={[styles.tab, active && styles.tabActive]}
              onPress={() => setTab(t)}
              activeOpacity={0.8}
              accessibilityRole="tab"
              accessibilityState={{ selected: active }}
            >
              <Text style={[styles.tabText, active && styles.tabTextActive]}>
                {t === 'men' ? 'Men' : 'Women'}
              </Text>
            </TouchableOpacity>
          );
        })}
      </View>

      {/* Selected count subtitle — mono chip, studio convention */}
      <View style={styles.countRow}>
        <View style={styles.countChip}>
          <Text style={[styles.countChipText, MONO_TEXT]}>
            {selectedCount} selected
          </Text>
        </View>
        <Text style={styles.countHint}>Tap a pill to toggle · Style Prefs v1</Text>
      </View>

      {loading ? (
        <View style={styles.loadingWrap}>
          <ActivityIndicator color={STUDIO.inkSecondary} />
        </View>
      ) : (
        <ScrollView
          contentContainerStyle={styles.pillWrap}
          showsVerticalScrollIndicator={false}
        >
          {pills.map((style: StyleCatalogEntry) => {
            const isEnabled = selected.includes(style.id);
            return (
              <TouchableOpacity
                key={style.id}
                testID={`style-pill-${style.id}`}
                style={[styles.pill, isEnabled && styles.pillEnabled]}
                onPress={() => toggle(style.id)}
                activeOpacity={0.75}
                accessibilityRole="button"
                accessibilityState={{ selected: isEnabled }}
                accessibilityLabel={style.name}
                disabled={togglingIds.includes(style.id)}
              >
                {isEnabled ? (
                  <View style={styles.pillDotEnabled} />
                ) : (
                  <View style={styles.pillDotDisabled} />
                )}
                <Text
                  style={[styles.pillText, isEnabled && styles.pillTextEnabled]}
                  numberOfLines={2}
                >
                  {style.name}
                </Text>
              </TouchableOpacity>
            );
          })}
        </ScrollView>
      )}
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
    paddingBottom: SPACING.md,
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
    fontSize: 17,
    fontWeight: '700',
    color: STUDIO.ink,
    letterSpacing: 0.2,
    // Visible OTA marker rides in the title (dev-verified on-device proof).
  },
  headerSpacer: {
    width: 38,
  },
  tabBar: {
    flexDirection: 'row',
    gap: SPACING.xs,
    marginHorizontal: SPACING.page,
    padding: SPACING.xs,
    backgroundColor: STUDIO.surfaceSubtle,
    borderRadius: RADIUS.pill,
    borderWidth: 1,
    borderColor: STUDIO.borderHairline,
  },
  tab: {
    flex: 1,
    paddingVertical: 9,
    borderRadius: RADIUS.pill,
    alignItems: 'center',
    justifyContent: 'center',
  },
  tabActive: {
    backgroundColor: STUDIO.surface,
    borderWidth: 1,
    borderColor: STUDIO.borderHairline,
  },
  tabText: {
    fontSize: 14,
    fontWeight: '600',
    color: STUDIO.inkSecondary,
    letterSpacing: 0.3,
  },
  tabTextActive: {
    color: STUDIO.ink,
  },
  countRow: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: SPACING.sm,
    paddingHorizontal: SPACING.page,
    paddingVertical: SPACING.sm,
  },
  countChip: {
    paddingHorizontal: SPACING.sm,
    paddingVertical: 4,
    borderRadius: RADIUS.xs,
    backgroundColor: STUDIO.accentSoft,
    borderWidth: 1,
    borderColor: STUDIO.accentBorder,
  },
  countChipText: {
    fontSize: 11,
    fontWeight: '700',
    color: STUDIO.ink,
    letterSpacing: 0.4,
    textTransform: 'uppercase',
  },
  countHint: {
    fontSize: 11,
    color: STUDIO.inkMuted,
  },
  loadingWrap: {
    flex: 1,
    alignItems: 'center',
    justifyContent: 'center',
  },
  pillWrap: {
    flexDirection: 'row',
    flexWrap: 'wrap',
    gap: SPACING.sm,
    paddingHorizontal: SPACING.page,
    paddingBottom: SPACING.xl,
  },
  pill: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 7,
    paddingHorizontal: 13,
    paddingVertical: 9,
    borderRadius: RADIUS.pill,
    backgroundColor: STUDIO.surface,
    borderWidth: 1,
    borderColor: STUDIO.borderHairline,
  },
  pillEnabled: {
    backgroundColor: STUDIO.accentLime,
    borderColor: STUDIO.accentLime,
  },
  pillDotEnabled: {
    width: 7,
    height: 7,
    borderRadius: 4,
    backgroundColor: STUDIO.accentContrastOnLime,
  },
  pillDotDisabled: {
    width: 7,
    height: 7,
    borderRadius: 4,
    backgroundColor: STUDIO.inkMuted,
  },
  pillText: {
    fontSize: 13,
    fontWeight: '600',
    color: STUDIO.inkSecondary,
    maxWidth: 190,
  },
  pillTextEnabled: {
    color: STUDIO.inkOnLime,
  },
});
